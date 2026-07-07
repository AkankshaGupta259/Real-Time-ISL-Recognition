"""
hdgcn_model.py  —  HD-GCN (Hierarchically Decoupled Graph Convolutional Network)
                   Standalone Python module, extracted from HDGCN_ISL_Pipeline.ipynb.

Input tensor shape:  (N, C=3, T=80, V=75)
    N  = batch size (1 for live inference)
    C  = 3 channels  [x_norm, y_norm, rtmpose_confidence]
    T  = 80 time frames
    V  = 75 joints (RTMPose-X Wholebody 75-keypoint skeleton)

Joint layout:
    [  0-12 ]  13 body keypoints  (nose, eyes, ears, shoulders, elbows, wrists, hips)
    [ 13-32 ]  20 face keypoints  (face_0 … face_19)
    [ 33-53 ]  21 left-hand kps   (lh_root … lh_20)
    [ 54-74 ]  21 right-hand kps  (rh_root … rh_20)

Usage:
    from hdgcn_model import build_hdgcn
    model = build_hdgcn(num_classes=120)
    model.load_state_dict(torch.load("model-weights/HDGCN.pth", map_location="cpu"))
    model.eval()
    out = model(tensor)   # tensor shape (1, 3, 80, 75)
"""

import math
import numpy as np
import torch
import torch.nn as nn
from einops import rearrange, repeat


# ════════════════════════════════════════════════════════════════════════════
# Weight-init helpers
# ════════════════════════════════════════════════════════════════════════════

def conv_init(conv):
    if conv.weight is not None:
        nn.init.kaiming_normal_(conv.weight, mode="fan_out")
    if conv.bias is not None:
        nn.init.constant_(conv.bias, 0)


def bn_init(bn, scale):
    nn.init.constant_(bn.weight, scale)
    nn.init.constant_(bn.bias, 0)


# ════════════════════════════════════════════════════════════════════════════
# Graph — Hierarchical 75-joint RTMPose skeleton
# ════════════════════════════════════════════════════════════════════════════

def _edge2mat(link, num_node):
    A = np.zeros((num_node, num_node))
    for i, j in link:
        A[j, i] = 1
    return A


def _normalize_digraph(A):
    Dl = np.sum(A, axis=0)
    h, w = A.shape
    Dn = np.zeros((w, w))
    for i in range(w):
        if Dl[i] > 0:
            Dn[i, i] = Dl[i] ** (-1)
    return np.dot(A, Dn)


class Graph:
    """
    Hierarchical adjacency tensor for the 75-joint skeleton.
    Produces self.A  shape (L, 3, 75, 75)  where L = number of hierarchy levels.
    """

    def __init__(self, num_node: int = 75, center: int = 0):
        self.num_node = num_node
        self.center   = center
        self._build_edges()
        A_adj          = _edge2mat(self.edge, num_node)
        self.hop_dis   = self._get_hop_distance(num_node, A_adj, max_hop=num_node)
        self.groups    = self._build_hierarchical_groups()
        self.edgeset   = self._build_edgeset(self.groups)
        self.A         = self._get_hierarchical_graph()

    # ── Skeleton topology ────────────────────────────────────────────────────

    def _build_edges(self):
        upper_body = [
            (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
            (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
            (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
            (11, 23), (12, 24), (23, 24),
        ]
        left_hand = [
            (33, 34), (34, 35), (35, 36), (36, 37),
            (33, 38), (38, 39), (39, 40), (40, 41),
            (33, 42), (42, 43), (43, 44), (44, 45),
            (33, 46), (46, 47), (47, 48), (48, 49),
            (33, 50), (50, 51), (51, 52), (52, 53),
        ]
        right_hand = [
            (54, 55), (55, 56), (56, 57), (57, 58),
            (54, 59), (59, 60), (60, 61), (61, 62),
            (54, 63), (63, 64), (64, 65), (65, 66),
            (54, 67), (67, 68), (68, 69), (69, 70),
            (54, 71), (71, 72), (72, 73), (73, 74),
        ]
        body_hand = [(15, 33), (16, 54)]
        self.edge = upper_body + left_hand + right_hand + body_hand

    # ── Hop distance ─────────────────────────────────────────────────────────

    @staticmethod
    def _get_hop_distance(num_node, A, max_hop):
        A_sym    = A + A.T
        hop_dis  = np.zeros((num_node, num_node)) + np.inf
        mats     = [np.linalg.matrix_power(A_sym, d) for d in range(max_hop + 1)]
        arrive   = np.stack(mats) > 0
        for d in range(max_hop, -1, -1):
            hop_dis[arrive[d]] = d
        return hop_dis

    # ── Hierarchy ────────────────────────────────────────────────────────────

    def _build_hierarchical_groups(self):
        dists    = self.hop_dis[self.center]
        max_dist = int(np.max(dists[dists < np.inf]))
        groups   = []
        for d in range(max_dist + 1):
            nodes = np.where(dists == d)[0].tolist()
            if nodes:
                groups.append(nodes)
        return groups

    def _build_edgeset(self, groups):
        identity          = []
        forward_hierarchy = []
        reverse_hierarchy = []
        for i in range(len(groups) - 1):
            self_link = groups[i] + groups[i + 1]
            identity.append([(n, n) for n in self_link])
            forward_hierarchy.append(
                [(j, k) for j in groups[i] for k in groups[i + 1]]
            )
            reverse_hierarchy.append(
                [(j, k) for j in groups[-1 - i] for k in groups[-2 - i]]
            )
        edges = []
        for i in range(len(groups) - 1):
            edges.append([
                identity[i],
                forward_hierarchy[i],
                reverse_hierarchy[-1 - i],
            ])
        return edges

    def _get_hierarchical_graph(self):
        A = []
        for edges in self.edgeset:
            I       = _edge2mat(edges[0], self.num_node)
            Forward = _normalize_digraph(_edge2mat(edges[1], self.num_node))
            Reverse = _normalize_digraph(_edge2mat(edges[2], self.num_node))
            A.append(np.stack((I, Forward, Reverse)))
        return np.stack(A)   # (L, 3, 75, 75)


# ════════════════════════════════════════════════════════════════════════════
# Temporal convolution blocks
# ════════════════════════════════════════════════════════════════════════════

class TemporalConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1):
        super().__init__()
        pad      = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=(kernel_size, 1),
            padding=(pad, 0), stride=(stride, 1), dilation=(dilation, 1), bias=False,
        )
        self.bias = nn.Parameter(torch.zeros(1, out_channels, 1, 1), requires_grad=True)
        self.bn   = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return self.bn(self.conv(x) + self.bias)


class MultiScale_TemporalConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1,
                 dilations=(1, 2), residual=True, residual_kernel_size=1):
        super().__init__()
        assert out_channels % (len(dilations) + 2) == 0
        branch_ch = out_channels // (len(dilations) + 2)
        ks_list   = [kernel_size] * len(dilations)

        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, branch_ch, 1, padding=0),
                nn.BatchNorm2d(branch_ch),
                nn.ReLU(inplace=True),
                TemporalConv(branch_ch, branch_ch, kernel_size=ks, stride=stride, dilation=d),
            )
            for ks, d in zip(ks_list, dilations)
        ])
        # MaxPool branch
        self.branches.append(nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, 1, padding=0),
            nn.BatchNorm2d(branch_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((3, 1), stride=(stride, 1), padding=(1, 0)),
            nn.BatchNorm2d(branch_ch),
        ))
        # Identity-like branch
        self.branches.append(nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, 1, padding=0, stride=(stride, 1)),
            nn.BatchNorm2d(branch_ch),
        ))

        if not residual:
            self.residual = lambda x: 0
        elif in_channels == out_channels and stride == 1:
            self.residual = lambda x: x
        else:
            self.residual = TemporalConv(in_channels, out_channels,
                                         kernel_size=residual_kernel_size, stride=stride)

    def forward(self, x):
        out = torch.cat([b(x) for b in self.branches], dim=1)
        return out + self.residual(x)


# ════════════════════════════════════════════════════════════════════════════
# EdgeConv (dynamic graph features)
# ════════════════════════════════════════════════════════════════════════════

class EdgeConv(nn.Module):
    def __init__(self, in_channels, out_channels, k):
        super().__init__()
        self.k    = k
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True, negative_slope=0.2),
        )
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)

    def forward(self, x, dim=4):
        if dim == 3:
            _N, _C, _L = x.size()
            T = None
        else:
            _N, _C, T, _V = x.size()
            x = x.mean(dim=-2, keepdim=False)   # average over T → (N, C, V)

        feat = self._get_graph_feature(x, self.k)
        feat = self.conv(feat)
        feat = feat.max(dim=-1, keepdim=False)[0]

        if dim != 3:
            feat = repeat(feat, "n c v -> n c t v", t=T)
        return feat

    # k-NN helpers ─────────────────────────────────────────────────────────

    def _knn(self, x, k):
        inner             = -2 * torch.matmul(x.transpose(2, 1), x)
        xx                = torch.sum(x ** 2, dim=1, keepdim=True)
        pairwise_distance = -xx - inner - xx.transpose(2, 1)
        return pairwise_distance.topk(k=k, dim=-1)[1]   # (N, V, k)

    def _get_graph_feature(self, x, k, idx=None):
        """Compute edge features for all node pairs in the k-NN graph."""
        N, C, V = x.size()
        if idx is None:
            idx = self._knn(x, k=k)

        # Use x.device instead of x.get_device() to support CPU tensors
        idx_base = torch.arange(0, N, device=x.device).view(-1, 1, 1) * V
        idx      = (idx + idx_base).view(-1)

        x_t     = rearrange(x, "n c v -> n v c")
        feature = rearrange(x_t, "n v c -> (n v) c")[idx, :]
        feature = feature.view(N, V, k, C)
        x_t     = repeat(x_t, "n v c -> n v k c", k=k)
        feature = torch.cat((feature - x_t, x_t), dim=3)
        return rearrange(feature, "n v k c -> n c v k")


# ════════════════════════════════════════════════════════════════════════════
# Attention-Guided Hierarchy Aggregation (AHA)
# ════════════════════════════════════════════════════════════════════════════

class AHA(nn.Module):
    def __init__(self, in_channels, num_layers, groups):
        super().__init__()
        self.num_layers  = num_layers
        inter_ch         = in_channels // 4
        self.layers      = [groups[i] + groups[i + 1] for i in range(len(groups) - 1)]

        self.conv_down  = nn.Sequential(
            nn.Conv2d(in_channels, inter_ch, 1),
            nn.BatchNorm2d(inter_ch),
            nn.ReLU(inplace=True),
        )
        self.edge_conv  = EdgeConv(inter_ch, inter_ch, k=3)
        self.aggregate  = nn.Conv1d(inter_ch, in_channels, 1)
        self.sigmoid    = nn.Sigmoid()

    def forward(self, x):
        N, C, L, T, V = x.size()
        x_t       = x.max(dim=-2, keepdim=False)[0]   # (N, C, L, V)
        x_t       = self.conv_down(x_t)                # (N, inter, L, V)

        x_sampled = []
        for i in range(self.num_layers):
            s = x_t[:, :, i, self.layers[i]].mean(dim=-1, keepdim=True)
            x_sampled.append(s)
        x_sampled = torch.cat(x_sampled, dim=2)        # (N, inter, L, 1)

        att = self.edge_conv(x_sampled, dim=3)          # (N, inter, L, 1)
        att = self.aggregate(att).view(N, C, L, 1, 1)  # (N, C, L, 1, 1)
        return (x * self.sigmoid(att)).sum(dim=2)       # (N, C, T, V)


# ════════════════════════════════════════════════════════════════════════════
# Hierarchically-Decoupled Graph Convolution (HD_Gconv)
# ════════════════════════════════════════════════════════════════════════════

class HD_Gconv(nn.Module):
    def __init__(self, in_channels, out_channels, A,
                 adaptive=True, residual=True, att=False, groups=None):
        super().__init__()
        self.num_layers = A.shape[0]
        self.num_subset = A.shape[1]
        self.att        = att
        inter_ch        = out_channels // (self.num_subset + 1)

        self.PA       = nn.Parameter(torch.from_numpy(A.astype(np.float32)),
                                     requires_grad=True)
        self.conv_down = nn.ModuleList()
        self.conv      = nn.ModuleList()

        for _i in range(self.num_layers):
            self.conv_down.append(nn.Sequential(
                nn.Conv2d(in_channels, inter_ch, 1),
                nn.BatchNorm2d(inter_ch),
                nn.ReLU(inplace=True),
            ))
            conv_d = nn.ModuleList()
            for _j in range(self.num_subset):
                conv_d.append(nn.Sequential(
                    nn.Conv2d(inter_ch, inter_ch, 1),
                    nn.BatchNorm2d(inter_ch),
                ))
            conv_d.append(EdgeConv(inter_ch, inter_ch, k=5))
            self.conv.append(conv_d)

        if self.att and groups is not None:
            self.aha = AHA(out_channels, num_layers=self.num_layers, groups=groups)

        if residual:
            self.down = (
                nn.Sequential(nn.Conv2d(in_channels, out_channels, 1),
                               nn.BatchNorm2d(out_channels))
                if in_channels != out_channels else lambda x: x
            )
        else:
            self.down = lambda x: 0

        self.bn   = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        A   = self.PA
        out = []
        for i in range(self.num_layers):
            x_down = self.conv_down[i](x)
            y      = [self.conv[i][j](
                          torch.einsum("n c t u, v u -> n c t v", x_down, A[i, j])
                      ) for j in range(self.num_subset)]
            y.append(self.conv[i][-1](x_down))
            out.append(torch.cat(y, dim=1))

        out = torch.stack(out, dim=2)                 # (N, C, L, T, V)
        out = self.aha(out) if self.att else out.sum(dim=2)
        out = self.bn(out) + self.down(x)
        return self.relu(out)


# ════════════════════════════════════════════════════════════════════════════
# TCN-GCN unit
# ════════════════════════════════════════════════════════════════════════════

class TCN_GCN_unit(nn.Module):
    def __init__(self, in_channels, out_channels, A,
                 stride=1, residual=True, adaptive=True,
                 kernel_size=5, dilations=(1, 2), att=True, groups=None):
        super().__init__()
        self.gcn1 = HD_Gconv(in_channels, out_channels, A,
                              adaptive=adaptive, att=att, groups=groups)
        self.tcn1 = MultiScale_TemporalConv(out_channels, out_channels,
                                             kernel_size=kernel_size, stride=stride,
                                             dilations=dilations, residual=False)
        self.relu = nn.ReLU(inplace=True)

        if not residual:
            self.residual = lambda x: 0
        elif in_channels == out_channels and stride == 1:
            self.residual = lambda x: x
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        return self.relu(self.tcn1(self.gcn1(x)) + self.residual(x))


# ════════════════════════════════════════════════════════════════════════════
# HD-GCN Model
# ════════════════════════════════════════════════════════════════════════════

class HDGCN_Model(nn.Module):
    """
    HD-GCN  (Hierarchically Decoupled GCN) for sign-language classification.

    Args:
        num_class:   Number of output classes.
        num_point:   Number of skeleton joints (75).
        in_channels: Input channels per joint (3 = x, y, confidence).
        drop_out:    Dropout rate before final FC.
        adaptive:    Whether adjacency is learnable.
    """

    def __init__(self, num_class: int, num_point: int = 75,
                 in_channels: int = 3, drop_out: float = 0.5, adaptive: bool = True):
        super().__init__()
        graph  = Graph(num_node=num_point)
        A      = graph.A        # (L, 3, 75, 75)
        groups = graph.groups

        self.data_bn = nn.BatchNorm1d(in_channels * num_point)

        base = 64
        self.l1  = TCN_GCN_unit(in_channels, base,    A, residual=False, adaptive=adaptive, att=False, groups=groups)
        self.l2  = TCN_GCN_unit(base,        base,    A, adaptive=adaptive, groups=groups)
        self.l3  = TCN_GCN_unit(base,        base,    A, adaptive=adaptive, groups=groups)
        self.l4  = TCN_GCN_unit(base,        base,    A, adaptive=adaptive, groups=groups)
        self.l5  = TCN_GCN_unit(base,        base*2,  A, stride=2, adaptive=adaptive, groups=groups)
        self.l6  = TCN_GCN_unit(base*2,      base*2,  A, adaptive=adaptive, groups=groups)
        self.l7  = TCN_GCN_unit(base*2,      base*2,  A, adaptive=adaptive, groups=groups)
        self.l8  = TCN_GCN_unit(base*2,      base*4,  A, stride=2, adaptive=adaptive, groups=groups)
        self.l9  = TCN_GCN_unit(base*4,      base*4,  A, adaptive=adaptive, groups=groups)
        self.l10 = TCN_GCN_unit(base*4,      base*4,  A, adaptive=adaptive, groups=groups)

        self.fc = nn.Linear(base * 4, num_class)
        nn.init.normal_(self.fc.weight, 0, math.sqrt(2.0 / num_class))
        bn_init(self.data_bn, 1)

        self.drop_out = nn.Dropout(drop_out) if drop_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C, T, V) tensor
        Returns:
            logits: (N, num_class)
        """
        N, C, T, V = x.size()

        # BatchNorm expects (N, V*C, T)
        x = rearrange(x, "n c t v -> n (v c) t").contiguous()
        x = self.data_bn(x)
        x = rearrange(x, "n (v c) t -> n c t v", v=V).contiguous()

        x = self.l1(x)
        x = self.l2(x)
        x = self.l3(x)
        x = self.l4(x)
        x = self.l5(x)
        x = self.l6(x)
        x = self.l7(x)
        x = self.l8(x)
        x = self.l9(x)
        x = self.l10(x)

        # Global average pooling over (T, V) → (N, C_new)
        c_new = x.size(1)
        x     = x.view(N, c_new, -1).mean(2)
        x     = self.drop_out(x)
        return self.fc(x)


# ════════════════════════════════════════════════════════════════════════════
# Factory
# ════════════════════════════════════════════════════════════════════════════

def build_hdgcn(num_classes: int = 120, num_point: int = 75,
                in_channels: int = 3) -> HDGCN_Model:
    """Convenience factory — creates a fresh model with the given class count."""
    return HDGCN_Model(num_class=num_classes, num_point=num_point,
                       in_channels=in_channels)
