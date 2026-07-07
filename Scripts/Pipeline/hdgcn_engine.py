"""
hdgcn_engine.py  —  HD-GCN Temporal-Tiling Inference Engine.

Pipeline role:
    Reads JointFrame objects (75 joints × 3 channels) from Q_hdgcn,
    maintains a short deque of the last HDGCN_TILE_WINDOW *detected* frames,
    tiles them to 80 when building the model input tensor, and runs the
    HD-GCN model every HDGCN_STRIDE landmark frames.

    Results are delivered via a thread-safe result_callback(top1_label,
    top1_conf, top5_list) and can also be read from the .latest_prediction
    attribute at any time.

Input tensor shape:   (1, 3, 80, 75)
    C=3  — [x_norm, y_norm, rtmpose_confidence]
    T=80 — tiled from recent TILE_WINDOW frames
    V=75 — RTMPose Wholebody joints

Why temporal tiling?
    Training data used ~25fps video → T=80 ≈ 3.2 seconds of sign motion.
    Live RTMPose runs at ~1fps → a raw 80-frame window spans ~80 seconds
    of mixed history that overwhelms any individual sign signal.
    Tiling the last TILE_WINDOW (≈5) real frames to fill T=80 ensures the
    model always sees the *current* sign (≈5 s), not 80 s of history.

Thread safety:
    .latest_prediction is a plain dict updated under a threading.Lock.
    Reading it from the main (display) thread is safe.
"""

import json
import os
import sys
import queue
import threading
import logging
from collections import deque
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from data_models import JointFrame
import config

logger = logging.getLogger(__name__)

# Path to the Pipeline directory so hdgcn_model is importable
_PIPELINE_DIR = os.path.dirname(__file__)


def _get_device():
    """Prefer AMD GPU (DirectML) → CUDA → CPU."""
    try:
        import torch_directml
        dev = torch_directml.device(0)
        logger.info(f"HDGCNEngine: AMD GPU via DirectML — {torch_directml.device_name(0)}")
        return dev
    except ImportError:
        pass
    if torch.cuda.is_available():
        logger.info(f"HDGCNEngine: CUDA GPU — {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    logger.info("HDGCNEngine: CPU (no GPU found).")
    return torch.device("cpu")


class HDGCNEngine(threading.Thread):
    """
    Sliding-window HD-GCN inference thread.

    Args:
        input_queue:       Queue of JointFrame objects (from LandmarkEngine).
        result_callback:   callable(top1_label, top1_conf, top5)
                           called on every new prediction.
                           top5  = list of (label_str, conf_float) — 5 items.
        label_map_path:    Path to label_map.json  {class_name: class_id}.
        model_path:        Path to HDGCN.pth checkpoint.
        num_frames:        Sliding-window width (default 80 — must match training).
        stride:            Run inference every N new frames (default 8).
        conf_threshold:    Suppress predictions below this confidence.
    """

    def __init__(
        self,
        input_queue:     queue.Queue,
        result_callback: Optional[Callable] = None,
        label_map_path:  str  = config.LABEL_MAP_PATH,
        model_path:      str  = config.HDGCN_MODEL_PATH,
        num_frames:      int  = config.HDGCN_NUM_FRAMES,
        stride:          int  = config.HDGCN_STRIDE,
        conf_threshold:  float = config.HDGCN_CONF_THRESH,
        tile_window:     int  = config.HDGCN_TILE_WINDOW,
    ):
        super().__init__(daemon=True, name="HDGCNEngine")
        self.input_queue     = input_queue
        self.result_callback = result_callback or self._default_callback
        self.label_map_path  = label_map_path
        self.model_path      = model_path
        self.num_frames      = num_frames   # 80 — model input width
        self.stride          = stride       # 1  — infer every new frame
        self.conf_threshold  = conf_threshold
        self.tile_window     = tile_window  # 5  — recent frames for tiling

        self._stop_event     = threading.Event()
        self.device          = _get_device()
        self.model           = None
        self.class_names: dict[int, str] = {}

        # ── Temporal tiling buffers ────────────────────────────────────────────
        # _tile_buf: last tile_window DETECTED frames (only real sign data)
        # _raw_buf : full 80-frame window (kept for stats / debug only)
        self._tile_buf: deque[np.ndarray] = deque(maxlen=tile_window)  # (75,3) each
        self._raw_buf:  deque[np.ndarray] = deque(maxlen=num_frames)   # backup
        self._frames_since_pred           = 0
        self._lock                        = threading.Lock()

        # Latest prediction — safe to read from main thread at any time
        self.latest_prediction: dict = {
            "top1_label": "",
            "top1_conf":  0.0,
            "top5":       [],
            "tile_frames": 0,
        }

    def stop(self):
        self._stop_event.set()

    # ──────────────────────────────────────────────────────────────────────────
    # Default console callback
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _default_callback(top1_label: str, top1_conf: float,
                          top5: list[tuple[str, float]]):
        sep = "─" * 51
        print(f"\n{sep}")
        print(f"  HD-GCN Prediction")
        print(sep)
        for rank, (label, conf) in enumerate(top5, start=1):
            marker = "▶" if rank == 1 else " "
            print(f"  {marker} Top-{rank}: {label:<30}  {conf*100:5.1f}%")
        print(sep)

    # ──────────────────────────────────────────────────────────────────────────
    # Initialisation helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _load_label_map(self):
        with open(self.label_map_path, "r") as f:
            raw = json.load(f)
        # label_map.json format: {class_name: class_id}
        self.class_names = {int(v): k for k, v in raw.items()}
        logger.info(f"HDGCNEngine: {len(self.class_names)} classes loaded.")

    def _load_model(self):
        sys.path.insert(0, _PIPELINE_DIR)
        from hdgcn_model import build_hdgcn

        state_dict = torch.load(
            self.model_path, map_location="cpu", weights_only=False
        )
        num_classes = state_dict["fc.weight"].shape[0]

        model = build_hdgcn(num_classes=num_classes)
        # strict=False in case of minor key mismatches
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            logger.warning(f"HDGCNEngine: Missing keys (may be OK): {missing[:5]}")
        if unexpected:
            logger.warning(f"HDGCNEngine: Unexpected keys (ignored): {unexpected[:5]}")

        model.to(self.device).eval()
        self.model = model
        logger.info(
            f"HDGCNEngine: HD-GCN loaded  "
            f"({num_classes} classes, {sum(p.numel() for p in model.parameters()):,} params)"
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Inference helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _build_tensor(self) -> torch.Tensor:
        """
        Tile the last TILE_WINDOW detected frames to fill num_frames (80).

        Example (tile_window=5, num_frames=80):
            tile_buf = [f1, f2, f3, f4, f5]  → repeated 16× → 80 frames

        This corrects the FPS mismatch:
            Training  ~25fps → T=80 ≈ 3.2 s of motion-rich content
            Live  RTMPose ~1fps → T=80 would span 80 s of history
            Tiling 5 real frames → model sees ≈5 s of CURRENT sign × 16
        """
        frames = list(self._tile_buf)   # [f1, ..., f_N]  N = 1..tile_window
        n = len(frames)
        # Tile to exactly num_frames
        reps   = (self.num_frames + n - 1) // n  # ceil division
        tiled  = (frames * reps)[:self.num_frames]          # exactly 80
        seq    = np.stack(tiled, axis=0)                    # (80, 75, 3)
        seq    = seq.transpose(2, 0, 1)                     # (3, 80, 75)
        return torch.from_numpy(seq).float().unsqueeze(0).to(self.device)  # (1,3,80,75)

    def _run_inference(self):
        """Run forward pass, log tensor stats, update latest_prediction."""
        tensor = self._build_tensor()

        # ── Diagnostic: print tensor stats every 10 inferences ────────────────
        if not hasattr(self, '_infer_count'):
            self._infer_count = 0
        self._infer_count += 1
        if self._infer_count % 10 == 1:   # 1st, 11th, 21st, ...
            t_np = tensor[0].cpu().numpy()  # (3, 80, 75)
            xch, ych, cch = t_np[0], t_np[1], t_np[2]
            logger.info(
                f"HDGCNEngine [tensor stats #{self._infer_count}]  "
                f"X: [{xch.min():.2f}, {xch.max():.2f}] mean={xch.mean():.3f}  "
                f"Y: [{ych.min():.2f}, {ych.max():.2f}] mean={ych.mean():.3f}  "
                f"conf mean={cch.mean():.3f}  "
                f"tile_frames={len(self._tile_buf)}"
            )

        with torch.no_grad():
            logits = self.model(tensor)                       # (1, num_classes)
            probs  = F.softmax(logits, dim=-1)[0]             # (num_classes,)

        top5_idx   = probs.topk(5).indices.cpu().tolist()
        top5_probs = probs.topk(5).values.cpu().tolist()

        top1_label = self.class_names.get(top5_idx[0], f"CLASS_{top5_idx[0]}")
        top1_conf  = float(top5_probs[0])
        top5       = [
            (self.class_names.get(idx, f"CLASS_{idx}"), float(p))
            for idx, p in zip(top5_idx, top5_probs)
        ]

        with self._lock:
            self.latest_prediction.update({
                "top1_label":  top1_label if top1_conf >= self.conf_threshold else "...",
                "top1_conf":   top1_conf,
                "top5":        top5,
                "tile_frames": len(self._tile_buf),
            })

        logger.info(
            f"HDGCNEngine: {top1_label}  ({top1_conf:.1%})  "
            f"tile={len(self._tile_buf)}  "
            f"| Top-5: {[l for l, _ in top5]}"
        )
        self.result_callback(top1_label, top1_conf, top5)

    # ──────────────────────────────────────────────────────────────────────────
    # Thread main loop
    # ──────────────────────────────────────────────────────────────────────────

    def run(self):
        self._load_label_map()
        self._load_model()
        logger.info(
            f"HDGCNEngine started  "
            f"(tile_window={self.tile_window}, num_frames={self.num_frames}, "
            f"stride={self.stride}, threshold={self.conf_threshold:.0%})"
        )

        while not self._stop_event.is_set():
            # ── Get next JointFrame ──────────────────────────────────────────
            try:
                jf: JointFrame = self.input_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            # ── Skip frames where RTMPose found nothing ──────────────────────
            # Only DETECTED frames go into the tile buffer, so undetected
            # frames are simply ignored (tile buffer preserves previous pose).
            if not jf.landmarks_detected:
                continue

            # ── Add to tile buffer (short recent-frames deque) ───────────────
            # Also append to raw_buf for optional debug inspection.
            self._tile_buf.append(jf.joints)   # (75, 3)
            self._raw_buf.append(jf.joints)
            self._frames_since_pred += 1

            # Update tile_frames count for the display overlay
            with self._lock:
                self.latest_prediction["tile_frames"] = len(self._tile_buf)

            # ── Fire inference every STRIDE real frames ──────────────────────
            # With STRIDE=1, this fires on EVERY detected landmark frame.
            # With tile_window=5 and STRIDE=1, latency ≈ RTMPose period (~1s).
            if self._frames_since_pred >= self.stride:
                self._frames_since_pred = 0
                try:
                    self._run_inference()
                except Exception as exc:
                    logger.error(f"HDGCNEngine: Inference failed — {exc}", exc_info=True)

        logger.info("HDGCNEngine stopped.")

