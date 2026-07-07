"""
hdgcn_engine.py  —  HD-GCN Sliding-Window Inference Engine.

Pipeline role:
    Reads JointFrame objects (75 joints × 3 channels) from Q_hdgcn,
    maintains a rolling 80-frame deque, and runs the HD-GCN model every
    HDGCN_STRIDE frames once the buffer is full.

    Results are delivered via a thread-safe result_callback(top1_label,
    top1_conf, top5_list) and can also be read from the .latest_prediction
    attribute at any time.

Input tensor shape:   (1, 3, 80, 75)
    C=3  — [x_norm, y_norm, rtmpose_confidence]
    T=80 — sliding window frames
    V=75 — RTMPose Wholebody joints

Inference strategy:
    Sliding window (not gesture-segmentation):
        • Always running — no gesture start/stop detection needed.
        • First prediction fires after 80 frames are collected.
        • Subsequent predictions fire every HDGCN_STRIDE frames.
        • Shows "Collecting N/80" on overlay while buffer is filling.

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
    ):
        super().__init__(daemon=True, name="HDGCNEngine")
        self.input_queue     = input_queue
        self.result_callback = result_callback or self._default_callback
        self.label_map_path  = label_map_path
        self.model_path      = model_path
        self.num_frames      = num_frames
        self.stride          = stride
        self.conf_threshold  = conf_threshold

        self._stop_event     = threading.Event()
        self.device          = _get_device()
        self.model           = None
        self.class_names: dict[int, str] = {}

        # Sliding-window state
        self._buffer: deque[np.ndarray] = deque(maxlen=num_frames)  # each (75, 3)
        self._frames_since_pred          = 0
        self._lock                       = threading.Lock()

        # Latest prediction — safe to read from main thread at any time
        self.latest_prediction: dict = {
            "top1_label": "",
            "top1_conf":  0.0,
            "top5":       [],
            "buffer_len": 0,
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
        Stack the sliding-window deque → (1, 3, 80, 75) model tensor.

        Deque contains num_frames arrays each of shape (75, 3).
        Stack  → (80, 75, 3)
        Permute→ (3, 80, 75)   i.e. (C, T, V)
        Unsqueeze→ (1, 3, 80, 75)
        """
        seq    = np.stack(list(self._buffer), axis=0)        # (80, 75, 3)
        seq    = seq.transpose(2, 0, 1)                       # (3, 80, 75)
        tensor = torch.from_numpy(seq).float().unsqueeze(0)   # (1, 3, 80, 75)
        return tensor.to(self.device)

    def _run_inference(self):
        """Run forward pass and update latest_prediction."""
        with torch.no_grad():
            logits = self.model(self._build_tensor())         # (1, num_classes)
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
                "top1_label": top1_label if top1_conf >= self.conf_threshold else "…",
                "top1_conf":  top1_conf,
                "top5":       top5,
                "buffer_len": len(self._buffer),
            })

        logger.info(
            f"HDGCNEngine: {top1_label}  ({top1_conf:.1%})  "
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
            f"(window={self.num_frames} frames, stride={self.stride}, "
            f"threshold={self.conf_threshold:.0%})"
        )

        _warm_started = False  # True after the first valid frame pre-fills the buffer

        while not self._stop_event.is_set():
            # ── Get next JointFrame ──────────────────────────────────────────
            try:
                jf: JointFrame = self.input_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            # ── NOTE: NO DRAIN here. ─────────────────────────────────────────
            # The sliding-window buffer needs EVERY frame to build a valid
            # temporal sequence. Draining would skip frames and corrupt the
            # temporal pattern the model sees.

            # ── Skip frames where RTMPose found nothing ──────────────────────
            if not jf.landmarks_detected:
                # Still track buffer length for the overlay counter
                with self._lock:
                    self.latest_prediction["buffer_len"] = len(self._buffer)
                continue

            # ── Warm start: pre-fill buffer with ZEROS (not first real frame) ─
            # Filling with the first real frame biases predictions toward the
            # class that happens to match the signer's starting pose. Zeros are
            # neutral: after BN the zero-vector produces z-scores near the BN
            # mean, which gives low-confidence uncertain outputs during the first
            # ~80 real frames while the buffer "refills" with genuine data.
            # This is preferable to confidently mispredicting one wrong class.
            if not _warm_started:
                zero_frame = np.zeros((75, 3), dtype=np.float32)
                for _ in range(self.num_frames):
                    self._buffer.append(zero_frame)
                _warm_started = True
                logger.info(
                    "HDGCNEngine: Warm start — buffer pre-filled with zeros. "
                    "First predictions may be low-confidence until buffer fills (~80 real frames)."
                )


            # ── Append to sliding window ────────────────────────────────────
            self._buffer.append(jf.joints)   # (75, 3)  — deque auto-pops oldest
            self._frames_since_pred += 1

            with self._lock:
                self.latest_prediction["buffer_len"] = len(self._buffer)

            # ── Fire inference every STRIDE real frames ──────────────────────
            # Warm start guarantees buffer is always full — no length check needed.
            if self._frames_since_pred >= self.stride:
                self._frames_since_pred = 0
                try:
                    self._run_inference()
                except Exception as exc:
                    logger.error(f"HDGCNEngine: Inference failed — {exc}", exc_info=True)

        logger.info("HDGCNEngine stopped.")
