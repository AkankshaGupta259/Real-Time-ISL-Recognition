"""
data_models.py — Strict Dataclass Schema for Inter-Engine Communication.

Defines the objects that flow through the 5 queues of the pipeline.
Using typed dataclasses instead of plain dicts enforces a strict schema,
prevents silent key-name bugs, and makes queue contents self-documenting.

Queue topology:
    ReceiverEngine  → [Queue_1: RawFrame]       → BoundingBoxEngine
    BoundingBoxEngine → [Queue_2: CroppedFrame] → LandmarkEngine
    LandmarkEngine  → [Queue_3: FeatureVector]  → DecisionEngine
    DecisionEngine  → [Queue_4: GestureBuffer]  → TemporalEngine
    TemporalEngine  → [Queue_5: FixedMatrix]    → InferenceEngine
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List
import numpy as np
import time


# ════════════════════════════════════════════════════════════════════════════
# Queue 1 payload
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class RawFrame:
    """
    Decoded video frame as received from the app stream.
    Output of ReceiverEngine, input to BoundingBoxEngine.
    """
    frame:      np.ndarray       # BGR image, shape (H, W, 3), dtype uint8
    timestamp:  float = field(default_factory=time.time)  # epoch seconds (from receiver)
    frame_id:   int   = 0        # monotonically increasing counter for ordering


# ════════════════════════════════════════════════════════════════════════════
# Queue 2 payload
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class CroppedFrame:
    """
    512×512 BGR crop centred on the signer's stabilised torso anchor.
    Output of BoundingBoxEngine, input to LandmarkEngine.
    """
    frame:     np.ndarray   # BGR image, shape (512, 512, 3), dtype uint8
    timestamp: float = 0.0
    frame_id:  int   = 0
    anchor_x:  float = 256.0   # torso anchor X in ORIGINAL frame pixel coords
    anchor_y:  float = 256.0   # torso anchor Y in ORIGINAL frame pixel coords
    yolo_detected: bool = True  # False if YOLO found no person → fallback anchor used


# ════════════════════════════════════════════════════════════════════════════
# Queue 3 payload
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class FeatureVector:
    """
    150 normalised 2D landmark coordinates for a single frame  (75 kps × 2).
    Output of LandmarkEngine, input to DecisionEngine.

    Feature layout (150 floats) — RTMPose-X Wholebody 75-keypoint skeleton:
        [  0: 26]  → 13 body  keypoints × 2D  (nose … right_hip)
        [ 26: 66]  → 20 face  keypoints × 2D  (face_0 … face_19)
        [ 66:108]  → 21 left-hand kps   × 2D  (lh_root … lh_20)
        [108:150]  → 21 right-hand kps  × 2D  (rh_root … rh_20)

    All coordinates are normalised (shoulder-width):
        root  = midpoint(kp[5]=left_shoulder, kp[6]=right_shoulder)
        D_ref = ||kp[5] − kp[6]||
        P_norm = (P_raw − root) / D_ref
    """
    features:           np.ndarray   # shape (150,), dtype float32
    timestamp:          float = 0.0
    frame_id:           int   = 0
    landmarks_detected: bool  = True  # False → features are all-zero, skip in decision


# ════════════════════════════════════════════════════════════════════════════
# Queue 4 payload
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class GestureBuffer:
    """
    A complete, variable-length sign gesture window.
    Output of DecisionEngine, input to TemporalEngine.

    frames      → list of np.ndarray, each shape (150,)
    timestamps  → list of float epoch seconds, one per frame
    """
    frames:         List[np.ndarray]
    timestamps:     List[float]
    start_frame_id: int = 0
    end_frame_id:   int = 0

    @property
    def num_frames(self) -> int:
        return len(self.frames)


# ════════════════════════════════════════════════════════════════════════════
# Queue 5 payload
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class FixedMatrix:
    """
    Time-normalised (30, 150) feature matrix ready for model inference.
    Output of TemporalEngine, input to InferenceEngine.
    """
    matrix:          np.ndarray                  # shape (30, 150), dtype float32
    source_gesture:  Optional[GestureBuffer] = None   # kept for debug/traceability


# ════════════════════════════════════════════════════════════════════════════
# HD-GCN queue payload  (Q_hdgcn — LandmarkEngine → HDGCNEngine)
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class JointFrame:
    """
    Per-frame 75-joint array consumed by HDGCNEngine's sliding-window buffer.

    Layout (75 rows, 3 columns):
        col 0  x_norm       — shoulder-width normalised X coordinate
        col 1  y_norm       — shoulder-width normalised Y coordinate
        col 2  confidence   — RTMPose per-joint detection score  (0 … 1)

    Joint ordering  (RTMPose Wholebody 75-pt):
        [ 0-12 ]  13 body keypoints
        [13-32 ]  20 face keypoints
        [33-53 ]  21 left-hand keypoints
        [54-74 ]  21 right-hand keypoints
    """
    joints:             np.ndarray   # shape (75, 3), dtype float32
    timestamp:          float = 0.0
    frame_id:           int   = 0
    landmarks_detected: bool  = True  # False → joints are zero-filled, skip in HDGCN

