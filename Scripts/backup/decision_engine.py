"""
decision_engine.py — Motion Trigger & Gesture Segmentation Engine.

Pipeline role:
    Monitors the continuous stream of FeatureVectors and uses wrist + index-
    fingertip velocity to determine when a sign is being actively performed.
    Collects frames into a discrete GestureBuffer and emits it when the sign ends.

State Machine:
    IDLE
      │  velocity > START_THRESHOLD  AND  wrist Y above navel proxy
      ▼
    SIGNING
      │  (a) velocity < STOP_THRESHOLD for ≥ STOP_FRAMES_REQUIRED frames  → flush
      │  (b) buffer length ≥ BUFFER_MAX_FRAMES (safety cap)               → flush
      ▼
    IDLE

Velocity formula (per frame pair):
    v_t = ‖wrist_t − wrist_{t−1}‖  +  ‖fingertip_t − fingertip_{t−1}‖

    Left and right sides are computed independently; the dominant (higher) side is used.

Ready-state check (navel proxy):
    In normalised coords (root = shoulder midpoint, D_ref = shoulder width):
    A wrist is "raised" if its normalised Y < NAVEL_Y_THRESHOLD (≈ 0.5 units
    below the shoulder centre, which approximates navel height).

# Feature index reference (from data_models.py / config.py — RTMPose 150-feature layout):
#
# Feature layout:  [0:26] body | [26:66] face | [66:108] L-hand | [108:150] R-hand
#
# feature_index = keypoint_index_in_75pt_set × 2
#
#   lh_root = kp33  →  feat[66], feat[67]
#   rh_root = kp54  →  feat[108], feat[109]
#   lh_8    = kp41  →  feat[82],  feat[83]   (index fingertip, MediaPipe/RTMPose convention)
#   rh_8    = kp62  →  feat[124], feat[125]

Inputs:  FeatureVector (from Queue_3)
Outputs: GestureBuffer (to Queue_4)
"""

import queue
import threading
import logging
import numpy as np
from enum import Enum, auto

from data_models import FeatureVector, GestureBuffer
import config

logger = logging.getLogger(__name__)

_LW_X, _LW_Y = 66,  67    # Left  Wrist  = lh_root (kp33 × 2 = 66)
_RW_X, _RW_Y = 108, 109   # Right Wrist  = rh_root (kp54 × 2 = 108)
_LF_X, _LF_Y = 82,  83    # Left  Index Tip = lh_8  (kp41 × 2 = 82)
_RF_X, _RF_Y = 124, 125   # Right Index Tip = rh_8  (kp62 × 2 = 124)

# A wrist Y coordinate (normalised) below this threshold means the hand is
# above the navel proxy (shoulder is Y=0; positive Y is downward).
_NAVEL_Y_THRESHOLD = 0.5


class _State(Enum):
    IDLE    = auto()
    SIGNING = auto()


class DecisionEngine(threading.Thread):
    """
    Pops FeatureVector from Queue_3, manages sign-state machine,
    pushes completed GestureBuffer objects to Queue_4.
    """

    def __init__(self, input_queue: queue.Queue, output_queue: queue.Queue):
        super().__init__(daemon=True, name="DecisionEngine")
        self.input_queue  = input_queue
        self.output_queue = output_queue
        self._stop_event  = threading.Event()

        self._state      = _State.IDLE
        self._buffer: list[FeatureVector] = []
        self._prev_feat: np.ndarray | None = None
        self._stop_count = 0

    def stop(self):
        self._stop_event.set()

    # ──────────────────────────────────────────────────────────────────────────
    # Kinematics
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _dist(f: np.ndarray, g: np.ndarray, xi: int, yi: int) -> float:
        dx = f[xi] - g[xi]
        dy = f[yi] - g[yi]
        return float(np.sqrt(dx * dx + dy * dy))

    def _velocity(self, curr: np.ndarray, prev: np.ndarray) -> float:
        """
        Combined wrist + fingertip velocity.
        Uses the dominant (higher-velocity) hand.

            v_t = ‖wrist_t − wrist_{t−1}‖  +  ‖fingertip_t − fingertip_{t−1}‖
        """
        v_left  = (self._dist(curr, prev, _LW_X, _LW_Y)
                 + self._dist(curr, prev, _LF_X, _LF_Y))
        v_right = (self._dist(curr, prev, _RW_X, _RW_Y)
                 + self._dist(curr, prev, _RF_X, _RF_Y))
        return max(v_left, v_right)

    @staticmethod
    def _wrists_raised(feat: np.ndarray) -> bool:
        """
        Returns True if at least one wrist is above the navel proxy.
        Normalised Y < _NAVEL_Y_THRESHOLD means the hand is raised relative
        to the shoulder midpoint.
        """
        return feat[_LW_Y] < _NAVEL_Y_THRESHOLD or feat[_RW_Y] < _NAVEL_Y_THRESHOLD

    # ──────────────────────────────────────────────────────────────────────────
    # Buffer management
    # ──────────────────────────────────────────────────────────────────────────

    def _flush(self):
        """Package buffer → GestureBuffer and push to Queue_4."""
        if len(self._buffer) < 2:
            self._buffer.clear()
            self._stop_count = 0
            return

        gb = GestureBuffer(
            frames         = [fv.features for fv in self._buffer],
            timestamps     = [fv.timestamp for fv in self._buffer],
            start_frame_id = self._buffer[0].frame_id,
            end_frame_id   = self._buffer[-1].frame_id,
        )
        try:
            self.output_queue.put(gb, timeout=0.2)
            logger.info(
                f"DecisionEngine: Gesture emitted  "
                f"frames={gb.num_frames}  "
                f"id={gb.start_frame_id}→{gb.end_frame_id}"
            )
        except queue.Full:
            logger.warning("DecisionEngine: Queue_4 full — gesture dropped.")

        self._buffer.clear()
        self._stop_count = 0

    # ──────────────────────────────────────────────────────────────────────────
    # Thread main loop
    # ──────────────────────────────────────────────────────────────────────────

    def run(self):
        logger.info("DecisionEngine started.")

        while not self._stop_event.is_set():
            try:
                fv: FeatureVector = self.input_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            # Skip frames where MediaPipe found nothing; also reset velocity baseline
            if not fv.landmarks_detected:
                self._prev_feat = None
                continue

            velocity = 0.0
            if self._prev_feat is not None:
                velocity = self._velocity(fv.features, self._prev_feat)
            self._prev_feat = fv.features

            # ── State machine ──────────────────────────────────────────────────
            if self._state == _State.IDLE:
                if (velocity > config.VELOCITY_START_THRESHOLD
                        and self._wrists_raised(fv.features)):
                    self._state = _State.SIGNING
                    self._buffer = [fv]
                    self._stop_count = 0
                    logger.debug(f"DecisionEngine: SIGN START  v={velocity:.2f}")

            elif self._state == _State.SIGNING:
                self._buffer.append(fv)

                if velocity < config.VELOCITY_STOP_THRESHOLD:
                    self._stop_count += 1
                    if self._stop_count >= config.STOP_FRAMES_REQUIRED:
                        logger.debug(f"DecisionEngine: SIGN END (velocity)  v={velocity:.2f}")
                        self._state = _State.IDLE
                        self._flush()
                else:
                    self._stop_count = 0

                # Safety cap
                if len(self._buffer) >= config.BUFFER_MAX_FRAMES:
                    logger.debug("DecisionEngine: SIGN END (buffer cap)")
                    self._state = _State.IDLE
                    self._flush()

        logger.info("DecisionEngine stopped.")
