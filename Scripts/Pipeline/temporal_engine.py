"""
temporal_engine.py — Temporal Normalisation Engine.

Pipeline role:
    Receives a variable-length GestureBuffer (N raw frames, irregular WebRTC
    timestamps) and resamples it to exactly 30 uniformly-spaced frames using
    1D linear interpolation.  The output is a (30, 150) FixedMatrix that all
    classifier models can consume without further reshaping.

Math:
    1. Normalise raw timestamps t₀…t_{N−1} to the unit interval [0, 1]:
           t_norm[i] = (t[i] − t[0]) / (t[N−1] − t[0])
       Edge case: if t[N−1] == t[0] (constant-timestamp stream) → linspace(0,1,N)

    2. Define 30-point uniform target timeline:
           T_target = linspace(0, 1, 30)

    3. For each of the 150 feature dimensions, use scipy interp1d (linear,
       fill_value="extrapolate") to evaluate the feature value at each T_target
       point.

    4. Output: np.ndarray  shape (30, 150), dtype float32

Inputs:  GestureBuffer (from Queue_4)
Outputs: FixedMatrix   (to Queue_5)
"""

import queue
import threading
import logging
import numpy as np
from scipy.interpolate import interp1d

from data_models import GestureBuffer, FixedMatrix
import config

logger = logging.getLogger(__name__)


class TemporalEngine(threading.Thread):
    """
    Pops GestureBuffer from Queue_4, interpolates to TARGET_FRAMES,
    pushes FixedMatrix to Queue_5.
    """

    def __init__(self, input_queue: queue.Queue, output_queue: queue.Queue):
        super().__init__(daemon=True, name="TemporalEngine")
        self.input_queue  = input_queue
        self.output_queue = output_queue
        self._stop_event  = threading.Event()

    def stop(self):
        self._stop_event.set()

    # ──────────────────────────────────────────────────────────────────────────
    # Core interpolation (also used by preprocessing/stage3_interpolation.py)
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def interpolate_to_fixed(
        frames:     list,        # list of np.ndarray, each shape (94,)
        timestamps: list,        # list of float (epoch seconds or frame indices)
    ) -> np.ndarray:
        """
        Resample a variable-length gesture window to exactly TARGET_FRAMES frames.

        Handles edge cases:
          - N == TARGET_FRAMES → return as-is
          - N == 1             → tile the single frame
          - constant timestamps → uniform spacing assumed

        Returns:
            np.ndarray  shape (30, 150), dtype float32
        """
        T    = config.TARGET_FRAMES
        data = np.array(frames, dtype=np.float32)   # (N, 150)
        N    = data.shape[0]

        if N == T:
            return data

        if N == 1:
            return np.tile(data, (T, 1))

        # Normalise timestamps → [0, 1]
        t = np.array(timestamps, dtype=np.float64)
        span = t[-1] - t[0]
        if span < 1e-9:
            t_norm = np.linspace(0.0, 1.0, N)
        else:
            t_norm = (t - t[0]) / span

        t_target  = np.linspace(0.0, 1.0, T)
        interp_fn = interp1d(
            t_norm, data,
            axis=0,
            kind="linear",
            fill_value="extrapolate",
        )
        return interp_fn(t_target).astype(np.float32)   # (30, 94)

    # ──────────────────────────────────────────────────────────────────────────
    # Thread main loop
    # ──────────────────────────────────────────────────────────────────────────

    def run(self):
        logger.info("TemporalEngine started.")

        while not self._stop_event.is_set():
            try:
                gb: GestureBuffer = self.input_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            try:
                matrix = self.interpolate_to_fixed(gb.frames, gb.timestamps)
            except Exception as exc:
                logger.error(f"TemporalEngine: Interpolation failed — {exc}")
                continue

            fm = FixedMatrix(matrix=matrix, source_gesture=gb)

            try:
                self.output_queue.put(fm, timeout=0.2)
            except queue.Full:
                logger.warning("TemporalEngine: Queue_5 full — FixedMatrix dropped.")

        logger.info("TemporalEngine stopped.")
