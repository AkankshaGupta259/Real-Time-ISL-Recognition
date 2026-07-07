"""
bounding_box_engine.py — Bounding Box Stabilisation Engine.

Pipeline role:
    Locates the target signer's torso in each raw frame, applies an Exponential
    Moving Average (EMA) to suppress camera jitter, extracts a fixed 512×512
    viewport centred on the smoothed torso anchor, and (optionally) pushes an
    annotated preview frame to a dedicated PreviewEngine.

Math:
    Torso Anchor at time t:
        A_t = midpoint(left_shoulder, right_shoulder)
              = ( (x_ls + x_rs)/2,  (y_ls + y_rs)/2 )

    EMA smoothing:
        B_t = α · A_t  +  (1 − α) · B_{t−1}
        α = config.EMA_ALPHA  (default 0.05; lower = more smoothing, higher latency)

    Fixed 512×512 crop (immutable viewport):
        top_left     = (B_x − 256,  B_y − 256)
        bottom_right = (B_x + 256,  B_y + 256)
        If crop extends beyond frame edges → pad with black.

Inputs:  RawFrame   (from Queue_1)
Outputs: CroppedFrame (to Queue_2)
         Annotated frame (to preview_queue, optional — consumed by PreviewEngine)
"""

import cv2
import queue
import threading
import time
import logging
import numpy as np
from ultralytics import YOLO

from data_models import RawFrame, CroppedFrame
import config

logger = logging.getLogger(__name__)


class BoundingBoxEngine(threading.Thread):
    """
    Pops RawFrame from Queue_1, computes stable 512×512 crop, pushes
    CroppedFrame to Queue_2.  Optionally draws a rich debug overlay and
    sends the annotated original frame to preview_queue for display.

    Args:
        input_queue:   Queue_1 (RawFrame objects in).
        output_queue:  Queue_2 (CroppedFrame objects out).
        preview_queue: Optional queue for annotated preview frames.
                       Pass a queue.Queue to enable the live PC preview;
                       pass None to run headless.
    """

    def __init__(self, input_queue: queue.Queue, output_queue: queue.Queue,
                 preview_queue: queue.Queue | None = None):
        super().__init__(daemon=True, name="BoundingBoxEngine")
        self.input_queue   = input_queue
        self.output_queue  = output_queue
        self.preview_queue = preview_queue
        self._stop_event   = threading.Event()
        self.yolo          = None

        # EMA state — initialised lazily on first detection
        self._smooth_x: float | None = None
        self._smooth_y: float | None = None

        # Preview FPS tracking
        self._fps_count    = 0
        self._fps_display  = 0.0
        self._fps_last     = time.time()

    def stop(self):
        self._stop_event.set()

    # ──────────────────────────────────────────────────────────────────────────
    # YOLO inference
    # ──────────────────────────────────────────────────────────────────────────

    def _load_model(self):
        """Load YOLOv8n-pose model (deferred to thread so main thread isn't blocked)."""
        self.yolo = YOLO(config.YOLO_MODEL_WEIGHTS)
        logger.info(f"BoundingBoxEngine: Loaded {config.YOLO_MODEL_WEIGHTS}")

    def _detect_anchor(
        self, frame: np.ndarray
    ) -> tuple[float, float, bool, np.ndarray | None]:
        """
        Run YOLO-pose on frame to locate the signer.

        Strategy:
          1. Detect all persons.
          2. Select the person with the largest bounding box (closest / most prominent).
          3. Use shoulder keypoints (joints 5 & 6) as the torso anchor.
          4. Fallback: use bounding box centre if shoulders are not visible.
          5. Double-fallback: frame centre if no detection at all.

        Returns:
            (anchor_x, anchor_y, detected: bool, all_boxes: np.ndarray | None)
            all_boxes has shape (N, 4) in xyxy format, or None when no person found.
        """
        results = self.yolo(
            frame,
            conf    = config.YOLO_CONFIDENCE,
            classes = [config.YOLO_PERSON_CLASS],
            verbose = False,
        )

        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            h, w = frame.shape[:2]
            return w / 2.0, h / 2.0, False, None

        boxes = results[0].boxes.xyxy.cpu().numpy()     # (N, 4)
        kpts  = results[0].keypoints                    # may be None for non-pose model

        # Pick largest-area person
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        best  = int(np.argmax(areas))
        b     = boxes[best]

        # Attempt shoulder keypoints
        if kpts is not None and kpts.xy is not None and len(kpts.xy) > best:
            kp = kpts.xy.cpu().numpy()[best]        # (17, 2)
            ls = kp[config.YOLO_KP_LEFT_SHOULDER]
            rs = kp[config.YOLO_KP_RIGHT_SHOULDER]
            if ls[0] > 1 and rs[0] > 1:            # keypoints visible (not at origin)
                ax = (ls[0] + rs[0]) / 2.0
                ay = (ls[1] + rs[1]) / 2.0
                return ax, ay, True, boxes

        # Fallback: bounding box centre
        ax = (b[0] + b[2]) / 2.0
        ay = (b[1] + b[3]) / 2.0
        return ax, ay, True, boxes

    # ──────────────────────────────────────────────────────────────────────────
    # EMA smoothing
    # ──────────────────────────────────────────────────────────────────────────

    def _ema_update(self, raw_x: float, raw_y: float) -> tuple[float, float]:
        """
        Apply Exponential Moving Average to the raw torso anchor.
        On first call initialises the EMA state with the raw measurement.
        """
        α = config.EMA_ALPHA
        if self._smooth_x is None:
            self._smooth_x, self._smooth_y = raw_x, raw_y
        else:
            self._smooth_x = α * raw_x + (1 - α) * self._smooth_x
            self._smooth_y = α * raw_y + (1 - α) * self._smooth_y
        return self._smooth_x, self._smooth_y

    # ──────────────────────────────────────────────────────────────────────────
    # 512×512 crop
    # ──────────────────────────────────────────────────────────────────────────

    def _crop_512(self, frame: np.ndarray, ax: float, ay: float) -> np.ndarray:
        """
        Extract a 512×512 region centred on (ax, ay).
        Regions that extend beyond the frame boundary are padded with black.
        """
        half  = config.CROP_SIZE // 2
        h, w  = frame.shape[:2]
        x1, y1 = int(ax) - half, int(ay) - half
        x2, y2 = x1 + config.CROP_SIZE, y1 + config.CROP_SIZE

        canvas = np.zeros((config.CROP_SIZE, config.CROP_SIZE, 3), dtype=np.uint8)

        # Source region (clipped to frame)
        sx1, sy1 = max(0, x1), max(0, y1)
        sx2, sy2 = min(w, x2), min(h, y2)
        # Destination region on canvas
        dx1, dy1 = sx1 - x1, sy1 - y1
        dx2, dy2 = dx1 + (sx2 - sx1), dy1 + (sy2 - sy1)

        if sx2 > sx1 and sy2 > sy1:
            canvas[dy1:dy2, dx1:dx2] = frame[sy1:sy2, sx1:sx2]

        return canvas

    # ──────────────────────────────────────────────────────────────────────────
    # Preview frame annotation
    # ──────────────────────────────────────────────────────────────────────────

    def _draw_preview(
        self,
        frame:      np.ndarray,
        raw_boxes:  np.ndarray | None,
        smooth_x:   float,
        smooth_y:   float,
        detected:   bool,
        frame_id:   int,
    ) -> np.ndarray:
        """
        Draw YOLO detection overlay on a COPY of the original raw frame.

        Visual elements:
          • Green rectangles  — all detected person bounding boxes
          • Cyan crosshair    — EMA-smoothed torso anchor
          • Yellow rectangle  — 512×512 crop boundary (what goes to Q2)
          • Top-left HUD      — processing FPS, frame ID, detection status
                                (green text = detected, red text = fallback)
        """
        # ── colours ──────────────────────────────────────────────────────────
        CLR_BOX     = (0,   255,   0)    # green  — person bounding box
        CLR_ANCHOR  = (255, 255,   0)    # cyan   — EMA anchor
        CLR_CROP    = (0,   255, 255)    # yellow — crop boundary
        CLR_OK      = (0,   220,   0)    # green  — status OK text
        CLR_WARN    = (0,    50, 220)    # red    — no-detection text
        CLR_SHADOW  = (0,     0,   0)    # black shadow for readability

        vis   = frame.copy()
        h, w  = vis.shape[:2]
        ax, ay = int(smooth_x), int(smooth_y)

        # ── person bounding boxes ─────────────────────────────────────────────
        if raw_boxes is not None:
            for box in raw_boxes:
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(vis, (x1, y1), (x2, y2), CLR_BOX, 2)
                cv2.putText(
                    vis, "PERSON",
                    (x1 + 4, y1 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, CLR_BOX, 2, cv2.LINE_AA,
                )

        # ── EMA anchor crosshair ──────────────────────────────────────────────
        cv2.drawMarker(
            vis, (ax, ay), CLR_ANCHOR,
            markerType = cv2.MARKER_CROSS,
            markerSize = 36, thickness = 2,
        )
        cv2.circle(vis, (ax, ay), 7, CLR_ANCHOR, -1)

        # ── 512×512 crop boundary ─────────────────────────────────────────────
        half  = config.CROP_SIZE // 2
        cx1   = max(0, ax - half);  cy1 = max(0, ay - half)
        cx2   = min(w, ax + half);  cy2 = min(h, ay + half)
        cv2.rectangle(vis, (cx1, cy1), (cx2, cy2), CLR_CROP, 2)
        cv2.putText(
            vis, f"{config.CROP_SIZE}x{config.CROP_SIZE} crop",
            (cx1 + 4, cy1 + 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, CLR_CROP, 1, cv2.LINE_AA,
        )

        # ── HUD (top-left) ────────────────────────────────────────────────────
        # Update FPS counter
        self._fps_count += 1
        now     = time.time()
        elapsed = now - self._fps_last
        if elapsed >= 1.0:
            self._fps_display = self._fps_count / elapsed
            self._fps_count   = 0
            self._fps_last    = now

        status_text  = "PERSON DETECTED" if detected else "NO DETECTION (fallback: centre)"
        status_color = CLR_OK if detected else CLR_WARN

        hud_lines = [
            (f"BBox FPS : {self._fps_display:.1f}", (220, 220, 220)),
            (f"Frame ID : {frame_id}",               (200, 200, 200)),
            (f"{status_text}",                        status_color),
        ]

        y = 30
        for text, color in hud_lines:
            # Shadow pass
            cv2.putText(
                vis, text, (9, y + 1),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, CLR_SHADOW, 3, cv2.LINE_AA,
            )
            # Colour pass
            cv2.putText(
                vis, text, (9, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA,
            )
            y += 28

        return vis

    # ──────────────────────────────────────────────────────────────────────────
    # Thread main loop
    # ──────────────────────────────────────────────────────────────────────────

    def run(self):
        self._load_model()
        logger.info("BoundingBoxEngine started.")

        while not self._stop_event.is_set():
            try:
                raw: RawFrame = self.input_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            # ── Always process the FRESHEST frame — drain any stale backlog ──
            # YOLO is slower than the incoming stream. Without this drain,
            # Q1 fills up and we end up processing frames that are seconds old,
            # causing visible delay. We discard all queued frames except the
            # very latest one before running inference.
            while True:
                try:
                    raw = self.input_queue.get_nowait()
                except queue.Empty:
                    break

            raw_ax, raw_ay, detected, raw_boxes = self._detect_anchor(raw.frame)
            smooth_x, smooth_y                  = self._ema_update(raw_ax, raw_ay)
            crop                                = self._crop_512(raw.frame, smooth_x, smooth_y)

            # ── Push cropped frame to Queue_2 (next stage) ────────────────────
            cropped = CroppedFrame(
                frame         = crop,
                timestamp     = raw.timestamp,
                frame_id      = raw.frame_id,
                anchor_x      = smooth_x,
                anchor_y      = smooth_y,
                yolo_detected = detected,
            )
            try:
                self.output_queue.put_nowait(cropped)
            except queue.Full:
                logger.debug("BoundingBoxEngine: Queue_2 full — dropping frame.")

            # ── Push annotated frame to preview (non-blocking, drop if slow) ──
            if self.preview_queue is not None:
                preview_frame = self._draw_preview(
                    raw.frame, raw_boxes, smooth_x, smooth_y,
                    detected, raw.frame_id,
                )
                try:
                    self.preview_queue.put_nowait(preview_frame)
                except queue.Full:
                    pass   # display is lagging — skip this frame, keep processing

        logger.info("BoundingBoxEngine stopped.")
