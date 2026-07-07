"""
receiver_engine.py — Frame Receiver Engine  [APP INTEGRATION PLACEHOLDER]

═══════════════════════════════════════════════════════════════════════════
CURRENT STATE:  Development Stub
  Reads frames from a local video file or webcam using OpenCV.

PRODUCTION TARGET:  MJPEG-over-HTTP stream from the phone app
  The Meta Glasses camera output is forwarded by the phone app as an
  HTTP multipart/x-mixed-replace (MJPEG) stream on port 8080.
  Replace the body of _open_source() with a urllib/requests-based
  MJPEG reader or an aiortc WebRTC consumer.

  Look for all # TODO: APP_INTEGRATION markers in this file.
═══════════════════════════════════════════════════════════════════════════

Output: RawFrame objects pushed to Queue_1
"""

import cv2
import queue
import threading
import time
import logging

from data_models import RawFrame
import config

logger = logging.getLogger(__name__)


class ReceiverEngine(threading.Thread):
    """
    Reads frames from a source and pushes RawFrame objects to output_queue (Queue_1).

    Designed to be replaced at the stream-reading level only; the queue interface
    is stable and must not change.

    Args:
        output_queue (queue.Queue): Queue_1; accepts RawFrame objects.
        source: Development source — int for webcam index, str for video file path.
                In production this argument will be replaced by connection params.
    """

    def __init__(self, output_queue: queue.Queue, source=0):
        super().__init__(daemon=True, name="ReceiverEngine")
        self.output_queue = output_queue
        self.source       = source
        self._stop_event  = threading.Event()
        self.frame_id     = 0

    # ─────────────────────────────────────────────────────────────────────────
    # TODO: APP_INTEGRATION — Replace this method for production
    # ─────────────────────────────────────────────────────────────────────────
    def _open_source(self):
        """
        Opens the frame source and returns a cv2.VideoCapture object.

        PRODUCTION REPLACEMENT:
            For MJPEG stream from phone app:
                cap = cv2.VideoCapture(f"http://<phone_ip>:{config.RECEIVER_PORT}/video")

            For WebRTC (requires aiortc):
                Implement an async aiortc consumer that feeds frames to a
                threading.Event-based buffer, then yield frames from that buffer here.

            Phone app should send MJPEG as:
                Content-Type: multipart/x-mixed-replace; boundary=frame
                --frame
                Content-Type: image/jpeg
                <JPEG bytes>
        """
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            raise RuntimeError(
                f"ReceiverEngine: Cannot open source '{self.source}'. "
                f"For webcam use integer index (e.g. 0). "
                f"For video file use full path string."
            )
        logger.info(
            f"ReceiverEngine: Source opened — "
            f"{'webcam ' + str(self.source) if isinstance(self.source, int) else self.source}"
        )
        return cap

    def _push_frame(self, frame):
        """Push a decoded frame to Queue_1. Drops oldest frame if queue is full."""
        raw = RawFrame(
            frame=frame.copy(),
            timestamp=time.time(),
            frame_id=self.frame_id,
        )
        self.frame_id += 1
        try:
            self.output_queue.put(raw, timeout=0.05)
        except queue.Full:
            # Drop the oldest unprocessed frame to keep latency low
            try:
                self.output_queue.get_nowait()
            except queue.Empty:
                pass
            self.output_queue.put_nowait(raw)
            logger.debug("ReceiverEngine: Queue_1 full — dropped stale frame.")

    def stop(self):
        """Signal the engine thread to stop."""
        self._stop_event.set()

    def run(self):
        logger.info("ReceiverEngine started.")
        try:
            cap = self._open_source()
        except RuntimeError as e:
            logger.error(str(e))
            return

        while not self._stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                if isinstance(self.source, str):
                    # Video file ended → loop back for development convenience
                    logger.debug("ReceiverEngine: Video file ended — looping.")
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    logger.warning("ReceiverEngine: Frame read failed — retrying in 10 ms.")
                    time.sleep(0.01)
                    continue

            self._push_frame(frame)

        cap.release()
        logger.info("ReceiverEngine stopped.")
