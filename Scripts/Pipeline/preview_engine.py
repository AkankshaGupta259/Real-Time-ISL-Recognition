"""
preview_engine.py — Dedicated Preview Display Engine.

Pipeline role:
    Reads annotated BGR frames from a preview_queue and renders them in a
    named OpenCV window. Running display in its own thread keeps imshow
    isolated from the processing threads and allows multiple stages to share
    a single window (e.g. BoundingBoxEngine draws YOLO boxes; later,
    LandmarkEngine can overlay skeleton keypoints on the same preview).

Inputs:  Pre-annotated np.ndarray (BGR) frames from preview_queue.
         Frames are already drawn on by the upstream engine before being
         pushed here — this thread is display-only.

ESC key:  Closes the preview window and sets its internal stop event.
          main.py detects the dead thread and performs a full pipeline shutdown.
"""

import cv2
import queue
import threading
import logging

logger = logging.getLogger(__name__)


class PreviewEngine(threading.Thread):
    """
    Dedicated display thread.  Reads annotated frames from preview_queue
    and shows them in a named OpenCV window.

    Args:
        preview_queue: queue.Queue whose items are np.ndarray (BGR, annotated).
        window_title:  OpenCV window name shown in the title bar.
    """

    def __init__(self, preview_queue: queue.Queue,
                 window_title: str = "Pipeline Preview"):
        super().__init__(daemon=True, name="PreviewEngine")
        self.preview_queue = preview_queue
        self.window_title  = window_title
        self._stop_event   = threading.Event()

    # ──────────────────────────────────────────────────────────────────────────
    # Public control interface
    # ──────────────────────────────────────────────────────────────────────────

    def stop(self):
        self._stop_event.set()

    # ──────────────────────────────────────────────────────────────────────────
    # Thread main loop
    # ──────────────────────────────────────────────────────────────────────────

    def run(self):
        logger.info("PreviewEngine started.")
        cv2.namedWindow(self.window_title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_title, 960, 540)   # sensible default size

        while not self._stop_event.is_set():
            try:
                frame = self.preview_queue.get(timeout=0.1)
            except queue.Empty:
                # Keep window events pumped even when no frame arrives
                cv2.waitKey(1)
                continue

            cv2.imshow(self.window_title, frame)
            key = cv2.waitKey(1) & 0xFF

            if key == 27:   # ESC → request full pipeline shutdown
                logger.info("PreviewEngine: ESC pressed — requesting stop.")
                self._stop_event.set()
                break

        cv2.destroyAllWindows()
        logger.info("PreviewEngine stopped.")
