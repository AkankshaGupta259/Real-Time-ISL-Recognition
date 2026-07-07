
"""
main.py — ISL Real-Time Recognition Pipeline Orchestrator.

Supports two modes:

  WebSocket mode  (--ws)  ← USE THIS for Meta Ray-Ban glasses
  ─────────────────────────────────────────────────────────────
  Starts only the two active stages:
      WebSocketReceiverEngine → [Q1: RawFrame] → BoundingBoxEngine
                                                → [Q2: CroppedFrame] (stored for next stage)
  + a dedicated PreviewEngine that shows the YOLO detection overlay in a PC window.

  Workflow:
      1. python main.py --ws          (server starts, waits for connection)
      2. Open the phone app           (glasses stream connects via WebSocket)
      3. PC preview window opens automatically showing live YOLO detection.

  Full pipeline mode  (default / webcam / file)
  ─────────────────────────────────────────────
      ReceiverEngine  →[Q1: RawFrame]→    BoundingBoxEngine
                      →[Q2: CroppedFrame]→ LandmarkEngine
                      →[Q3: FeatureVector]→ DecisionEngine
                      →[Q4: GestureBuffer]→ TemporalEngine
                      →[Q5: FixedMatrix]→  InferenceEngine → label

Usage:
    python main.py --ws                         # Meta glasses via WebSocket
    python main.py --ws --no-preview            # WebSocket, headless
    python main.py                              # webcam 0 (full pipeline)
    python main.py --source 1                   # webcam device 1
    python main.py --source path/to/video.mp4  # local video file
    python main.py --debug                      # enable queue-size logging
"""

import queue
import signal
import sys
import time
import logging
import argparse

import cv2

# ── Engine imports ────────────────────────────────────────────────────────────
from receiver_engine      import ReceiverEngine
from bounding_box_engine  import BoundingBoxEngine
from websocket_receiver   import WebSocketReceiverEngine
from landmark_engine      import LandmarkEngine
from hdgcn_engine         import HDGCNEngine
# NOTE: DecisionEngine / TemporalEngine / InferenceEngine are imported lazily
#       inside main() (full-pipeline mode) so their heavy deps are never loaded
#       when running in --ws mode.
# NOTE: PreviewEngine (background thread) is NOT used in --ws mode because
#       Windows requires cv2.imshow to run on the main thread. Display is
#       handled directly in the main-thread loop below.

import config

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  [%(threadName)-24s]  %(levelname)-7s  %(message)s",
    datefmt = "%H:%M:%S",
)
logger = logging.getLogger("main")


def build_prediction_callback():
    """
    Returns a callable that will be invoked by InferenceEngine on every prediction.
    Currently prints to console.

    TODO: APP_INTEGRATION
        Replace the print() with a WebSocket/HTTP send so the phone app can
        receive the label and trigger TTS playback.
    """
    def callback(label: str):
        print(f"\n{'─'*50}")
        print(f"  🤟  PREDICTED SIGN:  {label}")
        print(f"{'─'*50}\n")
    return callback


def main(
    source,
    debug:      bool = False,
    use_ws:     bool = False,
    no_preview: bool = False,
):
    # ── Queue initialisation ──────────────────────────────────────────────────
    q1 = queue.Queue(maxsize=config.QUEUE_SIZE)   # RawFrame
    q2 = queue.Queue(maxsize=config.Q2_MAXSIZE)   # CroppedFrame — small to prevent stale crop pile-up

    # ── WebSocket mode: Receiver + BoundingBox + Landmark ──────────────────
    if use_ws:
        # Queue 3: CroppedFrame → LandmarkEngine
        q3 = queue.Queue(maxsize=config.QUEUE_SIZE)

        # preview_queue:          original frame + YOLO boxes  (BoundingBoxEngine → main)
        # landmark_preview_queue: 512×512 crop + skeleton     (LandmarkEngine → main)
        preview_queue          = None if no_preview else queue.Queue(maxsize=4)
        landmark_preview_queue = None if no_preview else queue.Queue(maxsize=4)

        # ── HDGCNEngine sliding-window inference ─────────────────────────────
        q_hdgcn = queue.Queue(maxsize=4)   # JointFrame — small, drain handled by engine

        ws_receiver = WebSocketReceiverEngine(output_queue=q1)

        from tts_decision_engine import TTSDecisionEngine
        tts_engine = TTSDecisionEngine(output_callback=ws_receiver.send_json)

        bbox_engine = BoundingBoxEngine(
            input_queue   = q1,
            output_queue  = q2,
            preview_queue = preview_queue,
        )
        lm_engine = LandmarkEngine(
            input_queue            = q2,
            output_queue           = q3,
            landmark_preview_queue = landmark_preview_queue,
            hdgcn_queue            = q_hdgcn,
        )
        hdgcn_engine = HDGCNEngine(
            input_queue     = q_hdgcn,
            result_callback = tts_engine.process_prediction,
        )
        engines: list = [ws_receiver, bbox_engine, lm_engine, hdgcn_engine]
        # No PreviewEngine thread — main thread handles imshow (see loop below)

        mode_label = (
            f"WebSocket mode  |  ws://0.0.0.0:{config.WS_PORT}  "
            f"|  Preview: {'OFF (headless)' if no_preview else 'ON (main thread)'}"
        )

    # ── Full pipeline mode: all 6 engines ────────────────────────────────────
    else:
        # Lazy imports — only load these (and their heavy deps) when needed
        from decision_engine  import DecisionEngine
        from temporal_engine  import TemporalEngine
        from inference_engine import InferenceEngine

        q3 = queue.Queue(maxsize=config.QUEUE_SIZE)
        q4 = queue.Queue(maxsize=config.QUEUE_SIZE)
        q5 = queue.Queue(maxsize=config.QUEUE_SIZE)

        engines = [
            ReceiverEngine    (output_queue  = q1, source          = source),
            BoundingBoxEngine (input_queue   = q1, output_queue    = q2),
            LandmarkEngine    (input_queue   = q2, output_queue    = q3),
            DecisionEngine    (input_queue   = q3, output_queue    = q4),
            TemporalEngine    (input_queue   = q4, output_queue    = q5),
            InferenceEngine   (input_queue   = q5, result_callback = build_prediction_callback()),
        ]

        mode_label = f"Full pipeline mode  |  source={source}"

    # ── Graceful shutdown ─────────────────────────────────────────────────────
    def shutdown(signum=None, frame=None):
        logger.info("Shutdown requested — stopping all engines…")
        for eng in engines:
            eng.stop()
        for eng in engines:
            eng.join(timeout=2.0)
        logger.info("All engines stopped. Goodbye.")
        sys.exit(0)

    signal.signal(signal.SIGINT,  shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # ── Start all engines ─────────────────────────────────────────────────────
    logger.info("═" * 65)
    logger.info("  ISL Real-Time Recognition Pipeline  —  Starting")
    logger.info(f"  {mode_label}")
    logger.info("═" * 65)

    for eng in engines:
        eng.start()
        logger.info(f"  ✓  {eng.name} started.")

    logger.info(f"  {len(engines)} engine(s) running.  Press Ctrl+C to stop.")
    logger.info("═" * 65)
    print("\n" + "█" * 65)
    print("  PIPELINE RUNNING  —  press Ctrl+C to stop")
    print("  Correct run command: venv\\Scripts\\python.exe Scripts\\Pipeline\\main.py --ws")
    print("█" * 65 + "\n")

    # ── Main loop ─────────────────────────────────────────────────────────────
    #
    # WebSocket + preview mode:
    #   cv2.imshow MUST run on the main thread on Windows — so the main thread
    #   IS the display loop. It reads annotated frames from preview_queue and
    #   renders them. Health checks happen every ~5 s inside the same loop.
    #
    # All other modes (headless ws, full pipeline):
    #   Simple sleep-based health monitor (original behaviour).
    # ─────────────────────────────────────────────────────────────────────────

    if use_ws and (preview_queue is not None or landmark_preview_queue is not None):
        WIN_YOLO = "YOLO Detection -- Meta Glasses Preview"
        WIN_LM   = "Landmark Detection -- 512x512 Crop"

        if preview_queue is not None:
            cv2.namedWindow(WIN_YOLO, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WIN_YOLO, 960, 540)
            cv2.moveWindow(WIN_YOLO, 50, 50)     # top-left so it's always visible
        if landmark_preview_queue is not None:
            cv2.namedWindow(WIN_LM, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WIN_LM, 512, 512)
            cv2.moveWindow(WIN_LM, 1020, 50)     # to the right of YOLO window

        # Force a waitKey to flush the window creation and bring them to the front
        cv2.waitKey(1)

        print("\n" + "\u2550" * 65)
        if preview_queue is not None:
            print(f"  \u25b6  YOLO window opened  \u2014  title: '{WIN_YOLO}'")
        if landmark_preview_queue is not None:
            print(f"  \u25b6  Landmark window opened  \u2014  title: '{WIN_LM}'")
        print(f"  \u25b6  HD-GCN collecting frames... (first prediction after {config.HDGCN_NUM_FRAMES} frames)")
        print("  \u25b6  If windows are hidden: check your taskbar or press Alt+Tab")
        print("\u2550" * 65 + "\n")

        last_health = time.time()

        try:
            while True:
                # ── YOLO preview (original frame + bounding box) ─────────────────
                if preview_queue is not None:
                    try:
                        frame = preview_queue.get_nowait()

                        # ── Overlay HD-GCN prediction ────────────────────────
                        pred   = hdgcn_engine.latest_prediction
                        label  = pred.get("top1_label", "")
                        conf   = pred.get("top1_conf",  0.0)
                        h_fr   = frame.shape[0]

                        if not label:
                            # HDGCNEngine still loading model
                            overlay_text = "HD-GCN loading model..."
                            colour       = (0, 200, 255)   # amber
                        elif conf < config.HDGCN_CONF_THRESH:
                            overlay_text = "Low confidence"
                            colour       = (0, 150, 255)   # orange
                        else:
                            overlay_text = f"{label}  ({conf*100:.1f}%)"
                            colour       = (50, 230, 50)   # green



                        # Background bar for readability
                        (tw, th), _ = cv2.getTextSize(
                            overlay_text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2
                        )
                        cv2.rectangle(
                            frame, (6, h_fr - 44), (tw + 14, h_fr - 8),
                            (20, 20, 20), -1
                        )
                        cv2.putText(
                            frame, overlay_text,
                            (10, h_fr - 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, colour, 2,
                        )

                        cv2.imshow(WIN_YOLO, frame)
                    except queue.Empty:
                        pass

                # ── Landmark preview (crop + skeleton dots) ───────────────────
                if landmark_preview_queue is not None:
                    try:
                        lm_frame = landmark_preview_queue.get_nowait()
                        cv2.imshow(WIN_LM, lm_frame)
                    except queue.Empty:
                        pass

                # waitKey drives both windows; 16 ms ≈ 60 fps poll rate
                key = cv2.waitKey(16) & 0xFF
                if key == 27:          # ESC → clean shutdown
                    logger.info("ESC pressed — shutting down.")
                    break

                # ── Periodic health checks (every 5 s) ─────────────────────────
                now = time.time()
                if now - last_health >= 5.0:
                    last_health = now

                    if debug:
                        logger.info(
                            f"Queue depths  Q1={q1.qsize():3d}  "
                            f"Q2={q2.qsize():3d}  Q3={q3.qsize():3d}"
                        )

                    for eng in engines:
                        if not eng.is_alive():
                            logger.error(
                                f"Engine '{eng.name}' died unexpectedly — "
                                "shutting down."
                            )
                            break

        except KeyboardInterrupt:
            pass
        finally:
            cv2.destroyAllWindows()
            shutdown()

    else:
        # ── Headless health monitor (no display) ─────────────────────────────
        try:
            while True:
                time.sleep(5.0)
                if debug:
                    q_info = f"Q1={q1.qsize():3d}  Q2={q2.qsize():3d}"
                    if not use_ws:
                        q_info += (
                            f"  Q3={q3.qsize():3d}  Q4={q4.qsize():3d}"
                            f"  Q5={q5.qsize():3d}"
                        )
                    logger.info(f"Queue depths  {q_info}")

                for eng in engines:
                    if not eng.is_alive():
                        logger.error(
                            f"Engine '{eng.name}' died unexpectedly — shutting down."
                        )
                        shutdown()
        except KeyboardInterrupt:
            shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description     = "ISL Real-Time Recognition Pipeline",
        formatter_class = argparse.RawDescriptionHelpFormatter,
        epilog          = (
            "Examples:\n"
            "  python main.py --ws                   # Meta glasses (WebSocket)\n"
            "  python main.py --ws --no-preview       # WebSocket, headless\n"
            "  python main.py                         # webcam 0 (full pipeline)\n"
            "  python main.py --source path/vid.mp4  # video file\n"
        ),
    )
    parser.add_argument(
        "--ws", action="store_true",
        help="Use WebSocket receiver (Meta Ray-Ban glasses). Only runs stage 1+2.",
    )
    parser.add_argument(
        "--no-preview", action="store_true",
        help="Disable the live PC preview window (headless mode).",
    )
    parser.add_argument(
        "--source", default="0",
        help=(
            "[Full pipeline only] Frame source: '0' for webcam 0, "
            "integer string for other webcam, or path to a video file."
        ),
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Print queue depths every 5 seconds.",
    )

    args = parser.parse_args()

    # Convert numeric strings to int (camera index) for full-pipeline mode
    src = args.source
    try:
        src = int(src)
    except ValueError:
        pass   # keep as file path string

    main(
        source      = src,
        debug       = args.debug,
        use_ws      = args.ws,
        no_preview  = args.no_preview,
    )
