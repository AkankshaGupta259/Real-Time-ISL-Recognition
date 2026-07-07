"""
websocket_receiver.py — WebSocket Frame Receiver Engine.

Pipeline role:
    Starts an asyncio WebSocket server inside a background thread, receives
    JPEG-compressed frames from the Meta Ray-Ban glasses (via Android phone
    app), decodes them to BGR numpy arrays, and pushes RawFrame objects to
    Queue_1.

Connection flow (unchanged from before):
    1. python main.py --ws          ← starts this engine; WebSocket server binds
    2. Open the phone app           ← app connects to ws://<PC_IP>:8765
    3. Frames flow into the pipeline automatically.

Inputs:  JPEG bytes over WebSocket (from Meta glasses Android app)
Outputs: RawFrame objects pushed to Queue_1
"""

import asyncio
import queue
import sys
import threading
import time
import json
import logging

import cv2
import numpy as np
import websockets

from data_models import RawFrame
import config

logger = logging.getLogger(__name__)


class WebSocketReceiverEngine(threading.Thread):
    """
    Starts a WebSocket server and pushes incoming frames as RawFrame objects
    to output_queue (Queue_1). Mirrors the stop/start interface of ReceiverEngine.

    Args:
        output_queue: Queue_1; accepts RawFrame objects.
        host:         WebSocket bind address (default: config.WS_HOST).
        port:         WebSocket port         (default: config.WS_PORT).
    """

    def __init__(self, output_queue: queue.Queue,
                 host: str = None, port: int = None):
        super().__init__(daemon=True, name="WebSocketReceiverEngine")
        self.output_queue = output_queue
        self.host         = host or config.WS_HOST
        self.port         = port or config.WS_PORT
        self._stop_event  = threading.Event()
        self._loop        = None
        self._async_tx_queue = None
        self.frame_id     = 0

    # ──────────────────────────────────────────────────────────────────────────
    # Public control interface
    # ──────────────────────────────────────────────────────────────────────────

    def stop(self):
        """Signal the engine to stop. The asyncio loop will exit after the
        current _serve() sleep cycle (~0.1 s), giving the WebSocket server
        time to close cleanly (no coroutine-never-awaited warnings)."""
        self._stop_event.set()

    def send_json(self, data: dict):
        """Thread-safe method to queue a JSON message for transmission."""
        if self._loop and self._async_tx_queue:
            self._loop.call_soon_threadsafe(self._async_tx_queue.put_nowait, data)

    # ──────────────────────────────────────────────────────────────────────────
    # Thread entry point
    # ──────────────────────────────────────────────────────────────────────────

    def run(self):
        logger.info("WebSocketReceiverEngine starting…")

        # Windows requires the SelectorEventLoop for WebSocket support
        if sys.platform == "win32":
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        
        # Create queue in the event loop context
        self._async_tx_queue = asyncio.Queue()
        
        try:
            self._loop.run_until_complete(self._serve())
        except Exception as e:
            logger.error(f"WebSocketReceiverEngine loop error: {e}")
        finally:
            self._loop.close()

        logger.info("WebSocketReceiverEngine stopped.")

    # ──────────────────────────────────────────────────────────────────────────
    # Async server logic
    # ──────────────────────────────────────────────────────────────────────────

    async def _serve(self):
        """Run the WebSocket server until stop() is called, then close cleanly."""
        self._ws_server = await websockets.serve(self._handler, self.host, self.port)
        logger.info(
            f"WebSocket server listening on  ws://{self.host}:{self.port}"
        )
        logger.info("Waiting for Meta glasses connection…  (open the phone app)")

        # Poll stop_event; exits naturally so context manager cleans up properly
        while not self._stop_event.is_set():
            await asyncio.sleep(0.1)

        # Explicitly close the server so no coroutines are left dangling
        self._ws_server.close()
        await self._ws_server.wait_closed()
        logger.info("WebSocket server closed cleanly.")

    async def _tx_loop(self, websocket):
        """Reads from tx_queue and sends JSON messages to the client."""
        try:
            while not self._stop_event.is_set():
                try:
                    data = await asyncio.wait_for(self._async_tx_queue.get(), timeout=0.5)
                    await websocket.send(json.dumps(data))
                except asyncio.TimeoutError:
                    continue
        except websockets.exceptions.ConnectionClosed:
            pass
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"WebSocket tx_loop error: {e}")

    async def _handler(self, websocket):
        """Handle one client connection (the phone / glasses app)."""
        logger.info("✓ Meta glasses connected!")
        
        # Start transmit loop concurrently
        tx_task = asyncio.create_task(self._tx_loop(websocket))
        
        frame_count = 0
        last_log    = time.time()

        try:
            async for message in websocket:
                if self._stop_event.is_set():
                    break

                # Decode JPEG → BGR numpy array
                jpg   = np.frombuffer(message, dtype=np.uint8)
                frame = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
                if frame is None:
                    continue

                # FPS heartbeat (logged once per second)
                frame_count += 1
                now = time.time()
                if now - last_log >= 1.0:
                    logger.info(
                        f"Receiving FPS: {frame_count / (now - last_log):.1f}"
                    )
                    frame_count = 0
                    last_log    = now

                self._push_frame(frame)

        except websockets.exceptions.ConnectionClosedOK:
            logger.info("Meta glasses disconnected (clean close).")
        except websockets.exceptions.ConnectionClosedError as e:
            logger.warning(f"Meta glasses disconnected (error): {e}")
        finally:
            tx_task.cancel()
            try:
                await tx_task
            except asyncio.CancelledError:
                pass

    # ──────────────────────────────────────────────────────────────────────────
    # Queue push helper
    # ──────────────────────────────────────────────────────────────────────────

    def _push_frame(self, frame: np.ndarray):
        """Push a decoded frame to Queue_1. Drops oldest frame if queue is full."""
        raw = RawFrame(
            frame     = frame.copy(),
            timestamp = time.time(),
            frame_id  = self.frame_id,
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
            logger.debug(
                "WebSocketReceiverEngine: Queue_1 full — dropped stale frame."
            )