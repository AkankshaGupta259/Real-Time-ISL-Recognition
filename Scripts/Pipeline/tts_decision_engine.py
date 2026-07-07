"""
tts_decision_engine.py — TTS Feedback Decision Engine.

Pipeline role:
    Receives predictions from HDGCNEngine and decides when to trigger a TTS event.
    Prevents spamming by debouncing predictions.
    Rules:
    - Trigger when a stable word changes.
    - If the same sign is held for 3 seconds without changing, resend the prediction.
"""

import time
import logging
from typing import Callable, Optional
import config

logger = logging.getLogger(__name__)

class TTSDecisionEngine:
    def __init__(
        self,
        output_callback: Callable[[dict], None],
        conf_threshold: float = config.HDGCN_CONF_THRESH,
        repeat_delay_sec: float = 3.0
    ):
        """
        Args:
            output_callback: Called with a JSON-serializable dict when a TTS event should trigger.
            conf_threshold:  Minimum confidence to consider a prediction valid.
            repeat_delay_sec: How long to wait before repeating the same word (in seconds).
        """
        self.output_callback = output_callback
        self.conf_threshold = conf_threshold
        self.repeat_delay_sec = repeat_delay_sec
        
        self.last_spoken_word = None
        self.last_spoken_time = 0.0

    def process_prediction(self, top1_label: str, top1_conf: float, top5: list):
        """
        Called by HDGCNEngine whenever a new prediction is available (usually every `STRIDE` frames).
        """
        if top1_conf < self.conf_threshold:
            # Low confidence - do not speak, wait for stability
            return

        now = time.time()
        
        # Determine if we should speak
        should_speak = False
        
        if top1_label != self.last_spoken_word:
            # Word changed
            should_speak = True
            logger.debug(f"TTSDecisionEngine: Word changed to {top1_label}")
        else:
            # Word is the same. Have we held it for repeat_delay_sec?
            if now - self.last_spoken_time >= self.repeat_delay_sec:
                should_speak = True
                logger.debug(f"TTSDecisionEngine: Word {top1_label} held for {self.repeat_delay_sec}s, repeating.")

        if should_speak:
            self._trigger_tts(top1_label, top1_conf)
            self.last_spoken_word = top1_label
            self.last_spoken_time = now

    def _trigger_tts(self, label: str, conf: float):
        payload = {
            "type": "tts",
            "text": label,
            "confidence": float(conf)
        }
        try:
            self.output_callback(payload)
        except Exception as e:
            logger.error(f"TTSDecisionEngine: Error calling output callback: {e}")
