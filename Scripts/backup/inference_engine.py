"""
inference_engine.py — ISL Sign Classification Engine.

Pipeline role:
    Loads a trained GCN/Transformer classifier, runs it on the (30, 94) FixedMatrix
    produced by TemporalEngine, and delivers the predicted sign label string.

═══════════════════════════════════════════════════════════════════════════
HOW TO SWITCH MODELS
    Edit the two variables below (MODEL_PATH and MODEL_TYPE) and restart.
    No config file, no CLI flags — just change these two lines.

    MODEL_PATH → absolute or relative path to the .pth checkpoint file
    MODEL_TYPE → architecture key so the engine knows which class to instantiate

    Supported MODEL_TYPE values:
        "stgcn"   | "ctrgcn" | "fusion" | "hagcn"
        "msg3d"   | "infogcn"| "hdgcn"  | "sttr"
═══════════════════════════════════════════════════════════════════════════

GPU Strategy:
    AMD RX 6900 XT → torch-directml (Windows DirectML backend)
    Falls back to CUDA → CPU.

APP_INTEGRATION:
    _send_prediction() currently prints to console.
    In production, replace with a WebSocket/HTTP send to the phone app,
    which will call its TTS engine to speak the predicted word aloud.

Inputs:  FixedMatrix (from Queue_5)
Outputs: str prediction → result_callback (or console)
"""

import json
import os
import sys
import queue
import threading
import logging
import numpy as np
import torch
import torch.nn.functional as F

from data_models import FixedMatrix
import config

logger = logging.getLogger(__name__)

# ════════════════════════════════════════════════════════════════════════════
#  ▼▼▼  CHANGE THESE TWO LINES TO SWITCH THE ACTIVE MODEL  ▼▼▼
# ════════════════════════════════════════════════════════════════════════════
MODEL_PATH = r"final-model\stgcn\best_model.pth"
MODEL_TYPE = "stgcn"
# ════════════════════════════════════════════════════════════════════════════
#  ▲▲▲  END OF MODEL SELECTION BLOCK  ▲▲▲
# ════════════════════════════════════════════════════════════════════════════

# Path to the training models directory (so we can import model classes)
_MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "Training", "models")


def _get_device():
    """Prefer AMD GPU (DirectML) → CUDA → CPU."""
    try:
        import torch_directml
        dev = torch_directml.device(0)
        logger.info(f"InferenceEngine: AMD GPU via DirectML — {torch_directml.device_name(0)}")
        return dev
    except ImportError:
        pass
    if torch.cuda.is_available():
        logger.info(f"InferenceEngine: CUDA GPU — {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    logger.info("InferenceEngine: CPU (no GPU found).")
    return torch.device("cpu")


def _load_model(model_type: str, checkpoint_path: str, num_classes: int, device):
    """
    Import the correct model class from the training models directory and
    load the saved checkpoint weights.

    Checkpoint format (saved by all train_*.py files):
        {
            "model_state":   OrderedDict,
            "num_classes":   int,
            "class_mapping": dict,
            "epoch":         int,
            "val_accuracy":  float,
        }
    """
    sys.path.insert(0, _MODELS_DIR)

    model_map = {
        "stgcn":   ("train_stgcn",              "STGCN"),
        "ctrgcn":  ("train_ctrgcn",             "CTRGCN"),
        "fusion":  ("train_fusion_stgcn_ctrgcn","FusionModel"),
        "hagcn":   ("train_hagcn",              "HAGCN"),
        "msg3d":   ("train_msg3d",              "MSG3D"),
        "infogcn": ("train_infogcn",            "InfoGCN"),
        "hdgcn":   ("train_hdgcn",              "HDGCN"),
        "sttr":    ("train_sttr",               "STTR"),
    }

    if model_type not in model_map:
        raise ValueError(
            f"Unknown MODEL_TYPE '{model_type}'. "
            f"Valid options: {list(model_map.keys())}"
        )

    module_name, class_name = model_map[model_type]
    module  = __import__(module_name)
    cls     = getattr(module, class_name)
    model   = cls(num_classes=num_classes)

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    logger.info(
        f"InferenceEngine: Loaded {model_type.upper()} from {checkpoint_path}  "
        f"(val_acc={checkpoint.get('val_accuracy', '?'):.2%})"
    )
    return model


def _prepare_input(matrix: np.ndarray, device) -> torch.Tensor:
    """
    Convert (30, 150) numpy array → (1, 2, 30, 75) model input tensor.

    Reshape logic:
        (30, 150)          ← FixedMatrix.matrix
        (30, 75, 2)        ← group x,y per joint
        (2, 30, 75)        ← channel-first: C=2 (x,y), T=30, V=75
        (1, 2, 30, 75)     ← add batch dim  (batch=1 for live inference)

    For ST-TR (transformer), the model's forward() will reshape internally.
    """
    x = matrix.reshape(30, 75, 2).transpose(2, 0, 1)   # (2, 30, 75)
    x = x[np.newaxis, ...]                               # (1, 2, 30, 75)
    return torch.from_numpy(x).float().to(device)


class InferenceEngine(threading.Thread):
    """
    Pops FixedMatrix from Queue_5, runs the active model, delivers prediction.
    """

    def __init__(self, input_queue: queue.Queue, result_callback=None):
        """
        Args:
            input_queue:     Queue_5 — pops FixedMatrix objects from.
            result_callback: callable(label: str) invoked on each prediction.
                             Defaults to console print.
        """
        super().__init__(daemon=True, name="InferenceEngine")
        self.input_queue     = input_queue
        self.result_callback = result_callback or self._default_callback
        self._stop_event     = threading.Event()
        self.device          = _get_device()
        self.model           = None
        self.class_mapping: dict[int, str] = {}

    def stop(self):
        self._stop_event.set()

    # ──────────────────────────────────────────────────────────────────────────
    # Callbacks & app integration
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _default_callback(label: str):
        print(f"\n🤟  Predicted Sign: {label}\n")

    def _send_prediction(self, label: str):
        """
        TODO: APP_INTEGRATION
        Replace this method body with a WebSocket send to the phone app.
        The phone app receives the label and calls its TTS engine.

        Example (using websockets library):
            import asyncio, json, websockets
            asyncio.run(ws.send(json.dumps({"prediction": label})))
        """
        self.result_callback(label)

    # ──────────────────────────────────────────────────────────────────────────
    # Initialisation helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _load_class_mapping(self):
        with open(config.CLASS_MAPPING_PATH, "r") as f:
            raw = json.load(f)
        self.class_mapping = {int(k): v for k, v in raw.items()}
        logger.info(f"InferenceEngine: {len(self.class_mapping)} classes loaded.")

    # ──────────────────────────────────────────────────────────────────────────
    # Thread main loop
    # ──────────────────────────────────────────────────────────────────────────

    def run(self):
        self._load_class_mapping()
        self.model = _load_model(
            model_type      = MODEL_TYPE,
            checkpoint_path = MODEL_PATH,
            num_classes     = config.NUM_CLASSES,
            device          = self.device,
        )
        logger.info("InferenceEngine started.")

        while not self._stop_event.is_set():
            try:
                fm: FixedMatrix = self.input_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            with torch.no_grad():
                x      = _prepare_input(fm.matrix, self.device)
                logits = self.model(x)                           # (1, num_classes)
                probs  = F.softmax(logits, dim=-1)
                pred   = int(probs.argmax(dim=-1).item())
                conf   = float(probs.max().item())

            label = self.class_mapping.get(pred, f"CLASS_{pred}")
            logger.info(f"InferenceEngine: {label}  ({conf:.1%})")
            self._send_prediction(label)

        logger.info("InferenceEngine stopped.")
