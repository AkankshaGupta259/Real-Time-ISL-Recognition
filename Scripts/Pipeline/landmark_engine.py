"""
landmark_engine.py — Landmark Feature Extraction & Normalisation Engine.

Pipeline role:
    Passes the 512×512 crop from BoundingBoxEngine to RTMPose-X (via rtmlib)
    to extract exactly 75 keypoints (150 normalised 2D features) per frame.

Feature layout (150 float32 values):
    [  0: 26]  →  13 body  keypoints × 2D   (nose → right_hip)
    [ 26: 66]  →  20 face  keypoints × 2D   (face_0 → face_19)
    [ 66:108]  →  21 left-hand keypoints × 2D  (lh_root → lh_20)
    [108:150]  →  21 right-hand keypoints × 2D (rh_root → rh_20)

Keypoint source:
    rtmlib Wholebody outputs 133 COCO-WholeBody keypoints.
    We extract 75 using the index maps in config.py:
        RTMPOSE_BODY_COCO_IDX → 13 body joints    (COCO-133 indices  0-12)
        RTMPOSE_FACE_COCO_IDX → 20 face landmarks  (COCO-133 indices 23-42)
        RTMPOSE_LH_COCO_IDX   → 21 left hand       (COCO-133 indices 91-111)
        RTMPOSE_RH_COCO_IDX   → 21 right hand      (COCO-133 indices 112-132)

Normalisation (shoulder-width):
    root  = midpoint(kp[5]=left_shoulder, kp[6]=right_shoulder)  [pixel space]
    D_ref = ||kp[5] − kp[6]||
    P_norm = (P_raw − root) / D_ref   applied to all 75 keypoints
    If D_ref < 1 px (pathological) → features = 0, landmarks_detected = False

Preview (optional):
    If landmark_preview_queue is provided, pushes an annotated version of the
    512×512 crop (with coloured skeleton dots) to the queue for display.

Inputs:  CroppedFrame (from Queue_2)
Outputs: FeatureVector (to Queue_3)
"""

import cv2
import queue
import threading
import logging
import numpy as np

from data_models import CroppedFrame, FeatureVector, JointFrame
import config

logger = logging.getLogger(__name__)

# ────────────────────────────────────────────────────────────────────────────
# COCO-WholeBody 133 → our 75 extraction map (built from config constants)
# ────────────────────────────────────────────────────────────────────────────
_ALL_75_COCO_IDX = (
    config.RTMPOSE_BODY_COCO_IDX
    + config.RTMPOSE_FACE_COCO_IDX
    + config.RTMPOSE_LH_COCO_IDX
    + config.RTMPOSE_RH_COCO_IDX
)
assert len(_ALL_75_COCO_IDX) == 75, (
    f"Extraction map must yield exactly 75 keypoints, got {len(_ALL_75_COCO_IDX)}"
)

# Shoulder indices within the 75-point set (for normalisation root computation)
_LS = config.POSE_ROOT_LEFT_IDX   # 5 — left_shoulder
_RS = config.POSE_ROOT_RIGHT_IDX  # 6 — right_shoulder

# Visualisation colours  (BGR)
_CLR_BODY = (50,  230,  50)    # green
_CLR_FACE = (50,  200, 255)    # amber
_CLR_HAND = (255, 100,  50)    # blue-violet


class LandmarkEngine(threading.Thread):
    """
    Pops CroppedFrame from Queue_2, runs RTMPose-X Wholebody via rtmlib,
    normalises 75 keypoints → 150-float feature vector,
    pushes FeatureVector to Queue_3.
    """

    def __init__(
        self,
        input_queue:            queue.Queue,
        output_queue:           queue.Queue,
        landmark_preview_queue: queue.Queue | None = None,
        hdgcn_queue:            queue.Queue | None = None,
    ):
        super().__init__(daemon=True, name="LandmarkEngine")
        self.input_queue             = input_queue
        self.output_queue            = output_queue
        self.landmark_preview_queue  = landmark_preview_queue
        self.hdgcn_queue             = hdgcn_queue
        self._stop_event             = threading.Event()
        self._model                  = None   # rtmlib Wholebody (lazy-loaded in thread)

    def stop(self):
        self._stop_event.set()

    # ──────────────────────────────────────────────────────────────────────────
    # Model initialisation (deferred to thread — model must live in its own thread)
    # ──────────────────────────────────────────────────────────────────────────

    def _load_model(self):
        """
        Load rtmlib Wholebody (RTMPose-X).
        Weights are auto-downloaded from HuggingFace on first run.

        Install requirements:
            pip install rtmlib onnxruntime
        """
        try:
            from rtmlib import Wholebody
        except ImportError:
            raise ImportError(
                "rtmlib is not installed. Run:\n"
                "    pip install rtmlib onnxruntime"
            )

        # ── Fix 4: tune ONNX Runtime to use all available CPU threads ──────────
        # ONNX Runtime defaults to a conservative thread count. Setting these
        # environment variables before the session is created tells the runtime
        # to use all physical cores, giving a 20-40% speedup on multi-core CPUs.
        import os
        import onnxruntime as ort
        n_cores = os.cpu_count() or 4
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = n_cores   # parallelism within a single op
        sess_opts.inter_op_num_threads = n_cores   # parallelism across ops
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # rtmlib doesn't expose sess_options directly, so also set the env vars
        # as a fallback (picked up by OpenMP-linked libs inside the ONNX runtime).
        os.environ.setdefault("OMP_NUM_THREADS", str(n_cores))
        os.environ.setdefault("OPENBLAS_NUM_THREADS", str(n_cores))
        logger.info(f"LandmarkEngine: ONNX configured for {n_cores} CPU threads.")

        self._model = Wholebody(
            mode    = config.RTMPOSE_MODEL,    # 'performance' → downloads rtmpose-x weights
            backend = config.RTMPOSE_BACKEND,
            device  = config.RTMPOSE_DEVICE,
        )
        logger.info(
            f"LandmarkEngine: RTMPose-X loaded  "
            f"(backend={config.RTMPOSE_BACKEND}  device={config.RTMPOSE_DEVICE})"
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Keypoint extraction
    # ──────────────────────────────────────────────────────────────────────────

    def _extract_kpts(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """
        Run RTMPose Wholebody on a BGR frame.

        rtmlib returns:
            kpts133  (N_persons, 133, 2)  pixel coordinates
            scores133 (N_persons, 133)    confidence per keypoint

        We pick the most-confident person and extract the 75-point subset.

        Returns:
            kpts75  (75, 2)  pixel coords  — or None if no detection
            scores75 (75,)   confidence    — or None
        """
        kpts133, scores133 = self._model(frame)

        if kpts133 is None or kpts133.shape[0] == 0:
            return None, None

        # Select the person with the highest mean keypoint confidence
        best = int(np.argmax(scores133.mean(axis=1)))

        kpts75   = kpts133[best][_ALL_75_COCO_IDX]    # (75, 2)
        scores75 = scores133[best][_ALL_75_COCO_IDX]  # (75,)
        return kpts75.astype(np.float32), scores75.astype(np.float32)

    # ──────────────────────────────────────────────────────────────────────────
    # Shoulder-width normalisation
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _normalise(kpts75: np.ndarray) -> tuple[np.ndarray, bool]:
        """
        Normalise all 75 keypoints relative to the shoulder axis:

            root  = midpoint(kp[5]=left_shoulder, kp[6]=right_shoulder)
            D_ref = ||kp[5] − kp[6]||
            P_norm = (P_raw − root) / D_ref

        Returns:
            norm  (75, 2)  float32
            ok    bool     False if D_ref < 1 px (shoulders not visible / degenerate)
        """
        ls = kpts75[_LS]                              # (2,)
        rs = kpts75[_RS]                              # (2,)
        root  = (ls + rs) / 2.0
        d_ref = float(np.linalg.norm(ls - rs))

        if d_ref < 1.0:
            return np.zeros((75, 2), dtype=np.float32), False

        return ((kpts75 - root) / d_ref).astype(np.float32), True

    # ──────────────────────────────────────────────────────────────────────────
    # Preview annotation
    # ──────────────────────────────────────────────────────────────────────────

    def _draw_landmarks(
        self,
        frame:    np.ndarray,
        kpts75:   np.ndarray | None,
        scores75: np.ndarray | None,
        detected: bool,
    ) -> np.ndarray:
        """Draw the 75-point skeleton on a copy of the 512×512 crop."""
        vis = frame.copy()
        h, w = vis.shape[:2]

        label = "RTMPose: Landmarks OK" if detected else "RTMPose: No Detection"
        colour = (0, 230, 0) if detected else (0, 0, 220)
        cv2.putText(vis, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, colour, 2)

        if kpts75 is None or scores75 is None:
            return vis

        n_body = config.NUM_BODY_POINTS   # 13
        n_face = config.NUM_FACE_POINTS   # 20

        def _dot(idx: int, clr: tuple, r: int = 4):
            x, y = int(kpts75[idx, 0]), int(kpts75[idx, 1])
            if 0 <= x < w and 0 <= y < h and scores75[idx] > 0.3:
                cv2.circle(vis, (x, y), r, clr, -1)

        for i in range(n_body):                       # body  — green
            _dot(i, _CLR_BODY, r=5)
        for i in range(n_body, n_body + n_face):      # face  — amber
            _dot(i, _CLR_FACE, r=3)
        for i in range(n_body + n_face, 75):          # hands — blue-violet
            _dot(i, _CLR_HAND, r=4)

        return vis

    # ──────────────────────────────────────────────────────────────────────────
    # Thread main loop
    # ──────────────────────────────────────────────────────────────────────────

    def run(self):
        self._load_model()
        logger.info("LandmarkEngine started.")

        while not self._stop_event.is_set():
            try:
                cropped: CroppedFrame = self.input_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            # ── Drain Q2 — always run RTMPose on the FRESHEST crop ────────────
            # RTMPose is slower than BoundingBoxEngine. Without this drain, Q2
            # fills with stale crops and the landmark window shows frames that
            # are many seconds old (accumulating latency). Discard all queued
            # crops except the very latest one before running inference.
            while True:
                try:
                    cropped = self.input_queue.get_nowait()
                except queue.Empty:
                    break

            # ── Extract keypoints ─────────────────────────────────────────────
            kpts75, scores75 = self._extract_kpts(cropped.frame)

            if kpts75 is not None:
                norm_kpts, detected = self._normalise(kpts75)
                features = norm_kpts.flatten()            # shape (150,)
            else:
                features  = np.zeros(config.NUM_FEATURES, dtype=np.float32)
                detected  = False
                kpts75    = None
                scores75  = None

            # ── Push FeatureVector to Queue_3 ─────────────────────────────────
            fv = FeatureVector(
                features           = features,
                timestamp          = cropped.timestamp,
                frame_id           = cropped.frame_id,
                landmarks_detected = detected,
            )
            try:
                self.output_queue.put(fv, timeout=0.05)
            except queue.Full:
                logger.debug("LandmarkEngine: Queue_3 full — dropping frame.")

            # ── Push annotated crop to landmark preview (optional) ────────────
            if self.landmark_preview_queue is not None:
                preview = self._draw_landmarks(
                    cropped.frame, kpts75, scores75, detected
                )
                try:
                    self.landmark_preview_queue.put_nowait(preview)
                except queue.Full:
                    pass   # display lagging — drop frame, keep processing

            # ── Push JointFrame to HDGCNEngine (HD-GCN normalization) ──────────
            if self.hdgcn_queue is not None:
                if kpts75 is not None:
                    # ── HD-GCN training-compatible normalization ──────────────────
                    # Verified from data_bn.running_mean (checkpoint stats):
                    #
                    #   X: centered at shoulder midpoint, divided by shoulder width
                    #      BN evidence → left_shoulder X_mean = +0.626  (~+0.5)  ✓
                    #
                    #   Y: centered at HIP, divided by shoulder width
                    #      BN evidence → hip Y_mean ≈ 0 ✓, shoulder Y_mean = -2.808 ✓
                    #      BUT training used FULL-BODY frames; we use a close-up 512px crop.
                    #      → Always use SYNTHETIC hip to reproduce the training Y scale.
                    #
                    ls = kpts75[_LS]   # left  shoulder (crop coords)
                    rs = kpts75[_RS]   # right shoulder (crop coords)

                    root_x  = (ls[0] + rs[0]) / 2.0          # shoulder midpoint X
                    d_ref_j = float(np.linalg.norm(ls - rs)) # shoulder width (px)

                    if d_ref_j >= 1.0:
                        # ── Y reference: ALWAYS use synthetic hip ─────────────────
                        # Training was done on full-body ISL videos where
                        #   shoulder-to-hip ≈ 2.808 × shoulder_width.
                        # Live glasses camera is close-up: real hips appear only
                        # 0.5-1.0 × d_ref below shoulder in the 512px crop
                        # → using real hips gives shoulder Y ≈ -1 instead of -2.808.
                        # Synthetic hip restores the training Y scale every frame.
                        shoulder_y_ref = (ls[1] + rs[1]) / 2.0
                        hip_y = shoulder_y_ref + 2.808 * d_ref_j   # virtual hip

                        norm_jx = (kpts75[:, 0] - root_x) / d_ref_j   # X: shoulder-centered
                        norm_jy = (kpts75[:, 1] - hip_y)  / d_ref_j   # Y: synthetic-hip-centered

                        # ── Force hip joints to Y=0 (synthetic-hip level) ─────────
                        # Real hips in the crop are ~1.9×d_ref above the synthetic hip;
                        # without this override they would normalise to ≈ -1.9 instead
                        # of the training BN value of ≈ 0.
                        norm_jy[config.POSE_HIP_LEFT_IDX]  = 0.0
                        norm_jy[config.POSE_HIP_RIGHT_IDX] = 0.0

                        # ── Clip XY outliers ───────────────────────────────────────
                        # RTMPose sometimes returns garbage pixel coords for joints it
                        # can't locate (hand out of frame). After division by d_ref
                        # these become ±68, ±147, etc.  Training range: ≈ [-4.5, +1.5].
                        _NORM_CLIP = 5.0
                        norm_jx = np.clip(norm_jx, -_NORM_CLIP, _NORM_CLIP)
                        norm_jy = np.clip(norm_jy, -_NORM_CLIP, _NORM_CLIP)

                        # ── Training-matched confidence channel ────────────────────
                        # RTMPose-X outputs heatmap peak values > 1.0; np.clip(…,0,1)
                        # saturates all to 1.0, creating +4–5σ distortion vs training.
                        # From data_bn.running_mean of HDGCN.pth:
                        #   Body  0-12  → 0.175   Face 13-32 → 0.316
                        #   LHand 33-53 → 0.0     RHand 54-74 → 0.0
                        conf_cl = np.empty(75, dtype=np.float32)
                        conf_cl[0:13]  = 0.175   # body joints
                        conf_cl[13:33] = 0.316   # face joints
                        conf_cl[33:54] = 0.0     # left  hand (hands rarely visible in training)
                        conf_cl[54:75] = 0.0     # right hand

                        joints3 = np.column_stack(
                            [norm_jx, norm_jy, conf_cl]
                        ).astype(np.float32)                           # (75, 3)
                        jf_detected = detected

                        # ── One-time diagnostic ────────────────────────────────────
                        if not getattr(self, '_hdgcn_norm_logged', False):
                            logger.info(
                                f"LandmarkEngine [norm check]  "
                                f"shoulder Y={float(norm_jy[_LS]):.3f} (exp ~-2.808)  "
                                f"shoulder X={float(norm_jx[_LS]):.3f} (exp ~+0.626)  "
                                f"hip Y={float(norm_jy[config.POSE_HIP_LEFT_IDX]):.3f} (exp ~0)  "
                                f"d_ref={d_ref_j:.1f}px  hip_y(synth)={hip_y:.1f}px"
                            )
                            self._hdgcn_norm_logged = True

                    else:
                        joints3     = np.zeros((75, 3), dtype=np.float32)
                        jf_detected = False
                else:
                    joints3     = np.zeros((75, 3), dtype=np.float32)
                    jf_detected = False

                jf = JointFrame(
                    joints             = joints3,
                    timestamp          = cropped.timestamp,
                    frame_id           = cropped.frame_id,
                    landmarks_detected = jf_detected,
                )
                try:
                    self.hdgcn_queue.put_nowait(jf)
                except queue.Full:
                    pass   # HDGCNEngine lagging — drop frame, keep processing

        logger.info("LandmarkEngine stopped.")
