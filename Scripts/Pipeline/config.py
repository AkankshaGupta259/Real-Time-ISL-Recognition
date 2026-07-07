"""
config.py — Central Configuration for the ISL Real-Time Recognition Pipeline.

All mathematical thresholds, hyperparameters, and file paths live here.
Changing a value here propagates automatically to every engine that imports this file.
"""

# ════════════════════════════════════════════════════════════════════════════
# YOLO Settings
# ════════════════════════════════════════════════════════════════════════════
YOLO_MODEL_WEIGHTS     = "yolov8n-pose.pt"   # YOLOv8 nano-pose (auto-downloaded on first run)
YOLO_CONFIDENCE        = 0.25                 # Minimum detection confidence (0.25 handles side-profile views from glasses)
YOLO_PERSON_CLASS      = 0                   # COCO class 0 = person
YOLO_KP_LEFT_SHOULDER  = 5                   # YOLO-pose keypoint index: left shoulder
YOLO_KP_RIGHT_SHOULDER = 6                   # YOLO-pose keypoint index: right shoulder

# ════════════════════════════════════════════════════════════════════════════
# Bounding Box Stabilisation (EMA)
# ════════════════════════════════════════════════════════════════════════════
CROP_SIZE  = 512      # Fixed viewport size (pixels, square)
EMA_ALPHA  = 0.05     # Smoothing factor α; lower → more lag, less jitter

# ════════════════════════════════════════════════════════════════════════════
# RTMPose Settings  (replaces MediaPipe Holistic)
# ════════════════════════════════════════════════════════════════════════════
# Backend choices:
#   'onnxruntime' — recommended (pip install onnxruntime)
#   'opencv'      — fallback if onnxruntime is unavailable
# Device choices: 'cpu', 'cuda'
RTMPOSE_MODEL    = "performance"   # rtmlib mode: 'lightweight'|'balanced'|'performance' (performance = rtmpose-x)
RTMPOSE_BACKEND  = "onnxruntime"   # inference backend
RTMPOSE_DEVICE   = "cpu"           # 'cpu' or 'cuda'

# Keypoint extraction: rtmlib Wholebody outputs 133 COCO-WholeBody keypoints.
# We extract exactly 75 to match the classifier training skeleton:
#
# COCO-WholeBody 133 layout:
#   [  0- 16]  17 body joints     (COCO-17 standard)
#   [ 17- 22]   6 foot keypoints   (skipped)
#   [ 23- 90]  68 face keypoints  (contour, eyebrows, nose, lips, eyes)
#   [ 91-111]  21 left-hand keypoints
#   [112-132]  21 right-hand keypoints
RTMPOSE_BODY_COCO_IDX = list(range(0,  13))    # 13 upper body  (drop knees/ankles 13-16)
RTMPOSE_FACE_COCO_IDX = list(range(23, 43))    # 20 face kps    (first 20 of 68 = contour+brows)
RTMPOSE_LH_COCO_IDX   = list(range(91, 112))   # 21 left  hand
RTMPOSE_RH_COCO_IDX   = list(range(112, 133))  # 21 right hand

# ════════════════════════════════════════════════════════════════════════════
# Feature Vector Layout  (RTMPose 75 keypoints × 2D = 150 features)
# ════════════════════════════════════════════════════════════════════════════
NUM_BODY_POINTS  = 13          # body kps  : nose(0) → right_hip(12)
NUM_FACE_POINTS  = 20          # face kps  : face_0(13) → face_19(32)
NUM_HAND_POINTS  = 21          # per hand  : *_root(33/54) → *_20(53/74)
NUM_JOINTS       = NUM_BODY_POINTS + NUM_FACE_POINTS + NUM_HAND_POINTS * 2   # = 75
NUM_FEATURES     = NUM_JOINTS * 2                                              # = 150

# Feature index layout (used by DecisionEngine for landmark lookup):
#   [  0: 26]  → 13 body  joints × 2  (nose … right_hip)
#   [ 26: 66]  → 20 face  joints × 2  (face_0 … face_19)
#   [ 66:108]  → 21 left  hand   × 2  (lh_root … lh_20)   feat[66]=lh_root_x
#   [108:150]  → 21 right hand   × 2  (rh_root … rh_20)   feat[108]=rh_root_x

# Shoulder-normalisation root — indices within the 75-point set
# (kp[5]=left_shoulder, kp[6]=right_shoulder, same as COCO-17)
POSE_ROOT_LEFT_IDX  = 5   # left_shoulder
POSE_ROOT_RIGHT_IDX = 6   # right_shoulder

# Hip indices — used as the Y-axis reference for HD-GCN normalization
# (kp[11]=left_hip, kp[12]=right_hip, same as COCO-17)
POSE_HIP_LEFT_IDX   = 11  # left_hip
POSE_HIP_RIGHT_IDX  = 12  # right_hip

# ════════════════════════════════════════════════════════════════════════════
# Motion Trigger (Decision Engine)
# ════════════════════════════════════════════════════════════════════════════
VELOCITY_START_THRESHOLD = 15.0   # normalised units/frame — triggers sign start
VELOCITY_STOP_THRESHOLD  = 5.0    # normalised units/frame — contributes to sign end
STOP_FRAMES_REQUIRED     = 5      # consecutive sub-threshold frames → sign complete
BUFFER_MAX_FRAMES        = 150    # safety flush if sign runs too long

# ════════════════════════════════════════════════════════════════════════════
# Temporal Engine
# ════════════════════════════════════════════════════════════════════════════
TARGET_FRAMES = 30   # fixed output frame count after interpolation

# ════════════════════════════════════════════════════════════════════════════
# Inference Engine
# ════════════════════════════════════════════════════════════════════════════
NUM_CLASSES        = 100
CLASS_MAPPING_PATH = "Scripts/Training/class_mapping.json"

# ════════════════════════════════════════════════════════════════════════════
# Network / Receiver (legacy MJPEG stub)
# ════════════════════════════════════════════════════════════════════════════
RECEIVER_HOST    = "0.0.0.0"
RECEIVER_PORT    = 8080
MJPEG_BOUNDARY   = b"--frame"

# ════════════════════════════════════════════════════════════════════════════
# WebSocket Receiver (Meta Ray-Ban glasses via phone app)
# ════════════════════════════════════════════════════════════════════════════
WS_HOST = "0.0.0.0"   # bind on all interfaces so phone on same LAN can reach PC
WS_PORT = 8765         # must match the port configured in the phone app

# ════════════════════════════════════════════════════════════════════════════
# Inter-Engine Queue Sizes
# ════════════════════════════════════════════════════════════════════════════
QUEUE_SIZE  = 30   # maximum items in Q3/Q4/Q5 (features, gestures, matrices)
Q2_MAXSIZE  = 4    # CroppedFrame queue (pixels) — kept small so stale crops
                   # never accumulate; LandmarkEngine drain discards all but latest

# ════════════════════════════════════════════════════════════════════════════
# HD-GCN Inference Engine
# ════════════════════════════════════════════════════════════════════════════
HDGCN_MODEL_PATH  = r"model-weights/HDGCN.pth"   # raw state_dict checkpoint
HDGCN_NUM_CLASSES = 120                            # must match fc.weight.shape[0]
HDGCN_NUM_FRAMES  = 80    # input width the model was trained on — do NOT change
HDGCN_STRIDE      = 1     # run inference on EVERY new landmark frame (~1 s at 1fps RTMPose)
HDGCN_CONF_THRESH = 0.20  # suppress display of predictions below this confidence

# Temporal tiling: keep the last N *detected* frames and tile them to fill 80.
# Training videos were ~25fps → T=80 ≈ 3.2 s.  Our RTMPose runs at ~1fps.
# Tiling the last TILE_WINDOW real frames (≈ 5 s) over 80 ensures the model
# always sees the CURRENT sign rather than 80 s of mixed history.
HDGCN_TILE_WINDOW = 5     # number of recent detected frames kept for tiling

LABEL_MAP_PATH    = r"label_map.json"             # {class_name: class_id}

# ════════════════════════════════════════════════════════════════════════════
# Dataset Paths (used by preprocessing scripts)
# ════════════════════════════════════════════════════════════════════════════
DATASET_ROOT       = "Datasets/ISL-Dataset"
COMPILED_DATA_DIR  = "Scripts/Training"   # where X_data.npy etc. are written
