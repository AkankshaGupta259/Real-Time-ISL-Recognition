# ISL Real-Time Recognition System — Implementation Plan

## Background

An end-to-end ISL (Indian Sign Language) recognition system for Ray-Ban Meta Smart Glasses. A non-signer wears the glasses; the egocentric camera captures a signer; the phone app streams frames to the PC; the PC pipeline detects the signer's torso, extracts skeletal landmarks, detects motion, buffers, interpolates to a fixed 30-frame sequence, and runs classification. The result (a word) is sent back to the phone to be spoken aloud.

**Dataset**: 100 ISL word classes, ~94 MP4 videos per class, `Datasets/ISL-Dataset/<CLASS_NAME>/<Class_N>.mp4`

---

## User Review Required

> [!IMPORTANT]
> The following design decisions require your confirmation before I proceed to code.

### 1. YOLO Model & Weights
For torso/person detection I plan to use **YOLOv8n** (`ultralytics`) — it is the lightest variant, suits real-time use, and can be loaded with one line. The pretrained COCO weights (`yolov8n.pt`) will be used (class 0 = person). Do you want a different variant (e.g. YOLOv8s, YOLOv8m) or a custom-trained torso detector?

### 2. App Communication Protocol
The plan describes WebRTC for the live stream. For the **PC receiver**, I'll implement a placeholder `receiver_engine.py` that expects an MJPEG-over-HTTP/WebSocket stream (easy to mock with OpenCV). The real WebRTC integration will come with the app. Is that acceptable, or do you want a specific protocol stub?

### 3. Inference Engine — Which Model is "Active" at Runtime?
You have 8 classifiers. At inference time, should the `inference_engine.py` load **one user-selected model** (e.g., controlled via `config.py`) or run **all 8 in parallel and vote**? For the PoC I'll default to a single configurable model.

### 4. Graph Skeleton Topology for GCN Models
ST-GCN, CTR-GCN, MS-G3D, etc. require an adjacency/graph definition matching your 94-feature skeleton. Your skeleton has **5 pose + 21L + 21R = 47 joints × 2D**. I will define a custom graph topology file (`graph_config.py`) mapping these 47 joints and their connections. Please confirm or clarify if any joint connectivity differs from standard MediaPipe body + hand topology.

### 5. Visual Overlay Output Format
For the 4 preprocessing stages, I'll save:
- **Stage 1 (YOLO)**: Side-by-side original + bounding box overlay as MP4 video
- **Stage 2 (MediaPipe)**: Frame with skeleton/landmark overlay as MP4 video
- **Stage 3 (Interpolation)**: A matplotlib plot of landmark trajectories before vs. after interpolation saved as PNG
- **Stage 4 (Tensor)**: A heatmap (matplotlib) of the final (30, 94) tensor saved as PNG

Is this format acceptable or do you want something different (e.g. GIF, HTML viewer)?

---

## Open Questions

> [!WARNING]
> These need answers to avoid rework later.

1. **CTR-GCN GitHub**: The Plan.md lists the HAGCN repo URL **twice** (once for HA-GCN and once again instead of CTR-GCN). The CTR-GCN URL in the plan is `https://github.com/Uason-Chen/CTR-GCN` — I'll use that. Please confirm.

2. **ST-GCN GitHub**: The plan lists `https://github.com/hazdzz/stgcn` (a PyTorch reimplementation). The original is `yysijie/st-gcn`. I'll use the `hazdzz/stgcn` one since it's the one listed. Confirm?

3. **`ST-GCN + CTR-GCN Fusion`**: Do you want a simple **late fusion** (average softmax of two models) or a more complex **feature-level fusion**? I'll default to late fusion.

4. **Number of classes**: Dataset has 100 classes. All training files will use `num_classes = 100` (auto-derived from `class_mapping.json`). Confirm?

5. **Train/Val/Test split**: I'll use 70/15/15. Is that acceptable?

6. **GPU/Device**: Training files will use `torch.device("cuda" if torch.cuda.is_available() else "cpu")` automatically. Any specific GPU requirements?

---

## Proposed File Structure

```
poc_implementation/
├── Scripts/
│   ├── Pipeline/               ← PC real-time processing (modular)
│   │   ├── config.py
│   │   ├── data_models.py
│   │   ├── receiver_engine.py  ← placeholder / stub
│   │   ├── bounding_box_engine.py
│   │   ├── landmark_engine.py
│   │   ├── decision_engine.py
│   │   ├── temporal_engine.py
│   │   ├── inference_engine.py
│   │   └── main.py
│   │
│   └── Training/
│       ├── preprocessing/
│       │   ├── stage1_yolo_crop.py          ← YOLO torso detection + 512×512 crop + overlay video
│       │   ├── stage2_mediapipe_extract.py  ← landmark extraction + overlay video
│       │   ├── stage3_interpolation.py      ← temporal normalisation to 30 frames + trajectory plot
│       │   ├── stage4_tensor_gen.py         ← final (30,94) tensor + heatmap PNG
│       │   └── run_all_preprocessing.py     ← orchestrator: runs all 4 stages in order
│       │
│       ├── compile_dataset.py               ← aggregates per-video tensors → X_data.npy, y_labels.npy, class_mapping.json
│       ├── graph_config.py                  ← 47-joint skeleton topology for GCN models
│       │
│       └── models/                          ← one file per classifier
│           ├── train_stgcn.py
│           ├── train_ctrgcn.py
│           ├── train_fusion_stgcn_ctrgcn.py
│           ├── train_hagcn.py
│           ├── train_msg3d.py
│           ├── train_infogcn.py
│           ├── train_hdgcn.py
│           └── train_sttr.py
│
└── Datasets/
    └── ISL-Dataset/
        └── <CLASS>/            ← 100 classes, ~94 MP4 each
```

---

## Proposed Changes

### A. PC Real-Time Pipeline (`Scripts/Pipeline/`)

#### [NEW] config.py
Central constants: EMA alpha, crop size, buffer size (30), motion thresholds, model path, server port, MediaPipe confidence, etc.

#### [NEW] data_models.py
Python `dataclasses`: `RawFrame`, `CroppedFrame`, `FeatureVector`, `GestureBuffer`. Enforces type safety across all queue passes.

#### [NEW] receiver_engine.py *(PLACEHOLDER)*
Stub that reads frames from a local video file or webcam. Actual WebRTC stream connection is left as a clearly-marked `# TODO: APP_INTEGRATION` block.

#### [NEW] bounding_box_engine.py
- YOLO person detection → pick the largest bounding box
- Extract torso anchor: midpoint of left/right shoulder landmarks (via pose mediapipe or bounding box center as fallback)
- EMA smoothing: `B_t = alpha * M_t + (1-alpha) * B_{t-1}`
- Fixed 512×512 crop centred on anchor

#### [NEW] landmark_engine.py
- MediaPipe Holistic (or Pose + Hands separately)
- Extract 5 pose points (nose, L-shoulder, R-shoulder, L-elbow, R-elbow) → 10 features
- Extract 21 left hand points → 42 features
- Extract 21 right hand points → 42 features
- Total: 94 features per frame
- Normalise: `P_norm = (P_raw - P_root) / D_reference` where root = midpoint of shoulders, D_ref = Euclidean distance L↔R shoulder

#### [NEW] decision_engine.py
- Velocity trigger: `v_t = ||wrist_t - wrist_{t-1}|| + ||fingertip_t - fingertip_{t-1}||`
- Ready-state check: wrist Y > navel Y (in normalised coords)
- State machine: IDLE → SIGNING → SIGN_COMPLETE
- Outputs a complete `GestureBuffer` when sign ends

#### [NEW] temporal_engine.py
- Maps irregular WebRTC timestamps → uniform [0..1] timeline
- `scipy.interpolate.interp1d` to resample to exactly 30 frames
- Output: `(30, 94)` NumPy array

#### [NEW] inference_engine.py
- Loads model specified in `config.py`
- Applies softmax, picks top-1 prediction
- Sends label string back to app (placeholder WebSocket send)

#### [NEW] main.py
- Initialises 5 `queue.Queue` objects
- Spawns 6 daemon threads (one per engine)
- Graceful SIGINT shutdown

---

### B. Preprocessing Pipeline (`Scripts/Training/preprocessing/`)

Each stage reads from the previous stage's output directory. Stages are designed to be run independently or via `run_all_preprocessing.py`.

**Intermediate data layout:**
```
Datasets/ISL-Dataset/
  <CLASS>/
    preprocessed/
      stage1_crops/        ← 512×512 MP4 crops + overlay video
      stage2_landmarks/    ← per-frame landmark CSVs + overlay video
      stage3_interpolated/ ← (30,94) .npy per video + trajectory plot PNG
      stage4_tensors/      ← final tensor .npy + heatmap PNG
```

#### [NEW] stage1_yolo_crop.py
- Input: raw MP4 from dataset folder
- YOLO person detection with EMA smoothing (reuses logic from `bounding_box_engine.py`)
- Output: cropped 512×512 MP4 + side-by-side overlay MP4

#### [NEW] stage2_mediapipe_extract.py
- Input: stage1 cropped MP4
- MediaPipe landmark extraction, 94 features per frame
- Output: CSV of raw coordinates + overlay MP4 with skeleton drawn

#### [NEW] stage3_interpolation.py
- Input: stage2 landmark CSV
- Frame-index-based interpolation (not timestamp, since dataset videos have known frame counts)
- `i / (N-1)` mapping → resample to 30 frames using `scipy.interpolate.interp1d`
- Output: `(30, 94)` .npy + matplotlib trajectory plot PNG (before vs. after)

#### [NEW] stage4_tensor_gen.py
- Input: stage3 .npy
- Apply coordinate normalisation (same formula as `landmark_engine.py`)
- Output: final `(30, 94)` tensor .npy + heatmap PNG (seaborn/matplotlib)

#### [NEW] run_all_preprocessing.py
- CLI orchestrator: loops over all classes and videos
- Progress bars (tqdm), error logging per video
- Parallel processing (multiprocessing.Pool)

---

### C. Dataset Compilation (`Scripts/Training/`)

#### [NEW] compile_dataset.py
- Reads all `stage4_tensors/*.npy` files
- Stacks into `X_data.npy` shape `[N, 30, 94]`
- Generates `y_labels.npy` and `class_mapping.json`

#### [NEW] graph_config.py
- Defines the 47-joint adjacency matrix for GCN models
- Joints: 0–4 pose, 5–25 left hand, 26–46 right hand
- Edges follow MediaPipe connectivity

---

### D. Model Training Files (`Scripts/Training/models/`)

Each file is **self-contained** and follows this structure:
1. Imports & config
2. Dataset loader (reads from `X_data.npy` + `class_mapping.json`)
3. Model definition (architecture implemented from scratch referencing the GitHub repo)
4. Training loop with validation
5. Save best checkpoint to `final-model/<model_name>/`
6. Print evaluation metrics (accuracy, per-class F1)

| File | Model | Reference |
|------|-------|-----------|
| `train_stgcn.py` | ST-GCN | github.com/hazdzz/stgcn |
| `train_ctrgcn.py` | CTR-GCN | github.com/Uason-Chen/CTR-GCN |
| `train_fusion_stgcn_ctrgcn.py` | ST-GCN + CTR-GCN Late Fusion | both above |
| `train_hagcn.py` | HA-GCN | github.com/Jiay-Li/HAGCN-for-Solving-APDP |
| `train_msg3d.py` | MS-G3D | github.com/kenziyuliu/MS-G3D |
| `train_infogcn.py` | InfoGCN | github.com/stnoah1/infogcn |
| `train_hdgcn.py` | HD-GCN | github.com/Jho-Yonsei/HD-GCN |
| `train_sttr.py` | ST-TR | github.com/Chiaraplizz/ST-TR |

---

## Verification Plan

### Smoke Tests (after file creation)
- `python Scripts/Pipeline/main.py` — confirms all imports work (no model loaded, stub stream)
- `python Scripts/Training/preprocessing/stage1_yolo_crop.py --video <one_video.mp4>` — single video smoke test
- `python Scripts/Training/compile_dataset.py --dry-run` — checks path resolution without loading all data

### Manual Verification
- Inspect overlay videos for Stage 1 (bounding box visible, crops look right)
- Inspect overlay videos for Stage 2 (skeleton landmarks visible on signer)
- Check Stage 3 trajectory plots (30 uniform frames visible)
- Check Stage 4 heatmaps (non-zero, visually distinct per class)
- Verify `X_data.npy` shape is `[N, 30, 94]` and `y_labels.npy` has `N` entries

