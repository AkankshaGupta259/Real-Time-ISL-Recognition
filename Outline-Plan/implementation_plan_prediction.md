# HD-GCN Live Prediction Integration

## Background

Confirmed model specs from checkpoint + training notebook:
- **Input shape**: `(1, C=3, T=80, V=75)` — x, y (shoulder-width normalised) + RTMPose confidence
- **Checkpoint format**: raw `state_dict` (not wrapped in `{'model_state': …}`)
- **Classes**: 120 (matching `label_map.json`)
- **Inference strategy**: sliding window (80-frame deque, run every 8 frames) **+**
  gesture-triggered (DecisionEngine segmentation path, for later use)

## Architecture (--ws mode after this change)

```
Glasses (24 FPS)
     │
     ▼
WebSocketReceiver → Q1 → BoundingBoxEngine → Q2 → LandmarkEngine
                                                        │
                            ┌───────────────────────────┤
                            │                           │
                            ▼                           ▼
                     Q3 (FeatureVector)          Q_hdgcn (JointFrame)
                     [future full pipeline]       (75×3 per frame)
                                                        │
                                                        ▼
                                                  HDGCNEngine
                                              [deque of 80 JointFrames]
                                              [inference every 8 frames]
                                                        │
                                          Top-1 + Top-5 → YOLO window + terminal
```

**Key design decision**: Q_hdgcn carries `JointFrame` objects (`(75,3)` arrays — x,y,conf).
This is separate from `FeatureVector` (the existing `(150,)` flat vector), so zero downstream
changes are needed to DecisionEngine/TemporalEngine/InferenceEngine.

---

## Proposed Changes

### New Files

#### [NEW] `Scripts/Pipeline/hdgcn_model.py`
Standalone Python module extracted from `HDGCN_ISL_Pipeline.ipynb`.
Contains: `Graph` class (75-joint RTMPose skeleton topology + hierarchical A matrix)
and `HDGCN_Model` class (10-layer TCN-GCN network, 4D native input).
No Jupyter dependencies — importable by `hdgcn_engine.py`.

#### [NEW] `Scripts/Pipeline/hdgcn_engine.py`
Sliding window inference thread.
- Pops `JointFrame` from `Q_hdgcn`
- Drains queue (always processes freshest frame)
- Maintains `deque(maxlen=80)` of `(75,3)` joint arrays
- Every `HDGCN_STRIDE=8` received frames with a full buffer:
  - Stacks → `(80,75,3)` → transpose `(2,0,1)` → `(3,80,75)` → unsqueeze → `(1,3,80,75)`
  - Runs HDGCN forward pass
  - Emits Top-1 label+confidence and Top-5 `[(label, conf)]` via thread-safe callback
- Shows "Collecting: N/80" while buffer is filling

---

### Modified Files

#### [MODIFY] `data_models.py`
Add `JointFrame` dataclass (7 lines):
```python
@dataclass
class JointFrame:
    joints:             np.ndarray   # shape (75, 3) — [x_norm, y_norm, rtmpose_conf]
    timestamp:          float = 0.0
    frame_id:           int   = 0
    landmarks_detected: bool  = True
```
No changes to `FeatureVector`, `GestureBuffer`, or `FixedMatrix`.

#### [MODIFY] `config.py`
Add HDGCN section (6 lines):
```python
HDGCN_MODEL_PATH  = r"model-weights/HDGCN.pth"
HDGCN_NUM_CLASSES = 120
HDGCN_NUM_FRAMES  = 80    # sliding window width (must match training)
HDGCN_STRIDE      = 8     # run inference every N new frames
HDGCN_CONF_THRESH = 0.30  # suppress predictions below this confidence
LABEL_MAP_PATH    = r"label_map.json"
```

#### [MODIFY] `landmark_engine.py`
- Add `hdgcn_queue: queue.Queue | None` parameter to `__init__`
- After normalisation, build `JointFrame` with `joints = np.column_stack([norm_kpts, scores75])`
  shape `(75,3)` — x_norm, y_norm, rtmpose_conf
- Push `JointFrame` to `hdgcn_queue` (non-blocking `put_nowait`, drop if full)
- No changes to the existing `FeatureVector` output path

#### [MODIFY] `main.py`
In `--ws` mode:
- Create `q_hdgcn = queue.Queue(maxsize=4)`
- Pass `hdgcn_queue=q_hdgcn` to `LandmarkEngine`
- Create `HDGCNEngine(input_queue=q_hdgcn, label_map_path=..., prediction_callback=...)`
- Add to `engines` list
- In the prediction callback: overlay Top-1 on YOLO window and print Top-5 to terminal
- Thread-safe shared variable (or a tiny `queue.Queue(maxsize=1)`) for latest prediction text

---

## Prediction Display

**YOLO window overlay** (bottom-left corner):
```
🤟 HELLO (87.3%)
Collecting: 45/80     ← while buffer filling
```

**Terminal (every prediction)**:
```
── HD-GCN Prediction ──────────────────────────────
  Top-1: HELLO         87.3%
  Top-2: GREET         5.1%
  Top-3: WAVE          3.2%
  Top-4: HI            2.8%
  Top-5: THANK         1.6%
───────────────────────────────────────────────────
```

---

## Open Questions

> [!IMPORTANT]
> **Normalisation for the 3rd channel**: The JointFrame will store `[x_norm, y_norm, rtmpose_conf]`.
> The x,y are shoulder-width normalised (same as current FeatureVector).
> The confidence is raw RTMPose score (0–1). Is this the correct format?

> [!IMPORTANT]
> **`einops` package**: The HDGCN_Model uses `einops.rearrange`. This must be installed.
> Should I add it to requirements or handle it with a pip install instruction?

---

## Verification Plan

### Automated
- Dry-run the HDGCN_Model with a random `(1,3,80,75)` tensor → confirms shapes load correctly
- Check `output.shape == (1, 120)`

### Manual
- Run `python Scripts/Pipeline/main.py --ws`
- Connect phone → observe "Collecting: N/80" count up on YOLO window
- After 80 frames: predictions appear on window + terminal
- Perform a sign → verify Top-1 + Top-5 change

---

## Files Summary

| File | Action | Lines changed |
|---|---|---|
| `Scripts/Pipeline/hdgcn_model.py` | **NEW** | ~250 |
| `Scripts/Pipeline/hdgcn_engine.py` | **NEW** | ~130 |
| `Scripts/Pipeline/data_models.py` | MODIFY | +7 |
| `Scripts/Pipeline/config.py` | MODIFY | +6 |
| `Scripts/Pipeline/landmark_engine.py` | MODIFY | +12 |
| `Scripts/Pipeline/main.py` | MODIFY | +25 |
