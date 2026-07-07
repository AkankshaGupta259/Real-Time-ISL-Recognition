# Indian Sign Language (ISL) Recognition System

A real-time Indian Sign Language recognition pipeline capable of processing video frames, extracting skeleton landmarks, and classifying dynamic signs using various advanced graph models.

## Features

- **Real-Time Pipeline**: Capable of processing live video feeds or pre-recorded videos to classify ISL gestures.
- **WebSocket Integration**: Natively supports streaming from wearable devices (like Meta Ray-Ban glasses) via WebSockets.
- **Advanced Graph Convolutional Networks**: Includes implementations for various GCN architectures such as:
  - ST-GCN (Spatial-Temporal Graph Convolutional Network)
  - HD-GCN (Hierarchical Decomposition Graph Convolutional Network)
  - CTR-GCN, MSG3D, HA-GCN, and more.
- **Robust Feature Extraction**: Utilizes YOLOv8 for accurate bounding box detection and MediaPipe for detailed 3D landmark extraction.
- **GPU Acceleration**: Supports PyTorch CUDA and DirectML (for AMD GPUs) for accelerated inference.

## Project Structure

- `Scripts/training/`: Jupyter notebooks containing the full training pipelines for the various models (STGCN, HDGCN, etc.).
- `Scripts/Pipeline/`: The core real-time inference engine.
  - `main.py`: The pipeline orchestrator.
  - `inference_engine.py`: Loads the selected GCN model and makes predictions.
  - `websocket_receiver.py`: Receives frames via WebSocket (for wearable integration).
  - `bounding_box_engine.py` & `landmark_engine.py`: Handles preprocessing of frames using YOLO and MediaPipe.
- `model-weights/`: Directory containing the compiled `.pth` model checkpoints (e.g., `HDGCN.pth`, `ST-GCN.pth`).

## Getting Started

1. **Activate Virtual Environment:**
   ```bash
   .\venv\Scripts\activate
   ```

2. **Training (Optional):**
   If you wish to train a new model from scratch, navigate to the `Scripts/training/` directory and run the relevant Jupyter Notebook (e.g., `HDGCN_ISL_Pipeline.ipynb`). The trained weights will be saved to the `model-weights/` folder.

3. **Inference / Real-Time Execution:**
   - Open `Scripts/Pipeline/inference_engine.py` and ensure `MODEL_PATH` and `MODEL_TYPE` are correctly pointing to a valid model in the `model-weights/` folder.
   - Run the main pipeline:
     
     python Scripts/Pipeline/main.py
     
   - For WebSocket streaming mode (e.g., Meta Ray-Ban glasses):
     
     python Scripts/Pipeline/main.py --ws
     

For a detailed step-by-step breakdown of how to run the components, please refer to the `run_order.txt` file.
