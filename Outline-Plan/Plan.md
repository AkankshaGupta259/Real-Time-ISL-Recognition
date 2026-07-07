PHASES: 
## 1: Bounding Box Stabilization(YOLO) 

1. Bounding Box Stabilization for Jitter Reduction 

   - -> Calculate the Anchor(Torso Point) 

      - -Using left Shoulder(ls) and right shoulder(rs), A_t= (x_ls + y_ls)/2 , (x_rs + y_rs)/2 

   - -> Use Exponential Moving Average(EMA) for smoothing 

- B_t = alpha.M_t + (1-alpha).B_t-1 Where B_t: Smoothed bounding box at the time t M_t: Measured bounding box from YOLO at time t Alpha: Smoothing factor (value=0.05; lower-lag; higher:jitter) -> 512x512 cropping 

- -Immutable bounding box using smoothed anchor as center Top Left= (Ax - 256,Ay - 256); Top Right=(Ax + 256,Ay + 256) 

## 2: Feature Extraction and Normalisation (MediaPipe) 

1. Feature Extraction 

   - -> 94 coordinate values per frame 

      - -Pose(Nose,Shoulders,Elbows) : 5 points * 2D = 10 features 

      - Left Hand: 21 points * 2D = 42 features 

      - Right Hand: 21 points * 2D = 42 features 

2. Normalisation for Coordinates 

   - -> P(norm)= (P_raw-P_root)/D_reference 

P_root : stable reference point D_ref: Euclidean Reference between left and right shoulder 

**==> picture [238 x 14] intentionally omitted <==**

## Models to be Used as Classifier: 
1. ST-GCN 

2. CTR-GCN 

3. Fusion of ST-GCN and CTR-GCN 

4. HA GCN 

5. MS-G3D 

6. InfoGCN 

7. HD-GCN 

8. ST-TR 

https://github.com/hazdzz/stgcn
https://github.com/Uason-Chen/CTR-GCN
https://github.com/Jiay-Li/HAGCN-for-Solving-APDP
https://github.com/kenziyuliu/MS-G3D
https://github.com/stnoah1/infogcn
https://github.com/Jho-Yonsei/HD-GCN
https://github.com/Chiaraplizz/ST-TR
https://github.com/Jiay-Li/HAGCN-for-Solving-APDP



## Pattern Matching 


## Motion Energy Trigger 

- -> Ready State: if Y-cood of a wrist moves higher than y-cood of the navel/hips 

->Calculate the velocity of wrist landmarks (w) and index fingertips between frames 

# v_t= sqrt[(w_{x,t} - w_{x,t-1})^2 + (w_{y,t}  - w_{y,t-1})^2] + sqrt[(f_{x,t} - f_{x,t-1})^2 + (f_{y,t}  - f_{y,t-1})^2] #If v_t>Movement start threshold, start recording frames to the buffer. If v_t<Movement stop threshold for more than N(e.g 5) frames, stop recording and start the process 



# FRAMEWORK PIPELINE 

## 1. config.py 

-Output: Global Constants pushed to all files 

-Role: Centralizes all mathematical thresholds and hyperparameters 

## 2. data_models.py 

-Input: Raw variables from engines 

-Output: Structured Python dataclasses 

-Role: Enforces a strict schema for data moving between threads. Defines objects like RawFrame, CroppedFrame, FeatureVector, and GestureBuffer so queues do not pass messy dictionaries 

## 1. receiver_engine.py 

-Input: WebRTC live stream 

-Output: RawFrame Object pushed to Queue_1 

-Role: Reads the incoming frames and tags them with the timestamp 

## 2. bounding_box_engine.py 

- -Input: Pops RawFrame from Queue_1 

-Output: CroppedFrame  pushed to Queue_2 

-Role: locates the target signer's torso, applies an Exponential Moving Average (EMA) to prevent jitter, and extracts the 512 * 512 viewport 


## 3. landmark_engine.py 

-Input: Pops : CroppedFrame from Queue_2 

-Output: FeatureVector pushed to Queue_3 

-Role: Passes the crop to Mediapipe to extract 94 specific 2D coordinates (10Pose,42 Left 42 Right) and normalises them to get rid of camera distance 



## 4. decision_engine.py 

-Input: FeatureVector from to Queue_3 

-Output: GestureBuffer pushed to Queue_4 

-Role:aCalculates continuous "Motion Energy" to determine if a sign is actively being performed. groups the continuous stream into discrete gesture blocks. 

-Maths: 1. velocity of wrist landmarks (w) and index fingertips between frames 

# v_t= sqrt[(w_{x,t} - w_{x,t-1})^2 + (w_{y,t}  - w_{y,t-1})^2] + sqrt[(f_{x,t} - f_{x,t-1})^2 + (f_{y,t}  - f_{y,t-1})^2] #If v_t>Movement start threshold, start recording frames to the buffer. If v_t<Movement stop threshold for more than N(e.g 5) frames, stop recording and start the process 

## 5. temporal_engine.py 

-Input: Pops :GestureBuffer from Queue_4 

-Output: fixed_matrix pushed to Queue_5 

-Role: maps the irregular WebRTC timestamps to a standardized timeline and uses 1D linear interpolation to generate exactly 30 uniform frames “= t; — to 1 2 -Maths: Fractional Time Mapping:                                                      Target Timeline: “tena2— to Ttarget = [0 29’ ypqves29 ey lO 

Projection: Use scipy.interpolate.interp1d to calculate the 94 values at the exact intervals of T_target 

## 6. inference_engine.py 

-Input: : fixed_matrix from  to Queue_5 

- -Output: String prediction send to UI 

-Role:.Flatten the structural matrix and run it through the model 

- -Maths: 1. velocity of wrist landmarks (w) and index fingertips between frames 

# v_t= sqrt[(w_{x,t} - w_{x,t-1})^2 + (w_{y,t}  - w_{y,t-1})^2] + sqrt[(f_{x,t} - f_{x,t-1})^2 + (f_{y,t}  - f_{y,t-1})^2] #If v_t>Movement start threshold, start recording frames to the buffer. If v_t<Movement stop threshold for more than N(e.g 5) frames, stop recording and start the process 

## 7. main.py 

Role: initialises the 5 thread-safe queues. Instantiates the engine classes and spins them in parallel. Manages graceful shutdown so that threads do not hang in the memory. sows the outyput sned by inferenc_engine.py

# TRAINING PIPELINE 

## 1. video_processor.py 

1. Imports bounding_box_engine, landmark_engine,temporal_engine. Code modiefied for the dataset processing

2. Input: video_path 

3. Output: fixed_matrix (NumPy array of shape (30,94)) 

4. Role: To read the video frame by frame and perform the tasks 

5. Maths: Normalisation based on frame count 

## 2.  compile_dataset.py 

1. Input: Directory path to dataset 

2. Output: X_data.npy (Shape: [Total_Samples, 30, 94]); y_labels.npy (Shape: [Total_Samples]); class_mapping.json (Maps integer labels like 0 to class names like "HELLO"). 

3. Role:iterates through every folder and every video and  passes each video to video_processor.py;  aggregates all the resulting 30 *  94 matrices into one massive, highly optimized NumPy tensor 

4. Maths: Normalisation based on frame count,ses frame-index math ($i / N-1$) instead of clock timestamps for interpolation. 

## 3. train_model.py 

1. Input: X_data.npy, y_labels.npy 

2. Output: Trained model file and evaluation metrics 

 

