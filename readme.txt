file structure
project/
│
├── original/                          # YOUR EXISTING DATA 
│   ├── Train/
│   │   ├── images/                   
│   │   ├── json/                      
│   │   └── masks/                     
│   └── Test/
│       ├── images/
│       ├── json/
│       └── masks/
│
├── data/
│   ├── converted/                     # Step 1: JSON → integer class masks
│   │   ├── Train/
│   │   │   ├── images/                # copied full-res images
│   │   │   └── masks/                 # grayscale masks (0,1,2,3 pixel values)
│   │   └── Test/
│   │       ├── images/
│   │       └── masks/
│   │
│   ├── patches/                       # Step 2: 512x512 sliding window crops
│   │   ├── Train/
│   │   │   ├── images/
│   │   │   └── masks/
│   │   └── Test/
│   │       ├── images/
│   │       └── masks/
│   │
│   └── final/                         # Step 3: train/val/test splits
│       ├── train/                     
│       │   ├── images/
│       │   └── masks/
│       ├── val/                      
│       │   ├── images/
│       │   └── masks/
│       └── test/                      
│           ├── images/
│           └── masks/
│
├── models/
│   ├── eem.py
│   ├── ffm.py
│   └── segformer_eem_ffm.py
├── datasets/
│   └── corrosion_dataset.py
├── losses/
│   └── focal_loss.py
├── scripts/
│   ├── step1_convert_json_to_masks.py
│   ├── step2_slice_patches.py
│   └── step3_make_splits.py
├── checkpoints/
├── train.py
├── evaluate.py
└── utils.py

Libraries
torch:           2.12.0.dev20260318+cu128
torchvision:     0.26.0.dev20260318+cu128
torchaudio:      2.11.0.dev20260318+cu128
    pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
CUDA (torch):    12.8
transformers:    4.44.2
albumentations:  1.4.11
opencv-python:   4.13.0
numpy:           2.4.3
matplotlib:      3.10.8
tqdm:            4.66.5
Pillow:          12.1.1
thop:            0.1.1


## Dataset Statistics

| Dataset | Train Fair (%) | Train Poor (%) | Train Severe (%) | Train Background (%) | Test Fair (%) | Test Poor (%) | Test Severe (%) | Test Background (%) |
|-------- |----------------|----------------|------------------|----------------------|---------------|---------------|-----------------|---------------------|
| Paper   | 21.00          | 10.90          | 2.40             | 64.50                | 19.90         | 12.80         | 1.70            | 67.20               |
MIN = 0.10   MAX = 0.90
| Our     | 25.06          | 12.02          | 2.16             | 60.75                | 25.87         | 11.62         | 2.86            | 58.65               |


## Dataset Split

| Dataset | Train Images | Validation Images | Test Images | 
|-------- |--------------|-------------------|-------------|
| Paper   | 5121         | 570               | 338         | 
| Our     | 4412         | 490               | 650         | 


## Hyperparameter Impact Results

| Learning Rate | Batch Size | Epoch | Training Loss | Validation Loss | mIoU (%) |
|-------------- |------------|-------|---------------|-----------------|----------|
Paper
| 0.001         | 8          | 300   | 0.047         | 0.061           | 91.15    |
| 0.001         | 16         | 300   | 0.042         | 0.056           | 91.20    |
| 0.0001        | 8          | 300   | 0.048         | 0.060           | 91.16    |
| 0.0001        | 16         | 300   | 0.038         | 0.054           | 91.41    |
Our
| 0.0001        | 16         | 300   | 0.058         | 0.062           | 84.78    |


## Model Performance Comparison

| Model     | mIoU ↑ | Acc ↑ | FPS ↑  | Params | Flops |
|---------- |--------|-------|--------|--------|-------|
| Paper     | 67.69  | 86.56 | 62.56  | 3.60   | 3.06  |
| Our       | 43.50  | 77.30 | 111.59 | 3.33   | 6.92  |