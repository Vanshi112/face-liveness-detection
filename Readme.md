# Face Liveness Detection Project

## About the Project

This project focuses on building a face liveness detection system that can distinguish between a real person and spoof attempts such as printed photos, replayed videos, or screen-based attacks.

Instead of relying only on a deep learning model, I explored combining multiple signals like depth, texture, and physiological cues to make the system more reliable in practical scenarios.

---

## What it does

* Classifies faces as live or spoof
* Works on both dataset images and real-time webcam input
* Uses multiple signals for decision making:

  * CNN-based prediction
  * Depth estimation
  * Texture analysis
  * rPPG (pulse detection)

---

## How it works

The core model is based on a ResNet18 backbone that extracts features from the face image.

On top of that:

* A depth branch helps identify whether the face surface is flat
* Texture analysis detects unnatural patterns often present in spoof attacks
* rPPG estimates subtle color variations related to pulse

These signals are combined to make the final prediction instead of relying on a single output.

---

## Dataset

The model is trained on:

* CASIA Face Anti-Spoofing Dataset
* OULU-NPU Dataset

Since OULU is a video dataset, frames were extracted before training.

### Dataset structure

```id="2r9hfi"
dataset/
 ├── casia/
 │    ├── live/
 │    └── spoof/
 ├── oulu/
      ├── live/
      └── spoof/
```

---

## Setup

```bash id="f8j0h7"
git clone https://github.com/your-username/face-liveness-detection.git
cd face-liveness-detection

python -m venv clean_env
source clean_env/bin/activate

pip install -r requirements.txt
```

---

## Training

```bash id="m6r8bt"
python training.py --mode train
```

---

## Testing

```bash id="z0bqyw"
python training.py --mode test
```

This outputs:

* Accuracy
* APCER / BPCER / ACER
* Confusion matrix

---

## Real-time demo

```bash id="0nb9o1"
python webcam.py
```

This opens the webcam and performs live detection using the trained model along with additional signals like depth and pulse estimation.

---

## Observations

* The model shows fast convergence during early training
* Combining multiple signals improves robustness compared to using only a CNN
* Data preprocessing, especially for OULU, plays a significant role

---

## Tech Stack

* Python
* PyTorch
* OpenCV
* MediaPipe
* NumPy / SciPy

---

## What I learned

* Liveness detection is not reliable with only image classification
* Combining multiple cues leads to better performance
* Dataset preparation can be more challenging than model training
* Real-time systems require careful balancing between accuracy and speed

---

## Future work

* Cross-dataset evaluation (train on CASIA, test on OULU)
* Temporal modeling using LSTM or BiLSTM
* Better supervision for depth estimation
* Optimization for real-time deployment

---

## Author

Vanshika Sharma
Anshul Sahu
B.Tech CSE (3rd Year)

---

## Note

This project is built for learning and experimentation purposes and serves as a base for further improvements.
