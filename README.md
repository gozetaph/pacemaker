# PACEMAKER 🫀
### AI-Generated Video & Deepfake Detection via Facial Blood Flow (rPPG)

PACEMAKER is a real-time computer vision and biometric forensic system that detects AI-generated synthetic face videos and deepfakes (e.g. OpenAI Sora, Runway Gen-2/3, Pika, KlingAI, FaceForensics++) by analyzing microscopic facial blood volume pulse (Remote Photoplethysmography / rPPG).

---

## 🔬 Core Biological & Forensic Principle

Real human cardiovascular activity pumps blood from the carotid artery upward through the facial and superficial temporal arteries, perfusing facial capillaries in rhythmic synchrony at ~540 nm (green light absorption). 

State-of-the-art generative neural networks create visually convincing facial textures, but **lack underlying cardiovascular hemodynamics**:
1. **Spatial Coherence & Arterial Synchrony**: In real humans, blood flows synchronously across the cranial midline (forehead) and malar cheeks ($r > 0.5$). Deepfakes exhibit uncorrelated or anti-phase generative pixel noise ($r < 0.1$ or negative).
2. **Spectral Peak Prominence**: Real blood volume pulse concentrates power into a focused systolic peak ($\ge 2.5\times$ background noise); generative video artifacts disperse energy across broad spatial flicker.
3. **Harmonic Coupling**: Real cardiac pulses exhibit a clear fundamental pulse $f_0$ and secondary dicrotic notch harmonic $2f_0$ (De Haan dual-harmonic model).

---

## 🚀 Features

- **Real-Time PyQt6 Forensic Interface**:
  - Live 📹 Camera Feed and 📁 Video File analysis.
  - Real-time live pulse waveform oscilloscope.
  - Live biometric telemetry cards: Heart Rate (BPM), Spatial Coherence, Peak Prominence, Cardiac SNR, and Real/Deepfake Verdict with confidence score.
- **Roll-Compensated Anatomical ROI Tracker**:
  - OpenCV YuNet ONNX deep face detector ($6.9\text{ ms}$ inference).
  - Head-roll vector normal tracking keeps the forehead ROI anchored to the rigid frontal bone—safely above the eyebrows and below the hairline even under head tilt.
  - EMA jitter stabilization eliminates frame-to-frame bounding box noise.
- **Hardware-Adaptive Signal Processing**:
  - Microsecond-precision wall-clock FPS tracking compensates for consumer webcam auto-exposure fluctuations ($7\text{–}30\text{ FPS}$).
  - Causal streaming IIR bandpass filter streams the live pulse wave immediately from frame 1.
  - POS (Plane-Orthogonal-to-Skin) and CHROM algorithm fusion cancels ambient lighting shifts and shadow artifacts.
- **Trained Machine Learning Classifier**:
  - 10-dimensional biometric feature vector space evaluated with scikit-learn ML pipeline.
  - Trained on 348 instances from clinical human BVP datasets (**UBFC-rPPG**) and official forensic synthetic benchmarks (**Netherlands Forensic Institute**).
  - Cross-validated at **99.1% accuracy** (0.9985 ROC-AUC).

---

## 🛠️ Installation

```bash
# Clone the repository
git clone https://github.com/gozetaph/pacemaker.git
cd pacemaker

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## 💻 Usage

### Run the Forensic GUI Application
```bash
python main.py
```
*(Or use the global launcher `pacemaker`)*

1. Click **📹 Camera Feed** to inspect your live webcam feed.
2. Click **📁 Video Feed** to choose and analyze a saved video file (`.mp4`, `.avi`, `.mov`).

### Retrain / Update the Machine Learning Model
```bash
# Retrain using local training samples and benchmarks
python train.py

# Automatically fetch latest online clinical and deepfake datasets from Hugging Face
python train.py --online
```
*(Or use the global launcher `pacemaker-train --online`)*

---

## 📁 Repository Structure

```
pacemaker/
├── main.py                     # Primary GUI application entry point
├── train.py                    # Training CLI pipeline
├── requirements.txt            # Project dependencies
├── CHANGES_LOG.txt             # Exhaustive 15-entry engineering and forensic audit log
├── pacemaker/
│   ├── core/
│   │   ├── detector.py         # YuNet deep face detection & anatomical ROI tracking
│   │   ├── rppg.py             # POS/CHROM signal extraction & causal streaming filter
│   │   ├── features.py         # 10-D biometric extraction (coherence, SNR, prominence)
│   │   └── classifier.py       # ML classifier + multi-biometric decision engine
│   ├── ui/
│   │   └── app.py              # Modern dark-mode PyQt6 GUI with real-time waveform plotting
│   └── models/
│       └── face_detection_yunet_2023mar.onnx
├── models/
│   ├── classifier.joblib       # Trained ML biometric model
│   └── face_detection_yunet_2023mar.onnx
├── pre training/               # Baseline project state prior to training calibration
├── post training/              # Post-training calibrated project state & 200-instance benchmark
└── data/
    ├── samples/                # Benchmark test videos (real_human, fake_sora, fake_runway)
    └── last_trained_dataset.csv
```

---

## 📜 Audit & Change Log
All technical architectural decisions, mathematical derivations, bug fixes, and calibration details are documented in [CHANGES_LOG.txt](CHANGES_LOG.txt).
