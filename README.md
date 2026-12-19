# PACEMAKER

**Detecting AI-generated videos and deepfakes by looking for a human heartbeat.**

All documentation and the full history of changes for this project are located in [docs/CHANGES_LOG.txt](docs/CHANGES_LOG.txt).

PACEMAKER reads a live webcam feed or a video file and checks whether the face has real, steady blood flow underneath the skin. AI-generated faces look realistic to the eye, but they do not have a real heart pumping blood through them.

---

## How It Works

Every time a human heart beats, blood briefly rushes into the tiny vessels in the face. Blood absorbs green light more than red or blue light, so human skin subtly darkens and brightens with every beat. You cannot see this with your eyes, but a camera can measure it. This technique is called **rPPG** (remote photoplethysmography).

The program runs in four simple steps:

1. **Find the face and skin patches (`pacemaker/core/detector.py`)**
   A lightweight face detector (YuNet) finds both eyes and places three small boxes on the **forehead**, **left cheek**, and **right cheek**. It averages the Red, Green, and Blue color inside each box on every frame.

2. **Turn raw color into a pulse wave (`pacemaker/core/rppg.py`)**
   Normal room light, camera glare, and small head movements add noise. Over an 8-second window, the program cleans the color signal, keeps only heartbeat speeds (**45 to 144 beats per minute**), and removes slow drift and static.

3. **Measure the heartbeat (`pacemaker/core/features.py`)**
   The program measures four simple clues from the three waves:
   - Whether the forehead and cheeks rise and fall together (spatial coherence)
   - Whether there is one clear heartbeat speed (BPM)
   - How strong that beat is compared to background noise (SNR and prominence)
   - Whether the wave looks smooth and regular or random (entropy and wave shape)

4. **Decide REAL or FAKE (`pacemaker/core/classifier.py`)**
   Those numbers go into a lightweight machine learning model (**Gradient Boosting**) combined with basic biological checks to produce a **REAL HUMAN** or **DEEPFAKE DETECTED** verdict.

**Short words used in this section:**
- **AI**: Artificial Intelligence
- **rPPG**: Remote Photoplethysmography (measuring pulse from a camera without touching the skin)
- **RGB**: Red, Green, and Blue color values

---

## The Math Behind It

### 1. Keeping the boxes on the forehead when the head tilts
Using the right eye $e_r$ and left eye $e_l$, we find the eye direction vector and turn it $90^\circ$ to always point straight up toward the forehead:

$$\vec{u}_{\text{eye}} = \frac{e_l - e_r}{\|e_l - e_r\|}, \qquad \vec{u}_{\text{up}} = \left(u_{\text{eye},y},\; -u_{\text{eye},x}\right)$$

The forehead box sits directly above the midpoint between the eyes along $\vec{u}_{\text{up}}$, staying above the eyebrows and below the hairline.

### 2. Smoothing jitter
To stop the boxes from shaking frame to frame, each box blends the new position with the previous one:

$$B_t = \alpha B_{\text{new}} + (1 - \alpha) B_{t-1}$$

where $\alpha = 0.30$.

### 3. Removing lighting and glare (POS and CHROM)
First, each color channel is divided by its average over time so skin tone and overall brightness cancel out:

$$R_n = \frac{R}{\bar{R}}, \qquad G_n = \frac{G}{\bar{G}}, \qquad B_n = \frac{B}{\bar{B}}$$

Then two standard rPPG formulas pull the pulse out of the noise:

**POS** (cancels shifting room light):

$$
S_1 = G_n - B_n, \qquad S_2 = -2R_n + G_n + B_n, \qquad \text{POS} = S_1 + \frac{\sigma(S_1)}{\sigma(S_2)} S_2
$$

**CHROM** (cancels shiny skin glare):

$$
X = 3R_n - 2G_n, \qquad Y = 1.5R_n + G_n - 1.5B_n, \qquad \text{CHROM} = X - \frac{\sigma(X)}{\sigma(Y)} Y
$$

Both signals are scaled to the same strength and added together:

$$P = \frac{\text{POS}}{\sigma(\text{POS})} + \frac{\text{CHROM}}{\sigma(\text{CHROM})}$$

### 4. Keeping only heart-rate speeds
A **Butterworth bandpass filter** keeps frequencies between **0.75 Hz and 2.40 Hz**, which matches:

$$\text{BPM} = 60 \times f \quad \Longrightarrow \quad 45 \text{ to } 144 \text{ BPM}$$

For irregular webcam frame rates, timestamps are first evenly spaced onto a 30 Hz grid using linear interpolation.

### 5. Checking if the face pulses together (Coherence)
We measure how well the forehead wave $x$ matches each cheek wave $y$ using **Pearson correlation**:

$$r(x, y) = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum (x_i - \bar{x})^2 \sum (y_i - \bar{y})^2}}$$

- Values near $+1$: both areas beat together (real blood flow).
- Values near $0$ or negative: unrelated or opposite noise (likely fake).

Overall spatial coherence is the average of forehead-to-left ($c_{fl}$) and forehead-to-right ($c_{fr}$):

$$\text{Coherence} = \frac{c_{fl} + c_{fr}}{2}$$

### 6. Finding heart rate and signal quality (FFT & SNR)
Using Welch's frequency spectrum, we pick the strongest frequency peak $f_{\text{peak}}$ in the heart-rate band:

- **Signal-to-Noise Ratio (dB)**: compares the power near the heartbeat (within 0.15 Hz of the peak) to the noise in the rest of the band:

$$
\text{SNR}_{\text{dB}} = 10 \cdot \log_{10}\left(\frac{P_{\text{signal}}}{P_{\text{noise}}}\right)
$$

- **Prominence**: peak height divided by the median power (how clearly the heartbeat stands out).
- **Entropy**: measures whether the energy sits in one clean rhythm (low) or spreads out like random noise (high).
- **Zero-Crossing Rate (Hz)**: how many times the wave crosses zero per second, independent of camera frame rate.

### 7. Final decision
The final probability blends the trained machine learning model with simple pulse rules:

$$P_{\text{final}} = 0.70 \times P_{\text{ML}} + 0.30 \times P_{\text{rules}}$$

A feed is marked **REAL HUMAN** when:

- Final probability is at least **0.40** (`P_final ≥ 0.40`)
- At least one cheek pulses in sync with the forehead (`max(c_fl, c_fr) ≥ 0.10`)
- Signal quality is clean enough (`SNR ≥ -5.5 dB`)
- Heart rate is in a realistic human range (**48 to 140 BPM**)

**Short words used in this section:**
- **POS**: Plane-Orthogonal-to-Skin (a math method that removes room-light changes)
- **CHROM**: Chrominance-based method (a color formula that removes shiny skin glare)
- **Hz**: Hertz (cycles or waves per second)
- **BPM**: Beats Per Minute (heart rate speed)
- **FFT**: Fast Fourier Transform (turns a wave over time into a list of speeds/frequencies)
- **SNR**: Signal-to-Noise Ratio (how strong the real signal is compared to background noise)
- **dB**: Decibels (the unit used to measure SNR)
- **$c_{fl}$ / $c_{fr}$**: Correlation between forehead and left cheek ($fl$) or right cheek ($fr$)
- **ML**: Machine Learning

---

## Datasets

The current model was trained on **183 distinct videos** (**737** training windows: `370` real, `367` fake) collected from these public datasets:

- **Real human & face-swap videos (Celeb-DF v2)** — [gonnerthetooner/deepfake_video_data](https://huggingface.co/datasets/gonnerthetooner/deepfake_video_data)
  - `YouTube-real`: 45 real human videos (179 windows)
  - `Celeb-real`: 44 real human videos (171 windows)
  - `Celeb-synthesis`: 45 face-swap deepfake videos (177 windows)
- **AI-generated portrait videos (Netherlands Forensic Institute)** — [NetherlandsForensicInstitute/synthetic-portrait-videos](https://huggingface.co/datasets/NetherlandsForensicInstitute/synthetic-portrait-videos)
  - 48 synthetic videos across Sora, Runway, Pika, KlingAI, Luma, and PixVerse (181 windows)
- **Clinical human pulse ground truth (UBFC-rPPG, supported by `train.py --online`)** — [thachha901/UBFC](https://huggingface.co/datasets/thachha901/UBFC)
  - 42 human subjects with recorded pulse waveforms (used as a reference dataset; not mixed into the final video-only model)

Plus 1 additional local real talking-face sample (`real_human.mp4`, 20 windows) and 4 local demo copies of the NFI clips (`9` windows).

### Dataset Evaluation Statistics

![PACEMAKER dataset evaluation statistics](docs/dataset_stats.png)

| Dataset | Type | Videos | Video-Level Detection |
| :--- | :--- | :---: | :---: |
| **NFI Synthetic Portraits** | AI-generated (Fake) | 48 | **83.3%** |
| **Celeb-real** | Real human | 44 | **72.7%** |
| **YouTube-real** | Real human | 45 | **71.1%** |
| **Celeb-DF (`Celeb-synthesis`)** | Face-swap (Fake) | 45 | **37.8%** |
| **Overall (5-Fold Group CV)** | All 4 datasets | **182** | **66.5% (ROC-AUC 0.765)** |

**Short words used in this section:**
- **Celeb-DF v2**: Celebrity Deepfake dataset version 2
- **NFI**: Netherlands Forensic Institute
- **UBFC-rPPG**: University of Burgundy Franche-Comté remote PPG dataset
- **CV**: Cross-Validation (testing the model on videos it did not train on)
- **ROC-AUC**: Receiver Operating Characteristic – Area Under the Curve (a score from 0.5 to 1.0 showing how well the model separates real from fake)
- **n**: Number of videos tested

---

## Project Structure

```text
pacemaker/
├── main.py             # Starts the desktop app
├── train.py            # Trains and evaluates the classifier
├── requirements.txt    # Required Python packages
├── pacemaker/
│   ├── core/
│   │   ├── detector.py     # Face detection and ROI color sampling
│   │   ├── rppg.py         # Resampling, POS + CHROM, and filtering
│   │   ├── features.py     # Coherence, BPM, SNR, and wave features
│   │   └── classifier.py   # Real vs fake decision logic
│   ├── ui/
│   │   ├── app.py          # Main window and layout
│   │   ├── worker.py       # Background camera/video thread
│   │   ├── widgets.py      # Pulse graph, cards, and indicator bars
│   │   └── theme.py        # Colors and styles
│   └── train.py        # Model training pipeline
├── models/
│   ├── face_detection_yunet_2023mar.onnx
│   └── classifier.joblib
├── docs/
│   └── CHANGES_LOG.txt # Full project documentation and change log
└── tests/              # Unit tests
```

**Short words used in this section:**
- **ROI**: Region of Interest (the small forehead or cheek box we measure)
- **UI**: User Interface (the app window and buttons)
- **ONNX**: Open Neural Network Exchange (a file format for saving trained neural networks)

---

## Quick Start

```bash
# Install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run the app
python main.py

# Run the tests
python -m unittest discover -s tests -v

# Retrain the model (add --online to download public datasets)
python train.py
```

If you want to try demo clips in the UI, place videos named `real_human.mp4`, `fake_sora.mp4`, `fake_runway.mp4`, `fake_kling.mp4`, or `fake_pika.mp4` inside `data/samples/` (or use **Open Video** to pick any video file).

**Short words used in this section:**
- **venv**: Virtual Environment (an isolated Python folder for this project's packages)
- **pip**: Package Installer for Python
- **-m / -s / -v**: Short Python flags for module (`-m`), start folder (`-s`), and verbose output (`-v`)

---

## Notes & Limits

- Works best with steady, even lighting on the face and minimal head movement.
- Very strong on fully AI-generated faces, since they do not have real blood flow underneath the skin.
- Harder on face-swap videos that blend a fake face over a real person's lighting and background.
