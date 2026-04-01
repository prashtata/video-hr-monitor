# rPPG Heart Rate Estimation from Video

Estimate heart rate from facial videos using a lightweight frequency-domain deep learning model.

This project implements an end-to-end remote photoplethysmography (rPPG) pipeline, combining classical signal processing (CHROM + STFT) with a neural model for robust heart rate estimation.


![App Preview](figures/preview_screenshot.png)


## Overview

Remote photoplethysmography (rPPG) enables non-contact heart rate estimation from facial videos by analyzing subtle color variations caused by blood flow.

This project focuses on a **frequency-domain learning approach**, where:

- Facial regions are extracted
- A CHROM signal is computed
- STFT is applied to obtain time-frequency representation
- A neural model predicts heart rate dynamically over time


## Pipeline

```mermaid
flowchart LR
A[Video Frames]
--> B[Face + ROI Extraction]
--> C[CHROM Signal]
--> D[1D Temporal Signal]
--> E[STFT Spectrogram]
--> F[Deep Model]
--> G[Frequency Prediction]
--> H["HR(t)"]

style F fill:#7c3aed,color:white
```


### Steps:

1. **Face Detection + ROI Extraction**
2. **CHROM Signal Computation**
3. **Short-Time Fourier Transform (STFT)**
4. **Neural Frequency Estimation**
5. **Heart Rate Prediction (BPM over time)**


## Features

- Video upload support
- Webcam recording mode
- Time-varying heart rate estimation
- Real-time-like feedback during processing
- Clean Streamlit UI with interactive plots
- Frequency-domain learning (robust to noise)


## Results

| Metric | Value |
|------|------|
| Train MAE | ~5.4 BPM |
| Test MAE | ~5.4 BPM |

- Strong generalization (no overfitting)
- Outperforms classical baselines (CHROM / POS)


## Model

- Input: STFT of CHROM signal
- Output: Frequency distribution over time
- HR computed via expectation over frequency bins

#### Key design choices:
- Frequency-domain supervision
- Gaussian target around ground truth frequency
- Temporal smoothness via STFT


## Installation

```bash
git clone https://github.com/yourusername/rppg-heart-rate.git
cd rppg-heart-rate

pip install -r requirements.txt
```


## Run the App
```bash
streamlit run app.py
```

## Project Structure

```
├── app.py                     # Streamlit application (UI + interaction)
├── inference.py              # End-to-end inference pipeline (video → HR)
├── train.py                  # Model training script
├── test.py                   # Evaluation / sanity checks
│
├── data/
│   ├── dataset.py            # Dataset loader (UBFC etc.)
│   └── preprocess.py         # Face + ROI + signal extraction
│
├── rppg_signal/
│   └── stft.py               # STFT processing + frequency handling
│
├── rppg_models/
│   ├── stft_model.py         # Main model
│   ├── loss.py               # Loss functions
│   └── utils.py              # HR computation + helpers
│
├── models_trained/
│   └── best_model.pt         # Trained model weights
│
└── requirements.txt          # Dependencies
```

## Dataset

[UBFC-rPPG Dataset](https://sites.google.com/view/ybenezeth/ubfcrppg)


## Future Work

- ROI reliability weighting (spatial prior)
- Motion-robust signal modeling
- Cross-dataset generalization
- Real-time inference optimization

## Key Takeaways

- Frequency-domain modeling provides strong inductive bias for physiological signals
- Simple architectures can outperform complex models when aligned with signal structure
- Robust rPPG requires handling noise, motion, and illumination variation

## Author

**Prasanth Tata**
MS EECS, UC Irvine
Incoming PhD (Fall 2026)
Focus: Machine Learning, Computer Vision, Physiological Signal Modeling

## Star

If you found this project useful or interesting, consider starring the repository!
