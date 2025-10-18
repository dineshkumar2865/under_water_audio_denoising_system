# 🎧 RL-Based Adaptive Wavelet Denoising for Audio Signals

This project implements a **Reinforcement Learning (RL)-driven wavelet denoising system** for audio signals. It intelligently selects the best wavelet and decomposition level based on signal characteristics, outperforming traditional fixed wavelet denoising methods.

## 🚀 Features

- ✅ **RL-Based Wavelet Selection** – Adaptive choice of wavelet family and decomposition level
- 📊 **Multi-Feature Extraction** – RMS, spectral centroid, kurtosis, PSD, spectral entropy, and SNR estimation
- 🎵 **Audio Preprocessing** – Bandpass filtering, normalization, and segmentation
- 📈 **Performance Metrics** – SNR, MSE, PSNR, and correlation evaluation
- 🔁 **Traditional vs RL Comparison** – Side-by-side evaluation of denoising approaches

## 🗂️ Project Structure
denoising_agentic_model_rl_based/
├── denoising_agentic_model_rl_based.py # Main RL denoising implementation
├── test_rl_based.py # Testing and evaluation script
├── data_rl_based/ # Input audio files directory
│ └── .wav # Test audio files
├── output_rl_based/ # Output directory
│ ├── rl_denoised_.wav # RL-denoised audio files
│ ├── trad_denoised_*.wav # Traditional denoised audio files
│ └── denoising_metrics_rl.csv # Performance metrics

## 🛠️ Tech Stack

- **Signal Processing:** `librosa`, `pywt` (PyWavelets), `scipy`
- **Reinforcement Learning:** Custom Q-learning implementation
- **Audio I/O:** `soundfile`, `librosa`
- **Numerical Computing:** `numpy`, `scipy`

## 📊 Core Components

### 1. Feature Extraction
- **RMS** – Signal power measurement
- **Spectral Centroid** – Sound brightness indicator
- **Kurtosis** – Impulse/spike detection
- **PSD & Spectral Entropy** – Frequency distribution analysis
- **SNR Estimation** – Signal quality assessment

### 2. RL Agent
- **State Space:** Extracted audio features
- **Action Space:** Wavelet families (`db4`, `db6`, `sym5`, `sym8`, `coif3`) and decomposition levels (3-6)
- **Reward Function:** Combined SNR, correlation, and MSE

### 3. Denoising Methods
- **RL-Based:** Adaptive wavelet selection per frame
- **Traditional:** Fixed `db4` wavelet with level 4 decomposition

## 📈 Performance Metrics

- **SNR (Signal-to-Noise Ratio)** – Higher is better
- **MSE (Mean Squared Error)** – Lower is better  
- **PSNR (Peak Signal-to-Noise Ratio)** – Higher is better
- **Correlation** – Closer to 1.0 is better

## ▶️ How to Run

1. **Install dependencies**
   ```bash
   pip install numpy PyWavelets librosa soundfile scipy pystoi

2. **Run the denoising system**
   ```bash
   python test_rl_based.py

3. **Check results**
- Denoised audio files in output_rl_based/
- Performance metrics in output_rl_based/denoising_metrics_rl.csv  
