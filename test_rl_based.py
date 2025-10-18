import os
import numpy as np
import soundfile as sf
import csv
from denoising_agentic_model_rl_based import (
    load_signal, normalize_signal, bandpass_filter, segment_signal,
    extract_features, wavelet_denoise, traditional_wavelet_denoise,
    evaluate_metrics, RLWaveletSelector, train_rl_model
)

# --- Directory containing test .wav files ---
input_dir = 'data_rl_based'  
output_dir = 'output_rl_based'
os.makedirs(output_dir, exist_ok=True)

# --- CSV File for Metrics ---
metrics_file = os.path.join(output_dir, "denoising_metrics_rl.csv")

# --- Load Trained Agent ---
trained_agent = train_rl_model(input_dir)

# --- Initialize CSV ---
with open(metrics_file, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["Filename", "Method", "SNR", "MSE", "PSNR", "Correlation"])

    # --- Testing ---
    for filename in os.listdir(input_dir):
        if filename.endswith(".wav"):
            filepath = os.path.join(input_dir, filename)
            signal, sr = load_signal(filepath)
            signal = normalize_signal(signal)
            signal = bandpass_filter(signal, 300, 3000, sr)
            frames = segment_signal(signal, sr)

            # === RL-Based Denoising ===
            denoised_signal_rl = np.zeros_like(signal)
            for idx, frame in enumerate(frames):
                features = extract_features(frame, sr)
                wavelet, level = trained_agent.select_action(features)
                denoised_frame = wavelet_denoise(frame, wavelet, level)
                start = idx * sr
                denoised_signal_rl[start:start + sr] = denoised_frame[:sr]

            output_rl = os.path.join(output_dir, f"rl_denoised_{filename}")
            sf.write(output_rl, denoised_signal_rl, sr)

            snr_rl, mse_rl, psnr_rl, corr_rl = evaluate_metrics(signal[:len(denoised_signal_rl)], denoised_signal_rl, sr)
            writer.writerow([filename, "RL-Based", f"{snr_rl:.2f}", f"{mse_rl:.4f}", f"{psnr_rl:.2f}", f"{corr_rl:.4f}"])

            # === Traditional Denoising ===
            denoised_signal_trad = np.zeros_like(signal)
            for idx, frame in enumerate(frames):
                denoised_frame = traditional_wavelet_denoise(frame)
                start = idx * sr
                denoised_signal_trad[start:start + sr] = denoised_frame[:sr]

            output_trad = os.path.join(output_dir, f"trad_denoised_{filename}")
            sf.write(output_trad, denoised_signal_trad, sr)

            snr_trad, mse_trad, psnr_trad, corr_trad = evaluate_metrics(signal[:len(denoised_signal_trad)], denoised_signal_trad, sr)
            writer.writerow([filename, "Traditional", f"{snr_trad:.2f}", f"{mse_trad:.4f}", f"{psnr_trad:.2f}", f"{corr_trad:.4f}"])

            print(f"{filename} -> RL: SNR={snr_rl:.2f}, MSE={mse_rl:.4f}, PSNR={psnr_rl:.2f}, Corr={corr_rl:.4f} | "
                  f"Traditional: SNR={snr_trad:.2f}, MSE={mse_trad:.4f}, PSNR={psnr_trad:.2f}, Corr={corr_trad:.4f}")
