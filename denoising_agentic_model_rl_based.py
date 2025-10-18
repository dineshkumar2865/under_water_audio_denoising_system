import numpy as np
import pywt
import librosa 
import soundfile as sf 
from scipy.signal import butter, lfilter, welch,get_window
from scipy.stats import entropy
from pystoi.stoi import stoi
import random
import os

def load_signal(filepath):
    signal, sr = librosa.load(filepath, sr=None)
    return signal, sr

def normalize_signal(signal):#*
    return (signal - np.mean(signal)) / np.std(signal)

def bandpass_filter(signal, lowcut, highcut, sr, order=5):
    nyquist = 0.5 * sr
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    return lfilter(b, a, signal)

def segment_signal(signal, frame_size):
    return [signal[i:i + frame_size] for i in range(0, len(signal), frame_size) if len(signal[i:i + frame_size]) == frame_size]

def extract_features(frame, sr):
    rms = np.sqrt(np.mean(frame**2))#root mean square measures avg power of a siganl
    centroid = librosa.feature.spectral_centroid(y=frame, sr=sr).mean()# how bright or sharp the sound is 
    kurtosis = np.mean((frame - np.mean(frame))**4) / (np.std(frame)**4)# detect spikes or impulses
    #psd
    freqs, psd = welch(frame, sr) # used welch to calculate psd
    mean_psd = np.mean(psd)
    #spectral Entropy
    psd_norm = psd/np.sum(psd)
    spec_entropy = entropy(psd_norm,base=2)
    #SNR estimate
    signal_power = np.mean(frame**2)
    noise_est = np.var(frame - np.mean(frame))
    snr_est = 10 * np.log10(signal_power/noise_est) if noise_est !=0 else 0
    
    return [rms, centroid, kurtosis,mean_psd,spec_entropy,snr_est]

class RLWaveletSelector:
    def __init__(self):
        self.wavelets = ['db4', 'db6', 'sym5', 'sym8', 'coif3']
        self.levels = [3, 4, 5, 6]
        self.q_table = {}  # key: (state), value: action

    def get_state_key(self, features):
        return tuple(np.round(features, 2))

    def select_action(self, features):
        state_key = self.get_state_key(features)
        if state_key not in self.q_table:
            self.q_table[state_key] = random.choice(self.wavelets), random.choice(self.levels), -np.inf
        return self.q_table[state_key][:2]  # return wavelet, level only

    def update_q_table(self, features, reward, action):
        state_key = self.get_state_key(features)
        if state_key not in self.q_table or reward > self.q_table[state_key][2]:
            self.q_table[state_key] = (*action, reward)

def wavelet_denoise(frame, wavelet_name, level, threshold_type='soft', threshold_func='sure'):
    coeffs = pywt.wavedec(frame, wavelet_name, level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745

    if threshold_func == 'sure':
        threshold = sigma * np.sqrt(2 * np.log(len(frame)))
    elif threshold_func == 'minimax':
        threshold = sigma * 0.3936
    elif threshold_func == 'bayes':
        threshold = sigma ** 2 / np.std(frame)
    else:
        threshold = sigma

    new_coeffs = [coeffs[0]] + [pywt.threshold(c, threshold, mode=threshold_type) for c in coeffs[1:]]
    return pywt.waverec(new_coeffs, wavelet_name)

def traditional_wavelet_denoise(frame):
    wavelet = 'db4'
    level = 4
    return wavelet_denoise(frame, wavelet, level)

#metrics evaluation 

def evaluate_metrics(original, denoised,sr):
    noise = original - denoised
    snr = 10 * np.log10(np.sum(original**2) / np.sum(noise**2))
    mse = np.mean((original - denoised)**2)
    psnr = 20 * np.log10(np.max(original) / np.sqrt(mse))
    correlation = np.corrcoef(original, denoised)[0, 1]

    return snr, mse, psnr, correlation

def train_rl_model(directory):
    agent = RLWaveletSelector()

    for file in os.listdir(directory):
        if file.endswith(".wav"):
            path = os.path.join(directory, file)
            signal, sr = load_signal(path)
            signal = normalize_signal(signal)
            signal = bandpass_filter(signal, 300, 3000, sr)
            frames = segment_signal(signal, sr)

            for frame in frames:
                features = extract_features(frame, sr)
                wavelet, level = agent.select_action(features)
                denoised = wavelet_denoise(frame, wavelet, level)
                snr, mse, psnr, corr = evaluate_metrics(frame, denoised,sr)
                reward = snr + corr - mse
                agent.update_q_table(features, reward, (wavelet, level))

    return agent
