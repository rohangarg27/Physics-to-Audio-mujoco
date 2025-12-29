# audio_synthesis/filters.py

import numpy as np
from scipy.signal import butter, lfilter

def normalize(signal: np.ndarray) -> np.ndarray:
    """
    Normalize signal to [-1, 1]
    """
    max_val = np.max(np.abs(signal)) + 1e-8
    return signal / max_val


def bandpass_filter(
    signal: np.ndarray,
    low_freq: float,
    high_freq: float,
    sample_rate: int,
    order: int = 4
) -> np.ndarray:
    """
    Band-pass filter for vibration-like frequencies
    """
    nyquist = 0.5 * sample_rate
    low = low_freq / nyquist
    high = high_freq / nyquist

    b, a = butter(order, [low, high], btype="band")
    return lfilter(b, a, signal)


def add_friction_noise(
    signal: np.ndarray,
    noise_level: float = 0.02
) -> np.ndarray:
    """
    Add Gaussian noise to simulate friction / micro-vibrations
    """
    noise = noise_level * np.random.randn(len(signal))
    return signal + noise


def smooth_signal(
    signal: np.ndarray,
    window_size: int = 5
) -> np.ndarray:
    """
    Simple moving average smoothing
    """
    if window_size <= 1:
        return signal

    kernel = np.ones(window_size) / window_size
    return np.convolve(signal, kernel, mode="same")
