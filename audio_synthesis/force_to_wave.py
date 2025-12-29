# audio_synthesis/force_to_wave.py

import numpy as np
import soundfile as sf
from pathlib import Path

from filters import (
    normalize,
    bandpass_filter,
    add_friction_noise,
    smooth_signal
)

# ===================== CONFIG =====================

SAMPLE_RATE = 2000        # Hz
BASE_CARRIER_FREQ = 200  # Hz
LOW_BAND = 50
HIGH_BAND = 800

# ================================================


def force_to_audio(
    force_signal: np.ndarray,
    mode: str,
    sample_rate: int = SAMPLE_RATE
) -> np.ndarray:
    """
    Convert force-time signal into vibration audio waveform.
    mode ∈ {"tight", "loose", "slip"}
    """

    # 1️⃣ Smooth raw forces
    force_signal = smooth_signal(force_signal, window_size=5)

    # 2️⃣ Normalize
    force_signal = normalize(force_signal)

    # 3️⃣ Force derivative (VERY IMPORTANT)
    force_diff = np.abs(np.diff(force_signal, prepend=force_signal[0]))

    # 4️⃣ Time axis
    t = np.linspace(
        0,
        len(force_signal) / sample_rate,
        len(force_signal),
        endpoint=False
    )

    # 5️⃣ Mode-dependent carrier (slip = unstable frequency)
    if mode == "slip":
        carrier_freq = BASE_CARRIER_FREQ + 80 * np.random.randn()
    elif mode == "loose":
        carrier_freq = BASE_CARRIER_FREQ + 20 * np.random.randn()
    else:  # tight
        carrier_freq = BASE_CARRIER_FREQ

    carrier = np.sin(2 * np.pi * carrier_freq * t)

    # 6️⃣ Physics-aware amplitude modulation
    if mode == "slip":
        audio = (0.5 * force_signal + 2.0 * force_diff) * carrier
    elif mode == "loose":
        audio = (0.7 * force_signal + 1.0 * force_diff) * carrier
    else:  # tight
        audio = (1.0 * force_signal + 0.3 * force_diff) * carrier

    # 7️⃣ Mode-dependent noise (TEXTURE difference)
    if mode == "slip":
        audio = add_friction_noise(audio, noise_level=0.08)
    elif mode == "loose":
        audio = add_friction_noise(audio, noise_level=0.04)
    else:
        audio = add_friction_noise(audio, noise_level=0.015)

    # 8️⃣ Band-pass filter
    audio = bandpass_filter(
        audio,
        low_freq=LOW_BAND,
        high_freq=HIGH_BAND,
        sample_rate=sample_rate
    )

    # 9️⃣ Final normalization
    audio = normalize(audio)

    return audio


def save_audio(force_path: str, output_path: str):
    """
    Load force signal and save synthesized audio
    """

    # 🔍 Determine class from output path
    output_path = str(output_path)
    if "slip" in output_path:
        mode = "slip"
    elif "loose" in output_path:
        mode = "loose"
    else:
        mode = "tight"

    force_signal = np.load(force_path)
    audio = force_to_audio(force_signal, mode)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, audio, SAMPLE_RATE)

    print(f"[✓] Saved audio ({mode}) → {output_path}")


# ===================== CLI =====================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Force → Audio synthesis")
    parser.add_argument("--force", type=str, required=True,
                        help="Path to .npy force file")
    parser.add_argument("--out", type=str, required=True,
                        help="Output .wav file")

    args = parser.parse_args()

    save_audio(args.force, args.out)
