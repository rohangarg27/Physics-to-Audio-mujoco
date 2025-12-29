import subprocess
from pathlib import Path

CLASSES = {
    "tight": "env_tight.xml",
    "loose": "env_loose.xml",
    "slip": "env_slip.xml"
}

SAMPLES_PER_CLASS = 20

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"

for cls, env in CLASSES.items():
    out_dir = DATASET_DIR / cls
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nGenerating {cls} samples...")

    for i in range(SAMPLES_PER_CLASS):
        print(f"  [{cls}] sample {i+1}/{SAMPLES_PER_CLASS}")

        # 1. Run MuJoCo → raw forces
        subprocess.run(
            ["python", "contact_logger.py", env],
            cwd=ROOT / "mujoco_env",
            check=True
        )

        # 2. Convert forces → audio
        subprocess.run(
            [
                "python",
                "audio_synthesis/force_to_wave.py",
                "--force", "data/raw_forces.npy",
                "--out", f"dataset/{cls}/{cls}_{i:02d}.wav"
            ],
            cwd=ROOT,
            check=True
        )
