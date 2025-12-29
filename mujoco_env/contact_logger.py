import mujoco
import numpy as np

import sys
from pathlib import Path

if len(sys.argv) < 2:
    raise RuntimeError(
        "You must specify an env XML file: env_tight.xml / env_loose.xml / env_slip.xml"
    )

ENV_NAME = sys.argv[1]


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / ENV_NAME
DURATION = 2.0  
SAMPLE_RATE = 2000  

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

forces = []
# random initial velocity (creates variation)
# Add lateral velocity so friction matters
data.qvel[:] = 0.0
data.qvel[0] = np.random.uniform(-1.5, 1.5)  # x-direction
data.qvel[1] = np.random.uniform(-1.5, 1.5)  # y-direction
data.qvel[2] = -1.0                           # downward

steps = int(DURATION * SAMPLE_RATE)

for _ in range(steps):
    mujoco.mj_step(model, data)

    total_force = 0.0

    for i in range(data.ncon):
        contact = data.contact[i]
        c_array = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, c_array)
        total_force += np.linalg.norm(c_array[:3])

    forces.append(total_force)

forces = np.array(forces)
# Create data directory if it doesn't exist
DATA_DIR = BASE_DIR.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

output_path = DATA_DIR / "raw_forces.npy"
np.save(output_path, forces)

print(f"Saved force signal: {forces.shape} → {output_path}")

