import numpy as np
import matplotlib.pyplot as plt

f = np.load("data/raw_forces.npy")
plt.plot(f)
plt.title("Contact Force Signal")
plt.xlabel("Time step")
plt.ylabel("Force magnitude")
plt.show()
