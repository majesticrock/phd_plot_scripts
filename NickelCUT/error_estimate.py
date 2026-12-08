import numpy as np
import matplotlib.pyplot as plt

L=20
TPRIME = -0.3
E_F = -1.2
X, Y = np.meshgrid(np.linspace(-np.pi, np.pi, L, endpoint=False), np.linspace(-np.pi, np.pi, L, endpoint=False))

epsilon = -2 * (np.cos(X) + np.cos(Y)) - 4 * TPRIME * np.cos(X) * np.cos(Y) - E_F

energy_sum = np.sum(epsilon**2) / (L*L)

Us = np.linspace(0.001, 10., 200)
error_estimate = 1.5 / np.sqrt(energy_sum / (Us**2) + 1)

fig, ax = plt.subplots(layout="constrained")
ax.set_xlabel("$U / t$")
ax.set_ylabel("Error estimate")

ax.plot(Us, error_estimate)

plt.show()