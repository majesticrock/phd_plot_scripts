import re

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from accuracy_phase_diagram import _available_points, _channel_values_at_threshold


SYSTEM_SIZES = ( 12, 14, 16, 18, 20)
FLOW_FILE_RE = re.compile(r"^flow\.json\.gz$")
CHANNELS = (
    ("extremal_sc_eigenvalues", "SC", "tab:red"),
    ("extremal_charge_eigenvalues", "Charge", "tab:blue"),
    ("extremal_spin_eigenvalues", "Spin", "tab:green"),
)
METZNER_TC = np.array([
    [-0.7450836820083683, 0.968416, 0.1517948717948718],
    [-0.7989539748953975, 0.946608, 0.14991452991452991],
    [-0.8308577405857741, 0.933240, 0.14991452991452991],
    [-0.8998953974895398, 0.902971, 0.11504273504273504],
    [-0.9506276150627615, 0.879326, 0.11452991452991454],
    [-1.0003138075313807, 0.854784, 0.10974358974358975],
    [-1.1498953974895398, 0.767673, 0.06444444444444444],
    [-1.2006276150627615, 0.725472, 0.039487179487179475],
    [-1.2524058577405857, 0.682998, 0.024444444444444435],
    [-1.297907949790795, 0.652862, 0.014871794871794852],
    [-1.349163179916318, 0.621974, 0.010256410256410248],
]).T
METZNER_DWAVE = np.array([
    [-1.121018062397373, 0.786820, 0.07020134228187919],
    [-1.0996715927750411, 0.800015, 0.07221476510067114],
    [-1.05, 0.828544, 0.04751677852348993],
    [-1.000328407224959, 0.854771, 0.04228187919463086],
    [-0.9506568144499179, 0.879313, 0.0006711409395973034],
]).T

def interpolate_zero(row1, row2, channel_idx):
    y1, y2 = row1['temperature'], row2['temperature']
    m1, m2 = row1['means'][channel_idx], row2['means'][channel_idx]

    se1 = row1['stds'][channel_idx] / np.sqrt(len(SYSTEM_SIZES))
    se2 = row2['stds'][channel_idx] / np.sqrt(len(SYSTEM_SIZES))

    if m1 * m2 > 0 or m1 == m2:
        return None

    t = -m1 / (m2 - m1)
    y0 = y1 + t * (y2 - y1)

    sigma_t = np.sqrt(
        (m2**2 * se1**2 + m1**2 * se2**2)
        / (m2 - m1)**4
    )

    sigma_y0 = abs(y2 - y1) * sigma_t

    return y0, sigma_y0


points_by_size = _available_points()
if not points_by_size:
    raise RuntimeError(
        "No flow data found for the configured parameters and system sizes."
    )

points_data = []
for (temperature, filling), available_sizes in sorted(points_by_size.items()):
    values_by_size = [
        _channel_values_at_threshold(size, temperature, filling)
        for size in SYSTEM_SIZES
        if size in available_sizes
    ]
    values_by_size = np.asarray(values_by_size)
    means = np.mean(values_by_size, axis=0)
    if len(values_by_size) > 1:
        stds = np.std(values_by_size, axis=0, ddof=1)
    else:
        stds = np.full(len(CHANNELS), np.nan)
        print(
            f"Only one system size has data at T={temperature:g}, "
            f"filling={filling:g}; showing full-opacity markers."
        )
    points_data.append((temperature, filling, means, stds))

points = pd.DataFrame(
    points_data,
    columns=("temperature", "filling", "means", "stds"),
).sort_values("filling").reset_index(drop=True)

unique_fillings = points["filling"].unique()
transistions    = np.full((3, len(unique_fillings)), None, dtype=float)
transistion_std = np.full((3, len(unique_fillings)), None, dtype=float)

for n, (key, group_df) in enumerate(points.groupby('filling', sort=False)):
    group_df = group_df.sort_values('temperature').reset_index(drop=True)
    for i in range(len(group_df) - 1):
        row1 = group_df.iloc[i]
        row2 = group_df.iloc[i + 1]

        for c in range(3):
            result = interpolate_zero(row1, row2, c)
            if result is not None:
                point, error = result
                transistions[c, n] = point
                transistion_std[c, n] = error

def _none_to_zero(arr):
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            if np.isnan(arr[i, j]):
                left = j > 0 and not np.isnan(arr[i, j-1]) and arr[i, j-1] != 0
                right = j < arr.shape[1]-1 and not np.isnan(arr[i, j+1]) and arr[i, j+1] != 0

                if left or right:
                    arr[i, j] = 0
    return arr

transistions    = _none_to_zero(transistions)
transistion_std = _none_to_zero(transistion_std)

fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
channel_labels = ["SC", "Charge", "Spin"]
marker = ["s", "o", "D"]
for c in range(3):
    ax.errorbar(1 - unique_fillings, 
                transistions[c], 
                transistion_std[c], 
                label=channel_labels[c], 
                marker=marker[c])


ax.plot(1-METZNER_TC[1], METZNER_TC[2], color="k", label="Metzner")
ax.plot(1-METZNER_DWAVE[1], METZNER_DWAVE[2], color="k", linestyle=":", label="Metzner-SC")
ax.set_xlabel(r"$\delta = 1 - n$")
ax.set_ylabel(r"$T / t$")
ax.set_ylim(0, None)
ax.grid(True, alpha=0.3)
ax.legend()

plt.show()