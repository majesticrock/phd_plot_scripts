import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from accuracy_phase_diagram import (
    SYSTEM_SIZES,
    _available_points,
    _phase_diagram_points,
    _channel_values_and_variance_at_threshold,
    _shade_confidence_regions,
    METZNER_DWAVE,
    METZNER_TC,
)

CHANNELS = (
    ("extremal_sc_eigenvalues", "SC", "tab:red"),
    ("extremal_charge_eigenvalues", "Charge", "tab:blue"),
    ("extremal_spin_eigenvalues", "Spin", "tab:green"),
)

def interpolate_zero(row1, row2, channel_idx):
    y1, y2 = row1['temperature'], row2['temperature']
    m1, m2 = row1['means'][channel_idx], row2['means'][channel_idx]

    se1 = row1['stds'][channel_idx] #/ np.sqrt(len(SYSTEM_SIZES))
    se2 = row2['stds'][channel_idx] #/ np.sqrt(len(SYSTEM_SIZES))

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


def largest_size_crossings(points_by_size):
    available_sizes = {
        size
        for available_sizes in points_by_size.values()
        for size in SYSTEM_SIZES
        if size in available_sizes
    }
    if not available_sizes:
        return None, None, None

    largest_size = max(available_sizes)
    points_by_filling = {}

    for (temperature, filling), available_sizes in sorted(points_by_size.items()):
        if largest_size not in available_sizes:
            continue

        values, _ = _channel_values_and_variance_at_threshold(
            largest_size, temperature, filling
        )
        points_by_filling.setdefault(filling, []).append((temperature, values))

    fillings = sorted(points_by_filling)
    crossings = np.full((3, len(fillings)), np.nan, dtype=float)

    for filling_index, filling in enumerate(fillings):
        temperature_points = sorted(
            points_by_filling[filling],
            key=lambda point: point[0],
            reverse=True,
        )
        for (temperature1, values1), (temperature2, values2) in zip(
            temperature_points,
            temperature_points[1:],
        ):
            for channel_index in range(3):
                if not np.isnan(crossings[channel_index, filling_index]):
                    continue

                value1 = values1[channel_index]
                value2 = values2[channel_index]
                if value1 * value2 > 0 or value1 == value2:
                    continue

                fraction = -value1 / (value2 - value1)
                crossings[channel_index, filling_index] = (
                    temperature1 + fraction * (temperature2 - temperature1)
                )

    crossings = _none_to_zero(crossings)
    return largest_size, np.asarray(fillings), crossings


points_by_size = _available_points()
if not points_by_size:
    raise RuntimeError(
        "No flow data found for the configured parameters and system sizes."
    )

points_data, variance_points = _phase_diagram_points(points_by_size)
if not points_data:
    raise RuntimeError(
        "No flow data remain below the configured confidence threshold."
    )

points = pd.DataFrame(
    points_data,
    columns=("temperature", "filling", "means", "stds"),
).sort_values("filling").reset_index(drop=True)

unique_fillings = points["filling"].unique()
transistions    = np.full((3, len(unique_fillings)), None, dtype=float)
transistion_std = np.full((3, len(unique_fillings)), None, dtype=float)

for n, (key, group_df) in enumerate(points.groupby('filling', sort=False)):
    group_df = group_df.sort_values(
        'temperature', ascending=False
    ).reset_index(drop=True)
    transition_found = np.zeros(3, dtype=bool)

    for i in range(len(group_df) - 1):
        row1 = group_df.iloc[i]
        row2 = group_df.iloc[i + 1]

        for c in range(3):
            if transition_found[c]:
                continue

            result = interpolate_zero(row1, row2, c)
            if result is not None:
                point, error = result
                transistions[c, n] = point
                transistion_std[c, n] = error
                transition_found[c] = True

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
_shade_confidence_regions(ax, variance_points, True)
channel_labels = ["SC", "Charge", "Spin"]
marker = ["s", "o", "D"]
color = ["tab:red", "tab:blue","tab:green"]
for c in [1, 0, 2]:
    ax.errorbar(1 - unique_fillings, 
                transistions[c], 
                transistion_std[c], 
                label=channel_labels[c], 
                marker=marker[c],
                color=color[c],
                capsize=8,
                capthick=3,
                markersize=6,)

largest_size, largest_fillings, largest_transitions = largest_size_crossings(
    points_by_size
)
if largest_size is not None:
    for c in [1, 0, 2]:
        ax.plot(
            1 - largest_fillings,
            largest_transitions[c],
            label=f"{channel_labels[c]}, L={largest_size}",
            marker="",
            linestyle="--",
            color=color[c],
            linewidth=1.8,
        )


#ax.plot(1-METZNER_TC[1], METZNER_TC[2], color="k", label="Metzner", zorder=0)
#ax.plot(1-METZNER_DWAVE[1], METZNER_DWAVE[2], color="k", linestyle=":", label="Metzner-SC", zorder=0)
ax.set_xlabel(r"$\delta = 1 - n$")
ax.set_ylabel(r"$T / t$")
ax.set_ylim(0, None)
ax.set_xlim(1-unique_fillings.max()-0.01, 1-unique_fillings.min())
ax.grid(True, alpha=0.3)
ax.legend(handlelength=4, handleheight=1.5)

plt.show()