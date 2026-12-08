import matplotlib.pyplot as plt
import numpy as np

from accuracy_phase_diagram import (
    CHANNELS,
    METZNER_DWAVE,
    METZNER_TC,
    SYSTEM_SIZES,
    _available_points,
    _channel_values_and_variance_at_threshold,
    _shade_confidence_regions,
)


SIZE_MARKERS = ("o", "s", "D", "^", "v", "P")


def interpolate_zero(temperature1, temperature2, value1, value2):
    if value1 * value2 > 0 or value1 == value2:
        return None

    fraction = -value1 / (value2 - value1)
    return temperature1 + fraction * (temperature2 - temperature1)


def crossings_by_size(points_by_size):
    points = {size: {} for size in SYSTEM_SIZES}
    variance_points = []

    for (temperature, filling), available_sizes in sorted(points_by_size.items()):
        sizes = [size for size in SYSTEM_SIZES if size in available_sizes]
        if not sizes:
            continue

        largest_size = max(sizes)
        for size in sizes:
            values, variance = _channel_values_and_variance_at_threshold(
                size, temperature, filling
            )
            points[size].setdefault(filling, []).append((temperature, values))
            if size == largest_size:
                variance_points.append((temperature, filling, variance))

    crossings = {size: {} for size in SYSTEM_SIZES}
    for size, points_by_filling in points.items():
        for filling, temperature_points in points_by_filling.items():
            temperature_points.sort(key=lambda point: point[0], reverse=True)
            found = [None] * len(CHANNELS)

            for (temperature1, values1), (temperature2, values2) in zip(
                temperature_points, temperature_points[1:]
            ):
                for channel_index in range(len(CHANNELS)):
                    if found[channel_index] is not None:
                        continue

                    crossing = interpolate_zero(
                        temperature1,
                        temperature2,
                        values1[channel_index],
                        values2[channel_index],
                    )
                    if crossing is not None:
                        found[channel_index] = crossing

            crossings[size][filling] = [
                crossing if crossing is not None else 0.0 for crossing in found
            ]

    return crossings, variance_points


def main():
    points_by_size = _available_points()
    if not points_by_size:
        raise RuntimeError(
            "No flow data found for the configured parameters and system sizes."
        )

    crossings, variance_points = crossings_by_size(points_by_size)
    if not variance_points:
        raise RuntimeError(
            "No flow data found for the configured system sizes."
        )

    fillings = sorted({filling for size_points in crossings.values()
                       for filling in size_points})
    crossing_distributions = {
        channel_index: [] for channel_index in range(len(CHANNELS))
    }
    for filling in fillings:
        for channel_index in range(len(CHANNELS)):
            values = [
                size_crossings[filling][channel_index]
                for size_crossings in crossings.values()
                if filling in size_crossings
                and size_crossings[filling][channel_index] is not None
            ]
            if values:
                crossing_distributions[channel_index].append((filling, values))

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    _shade_confidence_regions(ax, variance_points, True)

    unique_deltas = np.unique(1.0 - np.asarray(fillings))
    filling_spacing = (
        float(np.min(np.diff(unique_deltas))) if len(unique_deltas) > 1 else 0.02
    )
    box_width = max(min(0.22 * filling_spacing, 0.01), 0.002)
    channel_offset = 0#box_width * 1.15

    for channel_index, (_, _, color) in enumerate(CHANNELS):
        channel_data = crossing_distributions[channel_index]
        if not channel_data:
            continue
        positions = [
            1.0 - filling
            + (channel_index - (len(CHANNELS) - 1) / 2) * channel_offset
            for filling, _ in channel_data
        ]
        boxplot = ax.boxplot(
            [values for _, values in channel_data],
            positions=positions,
            widths=box_width,
            patch_artist=True,
            showfliers=False,
            manage_ticks=False,
        )
        for box in boxplot["boxes"]:
            box.set(facecolor=color, edgecolor=color, alpha=0.2, zorder=2)
        for artist_group in ("whiskers", "caps", "medians"):
            for artist in boxplot[artist_group]:
                artist.set(color=color, zorder=2)

    for size_index, size in enumerate(SYSTEM_SIZES):
        for channel_index, (_, _, color) in enumerate(CHANNELS):
            size_fillings = []
            size_temperatures = []
            for filling, channel_crossings in crossings[size].items():
                crossing = channel_crossings[channel_index]
                if crossing is not None:
                    size_fillings.append(filling)
                    size_temperatures.append(crossing)

            #ax.plot(
            #    1.0 - np.asarray(size_fillings),
            #    size_temperatures,
            #    marker=SIZE_MARKERS[size_index],
            #    color=color,
            #    linestyle="",
            #    label=f"L={size}" if channel_index == 0 else None,
            #)

    for channel_index, (_, channel_label, color) in enumerate(CHANNELS):
        channel_data = crossing_distributions[channel_index]
        if not channel_data:
            continue
        fillings_mean = [filling for filling, _ in channel_data]
        temperatures_mean = [np.mean(values) for _, values in channel_data]
        ax.plot(
            1.0 - np.asarray(fillings_mean),
            temperatures_mean,
            marker="X",
            markeredgecolor="black",
            markeredgewidth=0.8,
            color=color,
            linestyle="-",
            label=f"{channel_label} mean phase boundary",
            zorder=5,
        )

    ax.plot(
        1 - METZNER_TC[1],
        METZNER_TC[2],
        color="k",
        label="Metzner",
        zorder=0,
    )
    ax.plot(
        1 - METZNER_DWAVE[1],
        METZNER_DWAVE[2],
        color="k",
        linestyle=":",
        label="Metzner-SC",
        zorder=0,
    )
    ax.set_xlabel(r"$\delta = 1 - n$")
    ax.set_ylabel(r"$T / t$")
    ax.set_ylim(0, None)
    if fillings:
        ax.set_xlim(1 - max(fillings) - 0.01, 1 - min(fillings))
    ax.grid(True, alpha=0.3)
    ax.legend(handlelength=4, handleheight=1.5)

    plt.show()


if __name__ == "__main__":
    main()
