import numpy as np
import matplotlib.pyplot as plt

from accuracy_phase_diagram import (
    _available_points,
    _channel_values_and_variance_at_threshold,
    _phase_diagram_points,
    shade_tprime_confidence_regions,
)
from nickel_cut_parameters import FLOW_PARAMETERS


PLOTTED_CHANNELS = (
    ("extremal_sc_eigenvalues", "SC", "tab:red"),
    ("extremal_charge_eigenvalues", "Charge", "tab:blue"),
    ("extremal_spin_eigenvalues", "Spin", "tab:green"),
)


def interpolate_zero(
    temperature1, temperature2, value1, value2, std1=0.0, std2=0.0
):
    if value1 * value2 > 0 or value1 == value2:
        return None

    fraction = -value1 / (value2 - value1)
    transition_temperature = temperature1 + fraction * (
        temperature2 - temperature1
    )
    fraction_std = np.sqrt(
        (value2**2 * std1**2 + value1**2 * std2**2)
        / (value2 - value1) ** 4
    )
    transition_std = abs(temperature2 - temperature1) * fraction_std
    return transition_temperature, transition_std


def largest_size_crossings(points_by_size):
    available_sizes = {
        size
        for sizes in points_by_size.values()
        for size in sizes
    }
    if not available_sizes:
        return None, None, None

    largest_size = max(available_sizes)
    points_by_tprime = {}

    for (temperature, tprime), sizes in sorted(points_by_size.items()):
        if largest_size not in sizes:
            continue
        values, _ = _channel_values_and_variance_at_threshold(
            largest_size,
            temperature,
            FLOW_PARAMETERS["filling"],
            tprime=tprime,
        )
        points_by_tprime.setdefault(tprime, []).append((temperature, values))

    tprimes = np.asarray(sorted(points_by_tprime), dtype=float)
    crossings = np.full((len(PLOTTED_CHANNELS), len(tprimes)), np.nan)

    for tprime_index, tprime in enumerate(tprimes):
        temperature_points = sorted(
            points_by_tprime[tprime], key=lambda point: point[0], reverse=True
        )
        for first, second in zip(temperature_points, temperature_points[1:]):
            for channel_index in range(len(PLOTTED_CHANNELS)):
                if np.isfinite(crossings[channel_index, tprime_index]):
                    continue
                crossing = interpolate_zero(
                    first[0],
                    second[0],
                    first[1][channel_index],
                    second[1][channel_index],
                )
                if crossing is not None:
                    crossings[channel_index, tprime_index] = crossing[0]

    return largest_size, tprimes, crossings


def main():
    points_by_size = _available_points(vary_tprime=True)
    if not points_by_size:
        raise RuntimeError(
            "No flow data found for the configured parameters and system sizes."
        )

    points_data, variance_points = _phase_diagram_points(
        points_by_size, vary_tprime=True
    )
    if not points_data:
        raise RuntimeError(
            "No flow data remain for the configured temperature and tprime values."
        )

    points_by_tprime = {}
    for temperature, tprime, means, stds in points_data:
        points_by_tprime.setdefault(tprime, []).append(
            (temperature, means, stds)
        )

    tprimes = sorted(points_by_tprime)
    transitions = np.full((len(PLOTTED_CHANNELS), len(tprimes)), np.nan)
    transition_stds = np.full_like(transitions, np.nan)

    for tprime_index, tprime in enumerate(tprimes):
        temperature_points = sorted(
            points_by_tprime[tprime], key=lambda point: point[0], reverse=True
        )
        found = np.zeros(len(PLOTTED_CHANNELS), dtype=bool)

        for (temperature1, means1, stds1), (
            temperature2,
            means2,
            stds2,
        ) in zip(temperature_points, temperature_points[1:]):
            for channel_index in range(len(PLOTTED_CHANNELS)):
                if found[channel_index]:
                    continue
                crossing = interpolate_zero(
                    temperature1,
                    temperature2,
                    means1[channel_index],
                    means2[channel_index],
                    stds1[channel_index],
                    stds2[channel_index],
                )
                if crossing is not None:
                    transitions[channel_index, tprime_index] = crossing[0]
                    transition_stds[channel_index, tprime_index] = crossing[1]
                    found[channel_index] = True

    _, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    shade_tprime_confidence_regions(ax, variance_points, extend_to_zero=True)

    markers = ("s", "o", "D")
    for channel_index in (1, 0, 2):
        _, label, color = PLOTTED_CHANNELS[channel_index]
        ax.errorbar(
            tprimes,
            transitions[channel_index],
            yerr=transition_stds[channel_index],
            label=label,
            marker=markers[channel_index],
            color=color,
            capsize=8,
            capthick=3,
            markersize=6,
        )

    largest_size, largest_tprimes, largest_transitions = largest_size_crossings(
        points_by_size
    )
    if largest_size is not None:
        for channel_index in (1, 0, 2):
            _, label, color = PLOTTED_CHANNELS[channel_index]
            ax.plot(
                largest_tprimes,
                largest_transitions[channel_index],
                label=f"{label}, L={largest_size}",
                linestyle="--",
                color=color,
                linewidth=1.8,
            )

    ax.set_xlabel(r"$t'/t$")
    ax.set_ylabel(r"$T / t$")
    ax.set_ylim(0, None)
    ax.set_xlim(min(tprimes) - 0.01, max(tprimes) + 0.01)
    ax.grid(True, alpha=0.3)
    ax.legend(handlelength=4, handleheight=1.5)
    plt.show()


if __name__ == "__main__":
    main()
