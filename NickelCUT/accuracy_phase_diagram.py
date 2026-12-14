import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Wedge, Circle
import matplotlib.colors as colors
from matplotlib.colors import Normalize, to_rgba
from matplotlib.lines import Line2D
import numpy as np

from finite_size_energy_gap import energy_gap_for_parameters
from flow_reliability import CONFIDENCE_THRESHOLD, flow_variance
from load_flow_files import load_flow_file
from mrock.get_data import DataLoader
from nickel_cut_parameters import FLOW_PARAMETERS


SYSTEM_SIZES = ( 10, 12, 14, 16, 18, 20)
FLOW_FILE_RE = re.compile(r"^flow\.json\.gz$")
CHANNELS = (
    ("extremal_sc_eigenvalues",      "SC",      "tab:red"   ),
    ("extremal_charge_eigenvalues",  "Charge",  "tab:blue"  ),
    ("extremal_spin_eigenvalues",    "Spin",    "tab:green" ),
    ("extremal_triplet_eigenvalues", "Triplet", "tab:purple"),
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


def _draw_pie_with_boundary(ax,
                            x: float,
                            y: float,
                            means: np.ndarray,
                            stds: np.ndarray,
                            colors: list[tuple[float, float, float]],
                            max_radius: float = 0.015,
                            boundary_width: float = 0.6):
    if boundary_width > 0:
        circ = Circle((x, y), radius=max_radius,
                      edgecolor='black',
                      facecolor='none',
                      linewidth=boundary_width,
                      zorder=4)
        ax.add_patch(circ)
    clipped_means = np.clip(means, -1.0, 1.0)
    radii = max_radius * (1.0 - clipped_means)

    sector_angle = 360.0 / len(means)
    for i, (radius, std, col) in enumerate(zip(radii, stds, colors)):
        theta1 = i * sector_angle
        theta2 = (i + 1) * sector_angle

        if radius > 0.0:
            mean_wedge = Wedge((x, y), radius, theta1, theta2,
                               facecolor=col[:3],
                               edgecolor=col[:3],
                               zorder=3)
            ax.add_patch(mean_wedge)

        if np.isfinite(std) and std > 0.0:
            inner_radius = max_radius * (
                1.0 - np.clip(clipped_means[i] + std, -1.0, 1.0)
            )
            outer_radius = max_radius * (
                1.0 - np.clip(clipped_means[i] - std, -1.0, 1.0)
            )
            if outer_radius > inner_radius:
                std_shading = Wedge(
                    (x, y),
                    outer_radius,
                    theta1,
                    theta2,
                    width=outer_radius - inner_radius,
                    facecolor=(*col[:3], 0.25),
                    edgecolor="none",
                    zorder=3.5,
                )
                ax.add_patch(std_shading)

def _available_points(vary_tprime=False):
    loader = DataLoader()
    points_by_size = {}

    for system_size in SYSTEM_SIZES:
        base_directory = loader._to_path(
            "nickel_cut",
            FLOW_PARAMETERS["subdir"],
            L=system_size,
        )
        relative_base = base_directory.relative_to(loader.data_dir)
        flow_files = loader.get_all_files(relative_base, "flow.json.gz")

        for flow_file in flow_files:
            path = Path(flow_file)
            if not FLOW_FILE_RE.match(path.name):
                continue

            components = {}
            for part in path.parent.parts:
                if "=" in part:
                    key, value = part.split("=", 1)
                    components[key] = value

            try:
                matches_fixed_parameters = all(
                    math.isclose(
                        float(components[key]),
                        float(FLOW_PARAMETERS[key]),
                        rel_tol=1e-12,
                        abs_tol=1e-12,
                    )
                    for key in (
                        ("U_0", "filling")
                        if vary_tprime
                        else ("U_0", "tprime")
                    )
                )
                temperature = float(components["T"])
                filling = float(components["filling"])
                tprime = float(components["tprime"])
            except (KeyError, ValueError):
                continue

            if matches_fixed_parameters:
                second_coordinate = tprime if vary_tprime else filling
                points_by_size.setdefault(
                    (temperature, second_coordinate), set()
                ).add(system_size)

    return points_by_size

def _report_missing_system_sizes(points_by_size, vary_tprime=False):
    found_missing_sizes = False

    for (temperature, second_coordinate), available_sizes in sorted(
        points_by_size.items()
    ):
        missing_sizes = [
            size for size in SYSTEM_SIZES if size not in available_sizes
        ]
        if missing_sizes:
            found_missing_sizes = True
            sizes = ", ".join(f"L={size}" for size in missing_sizes)
            parameter = "tprime" if vary_tprime else "filling"
            print(
                f"Warning: Missing system sizes at T={temperature:g}, "
                f"{parameter}={second_coordinate:g}: {sizes}."
            )

    if not found_missing_sizes:
        print("Everything exists: all configured system sizes are present.")

def _channel_values_and_variance_at_threshold(
    system_size, temperature, filling, tprime=None
):
    parameters = {
        **FLOW_PARAMETERS,
        "L": system_size,
        "T": temperature,
        "filling": filling,
    }
    if tprime is not None:
        parameters["tprime"] = tprime

    data = load_flow_file(**parameters, resume_num="", force_json=False, dense=False, print_which=False)
    point_count = int(data["number_of_data_points"])
    l_times = np.asarray(data["l_times"][:point_count], dtype=float)
    if point_count == 0 or l_times.size == 0:
        raise ValueError(
            f"No flow points in L={system_size}, T={temperature:g}, "
            f"filling={filling:g}."
        )

    energy_gap = energy_gap_for_parameters(
        system_size,
        parameters["tprime"],
        data["E_F"],
    )
    if not np.isfinite(energy_gap) or energy_gap <= 0.0:
        raise ValueError(
            f"Invalid finite-size energy gap {energy_gap!r} in "
            f"L={system_size}, T={temperature:g}, filling={filling:g}."
        )

    threshold_index = int(np.argmin(np.abs(l_times - 1.0 / energy_gap)))
    values = np.array([
        np.asarray(data[key][:point_count], dtype=float)[threshold_index]
        for key, _, _ in CHANNELS
    ])
    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"Non-finite channel eigenvalue in L={system_size}, "
            f"T={temperature:g}, filling={filling:g}."
        )
    variance = flow_variance(data)
    if not np.isfinite(variance):
        raise ValueError(
            f"Non-finite flow variance in L={system_size}, "
            f"T={temperature:g}, filling={filling:g}."
        )
    return values, variance

def _phase_diagram_points(points_by_size, vary_tprime=False):
    points = []
    variance_points = []

    for (temperature, second_coordinate), available_sizes in sorted(
        points_by_size.items()
    ):
        filling = FLOW_PARAMETERS["filling"] if vary_tprime else second_coordinate
        tprime = second_coordinate if vary_tprime else None
        available_system_sizes = [
            size for size in SYSTEM_SIZES if size in available_sizes
        ]
        if not available_system_sizes:
            continue

        largest_system_size = max(available_system_sizes)
        values_by_size = []
        variance_of_largest_system = None
        for system_size in available_system_sizes:
            values, variance = _channel_values_and_variance_at_threshold(
                system_size, temperature, filling, tprime=tprime
            )
            values_by_size.append(values)
            if system_size == largest_system_size:
                variance_of_largest_system = variance

        if variance_of_largest_system is None:
            raise RuntimeError("The largest available system size was not processed.")
        variance_points.append(
            (temperature, second_coordinate, variance_of_largest_system)
        )
        #if variance_of_largest_system > CONFIDENCE_THRESHOLD:
        #    continue

        values_by_size = np.asarray(values_by_size)
        means = np.mean(values_by_size, axis=0)
        if len(values_by_size) > 1:
            stds = np.std(values_by_size, axis=0, ddof=1)
        else:
            stds = np.full(len(CHANNELS), np.nan)
            print(
                f"Only one system size has data at T={temperature:g}, "
                f"{'tprime' if vary_tprime else 'filling'}="
                f"{second_coordinate:g}; showing full-opacity markers."
            )
        points.append((temperature, second_coordinate, means, stds))

    return points, variance_points

def _shade_confidence_regions(ax, variance_points, extend_to_zero=False):
    if not variance_points:
        return

    if extend_to_zero:
        lowest_by_filling = {}
        for temperature, filling, variance in variance_points:
            if (
                filling not in lowest_by_filling
                or temperature < lowest_by_filling[filling][0]
            ):
                lowest_by_filling[filling] = (temperature, variance)
        variance_points = [
            *variance_points,
            *[
                (0.0, filling, variance)
                for filling, (temperature, variance) in sorted(
                    lowest_by_filling.items()
                )
                if temperature > 0.0
            ],
        ]

    coordinates = np.asarray(
        [(1.0 - filling, temperature) for temperature, filling, _ in variance_points]
    )
    variances = np.asarray([variance for _, _, variance in variance_points])
    lower_limit = 0.5 * CONFIDENCE_THRESHOLD
    cmap = plt.get_cmap("Greys")
    truncated_greys = colors.LinearSegmentedColormap.from_list(
        'trunc({n},{a:.2f},{b:.2f})'.format(n=cmap.name, a=0, b=0.5),
        cmap(np.linspace(0, 0.5, 51)))
    
    contour = ax.tricontourf(
        coordinates[:, 0],
        coordinates[:, 1],
        variances,
        levels=np.linspace(lower_limit, CONFIDENCE_THRESHOLD, 51),
        norm=Normalize(vmin=lower_limit, vmax=CONFIDENCE_THRESHOLD),
        cmap=truncated_greys,
        extend="both",
        zorder=0,
    )
    #colorbar = ax.figure.colorbar(
    #    contour, ax=ax, ticks=[lower_limit, CONFIDENCE_THRESHOLD]
    #)
    #colorbar.set_label("Flow variance")


def shade_tprime_confidence_regions(ax, variance_points, extend_to_zero=False):
    if not variance_points:
        return

    if extend_to_zero:
        lowest_by_tprime = {}
        for temperature, tprime, variance in variance_points:
            if (
                tprime not in lowest_by_tprime
                or temperature < lowest_by_tprime[tprime][0]
            ):
                lowest_by_tprime[tprime] = (temperature, variance)
        variance_points = [
            *variance_points,
            *[
                (0.0, tprime, variance)
                for tprime, (temperature, variance) in sorted(
                    lowest_by_tprime.items()
                )
                if temperature > 0.0
            ],
        ]

    coordinates = np.asarray(
        [(tprime, temperature) for temperature, tprime, _ in variance_points]
    )
    variances = np.asarray([variance for _, _, variance in variance_points])
    lower_limit = 0.5 * CONFIDENCE_THRESHOLD
    cmap = plt.get_cmap("Greys")
    truncated_greys = colors.LinearSegmentedColormap.from_list(
        f"trunc({cmap.name},0,0.5)",
        cmap(np.linspace(0, 0.5, 51)),
    )

    ax.tricontourf(
        coordinates[:, 0],
        coordinates[:, 1],
        variances,
        levels=np.linspace(lower_limit, CONFIDENCE_THRESHOLD, 51),
        norm=Normalize(vmin=lower_limit, vmax=CONFIDENCE_THRESHOLD),
        cmap=truncated_greys,
        extend="both",
        zorder=0,
    )


if __name__ == '__main__':
    points_by_size = _available_points()
    if not points_by_size:
        raise RuntimeError(
            "No flow data found for the configured parameters and system sizes."
        )
    _report_missing_system_sizes(points_by_size)

    points, variance_points = _phase_diagram_points(points_by_size)

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    _shade_confidence_regions(ax, variance_points, extend_to_zero=True)
    channel_handles = []
    base_colors = [to_rgba(col) for _, _, col in CHANNELS]

    for temperature, filling, means, stds in points:
            _draw_pie_with_boundary(
                ax,
                1.0 - filling,
                temperature,
                means,
                stds,
                base_colors,
                max_radius=0.005,
                boundary_width=0.6,
            )

    for _, label, color in CHANNELS:
            channel_handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="s",
                    linestyle="",
                    color=color,
                    label=label,
                )
            )

    ax.plot(1-METZNER_TC[1], METZNER_TC[2], color="k")
    ax.plot(1-METZNER_DWAVE[1], METZNER_DWAVE[2], color="k", linestyle=":")
    ax.set_xlabel(r"$\delta = 1 - n$")
    ax.set_ylabel(r"$T / t$")
    ax.set_ylim(0, None)
    ax.grid(True, alpha=0.3)
    ax.legend(
        handles=channel_handles
    )
    ax.set_aspect('equal', adjustable='box')
    
    plt.show()