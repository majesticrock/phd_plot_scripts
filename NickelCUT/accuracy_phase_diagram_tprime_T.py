import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgba

from accuracy_phase_diagram import (
    CHANNELS,
    _available_points,
    _draw_pie_with_boundary,
    _phase_diagram_points,
    _report_missing_system_sizes,
    shade_tprime_confidence_regions,
)


def main():
    points_by_size = _available_points(vary_tprime=True)
    if not points_by_size:
        raise RuntimeError(
            "No flow data found for the configured parameters and system sizes."
        )
    _report_missing_system_sizes(points_by_size, vary_tprime=True)

    points, variance_points = _phase_diagram_points(
        points_by_size, vary_tprime=True
    )
    if not points:
        raise RuntimeError("No flow data remain for the configured parameters.")

    _, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    shade_tprime_confidence_regions(ax, variance_points, extend_to_zero=True)
    channel_handles = []
    base_colors = [to_rgba(color) for _, _, color in CHANNELS]

    for temperature, tprime, means, stds in points:
        _draw_pie_with_boundary(
            ax,
            tprime,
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

    ax.set_xlabel(r"$t'/t$")
    ax.set_ylabel(r"$T / t$")
    ax.set_ylim(0, None)
    ax.grid(True, alpha=0.3)
    ax.legend(handles=channel_handles)
    ax.set_aspect("equal", adjustable="box")

    plt.show()


if __name__ == "__main__":
    main()
