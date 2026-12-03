import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mc

from load_flow_files import load_flow_file
from nickel_cut_parameters import FLOW_PARAMETERS
from finite_size_energy_gap import energy_gap_for_parameters
from Momentum import Momentum

# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------

data = load_flow_file(
    **FLOW_PARAMETERS,
    resume_num="",
    force_json=False,
    dense=False,
)

print("Loaded data was produced on", data["time"])

L = data["L"]
energy_gap = energy_gap_for_parameters(
    L,
    FLOW_PARAMETERS["tprime"],
    data["E_F"],
)
ell_threshold = 1.0 / energy_gap
end_index = data["number_of_data_points"]
l_times = data["l_times"]

cmap = plt.get_cmap("inferno")
norm = mc.Normalize(
    l_times[0],
    l_times[end_index - 1],
)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])

# ------------------------------------------------------------

susceptibility_channels = [
    ("sc", "SC", r"$\chi_s(q)$", r"$\chi_d(q)$"),
    ("charge", "Charge", r"$\chi_s(q)$", r"$\chi_d(q)$"),
    ("spin", "Spin", r"$\chi_s(q)$", r"$\chi_d(q)$"),
]
if "triplet_susceptibilities" in data:
    susceptibility_channels.insert(
        1,
        ("triplet", "Triplet Pairing", r"$\chi_{p_x}(q)$", r"$\chi_{p_y}(q)$"),
    )

fig, axes = plt.subplots(
    nrows=2, ncols=len(susceptibility_channels),
    figsize=(4.7 * len(susceptibility_channels), 7.5),
    constrained_layout=True,
    sharey=True, sharex=True
)

n = L // 2
path = (
    [Momentum(L, n, y) for y in range(n, -1, -1)]
    + [Momentum(L, x, 0) for x in range(n - 1, -1, -1)]
    + [Momentum(L, index, index) for index in range(1, n + 1)]
)

for ax in axes[1]:
    ax.set_xlabel(r"$\mathbf{q}$")
    ax.set_xticks([0, n, 2 * n, 3 * n])
    ax.set_xticklabels([r"$\Gamma$", "X", "M", r"$\Gamma$"])

for column, (key, title, first_state, second_state) in enumerate(susceptibility_channels):
    axes[0, column].set_title(title)
    axes[0, column].set_ylabel(first_state)
    axes[1, column].set_ylabel(second_state)

axes[0, 0].set_ylim(0, 2.5)

for i in range(0, end_index):
    color = cmap(norm(l_times[i]))

    for j, (key, _, _, _) in enumerate(susceptibility_channels):
        first_values, second_values = np.asarray(data[f"{key}_susceptibilities"][i]).T
        axes[0, j].plot(np.arange(len(path)), first_values, c=color)
        axes[1, j].plot(np.arange(len(path)), second_values, c=color)

fig.colorbar(
    sm,
    ax=axes,
    label=r"$\ell \cdot t$",
)

fig_ev, (ax_ev, ax_deriv, ax_rod) = plt.subplots(ncols=3, figsize=(15, 5), layout="constrained", sharex=True)

eigenvalue_channels = [
    ("extremal_sc_eigenvalues", "SC", "-"),
    ("extremal_charge_eigenvalues", "Charge", "--"),
    ("extremal_spin_eigenvalues", "Spin", "-."),
]
if "extremal_triplet_eigenvalues" in data:
    eigenvalue_channels.insert(1, ("extremal_triplet_eigenvalues", "Triplet Pairing", ":"))

evs = np.asarray([data[key] for key, _, _ in eigenvalue_channels])
for i, (_, label, linestyle) in enumerate(eigenvalue_channels):
    ax_ev.plot(l_times, evs[i], ls=linestyle, marker="o", label=label)
#ax_ev.plot(l_times, np.linalg.norm(evs, axis=0), ls=":", marker="o", c="k", label="Total")

ax_ev.set_xlabel(r"$\ell \cdot t$")
ax_ev.set_ylabel(r"$\lambda_\mathrm{ex}$")
ax_ev.axvline(
    ell_threshold,
    color="gray",
    linestyle=":",
    label=rf"$1/\Delta E={ell_threshold:.3g}$",
)
ax_ev.legend()

gradients = np.abs(np.array([np.gradient(channel_evs, l_times) for channel_evs in evs]))
ex_gradient = np.linalg.norm(gradients, axis=0)
for i, (_, label, linestyle) in enumerate(eigenvalue_channels):
    ax_deriv.plot(l_times, gradients[i] / ex_gradient[0], ls=linestyle, marker="o", label=label)

ax_deriv.plot(l_times, ex_gradient / ex_gradient[0], ls=":", c="k", marker="o", label="Total")
ax_deriv.legend()

ax_deriv.set_xlabel(r"$\ell \cdot t$")
ax_deriv.set_ylabel(r"$|\frac{\partial}{\partial \ell} \lambda_\mathrm{ex}| / |\frac{\partial}{\partial \ell} \lambda_\mathrm{ex}(0)|$")
ax_deriv.set_yscale("log")
ax_deriv.axvline(ell_threshold, color="gray", linestyle=":")
#ax_ev.set_xscale("log")
#ax_deriv.set_ylim(0, None)

ax_rod.plot(l_times, data["residual_offdiagonalities"], "-o", label=r"$\mathcal{H}$")
ax_rod.plot(l_times, data["max_interactions"] / 10, "-s", label=r"$\max |U|$ / 10")
ax_rod.plot(l_times, data["derivative_residual_offdiagonalities"] / 10, "-x", label=r"$\partial_\ell \mathcal{H}$ / 10")
ax_rod.set_xlabel(r"$\ell \cdot t$")
ax_rod.set_ylabel(r"$\mathrm{ROD} / t$")

ax_rod.set_ylim(0, None)
ax_rod.set_xlim(0, None)
ax_rod.axvline(ell_threshold, color="gray", linestyle=":")
ax_rod.legend()

plt.show()