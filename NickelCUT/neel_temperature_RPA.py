"""Compute the square-lattice Hubbard antiferromagnetic RPA instability.

The band is in t=1 units and the Brillouin zone is integrated on a dense
momentum grid. The configured L is a flow-system size, not an RPA parameter.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from nickel_cut_parameters import FLOW_PARAMETERS


MOMENTUM_GRID_SIZE = 20


def _bare_band(L, tprime):
    k = 2.0 * np.pi * np.arange(L) / L - np.pi
    cos_x, cos_y = np.meshgrid(np.cos(k), np.cos(k), indexing="xy")
    cos_product = cos_x * cos_y

    dispersion = -2.0 * (cos_x + cos_y) - 4.0 * tprime * cos_product
    dispersion_q = 2.0 * (cos_x + cos_y) - 4.0 * tprime * cos_product
    return dispersion.ravel(), dispersion_q.ravel()


def _chemical_potential(dispersion, temperature, filling):
    margin = max(50.0 * temperature, 1.0)
    lower = float(np.min(dispersion) - margin)
    upper = float(np.max(dispersion) + margin)

    def filling_residual(mu):
        return 2.0 * np.mean(expit(-(dispersion - mu) / temperature)) - filling

    return brentq(filling_residual, lower, upper, xtol=1e-12)


def _bare_spin_susceptibility_q(dispersion, dispersion_q, temperature, filling):
    mu = _chemical_potential(dispersion, temperature, filling)
    xi = dispersion - mu
    xi_q = dispersion_q - mu
    delta = xi_q - xi
    fermi = expit(-xi / temperature)
    fermi_q = expit(-xi_q / temperature)
    susceptibility_terms = np.empty_like(delta)

    degenerate = np.abs(delta) < 1e-10
    susceptibility_terms[degenerate] = (
        fermi[degenerate] * (1.0 - fermi[degenerate]) / temperature
    )
    np.divide(
        fermi - fermi_q,
        delta,
        out=susceptibility_terms,
        where=~degenerate,
    )
    return float(np.mean(susceptibility_terms)), mu


def _neel_temperature(grid_size, interaction, tprime, filling):
    if grid_size < 2 or grid_size % 2:
        raise ValueError("The momentum-grid size must be an even integer of at least 2.")
    if interaction <= 0.0:
        raise ValueError("U_0 must be positive.")
    if not 0.0 < filling < 2.0:
        raise ValueError("The filling must be strictly between 0 and 2.")

    dispersion, dispersion_q = _bare_band(grid_size, tprime)

    def stoner_factor(temperature):
        susceptibility, _ = _bare_spin_susceptibility_q(
            dispersion, dispersion_q, temperature, filling
        )
        return interaction * susceptibility

    lower_temperature = 1e-5
    if stoner_factor(lower_temperature) <= 1.0:
        return None

    upper_temperature = max(1.0, interaction)
    while stoner_factor(upper_temperature) >= 1.0:
        upper_temperature *= 2.0
        if upper_temperature > 1e4:
            raise RuntimeError("Could not bracket the RPA transition temperature.")

    return brentq(
        lambda temperature: stoner_factor(temperature) - 1.0,
        lower_temperature,
        upper_temperature,
        xtol=1e-10,
    )


if __name__ == "__main__":
    interaction = FLOW_PARAMETERS["U_0"]
    tprime = FLOW_PARAMETERS["tprime"]
    filling = FLOW_PARAMETERS["filling"]

    temperature = _neel_temperature(
        MOMENTUM_GRID_SIZE, interaction, tprime, filling
    )
    print(
        f"Standard RPA for the square-lattice Hubbard model "
        f"(U/t={interaction:g}, t'/t={tprime:g}, "
        f"filling={filling:g}; BZ grid={MOMENTUM_GRID_SIZE}x{MOMENTUM_GRID_SIZE}):"
    )
    if temperature is None:
        print("No finite-temperature Neel instability found.")
    else:
        susceptibility, chemical_potential = _bare_spin_susceptibility_q(
            *_bare_band(MOMENTUM_GRID_SIZE, tprime),
            temperature,
            filling,
        )
        print(f"T_Neel/t = {temperature:.8g}")
        print(f"Chemical potential at T_Neel: mu/t = {chemical_potential:.8g}")
        print(
            f"Stoner factor U*chi_0(pi, pi) = "
            f"{interaction * susceptibility:.10f}"
        )
