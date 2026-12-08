import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from mrock.get_data import DataLoader
from nickel_cut_parameters import FLOW_PARAMETERS

USE_LAST_N_EVS = 5
CONFIDENCE_THRESHOLD = 0.25

def flow_variance(row):
    summed_squared_std = 0.
    for channel in ["charge", "sc", "spin", "triplet"]:
        ev_label = f"extremal_{channel}_eigenvalues"
        mean = np.mean(row[ev_label][-USE_LAST_N_EVS:])
        std = np.std(row[ev_label][-USE_LAST_N_EVS:], mean=mean)

        summed_squared_std += std**2
    
    return np.sqrt(summed_squared_std)

if __name__ == '__main__':
    loader = DataLoader()
    L=FLOW_PARAMETERS["L"]
    
    main_df = loader.load_all(f"nickel_cut/L={L}/", 
                              "flow.json.gz", 
                              condition=[
                                  f"U_0={FLOW_PARAMETERS['U_0']}",
                                  f"tprime={FLOW_PARAMETERS['tprime']}"
                                ]
    )

    main_df["variances"] = main_df.apply(flow_variance, axis=1)

    fig, ax = plt.subplots(layout="constrained")

    Z = main_df["variances"]
    vmin, vcenter, vmax = 0., CONFIDENCE_THRESHOLD, max(1., np.max(Z))
    levels_per_region = 25
    levels = np.concatenate((
        np.linspace(vmin, vcenter, levels_per_region + 1),
        np.linspace(vcenter, vmax, levels_per_region + 1)[1:],
    ))
    norm = TwoSlopeNorm(vcenter=vcenter, vmin=vmin, vmax=vmax)
    contour = ax.tricontourf(1 - main_df["filling"], main_df["T"], Z, 
                             levels=levels, norm=norm, cmap="seismic")
    cbar = fig.colorbar(contour, ax=ax)
    cbar.set_label("Variances")

    ax.set_xlabel(r"$\delta = 1 - n$")
    ax.set_ylabel(r"$T / t$")

    plt.show()