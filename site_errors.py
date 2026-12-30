"""Plot held-out spatial block RMSE by station (Fig. 8) on the 27 × 37 grid."""
import numpy as np


def per_site(pos, data, idw):
    result = []
    for i in np.unique(data["station"]):
        ix = data["station"] == i
        def error(x):
            return np.sqrt(np.mean((x[ix] - data["true"][ix])**2))
        gfsc, inv = error(data["prediction"]), error(idw)
        result.append((pos[i, 0] + 1, pos[i, 1] + 1, gfsc, inv))
    return np.array(result)


def plot(sites, out, smoke):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    labels = {"no2": "NO₂", "o3": "O₃", "pm25": "PM₂.₅"}
    fig = Figure(figsize=(4.1 * len(sites), 3.95 if len(sites) == 1 else 3.8))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(sites), squeeze=False)[0]
    for ax, (pol, matrix) in zip(axes, sites.items()):
        row, col, gfsc, idw = matrix.T
        d = idw - gfsc
        colors = np.where(d > 0, "#2064A6", np.where(d < 0, "#CC6219", "#838383"))
        ax.set(xlim=(.5, 37.5), ylim=(27.5, .5), xlabel="Column", ylabel="Row",
               xticks=[1, 7, 13, 19, 25, 31, 37], yticks=[1, 7, 13, 19, 25, 27])
        ax.tick_params(labelsize=8)
        ax.set_aspect("equal")
        ax.grid(linewidth=.5, color="#e1e7eb")
        ax.scatter(col, row, c=colors, s=11 + 32*np.abs(d), edgecolor="white", linewidth=.45, zorder=3)
        ax.set_title(labels[pol], loc="left", fontsize=11, fontweight="bold")
        ax.set_title(f"GFSC lower at {(d > 0).sum()}/{len(d)} sites", loc="right", fontsize=9)
    handles = [Line2D([], [], color=c, marker="o", linestyle="", label=label)
               for c, label in (("#2064A6", "GFSC lower"), ("#CC6219", "IDW lower"))]
    handles += [Line2D([], [], color="#536270", linestyle="", marker="o",
                       markersize=np.sqrt(11 + 32*d), label=f"{d:g} µg m⁻³") for d in (.5, 2)]
    fig.legend(handles=handles, frameon=False, ncol=2 if len(sites) == 1 else 4,
               loc="lower center", fontsize=9)
    if smoke:
        fig.text(.5, .966, "Smoke test only", fontsize=8, ha="center", color="#862800")
    fig.tight_layout(rect=(0, .14 if len(sites) == 1 else .1, 1, .96))
    fig.savefig(out / "site_errors.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "site_errors.png", dpi=260)
