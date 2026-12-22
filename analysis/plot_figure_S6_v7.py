"""Plot signed interaction energies from the updated v7 graph groups."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/interaction_energy"
OUT.mkdir(parents=True, exist_ok=True)
groups = pd.read_csv(ROOT / "data/logP_all_v7_1200_graph_groups.csv")
manifest = pd.read_csv(ROOT / "data/groups.csv").rename(columns={"compound": "molecule_id"})
members = groups.merge(manifest[["graph_group", "molecule_id"]],
                       on="graph_group", validate="one_to_many")
assert len(groups) == 1200 and len(members) == 1295

# Signed time-averaged nonbonded LJ energies (kJ/mol), calculated over
# the final 250 ns. The archived CSV labels follow the physical input
# order PLA–solute, PEG–solute, solute–water, solute–solute.
# Each block includes the mean, SD and SEM; time values are in ps.
energy = pd.read_csv(ROOT / "data/interaction_energies_v7.csv")
descriptors = pd.read_csv(ROOT / "data/molecules.csv")
counts = descriptors.set_index("molecule").n_beads.to_dict()

data = members.merge(energy, on="molecule_id", validate="one_to_one")
data["n_beads"] = data.molecule_id.map(counts)
assert len(data) == 1295 and data.n_beads.notna().all()
assert (data.n_beads > 0).all()
assert (data.groupby("graph_group").n_beads.nunique() == 1).all()
for column in ("PLA", "PEG", "solute"):
    data[column] /= data.n_beads

group_data = data.groupby("graph_group", as_index=False).agg(
    logP=("logP", "first"), EE=("EE", "first"),
    n_members=("n_members", "first"), n_energy=("molecule_id", "size"),
    n_beads=("n_beads", "first"), PLA=("PLA", "mean"),
    PEG=("PEG", "mean"), solute=("solute", "mean"),
)
assert len(group_data) == 1200
assert (group_data.n_members == group_data.n_energy).all()
assert np.isfinite(group_data[["logP", "PLA", "PEG", "solute"]]).all().all()
group_data.to_csv(OUT / "figure_S6_plotting_data.csv", index=False)

# Preserve the original panel size, colors, labels, axis style and smoother.
panels = [
    ("PLA", r"$E^{\mathrm{norm}}_{\mathrm{PLA-solute}}$"),
    ("PEG", r"$E^{\mathrm{norm}}_{\mathrm{PEG-solute}}$"),
    ("solute", r"$E^{\mathrm{norm}}_{\mathrm{solute-solute}}$"),
]
colors = ["#2878B5", "#E07A25", "#23966F"]
plt.rcParams.update({
    "font.size": 22, "axes.labelsize": 24, "axes.titlesize": 26,
    "xtick.labelsize": 20, "ytick.labelsize": 20,
})
fig, axes = plt.subplots(1, 3, figsize=(14, 5), constrained_layout=True)
x = group_data.logP.to_numpy(float)
grid = np.linspace(x.min(), x.max(), 250)
trends = pd.DataFrame({"logP": grid})
summary = []
for ax, (column, label), color in zip(axes, panels, colors):
    y = group_data[column].to_numpy(float)
    ax.scatter(x, y, s=18, alpha=.36, color=color, edgecolors="none",
               rasterized=True)
    weights = np.exp(-.5 * ((x[None, :] - grid[:, None]) / .45) ** 2)
    smooth = (weights @ y) / weights.sum(axis=1)
    trends[column] = smooth
    ax.plot(grid, smooth, color="#B22222", linewidth=2.2)
    ax.set_xlabel("logP")
    ax.set_ylabel(label + " (kJ/mol)")
    ax.set_xlim(-10, 15)
    ax.set_xticks(np.arange(-10, 16, 5))
    ax.tick_params(direction="in", top=True, right=True, width=2, length=6)
    for spine in ax.spines.values():
        spine.set_linewidth(2.4)
    summary.append({
        "interaction": column, "n_graph_groups": len(group_data),
        "spearman_rho": group_data.logP.rank().corr(group_data[column].rank()),
    })

for extension in ("png", "pdf"):
    fig.savefig(OUT / f"figure_S6_v7.{extension}", dpi=600)
plt.close(fig)
trends.to_csv(OUT / "figure_S6_smoothed_trends.csv", index=False)
summary = pd.DataFrame(summary)
summary.to_csv(OUT / "figure_S6_spearman.csv", index=False)
print(summary.to_string(index=False))
