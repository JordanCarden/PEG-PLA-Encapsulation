"""Figure 4b from the updated v7 graph-group selection and existing profiles."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/spatial"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data/logP_all_v7_1200_graph_groups.csv"
MANIFEST = ROOT / "data/groups.csv"
PROFILE_ARCHIVE = ROOT / "data/radial_profiles_high_EE_v7.zip"

groups = pd.read_csv(DATA)
manifest = (pd.read_csv(MANIFEST).groupby("graph_group", as_index=False)
            .compound.agg(";".join).rename(columns={"compound": "member_compounds"}))
assert len(groups) == 1200 and groups.graph_group.is_unique
groups = groups.merge(manifest[["graph_group", "member_compounds"]],
                      on="graph_group", validate="one_to_one")
selected = groups[groups.EE > .8].copy()
selected["region"] = np.select(
    [selected.logP < -2, selected.logP <= 3],
    ["logP < -2", "-2 <= logP <= 3"], default="logP > 3")
assert len(selected) == 624

# Average member profiles within each graph group, then average graph groups
# with equal weights. The shared radial bins match the original panel.
radii = np.arange(.5, 61, 1)
profiles = {}
mean_distances = []
with ZipFile(PROFILE_ARCHIVE) as archive:
    for row in selected.itertuples():
        distributions, distances = [], []
        for molecule in row.member_compounds.split(";"):
            with archive.open(f"{molecule}_np_radial_profiles.dat") as profile:
                values = np.loadtxt(profile, comments="#")
            if not np.allclose(values[:61, 0], radii, atol=1e-8, rtol=0):
                raise ValueError(f"Unexpected radial grid for {molecule}")
            distributions.append(values[:61, 5])
            distances.append(np.dot(values[:, 0], values[:, 5]) / values[:, 5].sum())
        profiles[row.graph_group] = np.mean(distributions, axis=0)
        mean_distances.append(np.mean(distances))
selected["mean_distance_A"] = mean_distances
selected.to_csv(OUT / "selected_624_graph_groups.csv", index=False)

regions = ["logP < -2", "-2 <= logP <= 3", "logP > 3"]
colors = ["#2878B5", "#E5AE36", "#D73027"]
averages = pd.DataFrame({"r_A": radii})
summary = []
for region in regions:
    ids = selected.loc[selected.region.eq(region), "graph_group"]
    mean_profile = np.mean([profiles[group] for group in ids], axis=0)
    averages[region] = mean_profile
    summary.append({"region": region, "n_graph_groups": len(ids),
                    "peak_distance_A": radii[np.argmax(mean_profile)],
                    "peak_probability": mean_profile.max()})
averages.to_csv(OUT / "mean_radial_profiles_by_logP_region.csv", index=False)
pd.DataFrame(summary).to_csv(OUT / "radial_profile_summary.csv", index=False)

# Same layout, colors, boundaries, typography and scale as the source figure.
plt.rcParams.update({
    "font.family": "Arial", "font.size": 12, "axes.labelsize": 12,
    "xtick.labelsize": 12, "ytick.labelsize": 12,
    "pdf.fonttype": 42, "svg.fonttype": "none",
})
fig, ax = plt.subplots(figsize=(2.4, 3.3), layout="constrained")
ax.axvspan(0, 27, color="#ffecec", zorder=0)
ax.axvspan(27, 35, color="#f3f3f3", zorder=0)
ax.axvspan(35, 45, color="#e4f5fa", zorder=0)
for region, color in zip(regions, colors):
    ax.plot(radii, averages[region], color=color, linewidth=1.2)
for boundary in (27, 35):
    ax.axvline(boundary, color="black", linewidth=1, linestyle=(0, (8, 4)))
ax.text(22, .097, "PLA", ha="center", va="top", fontweight="bold", fontsize=10)
ax.text(31, .097, "PEG", ha="center", va="top", fontweight="bold", fontsize=10)
ax.text(39.5, .04, "WATER", ha="center", va="center", rotation=90,
        fontweight="bold", fontsize=10)
ax.set_xlabel(r"$d_{\mathrm{np-solute}}$ (Å)")
ax.set_ylabel("P (solute)")
ax.set_xlim(0, 45)
ax.set_xticks(np.arange(0, 41, 10))
ax.set_ylim(0, .1)
ax.set_yticks(np.arange(0, .101, .02))
ax.tick_params(direction="in", top=True, right=True, width=1.2, length=4)
for spine in ax.spines.values():
    spine.set_linewidth(1.5)
for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"figure4b_radial_probability_v7.{ext}", dpi=600)
plt.close(fig)

print(pd.DataFrame(summary).to_string(index=False))
print(f"Graph groups: {len(selected)}; original profile members: {selected.n_members.sum()}")
