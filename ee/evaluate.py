"""Numerical results for Figure 2b and SI S1–S3 from held-out predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .data import DATA, RESULTS, FOLDS_PATH, FEATURES, table, topology_labels


def performance(frame, names):
    rows = []
    for fold, block in frame.groupby("fold"):
        if len(block) != 240:
            raise ValueError("Expected 240 held-out groups per fold")
        for name in names:
            error = block[name] - block.EE
            rows.append(dict(model=name, fold=fold, MAE=error.abs().mean(),
                             RMSE=np.sqrt((error**2).mean()),
                             R2=1 - (error**2).sum() / ((block.EE - block.EE.mean())**2).sum()))
    return pd.DataFrame(rows).drop(columns="fold").groupby("model").agg(["mean", "std"])


def bootstrap(nodes, key):
    """Resample whole molecules and retain the within-molecule bead multiplicities."""
    grouped = nodes.groupby(["molecule_id", key]).signed_attribution
    sums = grouped.sum().unstack(fill_value=0).to_numpy()
    counts = grouped.size().unstack(fill_value=0)
    result = nodes.groupby(key).agg(mean=("signed_attribution", "mean"),
                                    beads=("node_index", "size"), graphs=("molecule_id", "nunique"))
    rng = np.random.default_rng(121)
    n = len(counts)
    multiplicity = rng.multinomial(n, np.full(n, 1/n), size=5000)
    with np.errstate(invalid="ignore"):
        means = (multiplicity @ sums) / (multiplicity @ counts.to_numpy(dtype=float))
    result[["lower", "upper"]] = np.nanpercentile(means, [2.5, 97.5], axis=0).T
    return result


def read_input(path, column):
    source = pd.read_csv(path)
    if column == "logP" and "molecule" not in source.columns:
        source = source.rename(columns={"compound": "molecule"})
    source = source.set_index("molecule", verify_integrity=True)[column]
    groups = pd.read_csv(DATA / "groups.csv").set_index("compound").graph_group
    if set(source.index) != set(groups.index) or not np.isfinite(source).all():
        raise ValueError(f"Supply a finite {column} for each of the 1,295 molecules")
    return source, groups


def sigmoid(x, a, b):
    return 1 / (1 + np.exp(-np.clip(a + b*x, -50, 50)))


def hydrophobicity(path, frame, shap, nodes, out):
    values, groups = read_input(path, "logP")
    frame["logP"] = values.groupby(groups).mean()
    frame[["representative_compound", "EE", "logP", "n_beads", "topology"]].to_csv(out / "library.csv")
    frame.groupby("n_beads").logP.quantile([.25, .5, .75]).unstack().to_csv(out / "size_logP.csv")
    for subset in [frame, frame[frame.logP < 3]]:
        print("Pearson r", len(subset), subset.logP.corr(subset.EE))
    # S2a uses all unordered pairs satisfying the hydrophobicity tolerance.
    x, y = frame.logP.to_numpy(), frame.EE.to_numpy()
    i, j = np.triu_indices(len(x), 1)
    keep = abs(x[i] - x[j]) <= .3
    i, j = i[keep], j[keep]
    mid, diff = (x[i] + x[j])/2, abs(y[i] - y[j])
    pd.DataFrame({"mean_logP": mid, "absolute_delta_EE": diff}).to_csv(out / "pairs_logP.csv", index=False)
    grid = np.linspace(mid.min(), mid.max(), 301)
    pct = [100*np.average(diff > .3, weights=np.exp(-.5*((mid-z)/.25)**2)) for z in grid]
    pd.DataFrame({"logP": grid, "percent": pct}).to_csv(out / "smooth.csv", index=False)
    for fold, rows in pd.read_csv(FOLDS_PATH).groupby("fold"):
        fit = frame.loc[rows.loc[rows.role == "fit", "graph_group"]]
        test = rows.loc[rows.role == "outer_validation", "graph_group"]
        p = least_squares(lambda p: sigmoid(fit.logP.to_numpy(), *p) - fit.EE.to_numpy(), [0., 1.]).x
        frame.loc[test, "sigmoid"] = sigmoid(frame.loc[test, "logP"], *p)
    print(performance(frame, ["sigmoid"]).round(4))
    frame[["fold", "sigmoid"]].to_csv(out / "sigmoid.csv")
    for tag, mask in {"low": x < -2, "middle": (x >= -2) & (x <= 3), "high": x > 3}.items():
        section = frame[mask]
        regional = shap.loc[section.index]
        pd.DataFrame({"mean_abs": regional.abs().mean(),
                      "spearman": regional.corrwith(section[FEATURES], method="spearman")}
                     ).sort_values("mean_abs", ascending=False).to_csv(out / f"mlp_{tag}.csv")
        subset = nodes[nodes.molecule_id.isin(section.representative_compound)]
        bootstrap(subset, "position").to_csv(out / f"beads_{tag}.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logp", type=Path, help="CSV with compound (or molecule) and logP")
    parser.add_argument("--errors", type=Path, help="CSV with molecule and EE_SE")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    predictions = pd.read_csv(RESULTS / "predictions.csv").set_index("graph_group", verify_integrity=True)
    frame = table().join(predictions)
    if frame.isna().any().any():
        raise ValueError("Incomplete graph predictions")
    summary = performance(frame, predictions.columns.drop("fold"))
    print(summary.round(4))
    summary.to_csv(out / "performance.csv")
    frame[FEATURES + ["EE"]].corr(method="spearman").to_csv(out / "spearman.csv")
    frame["topology"] = topology_labels(frame)
    pd.crosstab(frame.n_beads, frame.topology).to_csv(out / "sizes.csv")
    shap = pd.read_csv(RESULTS / "mlp_shap.csv").set_index("graph_group")[FEATURES]
    shap.abs().mean().sort_values(ascending=False).to_csv(out / "importance.csv", header=["mean_abs"])
    nodes = pd.read_csv(RESULTS / "bead_shapley.csv").dropna(subset=["interaction_family"])
    motifs = bootstrap(nodes.dropna(subset=["interaction_family_motif"]), "interaction_family_motif")
    eligible = nodes[nodes.degree.isin([1, 2])].copy()
    motifs.loc[(motifs.beads >= 10) & (motifs.graphs >= 5) &
               motifs.index.isin(eligible.interaction_family_motif)].to_csv(out / "motifs.csv")
    eligible["position"] = np.where(eligible.degree == 1, "terminal_", "internal_") + eligible.interaction_family
    if args.logp:
        hydrophobicity(args.logp, frame, shap, eligible, out)
    if args.errors:
        se, groups = read_input(args.errors, "EE_SE")
        frame["EE_SE"] = np.sqrt((se**2).groupby(groups).sum()) / groups.value_counts()
        sorted_ee = frame[["EE", "EE_SE"]].sort_values("EE")
        sorted_ee.join(sorted_ee.rolling(50, center=True).mean().add_suffix("_mean")).to_csv(out / "errors.csv")


if __name__ == "__main__":
    main()
