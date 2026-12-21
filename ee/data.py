"""Reconstruct the graph groups and stratified splits of SI S6.1."""
from pathlib import Path
from zipfile import ZipFile
import json
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from .graphs import MolecularGraphBuilder, parse_nbfix_table, assign_exact_graph_groups, normalize_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FOLDS_PATH = DATA / "folds.csv"
VOCAB = json.loads((DATA / "bead_type_to_id.json").read_text())
FEATURES = [
    "terminal_X", "terminal_R", "terminal_S", "terminal_C", "terminal_T",
    "terminal_N", "terminal_P", "internal_C", "internal_T", "internal_P",
    "internal_N", "internal_S", "internal_X", "internal_R", "pure_linear",
    "pure_branched", "cyclic", "graph_density_calc", "max_degree_graph",
    "avg_degree_graph", "number_of_unique_bead", "n_beads", "n_bond",
]
ROLES = ("fit", "early_stopping", "outer_validation")
SEED = 121  # model seed for outer fold k is SEED + k, as in the GNN runs
N_OUTER = 5
N_INNER = 10  # one held-out inner fold, approximately 10% of outer-training groups


def topology_labels(frame: pd.DataFrame) -> pd.Series:
    values = np.select(
        [frame.pure_linear.eq(1), frame.pure_branched.eq(1), frame.cyclic.eq(1)],
        ["linear", "branched", "cyclic"], default="other",
    )
    return pd.Series(values, index=frame.index, name="topology")


def make_strata(frame: pd.DataFrame, min_count: int) -> pd.Series:
    """Topology-by-EE-bin strata, coarsened only when a stratum is too sparse."""
    ee_bin = pd.qcut(frame.EE_mean, q=5, labels=False, duplicates="drop").astype(str)
    topology = frame.topology.astype(str)
    strata = topology + "__EEbin" + ee_bin
    counts = strata.value_counts()
    strata = strata.where(strata.map(counts).ge(min_count), topology)
    counts = strata.value_counts()
    strata = strata.where(strata.map(counts).ge(min_count), "EEbin" + ee_bin)
    counts = strata.value_counts()
    return strata.where(strata.map(counts).ge(min_count), "all")


def make_fold_splits(eligible: pd.DataFrame) -> list[dict]:
    """Outer StratifiedGroupKFold folds, each with one inner ~10% early-stopping fold."""
    outer_strata = make_strata(eligible, N_OUTER)
    outer_stratum_by_group = dict(zip(eligible.graph_group, outer_strata))
    outer = StratifiedGroupKFold(n_splits=N_OUTER, shuffle=True, random_state=SEED)
    splits = []
    for fold, (outer_train_index, outer_validation_index) in enumerate(
        outer.split(eligible, outer_strata, eligible.graph_group.to_numpy()), start=1
    ):
        outer_train = eligible.iloc[outer_train_index].reset_index(drop=True)
        outer_validation = eligible.iloc[outer_validation_index].reset_index(drop=True)
        inner_strata = make_strata(outer_train, N_INNER)
        inner = StratifiedGroupKFold(n_splits=N_INNER, shuffle=True, random_state=SEED + fold)
        inner_fit_index, inner_early_index = next(
            inner.split(outer_train, inner_strata, outer_train.graph_group.to_numpy())
        )
        splits.append({
            "fold": fold,
            "fit": outer_train.iloc[inner_fit_index].reset_index(drop=True),
            "early_stopping": outer_train.iloc[inner_early_index].reset_index(drop=True),
            "outer_validation": outer_validation,
            "outer_stratum_by_group": outer_stratum_by_group,
            "inner_stratum_by_group": dict(zip(outer_train.graph_group, inner_strata)),
        })
    return splits


def table():
    x = pd.read_csv(DATA / "molecules.csv").merge(pd.read_csv(DATA / "groups.csv"),
        left_on="molecule", right_on="compound", validate="one_to_one")
    if len(x) != 1295:
        raise ValueError("Expected 1,295 records")
    by = x.groupby("graph_group")
    if (by[FEATURES].nunique() > 1).any().any():
        raise ValueError("Descriptors differ within an exact graph group")
    frame = by[FEATURES + ["representative_compound"]].first()
    # Retain the original decimal serialization before conversion to float32.
    # Rounding a group mean at a float32 midpoint can change early stopping.
    frame["EE"] = by.group_mean_EE.first()
    means = x.EE.astype(np.float32).astype(float).groupby(x.graph_group).mean()
    if not np.allclose(frame.EE, means, atol=1e-14, rtol=0):
        raise ValueError("Group mean differs from the recorded target")
    return frame


def builder():
    return MolecularGraphBuilder(parse_nbfix_table(DATA / "NBFIX_table"), VOCAB)


def structures(names):
    make = builder()
    with ZipFile(DATA / "molecules.zip") as archive:
        for name in names:
            filename = name + ".itp"
            yield make.build_graph(filename, archive.read(filename).decode("utf-8"))


def raw_graphs():
    frame = table()
    graphs = {}
    for (group, target), graph in zip(frame.EE.items(), structures(frame.representative_compound), strict=True):
        graph.y = torch.tensor([target], dtype=torch.float32)
        graphs[group] = graph
    return graphs


def graph_fold(graphs, fold, extra=()):
    rows = pd.read_csv(FOLDS_PATH)
    ids = rows.loc[rows.fold == fold]
    parts = {role: [graphs[k].clone() for k in ids.loc[ids.role == role, "graph_group"]]
             for role in ROLES}
    normalize_features(parts["fit"], [parts["early_stopping"], parts["outer_validation"]] + ([list(extra)] if extra else []))
    return parts


def prepare_folds(groups: pd.DataFrame) -> dict[int, dict]:
    """The GNN's fit / early-stopping / outer groups per fold; preprocessing fit on fit rows only."""
    assignments = pd.read_csv(FOLDS_PATH)
    if set(assignments.graph_group) != set(groups.index):
        raise ValueError("ANN graph groups differ from the GNN fold assignments")
    outer = assignments[assignments.role == "outer_validation"]
    if len(outer) != len(groups) or outer.graph_group.nunique() != len(groups):
        raise ValueError("Each graph group must be in exactly one outer test fold")
    folds = {}
    for fold, part in assignments.groupby("fold"):
        ids = {role: part.loc[part.role == role, "graph_group"].to_numpy() for role in ROLES}
        preprocess = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
        x = {"fit": preprocess.fit_transform(groups.loc[ids["fit"], FEATURES])}
        for role in ROLES[1:]:
            x[role] = preprocess.transform(groups.loc[ids[role], FEATURES])
        folds[int(fold)] = {
            "ids": ids,
            "x": {role: x[role].astype(np.float32) for role in ROLES},
            "y": {role: groups.loc[ids[role], "EE"].to_numpy(np.float32) for role in ROLES},
        }
    return folds


def verify():
    inputs = pd.read_csv(DATA / "groups.csv")
    graphs = list(structures(inputs.compound))
    from .graphs import descriptors
    computed = pd.DataFrame([descriptors(g, VOCAB) for g in graphs], index=inputs.compound)
    recorded = pd.read_csv(DATA / "molecules.csv").set_index("molecule")
    np.testing.assert_allclose(computed[FEATURES], recorded.loc[computed.index, FEATURES], atol=1e-8)
    groups = assign_exact_graph_groups(graphs)
    mapping = {g.compound_id: k for k, members in groups.items() for g in members}
    if mapping != inputs.set_index("compound").to_dict()["graph_group"]:
        raise ValueError("Group assignments differ")
    frame = table().reset_index().rename(columns={"EE": "EE_mean"})
    frame["topology"] = topology_labels(frame)
    saved = pd.read_csv(FOLDS_PATH)
    for split in make_fold_splits(frame):
        for role in ROLES:
            expected = saved[(saved.fold == split["fold"]) & (saved.role == role)]
            if list(split[role].graph_group) != list(expected.graph_group):
                raise ValueError(f"Fold {split['fold']} differs for {role}")
    print(f"{len(graphs)} molecules, {len(groups)} groups, all five splits reproduced")


if __name__ == "__main__":
    verify()
