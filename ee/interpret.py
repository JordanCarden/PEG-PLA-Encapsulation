"""Figure 3 and SI S6.4. Explain held-out graphs and the six matched examples."""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import ROOT, FEATURES, VOCAB, builder, graph_fold, prepare_folds, raw_graphs, table
from .train import fit_model, network, selected, trials, GraphLoader

BACKGROUND_SIZE, BACKGROUND_SEED = 100, 20261102
DEVICE = torch.device("cpu")
CHUNK = 4096
EXAMPLES = {"HEaSC00432": "M1", "HEaSC00245": "M2", "B_n4_035": "A1",
            "HEaSC00413": "A2", "L_n4_026": "L1", "L_n4_010": "L2"}
GLOBAL_KEYS = ("num_atoms", "num_bonds", "avg_degree", "max_degree", "graph_density",
               "total_charge", "charge_std", "unique_bead_types")


def explain_fold(model, data: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """DeepExplainer on the fold's held-out graphs; background drawn from its fit rows."""
    import shap

    rng = np.random.default_rng(BACKGROUND_SEED)
    fit_x = data["x"]["fit"]
    index = rng.choice(len(fit_x), size=min(BACKGROUND_SIZE, len(fit_x)), replace=False)
    network = model.network  # (N, 1) output, as DeepExplainer expects
    explainer = shap.DeepExplainer(network, torch.from_numpy(fit_x[index]))
    x = torch.from_numpy(data["x"]["outer_validation"])
    raw = explainer.shap_values(x, check_additivity=False)
    values = np.asarray(raw[0] if isinstance(raw, list) else raw)
    if values.ndim == 3:
        values = values[:, :, 0]
    with torch.no_grad():
        prediction = network(x).numpy().reshape(-1)
    expected = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    additivity = np.abs(prediction - (expected + values.sum(axis=1))).max()
    return values, prediction, additivity


def coalition_values(model, g) -> np.ndarray:
    """Prediction for every coalition; index m has bead i present iff bit i of m is set."""
    n, e = g.num_nodes, g.edge_index.size(1)
    rep = model.make_node_representation(g.x, g.bead_type_id)
    bits = torch.arange(n, device=DEVICE)
    values = []
    for start in range(0, 2 ** n, CHUNK):
        m = torch.arange(start, min(start + CHUNK, 2 ** n), device=DEVICE)
        mask = ((m[:, None] >> bits) & 1).float()                      # [B, n]
        b = mask.size(0)
        node = (mask[:, :, None] * rep[None]).reshape(b * n, -1)
        src, dst = g.edge_index
        edge_dim = g.edge_attr.shape[-1] if g.edge_attr.dim() == 2 else 3
        edge_attr = (g.edge_attr.reshape(e, edge_dim)[None]
                     * (mask[:, src] * mask[:, dst])[:, :, None]).reshape(b * e, edge_dim)
        offsets = (torch.arange(b, device=DEVICE) * n)[:, None, None]
        edge_index = (g.edge_index[None] + offsets).permute(1, 0, 2).reshape(2, b * e)
        batch = torch.arange(b, device=DEVICE).repeat_interleave(n)
        globals_ = [getattr(g, k).reshape(-1).expand(b) for k in GLOBAL_KEYS]
        out = model.predict_from_node_representation(node, edge_index, edge_attr, batch, *globals_)
        values.append(out.reshape(-1).double().cpu())
    return torch.cat(values).numpy()


def exact_shapley(values: np.ndarray, n: int) -> np.ndarray:
    m = np.arange(2 ** n)
    size = np.array([bin(k).count("1") for k in m])
    weight = np.array([math.factorial(s) * math.factorial(n - s - 1) / math.factorial(n)
                       if s < n else 0.0 for s in range(n + 1)])
    phi = np.zeros(n)
    for i in range(n):
        without = m[(m >> i) & 1 == 0]
        phi[i] = np.sum(weight[size[without]] * (values[without | (1 << i)] - values[without]))
    return phi


def mlp():
    # S6.4.1 reports one common configuration selected by mean inner MAE.
    params = trials("mlp")[selected("mlp")]
    frames = []
    for fold, data in prepare_folds(table()).items():
        model, *_ = fit_model(params, fold, data)
        values, prediction, error = explain_fold(model, data)
        if error > 1e-4:
            raise ValueError(f"SHAP additivity error {error}")
        frame = pd.DataFrame(values, columns=FEATURES)
        frame.insert(0, "predicted_EE", prediction)
        frame.insert(0, "graph_group", data["ids"]["outer_validation"])
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def load_model(fold):
    model = network("edgeconv", trials("edgeconv")[selected("edgeconv", fold)])
    weights = ROOT / "checkpoints" / f"ec_mpnn_{fold}.pt"
    model.load_state_dict(torch.load(weights, weights_only=True, map_location=DEVICE))
    return model.eval()


def describe(graph):
    names = {v: k for k, v in VOCAB.items()}
    beads = [names[i] for i in graph.bead_type_id.tolist()]
    families = [name.lstrip("TS")[0] for name in beads]
    neighbors = [set() for _ in beads]
    for i, j in graph.edge_index.T.tolist():
        if i != j:
            neighbors[i].add(j)
    for i, (bead, family) in enumerate(zip(beads, families)):
        shell = sorted(families[j] for j in neighbors[i])
        motif = None
        if set([family] + shell) <= set("CNPX"):
            motif = f"{family}({','.join(shell)})"
        yield i, bead, len(shell), family if family in "CNPX" else None, motif


@torch.no_grad()
def explain_graphs(graphs, fold, examples=False):
    model = load_model(fold)
    for g in graphs:
        if examples and g.compound_id not in EXAMPLES:
            continue
        values = coalition_values(model, g)
        phi = exact_shapley(values, g.num_nodes)
        if abs(phi.sum() - (values[-1] - values[0])) > 1e-6:
            raise ValueError(g.compound_id)
        for i, bead, degree, family, motif in describe(g):
            yield dict(molecule_id=g.compound_id, node_index=i, bead_type=bead,
                       degree=degree, signed_attribution=phi[i], interaction_family=family,
                       interaction_family_motif=motif, baseline_EE=values[0], pred_EE=values[-1])


def ec_mpnn(mode, paths):
    graphs = raw_graphs()
    make = builder()
    rows = []
    for fold in range(1, 6):
        extra = [make.build_graph(p) for p in paths]
        parts = graph_fold(graphs, fold, extra)
        held = parts["outer_validation"]
        if mode in ("predict", "verify"):
            subset = extra if mode == "predict" else held
            model = load_model(fold)
            with torch.no_grad():
                for batch in GraphLoader(subset, batch_size=32):
                    pred = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch,
                                 batch.bead_type_id, *(getattr(batch, key) for key in GLOBAL_KEYS))
                    rows.extend(dict(molecule_id=name, fold=fold, predicted_EE=p)
                                for name, p in zip(batch.compound_id, pred.flatten().tolist(), strict=True))
        elif mode == "pairs":
            all_graphs = [g for part in parts.values() for g in part]
            rows.extend(explain_graphs(all_graphs, fold, True))
        else:
            rows.extend(explain_graphs(held, fold))
    df = pd.DataFrame(rows)
    if mode == "pairs":
        df = df.groupby(["molecule_id", "node_index", "bead_type"], as_index=False)[
            ["signed_attribution", "pred_EE", "baseline_EE"]].mean()
        df.insert(0, "label", df.molecule_id.map(EXAMPLES))
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["mlp", "beads", "pairs", "predict", "verify"])
    parser.add_argument("itp", type=Path, nargs="*")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if bool(args.itp) != (args.mode == "predict"):
        parser.error("Supply one or more ITP paths only for predict")
    torch.set_num_threads(1)
    result = mlp() if args.mode == "mlp" else ec_mpnn(args.mode, args.itp)
    args.output.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output / f"{args.mode}.csv", index=False)
