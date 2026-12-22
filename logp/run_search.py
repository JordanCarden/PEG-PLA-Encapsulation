"""Validation-based hyperparameter search for one EC-MPNN logP predictor."""
from pathlib import Path
import copy
import json
import statistics
import sys
import time
import tempfile
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
OUT = BASE / "runs"
sys.path.insert(0, str(BASE / "src"))
from build_graphs import MolecularGraphBuilder
from gnn_model import EncapsulationGNN
from parse_itp import parse_nbfix_table
from train import normalize_features, set_seed, train_epoch, validate

BASE_CONFIG = json.loads((BASE / "config.json").read_text())["config"]
# Keep the original validation-MAE checkpoint rule and EC-MPNN architecture.
CANDIDATES = {
    "dropout_0p10": dict(BASE_CONFIG, dropout=0.10),
    "dropout_0p15": dict(BASE_CONFIG, dropout=0.15),
    "compact_mae": dict(BASE_CONFIG, hidden_dim=96, num_layers=2, dropout=0.15),
    "huber_loss": dict(BASE_CONFIG, loss="huber", huber_delta=1.0),
}
SEED = 121
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PATIENCE = 40
MAX_EPOCHS = 180

def make_model(config):
    fields = ("node_dim", "edge_dim", "hidden_dim", "num_layers",
              "dropout", "num_bead_types", "embedding_dim")
    return EncapsulationGNN(**{key: config[key] for key in fields}).to(DEVICE)

def prepare():
    data = pd.read_csv(BASE / "training_all_1200_groups.csv")
    assert len(data) == 1200 and data.graph_group.is_unique
    mapping = json.loads((BASE / "results/final_single_GNN/bead_type_to_id.json").read_text())
    nbfix = parse_nbfix_table(str(ROOT / "data/NBFIX_table"))
    with tempfile.TemporaryDirectory() as temporary:
        with ZipFile(ROOT / "data/molecules.zip") as structures:
            for compound in data.compound:
                folder = Path(temporary) / compound
                folder.mkdir()
                filename = f"{compound}.itp"
                (folder / filename).write_bytes(structures.read(filename))
        builder = MolecularGraphBuilder(nbfix, data_dir=temporary, bead_type_to_id=mapping)
        graphs = builder.build_dataset(data)
    assert len(graphs) == 1200
    graph_by_compound = {g.compound_id: g for g in graphs}
    assert len(graph_by_compound) == 1200
    for row in data.itertuples():
        assert np.isclose(graph_by_compound[row.compound].y.item(), row.logP, atol=1e-6)
    return data, graph_by_compound, mapping

def fold_graphs(fold, graphs):
    folder = BASE / "fixed_original_folds" / f"fold_{fold}"
    sets = []
    for role, count in (("train", 840), ("validation", 120), ("test", 240)):
        table = pd.read_csv(folder / f"{role}.csv")
        assert len(table) == count
        sets.append([graphs[key].clone() for key in table.compound])
    assert len({g.compound_id for part in sets for g in part}) == 1200
    scalers = normalize_features(sets[0], sets[1:])
    return sets, scalers

def fit_candidate(config, train, val, path):
    set_seed(SEED)
    model = make_model(config)
    loader = DataLoader(train, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val, batch_size=config["batch_size"], shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    criterion = (torch.nn.HuberLoss(delta=config["huber_delta"]) if config.get("loss") == "huber" else torch.nn.MSELoss())
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)
    best = np.inf
    history = []
    start = time.monotonic()
    for epoch in range(1, MAX_EPOCHS + 1):
        loss = train_epoch(model, loader, optimizer, criterion, DEVICE)
        metrics, _, _, _ = validate(model, val_loader, DEVICE)
        value = metrics["mae"]
        assert np.isfinite(value)
        scheduler.step(value)
        history.append({"epoch": epoch, "train_loss": loss, **metrics})
        if value < best:
            best = value
            best_epoch = epoch
            best_metrics = metrics
            torch.save(model.state_dict(), path / "model.pth")
        if epoch % 20 == 0:
            print(f"  epoch {epoch}, val MAE {value:.4f}, best {best:.4f}, elapsed {time.monotonic()-start:.1f}s", flush=True)
        if epoch >= 50 and epoch - best_epoch >= PATIENCE:
            break
    pd.DataFrame(history).to_csv(path / "history.csv", index=False)
    result = dict(best_epoch=best_epoch, epochs_run=epoch, validation_MSE=best_metrics["mse"],
                  validation_MAE=best, validation_R2=best_metrics["r2"])
    (path / "validation.json").write_text(json.dumps(result, indent=2))
    return result

def evaluate(config, test, path, fold, data):
    model = make_model(config)
    model.load_state_dict(torch.load(path / "model.pth", map_location=DEVICE))
    metrics, prediction, target, ids = validate(
        model, DataLoader(test, batch_size=config["batch_size"], shuffle=False), DEVICE)
    rows = pd.DataFrame({"compound": ids, "target": target, "predicted": prediction, "fold": fold})
    rows = rows.merge(data[["compound", "graph_group", "n_members"]], on="compound", validate="one_to_one")
    assert len(rows) == 240
    rows.to_csv(path / "test_predictions.csv", index=False)
    return rows, metrics

def pooled(rows):
    e = rows.target - rows.predicted
    return dict(OOF_MAE=float(e.abs().mean()), OOF_RMSE=float(np.sqrt((e**2).mean())),
                OOF_R2=float(1-(e**2).sum()/((rows.target-rows.target.mean())**2).sum()))

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, choices=range(1, 6))
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    print("Device", DEVICE, flush=True)
    data, raw_graphs, bead_mapping = prepare()
    for config in CANDIDATES.values():
        config["num_bead_types"] = len(bead_mapping)
        config["max_epochs"] = MAX_EPOCHS
        config["early_stopping_patience"] = PATIENCE
        config["checkpoint_metric"] = "validation MAE"
    (OUT / "search_plan.json").write_text(json.dumps({
        "candidates": CANDIDATES, "seed": SEED, "device": str(DEVICE),
        "selection": "minimum mean inner-validation MAE across five fixed folds",
        "data": "v7, 1200 graph groups, fixed 840/120/240 splits",
        "evaluation": "all test predictions scored only after selection frozen",
    }, indent=2))
    validation = []
    folds_to_train = [] if args.finalize else ([args.fold] if args.fold else range(1, 6))
    for fold in folds_to_train:
        sets, _ = fold_graphs(fold, raw_graphs)
        for name, config in CANDIDATES.items():
            path = OUT / name / f"fold_{fold}"
            path.mkdir(parents=True, exist_ok=True)
            (path / "config.json").write_text(json.dumps({"config": config}, indent=2))
            print(f"TRAIN fold {fold}: {name}", flush=True)
            if (path / "validation.json").exists():
                result = json.loads((path / "validation.json").read_text())
            else:
                result = fit_candidate(config, sets[0], sets[1], path)
            validation.append({"candidate": name, "fold": fold, **result})
            print(f"DONE fold {fold} {name}: {result}", flush=True)
    if args.fold:
        return
    validation = []
    for fold in range(1, 6):
        for name in CANDIDATES:
            path = OUT / name / f"fold_{fold}" / "validation.json"
            validation.append({"candidate": name, "fold": fold, **json.loads(path.read_text())})
    validation = pd.DataFrame(validation)
    validation.to_csv(OUT / "validation_search.csv", index=False)
    ranking = validation.groupby("candidate").validation_MAE.mean().sort_values()
    selected = ranking.index[0]
    (OUT / "selection.json").write_text(json.dumps({
        "selected": selected, "mean_validation_MAE": float(ranking.iloc[0]),
        "criterion": "minimum mean validation MAE", "single_model": True}, indent=2))
    print("SELECTED", selected, ranking.to_dict(), flush=True)
    predictions = {name: [] for name in CANDIDATES}
    for fold in range(1, 6):
        sets, _ = fold_graphs(fold, raw_graphs)
        for name, config in CANDIDATES.items():
            path = OUT / name / f"fold_{fold}"
            rows, metrics = evaluate(config, sets[2], path, fold, data)
            predictions[name].append(rows)
    comparison = []
    for name in CANDIDATES:
        rows = pd.concat(predictions[name], ignore_index=True)
        assert len(rows) == 1200 and rows.graph_group.is_unique
        rows.to_csv(OUT / name / "out_of_fold_graph_predictions.csv", index=False)
        comparison.append(dict(candidate=name, mean_validation_MAE=ranking[name], **pooled(rows)))
        if name == selected:
            rows.to_csv(OUT / "out_of_fold_graph_predictions.csv", index=False)
    table = pd.DataFrame(comparison).sort_values("mean_validation_MAE")
    table.to_csv(OUT / "comparison.csv", index=False)
    print(table.to_string(index=False), flush=True)
    result = table.iloc[0].to_dict()
    (OUT / "summary.json").write_text(json.dumps(result, indent=2))
    # Fit a single deployment checkpoint to all 1200 graph groups.
    final = OUT / "final_single_GNN"
    final.mkdir(exist_ok=True)
    config = CANDIDATES[selected].copy()
    epochs = int(statistics.median(validation.loc[validation.candidate == selected, "best_epoch"]))
    config["max_epochs"] = epochs
    (final / "config.json").write_text(json.dumps({"config": config}, indent=2))
    train = [raw_graphs[key].clone() for key in data.compound]
    scalers = normalize_features(train, [])
    set_seed(SEED)
    model = make_model(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)
    loader = DataLoader(train, batch_size=config["batch_size"], shuffle=True)
    criterion = (torch.nn.HuberLoss(delta=config["huber_delta"]) if config.get("loss") == "huber" else torch.nn.MSELoss())
    print(f"Final all-1200 fit, {selected}, {epochs} epochs", flush=True)
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, loader, optimizer, criterion, DEVICE)
        scheduler.step(loss)
    torch.save(model.state_dict(), final / "model.pth")
    for name, scaler in zip(("node", "edge", "graph"), scalers):
        joblib.dump(scaler, final / f"{name}_scaler.pkl")
    (final / "bead_type_to_id.json").write_text(json.dumps(bead_mapping, indent=2))
    (final / "provenance.json").write_text(json.dumps({
        "candidate": selected, "epochs": epochs, "n_graph_groups": 1200,
        "selection": "mean validation MAE; median validation-selected epoch",
        "single_model": True, "ensemble": False,
    }, indent=2))
    print("COMPLETE", flush=True)

if __name__ == "__main__":
    main()
