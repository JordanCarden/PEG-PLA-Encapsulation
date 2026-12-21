"""Refit selected trials or repeat the complete inner-validation search."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import copy
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.loader import DataLoader as GraphLoader
from scipy.special import expit, logit
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from .data import (DATA, RESULTS, SEED, VOCAB, FEATURES, prepare_folds, table,
                   raw_graphs, graph_fold)
from .models import EncapsulationANN, EncapsulationGNN, hidden_layers, CONV_TYPES

MAX_EPOCHS, PATIENCE = 500, 30
LOGIT_EPS = 1e-3
MODELS = (*CONV_TYPES, "mlp", "rf", "ridge")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build(model: str, params: dict, fold: int):
    if model == "ridge":
        return TransformedTargetRegressor(
            regressor=Ridge(alpha=float(params["alpha"])),
            func=lambda y: logit(np.clip(y, LOGIT_EPS, 1 - LOGIT_EPS)), inverse_func=expit,
            check_inverse=False)
    depth = int(params["max_depth"])
    return RandomForestRegressor(
        n_estimators=int(params["n_estimators"]), max_depth=None if depth == 0 else depth,
        min_samples_split=int(params["min_samples_split"]), min_samples_leaf=int(params["min_samples_leaf"]),
        max_features=float(params["max_features"]), bootstrap=bool(params["bootstrap"]),
        random_state=SEED + fold, n_jobs=1)


def fit_model(params: dict, fold: int, data: dict) -> tuple[EncapsulationANN, float, int, float]:
    """Train on the fold's fit rows, early-stop on its early_stopping rows; returns the best-epoch model."""
    torch.set_num_threads(1)  # one fit per process; also keeps CPU results deterministic
    set_seed(SEED + fold)
    model = EncapsulationANN(len(FEATURES), hidden_layers(params), float(params["dropout"]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(params["learning_rate"]),
                                  weight_decay=float(params["weight_decay"]))
    loader = DataLoader(TensorDataset(torch.from_numpy(data["x"]["fit"]), torch.from_numpy(data["y"]["fit"])),
                        batch_size=int(params["batch_size"]), shuffle=True)
    x_val, y_val = torch.from_numpy(data["x"]["early_stopping"]), torch.from_numpy(data["y"]["early_stopping"])
    best_mae, best_state, best_epoch, stale = np.inf, None, 0, 0
    start = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for features, target in loader:
            optimizer.zero_grad()
            nn.functional.mse_loss(model(features), target).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            mae = (model(x_val) - y_val).abs().mean().item()
        if mae < best_mae - 1e-7:
            best_mae, best_state, best_epoch, stale = mae, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    seconds = time.perf_counter() - start
    model.load_state_dict(best_state)
    model.eval()
    return model, best_mae, best_epoch, seconds


def compute_metrics(y, pred):
    return {"mae": np.mean(np.abs(y - pred))}


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch,
                   batch.bead_type_id, batch.num_atoms, batch.num_bonds,
                   batch.avg_degree, batch.max_degree, batch.graph_density,
                   batch.total_charge, batch.charge_std, batch.unique_bead_types)

        loss = criterion(out.squeeze(), batch.y.squeeze())
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def validate(model, loader, device):
    """Return (metrics, preds, targets, compound_ids).

    compound_ids is aligned with preds/targets when each batch exposes
    ``compound_id`` (list of str, same length as preds); otherwise None.
    """
    model.eval()
    all_preds, all_targets, all_ids = [], [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch,
                       batch.bead_type_id, batch.num_atoms, batch.num_bonds,
                       batch.avg_degree, batch.max_degree, batch.graph_density,
                       batch.total_charge, batch.charge_std, batch.unique_bead_types)
            all_preds.append(out.cpu().numpy())
            all_targets.append(batch.y.cpu().numpy())
            cid = getattr(batch, "compound_id", None)
            if cid is not None:
                if isinstance(cid, str):
                    all_ids.append(cid)
                else:
                    all_ids.extend(list(cid))

    all_preds = np.concatenate(all_preds).flatten()
    all_targets = np.concatenate(all_targets).flatten()
    compound_ids = all_ids if len(all_ids) == len(all_preds) else None
    return compute_metrics(all_targets, all_preds), all_preds, all_targets, compound_ids


def nested_train(model, fit_loader, early_loader, device, config):
    def weighted_mse_loss(pred, target, group_weight=None):
        base_weights = 1.0 + 2.5 * target
        error_magnitude = torch.abs(pred - target)
        error_penalty = 1.0 + 0.5 * torch.clamp(error_magnitude - 0.2, min=0.0)
        weights = base_weights * error_penalty
        return torch.mean(weights * (pred - target) ** 2)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )
    best_mae, best_epoch, best_state = float("inf"), None, None
    patience_counter = 0
    for epoch in range(1000):
        train_epoch(model, fit_loader, optimizer, weighted_mse_loss, device)
        early_metrics, _, _, _ = validate(model, early_loader, device)
        scheduler.step(early_metrics["mae"])
        if early_metrics["mae"] < best_mae:
            best_mae = float(early_metrics["mae"])
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        elif epoch >= 50:
            patience_counter += 1
            if patience_counter >= 100:
                break
    model.load_state_dict(best_state)
    return best_epoch, best_mae


def trials(model):
    kind = "gnn" if model in CONV_TYPES else "mlp" if model == "mlp" else "linear_forest"
    frame = pd.read_csv(DATA / f"{kind}_trials.csv")
    if "model" in frame:
        frame = frame[frame.model == model].drop(columns="model")
    return frame.dropna(axis=1, how="all").set_index("trial").to_dict("index")


def selected(model, fold=None):
    v = pd.read_csv(RESULTS / "validation.csv")
    v = v[v.model == model]
    if fold is None:  # single configuration for SI S6.4.1
        return int(v.groupby("trial").inner_val_MAE.mean().idxmin())
    return int(v[v.fold == fold].set_index("trial").inner_val_MAE.idxmin())


def network(model, params):
    keys = ["num_layers", "hidden_dim", "dropout", "embedding_dim", "pooling"]
    return EncapsulationGNN(conv_type=model, num_bead_types=len(VOCAB),
                            **{key: params[key] for key in keys})


def fit(model, params, fold, data, device, score):
    if model in CONV_TYPES:
        set_seed(SEED + fold)
        net = network(model, params).to(device)
        def loader(role):
            return GraphLoader(data[role], batch_size=params["batch_size"], shuffle=role == "fit")
        fit_set, early, outer = map(loader, ["fit", "early_stopping", "outer_validation"])
        _, mae = nested_train(net, fit_set, early, device, params)
        pred = validate(net, outer, device)[1] if score else None
    elif model == "mlp":
        net, mae, _, _ = fit_model(params, fold, data)
        with torch.no_grad():
            pred = net(torch.from_numpy(data["x"]["outer_validation"])).numpy() if score else None
    else:
        x, y = data["x"], data["y"]
        net = build(model, params, fold).fit(x["fit"], y["fit"])
        mae = np.abs(net.predict(x["early_stopping"]).clip(0, 1) - y["early_stopping"]).mean()
        pred = net.predict(x["outer_validation"]).clip(0, 1) if score else None
    return mae, pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--search", action="store_true", help="Repeat all 120 trials in each fold")
    parser.add_argument("--fold", type=int, choices=range(1, 6))
    parser.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(1)
    model = args.model
    configs = trials(model)
    graphs = raw_graphs() if model in CONV_TYPES else None
    args.output.mkdir(exist_ok=True, parents=True)
    for fold, desc in prepare_folds(table()).items():
        if args.fold and fold != args.fold:
            continue
        data = graph_fold(graphs, fold) if graphs else desc
        if args.search:
            scores = {i: fit(model, cfg, fold, data, device, False)[0] for i, cfg in configs.items()}
            pd.Series(scores, name="inner_val_MAE").to_csv(
                args.output / f"{model}_{fold}_validation.csv", index_label="trial")
            choice = min(scores, key=scores.get)
        else:
            choice = selected(model, fold)
        mae, pred = fit(model, configs[choice], fold, data, device, True)
        out = pd.DataFrame({"graph_group": desc["ids"]["outer_validation"], "fold": fold,
                            "trial": choice, "predicted_EE": pred})
        print(model, fold, choice, "inner MAE", mae)
        out.to_csv(args.output / f"{model}_{fold}.csv", index=False)


if __name__ == "__main__":
    main()
