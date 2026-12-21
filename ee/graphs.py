"""Construct Martini graphs from ITP files and identify exact graph duplicates."""
from __future__ import annotations
from pathlib import Path
import re
import numpy as np
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple
import networkx as nx


def parse_itp(content: str) -> Dict:

    atoms = []
    atoms_section = re.search(r'\[ atoms \](.*?)(?=\[|\Z)', content, re.DOTALL)
    if atoms_section:
        for line in atoms_section.group(1).strip().split('\n'):
            line = line.strip()
            if line and not line.startswith(';'):
                parts = line.split()
                if len(parts) < 8:
                    raise ValueError(f"Expected eight atom fields in {line!r}")
                else:
                    atoms.append({
                        'nr': int(parts[0]),
                        'type': parts[1],
                        'charge': float(parts[6]),
                        'mass': float(parts[7])
                    })

    bonds = []
    bonds_section = re.search(r'\[ bonds \](.*?)(?=\[|\Z)', content, re.DOTALL)
    if bonds_section:
        for line in bonds_section.group(1).strip().split('\n'):
            line = line.strip()
            if line and not line.startswith(';'):
                parts = line.split()
                if len(parts) < 5:
                    raise ValueError(f"Expected five bond fields in {line!r}")
                else:
                    bonds.append({
                        'ai': int(parts[0]),
                        'aj': int(parts[1]),
                        'funct': int(parts[2]),
                        'b0': float(parts[3]),
                        'k': float(parts[4])
                    })

    return {'atoms': atoms, 'bonds': bonds}


def parse_nbfix_table(filepath: str) -> Dict[str, Tuple[float, float]]:
    nbfix_map = {}

    with open(filepath, 'r') as f:
        for line in f.readlines()[1:]:
            line = line.strip()
            if not line or line.startswith('NBFIX'):
                continue

            parts = line.split()
            if len(parts) >= 4 and parts[0] == parts[1]:
                try:
                    nbfix_map[parts[0]] = (float(parts[2]), float(parts[3]))
                except (ValueError, IndexError):
                    continue

    return nbfix_map


class MolecularGraphBuilder:
    def __init__(self, nbfix_map, bead_type_to_id):
        self.nbfix_map = nbfix_map
        self.bead_type_to_id = bead_type_to_id

    def get_bead_features(self, bead_type: str, charge: float, mass: float) -> np.ndarray:
        epsilon, sigma = self.nbfix_map[bead_type]
        return np.array([epsilon, sigma, mass, charge])

    def build_graph(self, itp_path, content=None):
        compound_id = Path(itp_path).stem
        data = parse_itp(Path(itp_path).read_text() if content is None else content)
        atoms = data['atoms']
        bonds = data['bonds']

        if not atoms:
            raise ValueError(f"No atoms in {itp_path}")
        if [atom["nr"] for atom in atoms] != list(range(1, len(atoms) + 1)):
            raise ValueError(f"Expected consecutive atom IDs starting at 1 in {itp_path}")
        node_features = []
        bead_type_ids = []

        for atom in atoms:
            features = self.get_bead_features(atom['type'], atom['charge'], atom['mass'])
            node_features.append(features)
            bead_id = self.bead_type_to_id.get(atom['type'])
            if bead_id is None:
                raise ValueError(f"Unknown bead {atom['type']} in {compound_id}")
            bead_type_ids.append(bead_id)

        node_features = np.array(node_features, dtype=np.float32)

        edge_indices = []
        edge_features = []

        for bond in bonds:
            idx_i = bond['ai'] - 1
            idx_j = bond['aj'] - 1

            if not (0 <= idx_i < len(atoms) and 0 <= idx_j < len(atoms)):
                raise ValueError(f"Out-of-range bond index in {itp_path}")
            edge_indices.append([idx_i, idx_j])
            edge_indices.append([idx_j, idx_i])

            edge_feat = np.array([bond['b0'], bond['k'], float(bond['funct'])], dtype=np.float32)
            edge_features.append(edge_feat)
            edge_features.append(edge_feat)

        if len(edge_indices) == 0:
            edge_indices = np.array([[], []], dtype=np.int64).reshape(2, 0)
            edge_features = np.array([], dtype=np.float32).reshape(0, 3)
        else:
            edge_indices = np.array(edge_indices, dtype=np.int64).T
            edge_features = np.array(edge_features, dtype=np.float32)

        degrees = np.zeros(len(atoms), dtype=np.float32)
        if len(edge_indices) > 0:
            for edge in edge_indices.T:
                degrees[edge[0]] += 1.0

        node_features = np.column_stack([node_features, degrees])

        num_atoms = len(atoms)
        num_bonds = len(bonds)
        avg_degree = np.mean(degrees) if len(degrees) > 0 else 0.0
        max_degree = np.max(degrees) if len(degrees) > 0 else 0.0
        graph_density = (2 * num_bonds) / (num_atoms * (num_atoms - 1)) if num_atoms > 1 else 0.0

        charges = [atom['charge'] for atom in atoms]
        total_charge = sum(charges)
        charge_std = np.std(charges) if len(charges) > 0 else 0.0

        unique_bead_types = len(set(atom['type'] for atom in atoms))

        data = Data(
            x=torch.tensor(node_features, dtype=torch.float32),
            bead_type_id=torch.tensor(bead_type_ids, dtype=torch.long),
            edge_index=torch.tensor(edge_indices, dtype=torch.long),
            edge_attr=torch.tensor(edge_features, dtype=torch.float32),
            num_atoms=torch.tensor([num_atoms], dtype=torch.float32),
            num_bonds=torch.tensor([num_bonds], dtype=torch.float32),
            avg_degree=torch.tensor([avg_degree], dtype=torch.float32),
            max_degree=torch.tensor([max_degree], dtype=torch.float32),
            graph_density=torch.tensor([graph_density], dtype=torch.float32),
            total_charge=torch.tensor([total_charge], dtype=torch.float32),
            charge_std=torch.tensor([charge_std], dtype=torch.float32),
            unique_bead_types=torch.tensor([unique_bead_types], dtype=torch.float32),
            compound_id=compound_id
        )

        return data


def _float32_hex(values: torch.Tensor) -> str:
    """Return a platform-stable exact representation of float32 values."""
    array = np.asarray(values.detach().cpu(), dtype="<f4")
    return array.tobytes().hex()


def to_labelled_networkx(graph) -> nx.Graph:
    """Convert an unnormalised PyG graph to the exact labelled graph we group."""
    result = nx.Graph()
    node_features = graph.x.detach().cpu()
    bead_ids = graph.bead_type_id.detach().cpu()

    for node_index in range(node_features.shape[0]):
        label = f"{int(bead_ids[node_index])}|{_float32_hex(node_features[node_index])}"
        result.add_node(node_index, label=label)

    edge_index = graph.edge_index.detach().cpu().numpy()
    edge_attr = graph.edge_attr.detach().cpu()
    seen = set()
    for edge_position in range(edge_index.shape[1]):
        source = int(edge_index[0, edge_position])
        target = int(edge_index[1, edge_position])
        label = _float32_hex(edge_attr[edge_position])
        key = (min(source, target), max(source, target), label)
        if key in seen:
            continue
        seen.add(key)
        result.add_edge(source, target, label=label)

    return result


def assign_exact_graph_groups(graphs: Sequence) -> Dict[str, List]:
    """Assign stable group IDs to exactly isomorphic GNN input graphs.

    The returned mapping is ``group_id -> graphs``. Each input graph also gets
    ``graph_group_id`` (string), ``graph_group_index`` (integer tensor),
    ``graph_group_size`` (integer tensor), and ``sample_weight`` (float tensor).
    """
    buckets = defaultdict(list)
    nx_graphs = {}

    for graph in graphs:
        compound = str(graph.compound_id)
        nx_graph = to_labelled_networkx(graph)
        wl_hash = nx.weisfeiler_lehman_graph_hash(
            nx_graph, node_attr="label", edge_attr="label", iterations=8
        )
        key = (nx_graph.number_of_nodes(), nx_graph.number_of_edges(), wl_hash)
        buckets[key].append(graph)
        nx_graphs[compound] = nx_graph

    node_match = nx.algorithms.isomorphism.categorical_node_match("label", None)
    edge_match = nx.algorithms.isomorphism.categorical_edge_match("label", None)
    exact_groups = []

    for candidates in buckets.values():
        bucket_groups = []
        for graph in sorted(candidates, key=lambda item: str(item.compound_id)):
            candidate_nx = nx_graphs[str(graph.compound_id)]
            for existing in bucket_groups:
                representative_nx = nx_graphs[str(existing[0].compound_id)]
                if nx.is_isomorphic(
                    candidate_nx,
                    representative_nx,
                    node_match=node_match,
                    edge_match=edge_match,
                ):
                    existing.append(graph)
                    break
            else:
                bucket_groups.append([graph])
        exact_groups.extend(bucket_groups)

    exact_groups.sort(key=lambda group: min(str(graph.compound_id) for graph in group))
    grouped = {}
    for group_index, members in enumerate(exact_groups, start=1):
        group_id = f"graph_group_{group_index:05d}"
        group_size = len(members)
        for graph in members:
            graph.graph_group_id = group_id
            graph.graph_group_index = torch.tensor([group_index - 1], dtype=torch.long)
            graph.graph_group_size = torch.tensor([group_size], dtype=torch.long)
            graph.sample_weight = torch.tensor([1.0 / group_size], dtype=torch.float32)
        grouped[group_id] = members

    return grouped


def _fit_scaler(features, label):
    """Fit a StandardScaler and patch zero-variance columns."""
    scaler = StandardScaler()
    scaler.fit(features)
    zero_var = np.where(scaler.scale_ == 0)[0]
    if len(zero_var) > 0:
        print(f"  Warning: zero-variance {label} feature columns (indices): {zero_var.tolist()}")
        scaler.scale_[zero_var] = 1.0
        scaler.mean_[zero_var]  = 0.0
    return scaler


def get_graph_level_feats(graphs):
    return np.array([[
        g.num_atoms.item(),
        g.num_bonds.item(),
        g.avg_degree.item(),
        g.max_degree.item(),
        g.graph_density.item(),
        g.total_charge.item(),
        g.charge_std.item(),
        g.unique_bead_types.item()
    ] for g in graphs], dtype=np.float32)


def apply_graph_scaler(graphs, scaler):
    feats  = get_graph_level_feats(graphs)
    normed = scaler.transform(feats)
    for g, row in zip(graphs, normed):
        g.num_atoms         = torch.tensor([row[0]], dtype=torch.float32)
        g.num_bonds         = torch.tensor([row[1]], dtype=torch.float32)
        g.avg_degree        = torch.tensor([row[2]], dtype=torch.float32)
        g.max_degree        = torch.tensor([row[3]], dtype=torch.float32)
        g.graph_density     = torch.tensor([row[4]], dtype=torch.float32)
        g.total_charge      = torch.tensor([row[5]], dtype=torch.float32)
        g.charge_std        = torch.tensor([row[6]], dtype=torch.float32)
        g.unique_bead_types = torch.tensor([row[7]], dtype=torch.float32)


def normalize_features(train_graphs, extra_graphs_lists):
    """Fit scalers on train_graphs, then apply to train + all extra lists."""
    all_graphs = list(train_graphs)
    for gl in extra_graphs_lists:
        all_graphs.extend(gl)

    node_scaler = _fit_scaler(
        np.vstack([g.x.numpy() for g in train_graphs]), "node")
    for g in all_graphs:
        g.x = torch.tensor(
            node_scaler.transform(g.x.numpy()), dtype=torch.float32)

    edge_scaler = _fit_scaler(
        np.vstack([g.edge_attr.numpy() for g in train_graphs
                   if g.edge_attr.shape[0] > 0]), "edge")
    for g in all_graphs:
        if g.edge_attr.shape[0] > 0:
            g.edge_attr = torch.tensor(
                edge_scaler.transform(g.edge_attr.numpy()), dtype=torch.float32)

    graph_scaler = _fit_scaler(get_graph_level_feats(train_graphs), "graph-level")
    for gl in [train_graphs] + extra_graphs_lists:
        apply_graph_scaler(gl, graph_scaler)

    return node_scaler, edge_scaler, graph_scaler


def descriptors(graph, vocabulary):
    """Table S1. Count D and Q beads by size only."""
    lookup = {v: k for k, v in vocabulary.items()}
    names = [lookup[i] for i in graph.bead_type_id.tolist()]
    network = nx.Graph()
    network.add_nodes_from(range(len(names)))
    network.add_edges_from(graph.edge_index.T.tolist())
    degree = np.array([network.degree(i) for i in range(len(names))])
    ring = bool(nx.cycle_basis(network))
    branch = bool(degree.max() > 2)
    row = dict(pure_linear=int(not ring and not branch), pure_branched=int(not ring and branch),
               cyclic=int(ring), graph_density_calc=nx.density(network),
               avg_degree_graph=degree.mean(), max_degree_graph=degree.max(),
               number_of_unique_bead=len(set(names)), n_beads=len(names),
               n_bond=network.number_of_edges())
    for position, mask in [("internal", degree >= 2), ("terminal", degree <= 1)]:
        counts = dict.fromkeys("CPNXRST", 0)
        for i in np.flatnonzero(mask):
            name = names[i]
            small = name[0] in "ST"
            counts[name[0] if small else "R"] += 1
            family = name[int(small)]
            if family in "CPNX":
                counts[family] += 1
        row.update({f"{position}_{key}": value for key, value in counts.items()})
    return row
