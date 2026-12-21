import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (GATConv, GCNConv, GINEConv, MessagePassing, global_add_pool,
                                global_mean_pool)
from torch_geometric.utils import add_self_loops

# Message-passing layer used inside EncapsulationGNN. Everything else in the
# model (bead embedding, residuals, pooling, global features, head) is shared,
# so architectures can be compared by swapping only this layer.
#   edgeconv: custom edge-conditioned MPNN layer (EC-MPNN, the original model)
#   gcn:      GCNConv, edge-blind baseline (cannot use multi-dimensional edges)
#   gat:      GATConv with edge features in the attention scores
#   gine:     GINEConv, GIN with edge features

CONV_TYPES = ("edgeconv", "gcn", "gat", "gine")
POOLINGS = {"add": global_add_pool, "mean": global_mean_pool}


class Identity(nn.Module):
    def forward(self, x):
        return x


class EdgeConv(MessagePassing):
    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int):
        super(EdgeConv, self).__init__(aggr='add', flow='source_to_target')
        self.input_node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim

        if node_dim != hidden_dim:
            self.node_mlp = nn.Sequential(
                nn.Linear(node_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
        else:
            self.node_mlp = Identity()

        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.message_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.update_mlp = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, x, edge_index, edge_attr):
        num_nodes = x.size(0)
        if edge_attr.size(0) == 0:
            edge_index = torch.empty((2, 0), dtype=torch.long, device=x.device)
            edge_attr = torch.zeros((0, self.edge_dim), dtype=torch.float32, device=x.device)
        # Always add self-loops. A batch of only single-bead molecules has no bonds, but each
        # bead must still get its self-loop message, exactly as it does inside a mixed batch;
        # otherwise a molecule's prediction depends on what else is in its batch.
        edge_index, edge_attr = add_self_loops(
            edge_index, edge_attr, num_nodes=num_nodes, fill_value=0.0
        )

        x_transformed = self.node_mlp(x)
        if edge_attr.size(0) > 0:
            edge_attr_transformed = self.edge_mlp(edge_attr)
        else:
            edge_attr_transformed = edge_attr

        out = self.propagate(edge_index, x=x_transformed, edge_attr=edge_attr_transformed,
                            transformed_x=x_transformed, original_edge_attr=edge_attr)

        return out

    def message(self, x_i, x_j, edge_attr, original_edge_attr):
        msg_input = torch.cat([x_j, x_i, original_edge_attr], dim=-1)
        msg = self.message_mlp(msg_input)
        return msg

    def update(self, aggr_out, transformed_x):
        update_input = torch.cat([transformed_x, aggr_out], dim=-1)
        out = self.update_mlp(update_input)
        return out


class EncapsulationGNN(nn.Module):
    def __init__(self,
                 node_dim: int = 5,
                 edge_dim: int = 3,
                 hidden_dim: int = 128,
                 num_layers: int = 3,
                 dropout: float = 0.2,
                 num_bead_types: int = 100,
                 embedding_dim: int = 32,
                 conv_type="edgeconv", pooling="add"):
        super(EncapsulationGNN, self).__init__()

        self.conv_type = conv_type.lower()
        if self.conv_type not in CONV_TYPES:
            raise ValueError(f"Unknown conv_type {conv_type!r}; choose {list(CONV_TYPES)}")
        if pooling not in POOLINGS:
            raise ValueError(f"Unknown pooling {pooling!r}; choose {list(POOLINGS)}")
        self.pooling = pooling
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.bead_type_embedding = nn.Embedding(num_bead_types, embedding_dim)
        self.input_proj = nn.Linear(node_dim + embedding_dim, hidden_dim)

        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(self._make_conv(hidden_dim, edge_dim))

        self.batch_norms = nn.ModuleList()
        for _ in range(num_layers):
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

        self.dropout = nn.Dropout(dropout)
        self.graph_feat_proj = nn.Linear(8, hidden_dim // 2)

        head_input_dim = hidden_dim + hidden_dim // 2

        self.regression_head = nn.Sequential(
            nn.Linear(head_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 4, 1)
        )

    def _make_conv(self, hidden_dim: int, edge_dim: int) -> nn.Module:
        if self.conv_type == "edgeconv":
            return EdgeConv(hidden_dim, edge_dim, hidden_dim)
        if self.conv_type == "gcn":
            return GCNConv(hidden_dim, hidden_dim)
        if self.conv_type == "gat":
            heads = 4
            if hidden_dim % heads:
                raise ValueError(f"hidden_dim={hidden_dim} must be divisible by {heads} GAT heads")
            return GATConv(hidden_dim, hidden_dim // heads, heads=heads, concat=True,
                           edge_dim=edge_dim)
        # gine
        mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        return GINEConv(mlp, train_eps=True, edge_dim=edge_dim)

    def _apply_conv(self, conv, x, edge_index, edge_attr, batch=None, bead_type_id=None):
        if self.conv_type == "gcn":
            return conv(x, edge_index)
        return conv(x, edge_index, edge_attr)

    def make_node_representation(self, x, bead_type_id):
        bead_emb = self.bead_type_embedding(bead_type_id)
        x = torch.cat([x, bead_emb], dim=-1)
        return x

    def message_passing_embedding(self, node_representation, edge_index, edge_attr, batch,
                                  bead_type_id=None):
        """Graph embedding after message passing/pooling and before global features."""
        x = self.input_proj(node_representation)
        for i, (conv, bn) in enumerate(zip(self.convs, self.batch_norms)):
            if i > 0:
                x_residual = x
            x = self._apply_conv(conv, x, edge_index, edge_attr, batch, bead_type_id)
            x = bn(x)
            x = F.relu(x)
            x = self.dropout(x)
            if i > 0:
                x = x + x_residual

        return POOLINGS[self.pooling](x, batch)

    @staticmethod
    def stack_global_features(reference, num_atoms=None, num_bonds=None,
                              avg_degree=None, max_degree=None, graph_density=None,
                              total_charge=None, charge_std=None,
                              unique_bead_types=None):
        values = (num_atoms, num_bonds, avg_degree, max_degree, graph_density,
                  total_charge, charge_std, unique_bead_types)
        if any(value is None for value in values):
            raise ValueError("All eight global graph features are required for this variant")
        return torch.stack([
            value.reshape(-1) if value.dim() > 0 else value.reshape(1)
            for value in values
        ], dim=-1).to(reference.device)

    def predict_from_node_representation(
            self, node_representation, edge_index, edge_attr, batch,
            num_atoms=None, num_bonds=None, avg_degree=None, max_degree=None,
            graph_density=None, total_charge=None, charge_std=None,
            unique_bead_types=None, return_graph_embedding=False, bead_type_id=None):
        """Predict from a differentiable node representation (used by attribution)."""
        graph_embedding = self.message_passing_embedding(
            node_representation, edge_index, edge_attr, batch, bead_type_id)
        graph_feats = self.stack_global_features(
            graph_embedding, num_atoms, num_bonds, avg_degree, max_degree,
            graph_density, total_charge, charge_std, unique_bead_types)
        final_embedding = torch.cat([graph_embedding, self.graph_feat_proj(graph_feats)], dim=-1)
        out = self.regression_head(final_embedding)
        out = torch.sigmoid(out)
        if return_graph_embedding:
            return out, graph_embedding
        return out

    def forward(self, x, edge_index, edge_attr, batch, bead_type_id,
                num_atoms=None, num_bonds=None, avg_degree=None,
                max_degree=None, graph_density=None, total_charge=None,
                charge_std=None, unique_bead_types=None,
                return_graph_embedding=False):
        node_representation = self.make_node_representation(x, bead_type_id)
        return self.predict_from_node_representation(
            node_representation, edge_index, edge_attr, batch,
            num_atoms, num_bonds, avg_degree, max_degree, graph_density,
            total_charge, charge_std, unique_bead_types,
            return_graph_embedding=return_graph_embedding, bead_type_id=bead_type_id)


class EncapsulationANN(nn.Module):
    """[Linear-ReLU-Dropout] x n, then Linear-Sigmoid."""

    def __init__(self, n_inputs: int, hidden_layers: list[int], dropout: float):
        super().__init__()
        layers, previous = [], n_inputs
        for size in hidden_layers:
            layers += [nn.Linear(previous, size), nn.ReLU(), nn.Dropout(dropout)]
            previous = size
        layers += [nn.Linear(previous, 1), nn.Sigmoid()]
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(1)


def hidden_layers(params: dict) -> list[int]:
    return [int(params["first_width"]) // 2 ** i for i in range(int(params["num_layers"]))]
