import math
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.nn import functional as F
import torch_geometric
from torch_geometric.utils import to_dense_batch
from torch_geometric.nn import TransformerConv

import utils


ATOM_NAMES = ("N", "Ca", "C", "O", "R")
NODE_DISTANCE_PAIRS = (
    ("Ca", "N"),
    ("Ca", "C"),
    ("Ca", "O"),
    ("N", "C"),
    ("N", "O"),
    ("O", "C"),
    ("R", "N"),
    ("R", "Ca"),
    ("R", "C"),
    ("R", "O"),
)
GRAPH_LEVEL_ATTENTION_TASKS = ("pHopt", "Topt", "Tm", "sol")


def _rbf(distance, d_min=0.0, d_max=20.0, d_count=16):
    centers = torch.linspace(d_min, d_max, d_count, device=distance.device).view(1, -1)
    sigma = (d_max - d_min) / d_count
    return torch.exp(-((distance.unsqueeze(-1) - centers) / sigma) ** 2)


def _local_coord(x_n, x_ca, x_c):
    u = F.normalize(x_ca - x_n, dim=-1)
    v = F.normalize(x_c - x_ca, dim=-1)
    b = F.normalize(u - v, dim=-1)
    n = F.normalize(torch.cross(u, v, dim=-1), dim=-1)
    return torch.stack([b, n, torch.cross(b, n, dim=-1)], dim=-1)


def _split_atom_positions(pos) -> Dict[str, torch.Tensor]:
    return {atom_name: pos[:, atom_idx] for atom_idx, atom_name in enumerate(ATOM_NAMES)}


def _apply_attention(node_embedding, attention_scores):
    return node_embedding + node_embedding * attention_scores



class GraphOptima(nn.Module):
    def __init__(self, graph_construct_params, graph_unit_params, 
                 regression_head_params, classification_head_params, annotation_head_params,
                 pretraining: bool = False):
        super(GraphOptima, self).__init__()

        self.graph_constructor = GraphConstructor(**graph_construct_params)
        self.graph_unit = GraphUnit(**graph_unit_params)

        self.tasks = list(utils.get_tasks(pretraining))
        self.heads = nn.ModuleDict()
        self.attention_heads = nn.ModuleDict()
        self.activeSite_heads = 0
        self._build_task_heads(regression_head_params, classification_head_params, annotation_head_params)

        self.log_vars = nn.ParameterDict({
            task: nn.Parameter(torch.zeros(1)) for task in self.tasks
        })

    def _has_task(self, task):
        return task in self.tasks

    def _build_task_heads(self, regression_head_params, classification_head_params, annotation_head_params):
        for task in ('pHopt', 'Topt', 'Tm', 'pHenv', 'Togt'):
            if self._has_task(task):
                self.heads[task] = RegressionHead(**regression_head_params)

        if self._has_task('sol'):
            self.heads['sol'] = ClassificationHead(**classification_head_params)

        if self._has_task('activeSite'):
            self.activeSite_heads = 1 + int(self._has_task('pHopt')) + int(self._has_task('Topt'))
            self.heads['activeSite'] = AnnotationHead(**annotation_head_params, output_dim=self.activeSite_heads)
        else:
            for task in ('pHopt', 'Topt'):
                if self._has_task(task):
                    self.attention_heads[f'{task}_annt'] = AnnotationHead(**annotation_head_params, output_dim=1)

        for task in ('Tm', 'sol'):
            if self._has_task(task):
                self.attention_heads[f'{task}_annt'] = AnnotationHead(**annotation_head_params, output_dim=1)

    def _predict_graph_level_task(self, task, node_embedding, batch_index):
        dense_embedding, mask = to_dense_batch(node_embedding, batch_index)
        return self.heads[task](dense_embedding, mask)

    def forward(self, batch):
        outputs = {}

        protein = self.graph_constructor(batch['protein'])
        batch['protein'] = protein
        graph_embedding = self.graph_unit(protein)

        attentive_embeddings = {}

        if self._has_task('activeSite'):
            active_site_output = self.heads['activeSite'](graph_embedding)
            outputs['activeSite'] = active_site_output[:, 0].unsqueeze(-1)

            active_site_offset = 1
            for task in ('pHopt', 'Topt'):
                if self._has_task(task):
                    attention_scores = active_site_output[:, active_site_offset].unsqueeze(-1)
                    attentive_embeddings[task] = _apply_attention(graph_embedding, attention_scores)
                    active_site_offset += 1
        else:
            for task in ('pHopt', 'Topt'):
                if self._has_task(task):
                    attention_scores = self.attention_heads[f'{task}_annt'](graph_embedding)
                    attentive_embeddings[task] = _apply_attention(graph_embedding, attention_scores)

        for task in ('Tm', 'sol'):
            if self._has_task(task):
                attention_scores = self.attention_heads[f'{task}_annt'](graph_embedding)
                attentive_embeddings[task] = _apply_attention(graph_embedding, attention_scores)

        for task in GRAPH_LEVEL_ATTENTION_TASKS:
            if self._has_task(task):
                outputs[task] = self._predict_graph_level_task(task, attentive_embeddings[task], protein.batch)
        
        if self._has_task('pHenv') or self._has_task('Togt'):
            dense_graph_embedding, mask = to_dense_batch(graph_embedding, protein.batch)
            if self._has_task('pHenv'):
                outputs['pHenv'] = self.heads['pHenv'](dense_graph_embedding, mask)
            if self._has_task('Togt'):
                outputs['Togt'] = self.heads['Togt'](dense_graph_embedding, mask)

        return outputs


    def get_task_loss(self, task, raw_loss):
        precision = torch.exp(-self.log_vars[task])
        weighted_loss = precision * raw_loss + self.log_vars[task]
        return weighted_loss


class GraphConstructor(nn.Module):
    def __init__(self, graph_mode, radius, knn_topk):
        super(GraphConstructor, self).__init__()
        self.graph_mode = graph_mode
        self.radius = radius
        self.knn_topk = knn_topk

    def forward(self, protein):
        X_ca = protein.pos[:, 1]
        if self.graph_mode == 'radius':
            edge_index = torch_geometric.nn.radius_graph(X_ca, r=self.radius, batch=protein.batch)
        elif self.graph_mode == 'knn':
            edge_index = torch_geometric.nn.knn_graph(X_ca, k=self.knn_topk, batch=protein.batch)
        else:
            raise ValueError(f"Unknown graph_mode: {self.graph_mode}")
        protein.edge_index = edge_index

        return protein



class GraphUnit(nn.Module):
    def __init__(self, PLM_dim, dssp_dim, node_geo_dim, edge_geo_dim,
                 hidden_dim, num_layers, heads, dropout):
        super(GraphUnit, self).__init__()

        self.node_dim = PLM_dim + dssp_dim + node_geo_dim
        self.edge_dim = edge_geo_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.node_geometric_featurizer = NodeGeometricFeaturizer()
        self.edge_geometric_featurizer = EdgeGeometricFeaturizer()
        self.feature_fuser = ProteinFeatureFusion(plm_dim=PLM_dim, dssp_dim=dssp_dim,
                                                 node_geo_dim=node_geo_dim, edge_geo_dim=edge_geo_dim)

        self.gnn_layers = nn.ModuleList([
            GeoGNNLayer(
                node_dim=self.node_dim if i == 0 else hidden_dim,
                edge_dim=self.edge_dim if i == 0 else hidden_dim,
                hidden_dim=hidden_dim,
                GTF_heads=heads,
                dropout=dropout,
            )
            for i in range(num_layers)
        ])

    def forward(self, batch):

        input_PLM = batch.node_feature_PLM
        input_DSSP = batch.node_feature_DSSP
        input_GEO, local_coord = self.node_geometric_featurizer(batch.pos)
        edge_geo_feat = self.edge_geometric_featurizer(batch.pos, batch.edge_index, local_coord)

        h_V, h_E = self.feature_fuser(input_PLM, input_DSSP, input_GEO, edge_geo_feat)
        edge_index = batch.edge_index

        for layer in self.gnn_layers:
            h_V, h_E = layer(h_V, edge_index, h_E)

        return h_V



class NodeGeometricFeaturizer(nn.Module):
    def __init__(self):
        super(NodeGeometricFeaturizer, self).__init__()

    def _rbf(self, D, D_min=0., D_max=20., D_count=16):
        return _rbf(D, d_min=D_min, d_max=D_max, d_count=D_count)

    def local_coord(self, X_N, X_Ca, X_C):
        return _local_coord(X_N, X_Ca, X_C)

    def node_feat_distance(self, X):
        atom_positions = _split_atom_positions(X)
        node_dist = []
        for atom1, atom2 in NODE_DISTANCE_PAIRS:
            E_vectors = atom_positions[atom1] - atom_positions[atom2]
            rbf = self._rbf(E_vectors.norm(dim=-1))
            node_dist.append(rbf)
        node_dist = torch.cat(node_dist, dim=-1)

        return node_dist

    def node_feat_direction(self, X, local_coord):
        X_Ca = X[:,1]

        t = F.normalize(X[:, [0,2,3,4]] - X_Ca.unsqueeze(1), dim=-1)
        node_direction = torch.matmul(t, local_coord).reshape(t.shape[0], -1)

        return node_direction


    def forward(self, pos):
        local_coord = self.local_coord(pos[:, 0], pos[:, 1], pos[:, 2])
        node_geo_distance = self.node_feat_distance(pos)
        node_geo_direction = self.node_feat_direction(pos, local_coord)

        node_geo = torch.cat([node_geo_distance, node_geo_direction], dim=-1)
        return node_geo, local_coord



class EdgeGeometricFeaturizer(nn.Module):
    def __init__(self):
        super(EdgeGeometricFeaturizer, self).__init__()

    def _rbf(self, D, D_min=0., D_max=20., D_count=16):
        return _rbf(D, d_min=D_min, d_max=D_max, d_count=D_count)

    def local_coord(self, X_N, X_Ca, X_C):
        return _local_coord(X_N, X_Ca, X_C)

    def _quaternions(self, R):
        """ Convert a batch of 3D rotations [R] to quaternions [Q]
            R [E,3,3]
            Q [E,4]
        """
        diag = torch.diagonal(R, dim1=-2, dim2=-1)
        Rxx, Ryy, Rzz = diag.unbind(-1)
        magnitudes = 0.5 * torch.sqrt(torch.abs(1 + torch.stack([
            Rxx - Ryy - Rzz,
            - Rxx + Ryy - Rzz,
            - Rxx - Ryy + Rzz
        ], -1)))
        _R = lambda i,j: R[:,i,j]
        signs = torch.sign(torch.stack([
            _R(2,1) - _R(1,2),
            _R(0,2) - _R(2,0),
            _R(1,0) - _R(0,1)
        ], -1))
        xyz = signs * magnitudes
        w = torch.sqrt(F.relu(1 + diag.sum(-1, keepdim=True))) / 2.
        Q = torch.cat((xyz, w), -1)
        Q = F.normalize(Q, dim=-1)

        return Q

    def positional_embeddings(self, edge_index, num_embeddings=16):
        d = edge_index[0] - edge_index[1]

        frequency = torch.exp(
            torch.arange(0, num_embeddings, 2, dtype=torch.float32, device=edge_index.device)
            * -(math.log(10000.0) / num_embeddings)
        )
        angles = d.unsqueeze(-1) * frequency
        PE = torch.cat((torch.cos(angles), torch.sin(angles)), -1)
        
        return PE

    def edge_feat_distance(self, X, edge_index):
        atom_positions = _split_atom_positions(X)
        edge_dist = []
        for atom1 in ATOM_NAMES:
            for atom2 in ATOM_NAMES:
                E_vectors = atom_positions[atom1][edge_index[0]] - atom_positions[atom2][edge_index[1]]
                rbf = self._rbf(E_vectors.norm(dim=-1))
                edge_dist.append(rbf)
        edge_dist = torch.cat(edge_dist, dim=-1)

        return edge_dist

    def edge_feat_direction_orientation(self, X, edge_index, local_coord):
        X_Ca = X[:,1]

        node_j, node_i = edge_index

        t = F.normalize(X[node_j] - X_Ca[node_i].unsqueeze(1), dim=-1)
        edge_direction_ji = torch.matmul(t, local_coord[node_i]).reshape(t.shape[0], -1)
        t = F.normalize(X[node_i] - X_Ca[node_j].unsqueeze(1), dim=-1)
        edge_direction_ij = torch.matmul(t, local_coord[node_j]).reshape(t.shape[0], -1)
        edge_direction = torch.cat([edge_direction_ji, edge_direction_ij], dim = -1)

        r = torch.matmul(local_coord[node_i].transpose(-1,-2), local_coord[node_j])
        edge_orientation = self._quaternions(r)

        return edge_direction, edge_orientation


    def forward(self, pos, edge_index, local_coord=None):
        if local_coord is None:
            local_coord = self.local_coord(pos[:, 0], pos[:, 1], pos[:, 2])

        edge_idx_distance = self.positional_embeddings(edge_index)
        edge_geo_distance = self.edge_feat_distance(pos, edge_index)
        edge_geo_direction, edge_geo_orientation = self.edge_feat_direction_orientation(pos, edge_index, local_coord)
        edge_feat = torch.cat([edge_idx_distance, edge_geo_distance, edge_geo_direction, edge_geo_orientation], dim=-1)

        return edge_feat



class ProteinFeatureFusion(nn.Module):
    def __init__(self, plm_dim=1024, dssp_dim=9, node_geo_dim=172, edge_geo_dim=450):
        super().__init__()

    def forward(self, plm_feat, dssp_feat, node_geo_feat, edge_geo_feat):
        node_feat = torch.cat([plm_feat, dssp_feat, node_geo_feat], dim=-1)
        return node_feat, edge_geo_feat



class GeoGNNLayer(nn.Module):
    def __init__(self, node_dim, edge_dim, hidden_dim, GTF_heads, dropout):
        super(GeoGNNLayer, self).__init__()

        self.node_mlp = ResidualMLP(input_dim=node_dim, hidden_dim=hidden_dim)
        self.edge_mlp = ResidualMLP(input_dim=edge_dim, hidden_dim=hidden_dim)

        self.gtf = TransformerConv(
            in_channels=hidden_dim,
            edge_dim=hidden_dim,
            out_channels=hidden_dim // GTF_heads,
            heads=GTF_heads,
            dropout=dropout,
            beta=True
        )
        self.edge_layer = EdgeLayer(hidden_dim=hidden_dim)
    
    def forward(self, h_V, edge_index, h_E):

        h_V = self.node_mlp(h_V)
        h_E = self.edge_mlp(h_E)

        h_V_updated = self.gtf(h_V, edge_index, h_E)
        h_E_updated = self.edge_layer(h_V_updated, edge_index, h_E)

        return h_V_updated, h_E_updated



class ResidualMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(ResidualMLP, self).__init__()

        self.ln1 = nn.LayerNorm(input_dim)
        self.linear1 = nn.Linear(input_dim, hidden_dim*3)
        self.act = nn.GELU()
        self.linear2 = nn.Linear(hidden_dim * 3, hidden_dim)
        self.shortcut = nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()
        self.ln2 = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.ln1(x)
        out = self.linear1(out)
        out = self.act(out)
        out = self.linear2(out)
        out = self.ln2(out + residual)
        return out



class EdgeLayer(nn.Module):
    def __init__(self, hidden_dim):
        super(EdgeLayer, self).__init__()
        self.W11 = nn.Linear(3*hidden_dim, hidden_dim, bias=True)
        self.W12 = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.act = nn.GELU()

    def forward(self, h_V, edge_index, h_E):
        src_idx = edge_index[0]
        dst_idx = edge_index[1]

        h_EV = torch.cat([h_V[src_idx], h_E, h_V[dst_idx]], dim=-1)
        h_message = self.W12(self.act(self.W11(h_EV)))
        h_E = h_E + h_message
        return h_E



class _PooledGraphHeadBase(nn.Module):
    def __init__(self, topk, hidden_dim, dense_layer_num, dropout, pooling_mode='topk'):
        super().__init__()

        self.pooling_mode = pooling_mode
        self.topk = topk
        self.layernorm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.dense_layers = nn.ModuleList()
        for _ in range(dense_layer_num):
            self.dense_layers.append(
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ELU(),
                    nn.Dropout(dropout)
                )
            )

    def _pool(self, h_V, mask: Optional[torch.Tensor] = None):
        mask_expand = mask.unsqueeze(-1).expand_as(h_V) if mask is not None else None

        if self.pooling_mode == 'topk':
            if mask is not None:
                h_V = h_V.masked_fill(mask_expand == 0, float('-inf'))
            h_V, _ = torch.topk(h_V, k=self.topk, dim=1, sorted=True)
            return torch.mean(h_V, dim=1)

        if self.pooling_mode == 'min':
            if mask is not None:
                h_V = h_V.masked_fill(mask_expand == 0, float('inf'))
            h_V, _ = torch.min(h_V, dim=1)
            return h_V

        if self.pooling_mode == 'max':
            if mask is not None:
                h_V = h_V.masked_fill(mask_expand == 0, float('-inf'))
            h_V, _ = torch.max(h_V, dim=1)
            return h_V

        if self.pooling_mode == 'mean':
            if mask is not None:
                sum_V = torch.sum(h_V * mask_expand, dim=1)
                count = torch.clamp(mask.sum(dim=1, keepdim=True), min=1e-9)
                return sum_V / count
            return torch.mean(h_V, dim=1)

        if self.pooling_mode == 'sum':
            if mask is not None:
                return torch.sum(h_V * mask_expand, dim=1)
            return torch.sum(h_V, dim=1)

        raise ValueError(f"Unknown pooling_mode: {self.pooling_mode}")

    def _encode(self, h_V, mask: Optional[torch.Tensor] = None):
        h_V = self._pool(h_V, mask)
        h_V = self.layernorm(h_V)
        h_V = self.dropout(h_V)
        for layer in self.dense_layers:
            h_V = h_V + layer(h_V)
        return h_V


class RegressionHead(_PooledGraphHeadBase):
    def __init__(self, topk, hidden_dim, dense_layer_num, dropout, pooling_mode='topk'):
        super(RegressionHead, self).__init__(topk, hidden_dim, dense_layer_num, dropout, pooling_mode)
        self.reg_head = nn.Linear(hidden_dim, 1)
        
    def forward(self, h_V, mask=None):
        output_reg = self.reg_head(self._encode(h_V, mask))
        return output_reg



class ClassificationHead(_PooledGraphHeadBase):
    def __init__(self, topk, hidden_dim, dense_layer_num, dropout, pooling_mode='topk'):
        super(ClassificationHead, self).__init__(topk, hidden_dim, dense_layer_num, dropout, pooling_mode)
        self.cls_head = nn.Linear(hidden_dim, 1)

    def forward(self, h_V, mask=None):
        output_cls = self.cls_head(self._encode(h_V, mask))
        output_cls = torch.sigmoid(output_cls)
        return output_cls



class AnnotationHead(nn.Module):
    def __init__(self, hidden_dim, dense_layer_num, dropout, output_dim):
        super(AnnotationHead, self).__init__()
        # Keep the full constructor signature to stay config-compatible with existing checkpoints.

        self.ann_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim, bias=True),
            nn.ELU(),
            nn.Linear(hidden_dim, output_dim, bias=True)
        )

    def forward(self, h_V):
        output_ann = self.ann_head(h_V)
        output_ann = torch.sigmoid(output_ann)
        return output_ann


def get_model(model_hyperparams, pretraining: bool = False):
    return GraphOptima(
        model_hyperparams.graph_constructor,
        model_hyperparams.graph_unit,
        model_hyperparams.regression_head,
        model_hyperparams.classification_head,
        model_hyperparams.annotation_head,
        pretraining=pretraining,
    )
