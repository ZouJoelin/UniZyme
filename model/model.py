import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
import torch_geometric
from torch_geometric.utils import to_dense_batch
from torch_geometric.nn import TransformerConv

import utils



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
        if 'activeSite' in self.tasks:
            self.activeSite_heads = 1
            if 'pHopt' in self.tasks:
                self.heads['pHopt'] = RegressionHead(**regression_head_params)
                self.activeSite_heads += 1
            if 'Topt' in self.tasks:
                self.heads['Topt'] = RegressionHead(**regression_head_params)
                self.activeSite_heads += 1
            self.heads['activeSite'] = AnnotationHead(**annotation_head_params, output_dim=self.activeSite_heads)
        else:
            if 'pHopt' in self.tasks:
                self.heads['pHopt'] = RegressionHead(**regression_head_params)
                self.attention_heads['pHopt_annt'] = AnnotationHead(**annotation_head_params, output_dim=1)
            if 'Topt' in self.tasks:
                self.heads['Topt'] = RegressionHead(**regression_head_params)
                self.attention_heads['Topt_annt'] = AnnotationHead(**annotation_head_params, output_dim=1)
        if 'Tm' in self.tasks:
            self.heads['Tm'] = RegressionHead(**regression_head_params)
            self.attention_heads['Tm_annt'] = AnnotationHead(**annotation_head_params, output_dim=1)
        if 'sol' in self.tasks:
            self.heads['sol'] = ClassificationHead(**classification_head_params)
            self.attention_heads['sol_annt'] = AnnotationHead(**annotation_head_params, output_dim=1)

        if 'pHenv' in self.tasks:
            self.heads['pHenv'] = RegressionHead(**regression_head_params)
        if 'Togt' in self.tasks:
            self.heads['Togt'] = RegressionHead(**regression_head_params)

        self.log_vars = nn.ParameterDict({
            task: nn.Parameter(torch.zeros(1)) for task in self.tasks
        })

    def forward(self, batch):
        outputs = {}

        batch['protein'] = self.graph_constructor(batch['protein'])
        
        graph_embedding = self.graph_unit(batch['protein'])

        if 'activeSite' in self.tasks:
            activeSite = self.heads['activeSite'](graph_embedding)
            outputs['activeSite'] = activeSite[:, 0].unsqueeze(-1)
            if 'pHopt' in self.tasks:
                pHopt_attn = activeSite[:, 1].unsqueeze(-1)
                graph_embedding_pHopt = graph_embedding + graph_embedding * pHopt_attn
            if 'Topt' in self.tasks:
                if self.activeSite_heads == 3:
                    Topt_attn = activeSite[:, 2].unsqueeze(-1)
                else:
                    Topt_attn = activeSite[:, 1].unsqueeze(-1)
                graph_embedding_Topt = graph_embedding + graph_embedding * Topt_attn
        else:
            if 'pHopt' in self.tasks:
                pHopt_attn = self.attention_heads['pHopt_annt'](graph_embedding)
                graph_embedding_pHopt = graph_embedding + graph_embedding * pHopt_attn
            if 'Topt' in self.tasks:
                Topt_attn = self.attention_heads['Topt_annt'](graph_embedding)
                graph_embedding_Topt = graph_embedding + graph_embedding * Topt_attn


        if 'pHopt' in self.tasks:
            graph_embedding_pHopt, mask = to_dense_batch(graph_embedding_pHopt, batch['protein'].batch)
            outputs['pHopt'] = self.heads['pHopt'](graph_embedding_pHopt, mask)
        if 'Topt' in self.tasks:
            graph_embedding_Topt, mask = to_dense_batch(graph_embedding_Topt, batch['protein'].batch)
            outputs['Topt'] = self.heads['Topt'](graph_embedding_Topt, mask)
        if 'Tm' in self.tasks:
            Tm_attn = self.attention_heads['Tm_annt'](graph_embedding)
            graph_embedding_Tm = graph_embedding + graph_embedding * Tm_attn
            graph_embedding_Tm, mask = to_dense_batch(graph_embedding_Tm, batch['protein'].batch)
            outputs['Tm'] = self.heads['Tm'](graph_embedding_Tm, mask)
        if 'sol' in self.tasks:
            sol_attn = self.attention_heads['sol_annt'](graph_embedding)
            graph_embedding_sol = graph_embedding + graph_embedding * sol_attn
            graph_embedding_sol, mask = to_dense_batch(graph_embedding_sol, batch['protein'].batch)
            outputs['sol'] = self.heads['sol'](graph_embedding_sol, mask)
        
        if 'pHenv' in self.tasks or 'Togt' in self.tasks:
            graph_embedding, mask = to_dense_batch(graph_embedding, batch['protein'].batch)
            if 'pHenv' in self.tasks:
                outputs['pHenv'] = self.heads['pHenv'](graph_embedding, mask)
            if 'Togt' in self.tasks:
                outputs['Togt'] = self.heads['Togt'](graph_embedding, mask)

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
            edge_index = torch_geometric.nn.radius_graph(
                X_ca, r=self.radius, batch=protein.batch)
        elif self.graph_mode == 'knn':
            edge_index = torch_geometric.nn.knn_graph(
                X_ca, k=self.knn_topk, batch=protein.batch)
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

        self.gnn_layers = nn.ModuleList()
        for i in range(num_layers):
            self.gnn_layers.append(
                GeoGNNLayer(node_dim=self.node_dim if i==0 else hidden_dim,
                            edge_dim=self.edge_dim if i==0 else hidden_dim,
                            hidden_dim=hidden_dim,
                            GTF_heads=heads,
                            dropout=dropout
                ))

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
        '''
        Returns an RBF embedding of `torch.Tensor` `D` along a new axis=-1.
        That is, if `D` has shape [...dims], then the returned tensor will have shape [...dims, D_count].
        '''
        D_mu = torch.linspace(D_min, D_max, D_count, device=D.device)
        D_mu = D_mu.view([1, -1])
        D_sigma = (D_max - D_min) / D_count
        D_expand = torch.unsqueeze(D, -1)
        RBF = torch.exp(-((D_expand - D_mu) / D_sigma) ** 2)

        return RBF

    def local_coord(self, X_N, X_Ca, X_C):

        u = F.normalize(X_Ca - X_N, dim=-1)
        v = F.normalize(X_C - X_Ca, dim=-1)
        b = F.normalize(u - v, dim=-1)
        n = F.normalize(torch.cross(u, v), dim=-1)
        local_frame = torch.stack([b, n, torch.cross(b, n)], dim=-1)

        return local_frame

    def node_feat_distance(self, X):
        atom_N = X[:,0]
        atom_Ca = X[:,1]
        atom_C = X[:,2]
        atom_O = X[:,3]
        atom_R = X[:,4]

        node_list = ['Ca-N', 'Ca-C', 'Ca-O', 'N-C', 'N-O', 'O-C', 'R-N', 'R-Ca', "R-C", 'R-O']
        node_dist = []
        for pair in node_list:
            atom1, atom2 = pair.split('-')
            E_vectors = vars()['atom_' + atom1] - vars()['atom_' + atom2]
            rbf = self._rbf(E_vectors.norm(dim=-1))
            node_dist.append(rbf)
        node_dist = torch.cat(node_dist, dim=-1)

        return node_dist

    def node_feat_direction(self, X, local_coord):
        X_N = X[:,0]
        X_Ca = X[:,1]
        X_C = X[:,2]

        t = F.normalize(X[:, [0,2,3,4]] - X_Ca.unsqueeze(1), dim=-1)
        node_direction = torch.matmul(t, local_coord).reshape(t.shape[0], -1)

        return node_direction


    def forward(self, pos):
        pos_N = pos[:, 0]
        pos_CA = pos[:, 1]
        pos_C = pos[:, 2]
        pos_O = pos[:, 3]
        pos_R = pos[:, 4]

        local_coord = self.local_coord(pos_N, pos_CA, pos_C)
        node_geo_distance = self.node_feat_distance(pos)
        node_geo_direction = self.node_feat_direction(pos, local_coord)

        node_geo = torch.cat([node_geo_distance, node_geo_direction], dim=-1)
        return node_geo, local_coord



class EdgeGeometricFeaturizer(nn.Module):
    def __init__(self):
        super(EdgeGeometricFeaturizer, self).__init__()

    def _rbf(self, D, D_min=0., D_max=20., D_count=16):
        '''
        Returns an RBF embedding of `torch.Tensor` `D` along a new axis=-1.
        That is, if `D` has shape [...dims], then the returned tensor will have shape [...dims, D_count].
        '''
        D_mu = torch.linspace(D_min, D_max, D_count, device=D.device)
        D_mu = D_mu.view([1, -1])
        D_sigma = (D_max - D_min) / D_count
        D_expand = torch.unsqueeze(D, -1)
        RBF = torch.exp(-((D_expand - D_mu) / D_sigma) ** 2)

        return RBF

    def local_coord(self, X_N, X_Ca, X_C):

        u = F.normalize(X_Ca - X_N, dim=-1)
        v = F.normalize(X_C - X_Ca, dim=-1)
        b = F.normalize(u - v, dim=-1)
        n = F.normalize(torch.cross(u, v), dim=-1)
        local_frame = torch.stack([b, n, torch.cross(b, n)], dim=-1)

        return local_frame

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
            * -(np.log(10000.0) / num_embeddings)
        )
        angles = d.unsqueeze(-1) * frequency
        PE = torch.cat((torch.cos(angles), torch.sin(angles)), -1)
        
        return PE

    def edge_feat_distance(self, X, edge_index):
        atom_N = X[:,0]
        atom_Ca = X[:,1]
        atom_C = X[:,2]
        atom_O = X[:,3]
        atom_R = X[:,4]

        atom_list = ["N", "Ca", "C", "O", "R"]
        edge_dist = []
        for atom1 in atom_list:
            for atom2 in atom_list:
                E_vectors = vars()['atom_' + atom1][edge_index[0]] - vars()['atom_' + atom2][edge_index[1]]
                rbf = self._rbf(E_vectors.norm(dim=-1))
                edge_dist.append(rbf)
        edge_dist = torch.cat(edge_dist, dim=-1)

        return edge_dist

    def edge_feat_direction_orientation(self, X, edge_index, local_coord):
        X_N = X[:,0]
        X_Ca = X[:,1]
        X_C = X[:,2]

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
        egde_feat = torch.cat([edge_idx_distance, edge_geo_distance, edge_geo_direction, edge_geo_orientation], dim=-1)

        return egde_feat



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



class RegressionHead(nn.Module):
    def __init__(self, topk, hidden_dim, dense_layer_num, dropout, pooling_mode='topk'):
        super(RegressionHead, self).__init__()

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
        self.reg_head = nn.Linear(hidden_dim, 1)
        
    def forward(self, h_V, mask=None):
        if mask is not None:
            mask_expand = mask.unsqueeze(-1).expand_as(h_V)

        if self.pooling_mode == 'topk':
            if mask is not None:
                h_V_masked = h_V.masked_fill(mask_expand == 0, float('-inf'))
                h_V_top, _ = torch.topk(h_V_masked, k=self.topk, dim=1, sorted=True)
                h_V = torch.mean(h_V_top, dim=1)
            else:
                h_V, _ = torch.topk(h_V, k=self.topk, dim=1, sorted=True)
                h_V = torch.mean(h_V, dim=1)
        
        elif self.pooling_mode == 'min':
            if mask is not None:
                h_V = h_V.masked_fill(mask_expand == 0, float('inf'))
            h_V, _ = torch.min(h_V, dim=1)
        
        elif self.pooling_mode == 'max':
            if mask is not None:
                h_V = h_V.masked_fill(mask_expand == 0, float('-inf'))
            h_V, _ = torch.max(h_V, dim=1)
        
        elif self.pooling_mode == 'mean':
            if mask is not None:
                sum_V = torch.sum(h_V * mask_expand, dim=1)
                count = torch.clamp(mask.sum(dim=1, keepdim=True), min=1e-9)
                h_V = sum_V / count
            else:
                h_V = torch.mean(h_V, dim=1)
        
        elif self.pooling_mode == 'sum':
            if mask is not None:
                h_V = torch.sum(h_V * mask_expand, dim=1)
            else:
                h_V = torch.sum(h_V, dim=1)
        
        else:
            raise ValueError(f"Unknown pooling_mode: {self.pooling_mode}")
        
        h_V = self.layernorm(h_V)
        h_V = self.dropout(h_V)
        for layer in self.dense_layers:
            h_V = h_V + layer(h_V)
        
        output_reg = self.reg_head(h_V)
        return output_reg



class ClassificationHead(nn.Module):
    def __init__(self, topk, hidden_dim, dense_layer_num, dropout, pooling_mode='topk'):
        super(ClassificationHead, self).__init__()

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
        self.cls_head = nn.Linear(hidden_dim, 1)

    def forward(self, h_V, mask=None):
        if mask is not None:
            mask_expand = mask.unsqueeze(-1).expand_as(h_V)

        if self.pooling_mode == 'topk':
            if mask is not None:
                h_V_masked = h_V.masked_fill(mask_expand == 0, float('-inf'))
                h_V_top, _ = torch.topk(h_V_masked, k=self.topk, dim=1, sorted=True)
                h_V = torch.mean(h_V_top, dim=1)
            else:
                h_V, _ = torch.topk(h_V, k=self.topk, dim=1, sorted=True)
                h_V = torch.mean(h_V, dim=1)
        
        elif self.pooling_mode == 'min':
            if mask is not None:
                h_V = h_V.masked_fill(mask_expand == 0, float('inf'))
            h_V, _ = torch.min(h_V, dim=1)
        
        elif self.pooling_mode == 'max':
            if mask is not None:
                h_V = h_V.masked_fill(mask_expand == 0, float('-inf'))
            h_V, _ = torch.max(h_V, dim=1)
        
        elif self.pooling_mode == 'mean':
            if mask is not None:
                sum_V = torch.sum(h_V * mask_expand, dim=1)
                count = torch.clamp(mask.sum(dim=1, keepdim=True), min=1e-9)
                h_V = sum_V / count
            else:
                h_V = torch.mean(h_V, dim=1)
        
        elif self.pooling_mode == 'sum':
            if mask is not None:
                h_V = torch.sum(h_V * mask_expand, dim=1)
            else:
                h_V = torch.sum(h_V, dim=1)

        else:
            raise ValueError(f"Unknown pooling_mode: {self.pooling_mode}")
        
        h_V = self.layernorm(h_V)
        h_V = self.dropout(h_V)
        for layer in self.dense_layers:
            h_V = h_V + layer(h_V)
        
        output_cls = self.cls_head(h_V)
        output_cls = torch.sigmoid(output_cls)
        return output_cls



class AnnotationHead(nn.Module):
    def __init__(self, hidden_dim, dense_layer_num, dropout, output_dim):
        super(AnnotationHead, self).__init__()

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
    model = GraphOptima(
                model_hyperparams.graph_constructor, 
                model_hyperparams.graph_unit, 
                model_hyperparams.regression_head,
                model_hyperparams.classification_head,
                model_hyperparams.annotation_head,
                pretraining=pretraining
            )
    return model
