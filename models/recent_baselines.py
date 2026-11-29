"""Explicitly adapted external baselines for the frozen 21-class TEP protocol.

GNN-TAM uses the pinned upstream implementation, including node BatchNorm,
min pooling, directed learned adjacency, and skip readout. LGF-MLTG follows
arXiv:2604.18765v1 equations 4--17 and Algorithm 1; see the experiment document
for choices not specified by that paper. Neither model uses QC quality targets,
fault labels as features, or process-unit graph edges.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from third_party.gnn_tam.common_types import TAMHyperParameters
from third_party.gnn_tam.gnn import GNN_TAM


class MeanSAGE(nn.Module):
    """Eq. 12: concatenate self with the mean of non-self neighbors.

    Pearson weights are retained for graph coarsening and link reconstruction;
    this equation's mean aggregator uses their nonzero support, not signed
    degree normalization. The same rule is used on the coarsened graph.
    """
    def __init__(self, inputs, outputs):
        super().__init__()
        self.linear = nn.Linear(inputs * 2, outputs)

    def forward(self, x, adjacency):
        n = adjacency.shape[-1]
        support = adjacency.ne(0) & ~torch.eye(n, device=x.device, dtype=torch.bool)
        weights = support.to(x.dtype)
        neighbors = weights @ x / weights.sum(-1, keepdim=True).clamp_min(1)
        return self.linear(torch.cat((x, neighbors), dim=-1))


class LGFMLTG(nn.Module):
    """One 52->8 soft-pooling stage, two pre-pool and one post-pool SAGE layers."""
    def __init__(self, spec, num_classes):
        super().__init__()
        self.threshold = float(spec['correlation_threshold'])
        h, d = int(spec['lstm_hidden']), int(spec['graph_hidden'])
        local, clusters = int(spec['local_hidden']), int(spec['clusters'])
        self.lstm = nn.LSTM(1, h, batch_first=True)
        self.sage1 = MeanSAGE(h, d)
        self.sage2 = MeanSAGE(d, d)
        self.assignment = MeanSAGE(d, clusters)
        self.post_pool = MeanSAGE(d, d)
        self.local = nn.Sequential(nn.Linear(d, local), nn.ReLU(), nn.Linear(local, local), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(52 * local + clusters * d, int(spec['classifier_hidden'])),
            nn.ReLU(), nn.Dropout(float(spec['dropout'])),
            nn.Linear(int(spec['classifier_hidden']), num_classes),
        )

    def correlation_graph(self, windows):
        centered = windows - windows.mean(-1, keepdim=True)
        normalized = centered / centered.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        correlation = (normalized @ normalized.transpose(-1, -2)).clamp(-1, 1)
        return torch.where(correlation.abs() >= self.threshold, correlation, 0.0)

    def forward(self, windows):
        batch, nodes, length = windows.shape
        adjacency = self.correlation_graph(windows)
        _, (hidden, _) = self.lstm(windows.reshape(batch * nodes, length, 1))
        x = hidden[-1].reshape(batch, nodes, -1)
        x = F.relu(self.sage1(x, adjacency))
        x = F.relu(self.sage2(x, adjacency))
        assignment = self.assignment(x, adjacency).softmax(-1)
        pooled_x = assignment.transpose(-1, -2) @ x
        pooled_adj = assignment.transpose(-1, -2) @ adjacency @ assignment
        pooled_x = F.relu(self.post_pool(pooled_x, pooled_adj))
        logits = self.head(torch.cat((pooled_x.flatten(1), self.local(x).flatten(1)), -1))
        # Per-graph DiffPool-style losses make the weight independent of batch size.
        residual = adjacency - assignment @ assignment.transpose(-1, -2)
        link_loss = residual.flatten(1).norm(dim=1).mean() / (nodes * nodes)
        entropy_loss = -(assignment * assignment.clamp_min(1e-12).log()).sum(-1).mean()
        return logits, link_loss + entropy_loss


class RecentBaseline(nn.Module):
    """Use the exact saved train-only scale on the original 52-variable window."""
    def __init__(self, kind, spec, scaler, window_length=30):
        super().__init__()
        self.kind = kind
        self.expected_scaler = scaler.fingerprint
        self.window_length = window_length
        self.register_buffer('mean', scaler.mean.float()[None, :, None])
        self.register_buffer('scale', scaler.scale.float()[None, :, None])
        self.pool_loss_weight = float(spec.get('pool_loss_weight', 0))
        if kind == 'gnn_tam':
            hp = TAMHyperParameters(
                n_nodes=52, window_size=window_length, n_classes=21,
                n_hidden=int(spec['n_hidden']), n_gnn=int(spec['n_gnn']),
                gsl_type=spec['gsl_type'], alpha=float(spec['alpha']),
                k=spec['k'], k_additional=spec['k_additional'],
            )
            self.backbone = GNN_TAM(hp)
        elif kind == 'lgf_mltg':
            self.backbone = LGFMLTG(spec, 21)
        else:
            raise ValueError(kind)

    def input_windows(self, x):
        actual = x.get('__scaler_fingerprint__')
        if isinstance(actual, str):
            actual = [actual]
        if not actual or any(value != self.expected_scaler for value in actual):
            raise ValueError('Baseline scaler mismatch')
        window, mask = x['__raw_window__'], x['__observed_mask__']
        if window.shape[1:] != (52, self.window_length) or mask.shape != window.shape:
            raise ValueError('Expected [batch, 52, window_length] observations and mask')
        valid = mask.bool() & torch.isfinite(window)
        # Exactly the fixed-scaler convention: missing values = training mean.
        return (torch.where(valid, window, self.mean) - self.mean) / self.scale

    def forward(self, x, edges):
        windows = self.input_windows(x)
        if self.kind == 'gnn_tam':
            return self.backbone(windows)
        logits, pool_loss = self.backbone(windows)
        output = {'logits': logits, 'pool_loss': pool_loss}
        # Labels enter only the training loss, never graph construction or logits.
        if self.training:
            classification = F.cross_entropy(logits, x['__y__'].reshape(-1).long())
            output.update(classification_loss=classification,
                          loss=classification + self.pool_loss_weight * pool_loss)
        return output
