"""
GcnGruConcat.py

2 nhánh: GCN + GRU → Concat → MLP → 0/1

    GCN (64)  ─┐
                ├→ Concat (128) → MLP (256) → Classifier → 0/1
    GRU (64)  ─┘
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init


class VocabGCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.2):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_dim, out_dim))
        self.dropout = nn.Dropout(dropout)
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, adj, x):
        support = self.dropout(x.matmul(self.weight))
        batch_size = support.size(0)
        out_list = []
        for i in range(batch_size):
            out_list.append(torch.sparse.mm(adj.float(), support[i]))
        return torch.stack(out_list, dim=0)


class GCNBranch(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, gcn_hidden_dim=128,
                 gcn_output_dim=64, num_gcn_layers=2, dropout=0.2):
        super().__init__()
        self.vocab_size = vocab_size
        self.node_embedding = nn.Embedding(vocab_size, embed_dim)

        self.gcn_layers = nn.ModuleList()
        for i in range(num_gcn_layers):
            in_d = embed_dim if i == 0 else gcn_hidden_dim
            self.gcn_layers.append(VocabGCNLayer(in_d, gcn_hidden_dim, dropout))

        self.pool_fc = nn.Sequential(
            nn.Linear(gcn_hidden_dim, gcn_output_dim),
            nn.ReLU(), nn.Dropout(dropout),
        )
        self.output_dim = gcn_output_dim

    def forward(self, vocab_adj_list, gcn_swop_eye, input_ids):
        all_indices = torch.arange(self.vocab_size, device=input_ids.device)
        node_embeds = self.node_embedding(all_indices)
        x = node_embeds.unsqueeze(0).expand(input_ids.size(0), -1, -1)

        adj = vocab_adj_list[0]
        for gcn_layer in self.gcn_layers:
            x = F.relu(gcn_layer(adj, x))

        doc_repr = gcn_swop_eye.transpose(1, 2).matmul(x)
        mask = (input_ids > 0).float().unsqueeze(-1)
        pooled = (doc_repr * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.pool_fc(pooled)


class GRUBranch(nn.Module):
    def __init__(self, input_size=10, hidden_size=64, num_layers=2, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size,
                          num_layers=num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0)
        self.output_dim = hidden_size

    def forward(self, x):
        out, _ = self.gru(x)
        return out[:, -1, :]


class ConcatFusion(nn.Module):
    def __init__(self, branch_dims, common_dim=256, dropout=0.2):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Linear(sum(branch_dims), common_dim),
            nn.LayerNorm(common_dim), nn.ReLU(), nn.Dropout(dropout),
        )
        self.output_dim = common_dim

    def forward(self, branch_outputs):
        return self.fusion(torch.cat(branch_outputs, dim=-1))


class GcnGruConcatModel(nn.Module):
    def __init__(self, gcn_branch, gru_branch, num_classes=2,
                 common_dim=256, dropout=0.2,
                 freeze_gcn=False, freeze_gru=False):
        super().__init__()
        self.gcn_branch = gcn_branch
        self.gru_branch = gru_branch

        if freeze_gcn:
            for p in self.gcn_branch.parameters():
                p.requires_grad = False
        if freeze_gru:
            for p in self.gru_branch.parameters():
                p.requires_grad = False

        self.fusion = ConcatFusion(
            [gcn_branch.output_dim, gru_branch.output_dim], common_dim, dropout
        )
        self.classifier = nn.Sequential(
            nn.Linear(common_dim, common_dim // 2), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(common_dim // 2, num_classes),
        )

    def forward(self, gcn_inputs, gru_input):
        gcn_out = self.gcn_branch(**gcn_inputs)
        gru_out = self.gru_branch(gru_input)
        fused = self.fusion([gcn_out, gru_out])
        return self.classifier(fused)