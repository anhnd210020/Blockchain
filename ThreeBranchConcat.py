"""
ThreeBranchConcat.py

3 nhánh độc lập → Concat Fusion → Classifier.

    BERT (768) ─┐
    GCN  (64)  ──┤→ Concat → MLP → Classifier → 0/1
    GRU  (64)  ─┘

Không dùng Attention, chỉ nối rồi đẩy qua MLP.

Công thức:
    f = ReLU(LayerNorm(W₁ · [z_bert; z_gcn; z_gru] + b₁))
    ŷ = W₃ · ReLU(W₂ · f + b₂) + b₃
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init

from pytorch_pretrained_bert.modeling import BertModel


# ============================================================
# 1. BERT BRANCH
# ============================================================
class BERTBranch(nn.Module):
    def __init__(self, bert_model):
        super().__init__()
        self.bert = bert_model
        self.output_dim = self.bert.config.hidden_size

    def forward(self, input_ids, token_type_ids=None, attention_mask=None):
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        _, pooled_output = self.bert(
            input_ids, token_type_ids, attention_mask,
            output_all_encoded_layers=False,
        )
        return pooled_output


# ============================================================
# 2. GCN BRANCH
# ============================================================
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


# ============================================================
# 3. GRU BRANCH
# ============================================================
class GRUBranch(nn.Module):
    def __init__(self, input_size=10, hidden_size=64,
                 num_layers=2, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size,
                          num_layers=num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0)
        self.output_dim = hidden_size

    def forward(self, x):
        out, _ = self.gru(x)
        return out[:, -1, :]


# ============================================================
# 4. CONCAT FUSION
# ============================================================
class ConcatFusion(nn.Module):
    """
    Concat tất cả branches → MLP.
    f = ReLU(LayerNorm(W · [z₁; z₂; z₃] + b))
    """

    def __init__(self, branch_dims, common_dim=256, dropout=0.2):
        super().__init__()
        total_dim = sum(branch_dims)
        self.fusion = nn.Sequential(
            nn.Linear(total_dim, common_dim),
            nn.LayerNorm(common_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.output_dim = common_dim

    def forward(self, branch_outputs):
        concatenated = torch.cat(branch_outputs, dim=-1)
        return self.fusion(concatenated)


# ============================================================
# 5. THREE BRANCH CONCAT MODEL
# ============================================================
class ThreeBranchConcatModel(nn.Module):
    """
    BERT (768) ─┐
    GCN  (64)  ──┤→ Concat (896) → MLP (256) → Classifier → 0/1
    GRU  (64)  ─┘
    """

    def __init__(self, bert_branch, gcn_branch, gru_branch,
                 num_classes=2, common_dim=256, dropout=0.2,
                 freeze_bert=False, freeze_gcn=False, freeze_gru=False):
        super().__init__()

        self.bert_branch = bert_branch
        self.gcn_branch = gcn_branch
        self.gru_branch = gru_branch

        if freeze_bert:
            for p in self.bert_branch.parameters():
                p.requires_grad = False
        if freeze_gcn:
            for p in self.gcn_branch.parameters():
                p.requires_grad = False
        if freeze_gru:
            for p in self.gru_branch.parameters():
                p.requires_grad = False

        branch_dims = [
            bert_branch.output_dim,
            gcn_branch.output_dim,
            gru_branch.output_dim,
        ]
        self.fusion = ConcatFusion(branch_dims, common_dim, dropout)

        self.classifier = nn.Sequential(
            nn.Linear(self.fusion.output_dim, self.fusion.output_dim // 2),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(self.fusion.output_dim // 2, num_classes),
        )

    def forward(self, bert_inputs, gcn_inputs, gru_input):
        bert_out = self.bert_branch(**bert_inputs)
        gcn_out = self.gcn_branch(**gcn_inputs)
        gru_out = self.gru_branch(gru_input)

        fused = self.fusion([bert_out, gcn_out, gru_out])
        logits = self.classifier(fused)

        return logits