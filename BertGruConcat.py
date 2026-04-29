"""
BertGruConcat.py

2 nhánh: BERT + GRU → Concat → MLP → 0/1

    BERT (768) ─┐
                 ├→ Concat (832) → MLP (256) → Classifier → 0/1
    GRU  (64)  ─┘
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from pytorch_pretrained_bert.modeling import BertModel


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
        _, pooled = self.bert(input_ids, token_type_ids, attention_mask,
                              output_all_encoded_layers=False)
        return pooled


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


class BertGruConcatModel(nn.Module):
    def __init__(self, bert_branch, gru_branch, num_classes=2,
                 common_dim=256, dropout=0.2,
                 freeze_bert=False, freeze_gru=False):
        super().__init__()
        self.bert_branch = bert_branch
        self.gru_branch = gru_branch

        if freeze_bert:
            for p in self.bert_branch.parameters():
                p.requires_grad = False
        if freeze_gru:
            for p in self.gru_branch.parameters():
                p.requires_grad = False

        self.fusion = ConcatFusion(
            [bert_branch.output_dim, gru_branch.output_dim], common_dim, dropout
        )
        self.classifier = nn.Sequential(
            nn.Linear(common_dim, common_dim // 2), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(common_dim // 2, num_classes),
        )

    def forward(self, bert_inputs, gru_input):
        bert_out = self.bert_branch(**bert_inputs)
        gru_out = self.gru_branch(gru_input)
        fused = self.fusion([bert_out, gru_out])
        return self.classifier(fused)