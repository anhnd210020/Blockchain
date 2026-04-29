"""
ThreeBranchModel.py

Kiến trúc 3 nhánh ĐỘC LẬP, cùng qua 1 Attention Fusion duy nhất.

    BERT  → pooled_output (768-dim)  → Project (common_dim) ─┐
    GCN   → graph repr    (gcn_dim)  → Project (common_dim) ──┤→ Attention Fusion → Classifier → 0/1
    GRU   → hidden_state  (hid_dim)  → Project (common_dim) ─┘

KHÔNG dùng DynamicFusionLayer / Gumbel softmax.
3 nhánh ngang hàng, model tự học α₁(BERT), α₂(GCN), α₃(GRU) cho mỗi sample.

Cách dùng:
    model = ThreeBranchFusionModel(bert_branch, gcn_branch, gru_branch)
    logits, attn_weights = model(bert_inputs, gcn_inputs, gru_input)
    # attn_weights: (batch, 3) → [α_bert, α_gcn, α_gru]
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init

from pytorch_pretrained_bert.modeling import BertModel


# ============================================================
# 1. BERT BRANCH — Standard BERT, no GCN
# ============================================================
class BERTBranch(nn.Module):
    """
    Standard BERT → pooled_output (768-dim).
    Không có GCN, không có DynamicFusionLayer.
    """

    def __init__(self, bert_model):
        """
        Args:
            bert_model: BertModel instance (from_pretrained)
        """
        super().__init__()
        self.bert = bert_model
        self.output_dim = self.bert.config.hidden_size  # 768

    def forward(self, input_ids, token_type_ids=None, attention_mask=None):
        """
        Returns: pooled_output (batch, 768)
        """
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        # BertModel returns (encoded_layers, pooled_output)
        encoded_layers, pooled_output = self.bert(
            input_ids,
            token_type_ids,
            attention_mask,
            output_all_encoded_layers=False,
        )
        return pooled_output  # (batch, 768)


# ============================================================
# 2. GCN BRANCH — Graph Convolution trên vocabulary graph
# ============================================================
class VocabGCNLayer(nn.Module):
    """Single GCN layer trên vocabulary graph."""

    def __init__(self, in_dim, out_dim, dropout=0.2):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_dim, out_dim))
        self.dropout = nn.Dropout(dropout)
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, adj, x):
        """
        adj: sparse (vocab_size, vocab_size)
        x:   (batch, vocab_size, in_dim)
        return: (batch, vocab_size, out_dim)
        """
        # Graph convolution: A × X × W
        # adj is shared across batch, x is per-batch
        support = x.matmul(self.weight)                    # (batch, vocab_size, out_dim)
        support = self.dropout(support)

        # Sparse mm per batch (adj × support)
        batch_size = support.size(0)
        out_list = []
        for i in range(batch_size):
            out_i = torch.sparse.mm(adj.float(), support[i])  # (vocab_size, out_dim)
            out_list.append(out_i)
        output = torch.stack(out_list, dim=0)              # (batch, vocab_size, out_dim)

        return output


class GCNBranch(nn.Module):
    """
    GCN trên vocabulary graph, ĐỘC LẬP với BERT.
    Có embedding layer riêng, chạy graph convolution,
    rồi pool thành 1 vector per sample.

    Input:  vocab_adj_list, gcn_swop_eye, input_ids
    Output: (batch, output_dim)
    """

    def __init__(self, vocab_size, embed_dim, gcn_hidden_dim=128,
                 gcn_output_dim=64, num_gcn_layers=2, dropout=0.2):
        """
        Args:
            vocab_size:     kích thước address_to_index (= gcn_adj_dim)
            embed_dim:      chiều embedding cho mỗi vocab node
            gcn_hidden_dim: hidden dim của GCN layers
            gcn_output_dim: output dim cuối cùng
            num_gcn_layers: số GCN layers
            dropout:        dropout rate
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

        # Embedding riêng cho GCN (KHÔNG dùng BERT embeddings)
        self.node_embedding = nn.Embedding(vocab_size, embed_dim)

        # GCN layers
        self.gcn_layers = nn.ModuleList()
        for i in range(num_gcn_layers):
            in_d = embed_dim if i == 0 else gcn_hidden_dim
            out_d = gcn_hidden_dim if i < num_gcn_layers - 1 else gcn_hidden_dim
            self.gcn_layers.append(VocabGCNLayer(in_d, out_d, dropout))

        # Pool + project → fixed output dim
        self.pool_fc = nn.Sequential(
            nn.Linear(gcn_hidden_dim, gcn_output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.output_dim = gcn_output_dim

    def forward(self, vocab_adj_list, gcn_swop_eye, input_ids):
        """
        Args:
            vocab_adj_list: list[sparse tensor], mỗi cái shape (vocab_size, vocab_size)
            gcn_swop_eye:   (batch, vocab_size, seq_len) — mapping token → vocab
            input_ids:      (batch, seq_len) — dùng để biết token nào active

        Returns:
            (batch, output_dim)
        """
        # Lấy node embeddings cho tất cả vocab nodes
        all_indices = torch.arange(self.vocab_size, device=input_ids.device)
        node_embeds = self.node_embedding(all_indices)  # (vocab_size, embed_dim)

        # Expand cho batch: (batch, vocab_size, embed_dim)
        batch_size = input_ids.size(0)
        x = node_embeds.unsqueeze(0).expand(batch_size, -1, -1)

        # Chạy GCN layers (dùng adj đầu tiên, mở rộng được cho multi-adj)
        adj = vocab_adj_list[0]
        for gcn_layer in self.gcn_layers:
            x = F.relu(gcn_layer(adj, x))  # (batch, vocab_size, gcn_hidden_dim)

        # Map token → vocab representation qua gcn_swop_eye
        # gcn_swop_eye: (batch, vocab_size, seq_len)
        # x: (batch, vocab_size, gcn_hidden_dim)
        # doc_repr = gcn_swop_eye^T × x → (batch, seq_len, gcn_hidden_dim)
        doc_repr = gcn_swop_eye.transpose(1, 2).matmul(x)  # (batch, seq_len, gcn_hidden_dim)

        # Mean pooling over sequence (chỉ lấy non-padding positions)
        # Dùng input_ids > 0 làm mask
        mask = (input_ids > 0).float().unsqueeze(-1)  # (batch, seq_len, 1)
        masked_repr = doc_repr * mask
        lengths = mask.sum(dim=1).clamp(min=1.0)  # (batch, 1)
        pooled = masked_repr.sum(dim=1) / lengths  # (batch, gcn_hidden_dim)

        # Project → output_dim
        output = self.pool_fc(pooled)  # (batch, gcn_output_dim)

        return output


# ============================================================
# 3. GRU BRANCH — Time-series
# ============================================================
class GRUBranch(nn.Module):
    """GRU cho time-series features."""

    def __init__(self, input_size=10, hidden_size=64,
                 num_layers=2, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.output_dim = hidden_size

    def forward(self, x):
        """
        x: (batch, seq_len, input_size)
        return: (batch, hidden_size)
        """
        out, _ = self.gru(x)
        return out[:, -1, :]


# ============================================================
# 4. ATTENTION FUSION — fuse N branches
# ============================================================
class AttentionFusion(nn.Module):
    """
    Attention-based fusion cho N branches.
    Project → Attention weights → Weighted sum.
    """

    def __init__(self, branch_dims, common_dim=256, dropout=0.2):
        """
        Args:
            branch_dims: list[int], e.g. [768, 64, 64] cho [BERT, GCN, GRU]
            common_dim:  chiều không gian chung
        """
        super().__init__()
        self.n_branches = len(branch_dims)
        self.common_dim = common_dim

        # Project mỗi branch về common_dim
        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, common_dim),
                nn.LayerNorm(common_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            for dim in branch_dims
        ])

        # Attention scores
        self.attention = nn.Sequential(
            nn.Linear(common_dim * self.n_branches, common_dim),
            nn.Tanh(),
            nn.Linear(common_dim, self.n_branches),
        )

        self.output_dim = common_dim

    def forward(self, branch_outputs):
        """
        Args:
            branch_outputs: list[Tensor], mỗi tensor (batch, branch_dim_i)
        Returns:
            fused: (batch, common_dim)
            attn_weights: (batch, n_branches)
        """
        projected = [proj(feat) for proj, feat in zip(self.projections, branch_outputs)]
        stacked = torch.stack(projected, dim=1)  # (batch, n_branches, common_dim)

        concat_all = torch.cat(projected, dim=-1)  # (batch, common_dim * n_branches)
        attn_scores = self.attention(concat_all)    # (batch, n_branches)
        attn_weights = F.softmax(attn_scores, dim=-1)

        fused = (attn_weights.unsqueeze(-1) * stacked).sum(dim=1)  # (batch, common_dim)
        return fused, attn_weights


# ============================================================
# 5. THREE BRANCH FUSION MODEL
# ============================================================
class ThreeBranchFusionModel(nn.Module):
    """
    3 nhánh độc lập → 1 Attention Fusion → Classifier.

        BERT (768) ─┐
        GCN  (64)  ──┤→ Attention Fusion (3 weights) → MLP → 0/1
        GRU  (64)  ─┘

    α₁, α₂, α₃ được học per-sample qua attention.
    """

    def __init__(
        self,
        bert_branch,
        gcn_branch,
        gru_branch,
        num_classes=2,
        common_dim=256,
        dropout=0.2,
        freeze_bert=False,
        freeze_gcn=False,
        freeze_gru=False,
    ):
        super().__init__()

        self.bert_branch = bert_branch
        self.gcn_branch = gcn_branch
        self.gru_branch = gru_branch

        # Freeze
        if freeze_bert:
            for p in self.bert_branch.parameters():
                p.requires_grad = False
        if freeze_gcn:
            for p in self.gcn_branch.parameters():
                p.requires_grad = False
        if freeze_gru:
            for p in self.gru_branch.parameters():
                p.requires_grad = False

        # Fusion
        branch_dims = [
            bert_branch.output_dim,  # 768
            gcn_branch.output_dim,   # gcn_output_dim
            gru_branch.output_dim,   # hidden_size
        ]
        self.fusion = AttentionFusion(branch_dims, common_dim, dropout)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(self.fusion.output_dim, self.fusion.output_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.fusion.output_dim // 2, num_classes),
        )

    def forward(self, bert_inputs, gcn_inputs, gru_input):
        """
        Args:
            bert_inputs: dict {input_ids, token_type_ids, attention_mask}
            gcn_inputs:  dict {vocab_adj_list, gcn_swop_eye, input_ids}
            gru_input:   Tensor (batch, seq_len, input_size)

        Returns:
            logits: (batch, num_classes)
            attn_weights: (batch, 3) → [α_bert, α_gcn, α_gru]
        """
        # Branch 1: BERT
        bert_out = self.bert_branch(**bert_inputs)  # (batch, 768)

        # Branch 2: GCN
        gcn_out = self.gcn_branch(**gcn_inputs)  # (batch, gcn_output_dim)

        # Branch 3: GRU
        gru_out = self.gru_branch(gru_input)  # (batch, hidden_size)

        # Fusion
        fused, attn_weights = self.fusion([bert_out, gcn_out, gru_out])

        # Classify
        logits = self.classifier(fused)

        return logits, attn_weights