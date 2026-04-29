"""
train_three_branch.py

Training script cho ThreeBranchFusionModel:
    BERT (standalone) + GCN (standalone) + GRU (standalone)
    → Attention Fusion → Classifier

KHÔNG dùng DynamicFusionLayer / Gumbel softmax.
3 nhánh ngang hàng, 1 Attention Fusion duy nhất.

Cách chạy:
    python train_three_branch.py --ds Dataset
    python train_three_branch.py --ds Dataset --bert_dir ./mlm_output/
    python train_three_branch.py --ds Dataset --freeze_bert
    python train_three_branch.py --ds Dataset --gru_hidden_size 128
"""

import argparse
import gc
import os
import pickle as pkl
import random
import time
import warnings

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset

from pytorch_pretrained_bert.optimization import BertAdam
from pytorch_pretrained_bert.modeling import BertModel
from pytorch_pretrained_bert.tokenization import BertTokenizer

from env_config import env_config
from ThreeBranchModel import (
    AttentionFusion,
    BERTBranch,
    GCNBranch,
    GRUBranch,
    ThreeBranchFusionModel,
)
from utils import (
    InputExample,
    get_class_count_and_weight,
    sparse_scipy2torch,
)


# ============================================================
# 0. GLOBAL
# ============================================================
random.seed(env_config.GLOBAL_SEED)
np.random.seed(env_config.GLOBAL_SEED)
torch.manual_seed(env_config.GLOBAL_SEED)

CUDA_AVAILABLE = torch.cuda.is_available()
if CUDA_AVAILABLE:
    torch.cuda.manual_seed_all(env_config.GLOBAL_SEED)

DEVICE = torch.device("cuda:0" if CUDA_AVAILABLE else "cpu")
warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# 1. ARGS
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Train 3-Branch: BERT + GCN + GRU")

    # Data
    parser.add_argument("--ds", type=str, default="Dataset")
    parser.add_argument("--timeseries_dir", type=str, default="")

    # BERT
    parser.add_argument("--bert_dir", type=str, default="",
                        help="Domain-adapted BERT checkpoint")

    # GCN
    parser.add_argument("--gcn_embed_dim", type=int, default=128,
                        help="Node embedding dim cho GCN")
    parser.add_argument("--gcn_hidden_dim", type=int, default=128)
    parser.add_argument("--gcn_output_dim", type=int, default=64)
    parser.add_argument("--gcn_num_layers", type=int, default=2)

    # GRU
    parser.add_argument("--gru_input_size", type=int, default=10)
    parser.add_argument("--gru_hidden_size", type=int, default=64)
    parser.add_argument("--gru_num_layers", type=int, default=2)

    # Fusion
    parser.add_argument("--common_dim", type=int, default=256)

    # Training
    parser.add_argument("--epochs", type=int, default=9)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=8e-6)
    parser.add_argument("--l2", type=float, default=0.001)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--warmup", type=float, default=0.1)
    parser.add_argument("--grad_accum", type=int, default=1)

    # Freeze
    parser.add_argument("--freeze_bert", action="store_true")
    parser.add_argument("--freeze_gcn", action="store_true")
    parser.add_argument("--freeze_gru", action="store_true")

    # Misc
    parser.add_argument("--load", type=int, default=0)
    parser.add_argument("--validate_program", action="store_true")
    parser.add_argument("--output_dir", type=str, default="./output_3branch/")

    return parser.parse_args()


# ============================================================
# 2. CONFIG
# ============================================================
def build_config(args):
    cfg = {
        "dataset": args.ds,
        "gcn_embed_dim": args.gcn_embed_dim,
        "gcn_hidden_dim": args.gcn_hidden_dim,
        "gcn_output_dim": args.gcn_output_dim,
        "gcn_num_layers": args.gcn_num_layers,
        "gru_input_size": args.gru_input_size,
        "gru_hidden_size": args.gru_hidden_size,
        "gru_num_layers": args.gru_num_layers,
        "common_dim": args.common_dim,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.l2,
        "dropout_rate": args.dropout,
        "warmup_proportion": args.warmup,
        "gradient_accumulation_steps": args.grad_accum,
        "total_train_epochs": args.epochs,
        "freeze_bert": args.freeze_bert,
        "freeze_gcn": args.freeze_gcn,
        "freeze_gru": args.freeze_gru,
        "do_lower_case": True,
        "loss_criterion": "cle",
        "output_dir": args.output_dir,
        "bert_model_scale": "bert-base-uncased",
    }

    if args.bert_dir:
        cfg["bert_model_scale"] = args.bert_dir
    elif env_config.TRANSFORMERS_OFFLINE == 1:
        cfg["bert_model_scale"] = os.path.join(
            env_config.HUGGING_LOCAL_MODEL_FILES_PATH,
            f"hf-maintainers_{cfg['bert_model_scale']}",
        )

    cfg["max_seq_length"] = 200
    cfg["data_dir"] = f"data/preprocessed/{args.ds}"
    cfg["timeseries_dir"] = args.timeseries_dir or cfg["data_dir"]

    if args.validate_program:
        cfg["total_train_epochs"] = 1

    cfg["model_file"] = (
        f"3Branch_gcn{cfg['gcn_output_dim']}_gru{cfg['gru_hidden_size']}_{args.ds}.pt"
    )

    os.makedirs(cfg["output_dir"], exist_ok=True)
    return cfg


def print_config(cfg):
    print("\n" + "=" * 60)
    print("  THREE-BRANCH FUSION TRAINING")
    print("  BERT + GCN + GRU → Attention Fusion")
    print("=" * 60)
    print(f"  Dataset:          {cfg['dataset']}")
    print(f"  BERT source:      {cfg['bert_model_scale']}")
    print(f"  GCN:              embed={cfg['gcn_embed_dim']}, hidden={cfg['gcn_hidden_dim']}, "
          f"output={cfg['gcn_output_dim']}, layers={cfg['gcn_num_layers']}")
    print(f"  GRU:              hidden={cfg['gru_hidden_size']}, layers={cfg['gru_num_layers']}")
    print(f"  Common dim:       {cfg['common_dim']}")
    print(f"  Batch size:       {cfg['batch_size']}")
    print(f"  Learning rate:    {cfg['learning_rate']}")
    print(f"  Epochs:           {cfg['total_train_epochs']}")
    print(f"  Freeze BERT:      {cfg['freeze_bert']}")
    print(f"  Freeze GCN:       {cfg['freeze_gcn']}")
    print(f"  Freeze GRU:       {cfg['freeze_gru']}")
    print(f"  Device:           {DEVICE}")
    print(f"  Model file:       {cfg['model_file']}")
    print("=" * 60 + "\n")


# ============================================================
# 3. DATA LOADING
# ============================================================
def load_pickle(path):
    with open(path, "rb") as f:
        return pkl.load(f, encoding="latin1")


def load_data(cfg):
    """Load text data + GCN adj + timeseries."""
    data_dir = cfg["data_dir"]
    ds = cfg["dataset"]

    print("[Data] Loading...")

    # Labels + docs
    names = ["labels", "train_y", "train_y_prob", "valid_y", "valid_y_prob",
             "test_y", "test_y_prob", "shuffled_clean_docs", "address_to_index"]
    objects = {}
    for name in names:
        objects[name] = load_pickle(os.path.join(data_dir, f"data_{ds}.{name}"))

    # GCN adjacency
    npz = np.load(os.path.join(data_dir, "norm_adj_coo.npz"))
    a_hat = sp.coo_matrix(
        (npz["data"], (npz["row"], npz["col"])),
        shape=tuple(npz["shape"]),
    )
    gcn_adj_list = [sparse_scipy2torch(a_hat).to(DEVICE)]

    # Timeseries
    ts_dir = cfg["timeseries_dir"]
    train_path = os.path.join(ts_dir, "X_timeseries_train.npy")
    if os.path.exists(train_path):
        X_ts_train = np.load(train_path)
        X_ts_valid = np.load(os.path.join(ts_dir, "X_timeseries_valid.npy"))
        X_ts_test = np.load(os.path.join(ts_dir, "X_timeseries_test.npy"))
    else:
        all_path = os.path.join(ts_dir, "X_timeseries.npy")
        X_all = np.load(all_path)
        train_size = len(objects["train_y"])
        valid_size = len(objects["valid_y"])
        X_ts_train = X_all[:train_size]
        X_ts_valid = X_all[train_size:train_size + valid_size]
        X_ts_test = X_all[train_size + valid_size:]

    print(f"  Train: {len(objects['train_y'])} | Valid: {len(objects['valid_y'])} | "
          f"Test: {len(objects['test_y'])}")
    print(f"  GCN adj: {a_hat.shape} | Timeseries: {X_ts_train.shape}")

    return objects, gcn_adj_list, X_ts_train, X_ts_valid, X_ts_test


def build_examples(objects):
    """Build InputExample list."""
    label2idx = objects["labels"][0]
    train_y = objects["train_y"]
    valid_y = objects["valid_y"]
    test_y = objects["test_y"]
    y = np.hstack((train_y, valid_y, test_y))
    y_prob = np.vstack((objects["train_y_prob"], objects["valid_y_prob"], objects["test_y_prob"]))
    docs = objects["shuffled_clean_docs"]

    examples = [InputExample(i, docs[i].strip(), confidence=y_prob[i], label=y[i])
                for i in range(len(docs))]

    ts = len(train_y)
    vs = len(valid_y)
    return {
        "label2idx": label2idx,
        "train_examples": examples[:ts],
        "valid_examples": examples[ts:ts + vs],
        "test_examples": examples[ts + vs:],
        "num_classes": len(label2idx),
        "train_y": train_y,
    }


# ============================================================
# 4. DATASET — 3 inputs (BERT + GCN + GRU)
# ============================================================
def tokenize_for_bert(text, tokenizer, max_seq_len):
    """Standard BERT tokenization: [CLS] tokens [SEP]."""
    tokens = text.split()
    if len(tokens) > max_seq_len - 2:
        tokens = tokens[:max_seq_len - 2]

    tokens = ["[CLS]"] + tokens + ["[SEP]"]
    input_ids = tokenizer.convert_tokens_to_ids(tokens)
    input_mask = [1] * len(input_ids)
    segment_ids = [0] * len(input_ids)

    return input_ids, input_mask, segment_ids


def get_gcn_vocab_ids(text, gcn_vocab_map, max_seq_len):
    """Map mỗi token → index trong GCN vocab. Truncate giống BERT."""
    tokens = text.split()
    if len(tokens) > max_seq_len - 2:
        tokens = tokens[:max_seq_len - 2]
    gcn_ids = []
    for word in tokens:
        if word in gcn_vocab_map:
            gcn_ids.append(gcn_vocab_map[word])
        else:
            gcn_ids.append(-1)
    return gcn_ids


class ThreeBranchDataset(Dataset):
    """Dataset cho 3 branches."""

    def __init__(self, examples, X_timeseries, tokenizer, gcn_vocab_map, max_seq_len):
        assert len(examples) == len(X_timeseries)
        self.examples = examples
        self.X_timeseries = X_timeseries
        self.tokenizer = tokenizer
        self.gcn_vocab_map = gcn_vocab_map
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        text = ex.text_a

        # BERT tokenization
        input_ids, input_mask, segment_ids = tokenize_for_bert(
            text, self.tokenizer, self.max_seq_len
        )

        # GCN vocab ids
        gcn_vocab_ids = get_gcn_vocab_ids(text, self.gcn_vocab_map, self.max_seq_len)

        # Timeseries
        ts = self.X_timeseries[idx]

        return (
            input_ids,      # 0: BERT
            input_mask,     # 1: BERT
            segment_ids,    # 2: BERT
            ex.confidence,  # 3: y_prob
            ex.label,       # 4: label
            gcn_vocab_ids,  # 5: GCN
            ts,             # 6: GRU timeseries
        )

    def pad(self, batch):
        """Custom collate: pad BERT + GCN + stack GRU."""
        gcn_vocab_size = len(self.gcn_vocab_map)
        seq_lens = [len(sample[0]) for sample in batch]
        max_len = max(seq_lens)

        def pad_1d(i, target_len, pad_val=0):
            return [sample[i] + [pad_val] * (target_len - len(sample[i]))
                    for sample in batch]

        def pad_gcn_ids(i, target_len):
            return [sample[i] + [-1] * (target_len - len(sample[i]))
                    for sample in batch]

        # BERT tensors
        batch_input_ids = torch.tensor(pad_1d(0, max_len), dtype=torch.long)
        batch_input_mask = torch.tensor(pad_1d(1, max_len), dtype=torch.long)
        batch_segment_ids = torch.tensor(pad_1d(2, max_len), dtype=torch.long)
        batch_confidences = torch.tensor([s[3] for s in batch], dtype=torch.float)
        batch_label_ids = torch.tensor([s[4] for s in batch], dtype=torch.long)

        # GCN swap eye (mapping token positions → vocab indices)
        # gcn_vocab_ids length = number of text tokens (without [CLS] and [SEP])
        # Need to align with BERT sequence including [CLS] and [SEP]
        gcn_ids_padded = []
        for sample in batch:
            raw_ids = sample[5]  # gcn_vocab_ids (without [CLS]/[SEP])
            # Add -1 for [CLS] at start, -1 for [SEP] at end, pad rest
            padded = [-1] + raw_ids + [-1] * (max_len - len(raw_ids) - 1)
            gcn_ids_padded.append(padded)

        gcn_ids_flat = np.array(gcn_ids_padded).reshape(-1)
        batch_gcn_swop_eye = torch.eye(gcn_vocab_size + 1)[gcn_ids_flat][:, :-1]
        batch_gcn_swop_eye = batch_gcn_swop_eye.view(
            len(batch), -1, gcn_vocab_size
        ).transpose(1, 2)

        # GRU timeseries
        batch_timeseries = torch.tensor(
            np.array([s[6] for s in batch]), dtype=torch.float32
        )

        return (
            batch_input_ids,     # 0
            batch_input_mask,    # 1
            batch_segment_ids,   # 2
            batch_confidences,   # 3
            batch_label_ids,     # 4
            batch_gcn_swop_eye,  # 5
            batch_timeseries,    # 6
        )


def build_dataloader(examples, X_ts, tokenizer, address_to_index,
                     max_seq_len, batch_size, shuffle=False):
    dataset = ThreeBranchDataset(
        examples, X_ts, tokenizer, address_to_index, max_seq_len,
    )
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=4, collate_fn=dataset.pad,
    )


# ============================================================
# 5. BUILD MODEL
# ============================================================
def build_model(cfg, label2idx, gcn_vocab_size, gcn_adj_list):
    print("\n[Model] Building ThreeBranchFusionModel...")

    # --- BERT Branch ---
    print(f"  BERT: loading from {cfg['bert_model_scale']}")
    bert_model = BertModel.from_pretrained(cfg["bert_model_scale"])
    bert_branch = BERTBranch(bert_model)
    print(f"  BERT output: {bert_branch.output_dim}-dim")

    # --- GCN Branch ---
    gcn_branch = GCNBranch(
        vocab_size=gcn_vocab_size,
        embed_dim=cfg["gcn_embed_dim"],
        gcn_hidden_dim=cfg["gcn_hidden_dim"],
        gcn_output_dim=cfg["gcn_output_dim"],
        num_gcn_layers=cfg["gcn_num_layers"],
        dropout=cfg["dropout_rate"],
    )
    print(f"  GCN output: {gcn_branch.output_dim}-dim")

    # --- GRU Branch ---
    gru_branch = GRUBranch(
        input_size=cfg["gru_input_size"],
        hidden_size=cfg["gru_hidden_size"],
        num_layers=cfg["gru_num_layers"],
        dropout=cfg["dropout_rate"],
    )
    print(f"  GRU output: {gru_branch.output_dim}-dim")

    # --- Fusion ---
    model = ThreeBranchFusionModel(
        bert_branch=bert_branch,
        gcn_branch=gcn_branch,
        gru_branch=gru_branch,
        num_classes=len(label2idx),
        common_dim=cfg["common_dim"],
        dropout=cfg["dropout_rate"],
        freeze_bert=cfg["freeze_bert"],
        freeze_gcn=cfg["freeze_gcn"],
        freeze_gru=cfg["freeze_gru"],
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params:     {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}")

    model.to(DEVICE)
    return model


# ============================================================
# 6. EVALUATE
# ============================================================
def evaluate(model, gcn_adj_list, dataloader, cfg, loss_weight, num_classes, epoch, name="Valid"):
    model.eval()
    all_preds, all_labels, all_attn = [], [], []
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for batch in dataloader:
            batch = tuple(t.to(DEVICE) for t in batch)
            (input_ids, input_mask, segment_ids, y_prob,
             label_ids, gcn_swop_eye, timeseries) = batch

            bert_inputs = {
                "input_ids": input_ids,
                "token_type_ids": segment_ids,
                "attention_mask": input_mask,
            }
            gcn_inputs = {
                "vocab_adj_list": gcn_adj_list,
                "gcn_swop_eye": gcn_swop_eye,
                "input_ids": input_ids,
            }

            logits, attn_weights = model(bert_inputs, gcn_inputs, timeseries)

            loss = F.cross_entropy(logits.view(-1, num_classes), label_ids, weight=loss_weight)
            total_loss += loss.item()

            _, predicted = torch.max(logits, -1)
            all_preds.extend(predicted.cpu().tolist())
            all_labels.extend(label_ids.cpu().tolist())
            total_correct += predicted.eq(label_ids).sum().item()
            total_samples += len(label_ids)

            if attn_weights is not None:
                all_attn.append(attn_weights.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    accuracy = total_correct / total_samples
    wf1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    attn_avg = None
    if all_attn:
        attn_avg = np.concatenate(all_attn, axis=0).mean(axis=0)

    print(f"\n--- {name} (Epoch {epoch}) ---")
    print(classification_report(y_true, y_pred, digits=4, zero_division=0))
    print(f"  Loss: {total_loss:.4f} | Acc: {accuracy*100:.2f}% | wF1: {wf1*100:.2f}%")

    if attn_avg is not None:
        print(f"  Avg attention: BERT={attn_avg[0]:.3f} | "
              f"GCN={attn_avg[1]:.3f} | GRU={attn_avg[2]:.3f}")

    return total_loss, accuracy, wf1, attn_avg


# ============================================================
# 7. TRAINING
# ============================================================
def train():
    args = parse_args()
    cfg = build_config(args)
    print_config(cfg)

    # Load data
    objects, gcn_adj_list, X_ts_train, X_ts_valid, X_ts_test = load_data(cfg)
    example_info = build_examples(objects)

    label2idx = example_info["label2idx"]
    train_examples = example_info["train_examples"]
    valid_examples = example_info["valid_examples"]
    test_examples = example_info["test_examples"]
    num_classes = example_info["num_classes"]
    address_to_index = objects["address_to_index"]
    gcn_vocab_size = len(address_to_index)

    # Auto-detect GRU input size
    actual_features = X_ts_train.shape[-1]
    if actual_features != cfg["gru_input_size"]:
        cfg["gru_input_size"] = actual_features

    if args.validate_program:
        train_examples = [train_examples[0]]
        valid_examples = [valid_examples[0]]
        test_examples = [test_examples[0]]
        X_ts_train = X_ts_train[:1]
        X_ts_valid = X_ts_valid[:1]
        X_ts_test = X_ts_test[:1]

    # Tokenizer
    tokenizer = BertTokenizer.from_pretrained(
        cfg["bert_model_scale"], do_lower_case=cfg["do_lower_case"]
    )

    # DataLoaders
    print("[DataLoader] Building...")
    train_loader = build_dataloader(
        train_examples, X_ts_train, tokenizer, address_to_index,
        cfg["max_seq_length"], cfg["batch_size"], shuffle=True,
    )
    valid_loader = build_dataloader(
        valid_examples, X_ts_valid, tokenizer, address_to_index,
        cfg["max_seq_length"], cfg["batch_size"], shuffle=False,
    )
    test_loader = build_dataloader(
        test_examples, X_ts_test, tokenizer, address_to_index,
        cfg["max_seq_length"], cfg["batch_size"], shuffle=False,
    )

    # Class weights
    train_classes_num, train_classes_weight = get_class_count_and_weight(
        example_info["train_y"], num_classes
    )
    loss_weight = torch.tensor(train_classes_weight, dtype=torch.float).to(DEVICE)

    # Model
    gc.collect()
    model = build_model(cfg, label2idx, gcn_vocab_size, gcn_adj_list)

    # Optimizer — different lr per branch
    param_groups = []
    if not cfg["freeze_bert"]:
        param_groups.append({
            "params": [p for p in model.bert_branch.parameters() if p.requires_grad],
            "lr": cfg["learning_rate"],
        })
    if not cfg["freeze_gcn"]:
        param_groups.append({
            "params": [p for p in model.gcn_branch.parameters() if p.requires_grad],
            "lr": cfg["learning_rate"] * 10,
        })
    if not cfg["freeze_gru"]:
        param_groups.append({
            "params": [p for p in model.gru_branch.parameters() if p.requires_grad],
            "lr": cfg["learning_rate"] * 10,
        })
    # Fusion + Classifier
    param_groups.append({
        "params": list(model.fusion.parameters()) + list(model.classifier.parameters()),
        "lr": cfg["learning_rate"] * 5,
    })

    total_train_steps = int(
        len(train_loader) / cfg["gradient_accumulation_steps"] * cfg["total_train_epochs"]
    )
    optimizer = BertAdam(
        param_groups, lr=cfg["learning_rate"],
        warmup=cfg["warmup_proportion"],
        t_total=total_train_steps,
        weight_decay=cfg["weight_decay"],
    )

    # Print summary
    print(f"\n  Train: {len(train_examples)} ({train_classes_num})")
    print(f"  Valid: {len(valid_examples)}")
    print(f"  Test:  {len(test_examples)}")
    print(f"  Total steps: {total_train_steps}")
    print("\n" + "=" * 60)
    print("  TRAINING START")
    print("=" * 60)

    # ---- Training loop ----
    train_start = time.time()
    best_valid_f1 = 0.0
    best_valid_epoch = -1
    best_test_f1 = 0.0
    best_test_epoch = -1
    test_f1_when_valid_best = 0.0
    history = {"train_loss": [], "valid_f1": [], "test_f1": [], "attn_weights": []}

    for epoch in range(cfg["total_train_epochs"]):
        model.train()
        tr_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            batch = tuple(t.to(DEVICE) for t in batch)
            (input_ids, input_mask, segment_ids, y_prob,
             label_ids, gcn_swop_eye, timeseries) = batch

            bert_inputs = {
                "input_ids": input_ids,
                "token_type_ids": segment_ids,
                "attention_mask": input_mask,
            }
            gcn_inputs = {
                "vocab_adj_list": gcn_adj_list,
                "gcn_swop_eye": gcn_swop_eye,
                "input_ids": input_ids,
            }

            logits, attn_weights = model(bert_inputs, gcn_inputs, timeseries)

            loss = F.cross_entropy(
                logits.view(-1, num_classes), label_ids, weight=loss_weight
            )

            if cfg["gradient_accumulation_steps"] > 1:
                loss = loss / cfg["gradient_accumulation_steps"]

            loss.backward()
            tr_loss += loss.item()

            if (step + 1) % cfg["gradient_accumulation_steps"] == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

            if step % 40 == 0:
                elapsed = (time.time() - train_start) / 60.0
                print(f"Epoch {epoch} [{step}/{len(train_loader)}] | "
                      f"Loss: {loss.item():.4f} | Time: {elapsed:.1f}m")

        # Evaluate
        print("\n" + "=" * 60)
        _, _, valid_f1, valid_attn = evaluate(
            model, gcn_adj_list, valid_loader, cfg, loss_weight, num_classes, epoch, "Valid"
        )
        _, _, test_f1, test_attn = evaluate(
            model, gcn_adj_list, test_loader, cfg, loss_weight, num_classes, epoch, "Test"
        )

        history["train_loss"].append(tr_loss)
        history["valid_f1"].append(valid_f1)
        history["test_f1"].append(test_f1)
        if valid_attn is not None:
            history["attn_weights"].append(valid_attn.tolist())

        elapsed = (time.time() - train_start) / 60.0
        print(f"\nEpoch {epoch} done | Train Loss: {tr_loss:.4f} | "
              f"Valid wF1: {valid_f1*100:.2f}% | Test wF1: {test_f1*100:.2f}% | "
              f"Time: {elapsed:.1f}m")

        if test_f1 > best_test_f1:
            best_test_f1 = test_f1
            best_test_epoch = epoch

        if valid_f1 > best_valid_f1:
            save_path = os.path.join(cfg["output_dir"], cfg["model_file"])
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "valid_f1": valid_f1,
                "test_f1": test_f1,
                "attn_weights": valid_attn.tolist() if valid_attn is not None else None,
                "config": cfg,
            }, save_path)
            best_valid_f1 = valid_f1
            best_valid_epoch = epoch
            test_f1_when_valid_best = test_f1
            print(f"  >>> Saved best (Valid wF1={valid_f1*100:.2f}%) → {save_path}")

        print("=" * 60)

    # Final report
    total_time = (time.time() - train_start) / 60.0
    print("\n" + "#" * 60)
    print("  TRAINING COMPLETE")
    print("#" * 60)
    print(f"  Total time:                  {total_time:.1f} minutes")
    print(f"  Best Valid wF1:              {best_valid_f1*100:.2f}% (epoch {best_valid_epoch})")
    print(f"  Test wF1 when valid best:    {test_f1_when_valid_best*100:.2f}%")
    print(f"  Best Test wF1 (absolute):    {best_test_f1*100:.2f}% (epoch {best_test_epoch})")

    if history["attn_weights"]:
        final_attn = history["attn_weights"][-1]
        print(f"\n  Final attention weights:")
        print(f"    BERT: {final_attn[0]:.3f}")
        print(f"    GCN:  {final_attn[1]:.3f}")
        print(f"    GRU:  {final_attn[2]:.3f}")

    print("#" * 60)

    history_path = os.path.join(cfg["output_dir"], "3branch_training_history.pkl")
    with open(history_path, "wb") as f:
        pkl.dump(history, f)
    print(f"\nHistory saved to: {history_path}")


if __name__ == "__main__":
    train()