"""
train_three_branch_concat.py

Training script cho ThreeBranchConcatModel:
    BERT + GCN + GRU → Concat Fusion → Classifier

Cách chạy:
    python train_three_branch_concat.py --ds Dataset
    python train_three_branch_concat.py --ds Dataset --bert_dir ./mlm_output/
    python train_three_branch_concat.py --ds Dataset --freeze_bert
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
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader, Dataset

from pytorch_pretrained_bert.optimization import BertAdam
from pytorch_pretrained_bert.modeling import BertModel
from pytorch_pretrained_bert.tokenization import BertTokenizer

from env_config import env_config
from ThreeBranchConcat import (
    BERTBranch, GCNBranch, GRUBranch,
    ThreeBranchConcatModel,
)
from utils import (
    InputExample,
    get_class_count_and_weight,
    sparse_scipy2torch,
)


# ============================================================
# GLOBAL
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
# ARGS + CONFIG
# ============================================================
def parse_args():
    p = argparse.ArgumentParser(description="Train 3-Branch Concat: BERT+GCN+GRU")
    p.add_argument("--ds", type=str, default="Dataset")
    p.add_argument("--timeseries_dir", type=str, default="")
    p.add_argument("--bert_dir", type=str, default="")
    p.add_argument("--gcn_embed_dim", type=int, default=128)
    p.add_argument("--gcn_hidden_dim", type=int, default=128)
    p.add_argument("--gcn_output_dim", type=int, default=64)
    p.add_argument("--gcn_num_layers", type=int, default=2)
    p.add_argument("--gru_input_size", type=int, default=10)
    p.add_argument("--gru_hidden_size", type=int, default=64)
    p.add_argument("--gru_num_layers", type=int, default=2)
    p.add_argument("--common_dim", type=int, default=256)
    p.add_argument("--epochs", type=int, default=9)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=8e-6)
    p.add_argument("--l2", type=float, default=0.001)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--freeze_bert", action="store_true")
    p.add_argument("--freeze_gcn", action="store_true")
    p.add_argument("--freeze_gru", action="store_true")
    p.add_argument("--validate_program", action="store_true")
    p.add_argument("--output_dir", type=str, default="./output_3branch_concat/")
    return p.parse_args()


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
        f"3BranchConcat_gcn{cfg['gcn_output_dim']}_gru{cfg['gru_hidden_size']}_{args.ds}.pt"
    )
    os.makedirs(cfg["output_dir"], exist_ok=True)
    return cfg


def print_config(cfg):
    print("\n" + "=" * 60)
    print("  THREE-BRANCH CONCAT FUSION")
    print("  BERT + GCN + GRU → Concat → MLP")
    print("=" * 60)
    print(f"  Dataset:       {cfg['dataset']}")
    print(f"  BERT source:   {cfg['bert_model_scale']}")
    print(f"  GCN:           embed={cfg['gcn_embed_dim']}, hidden={cfg['gcn_hidden_dim']}, "
          f"output={cfg['gcn_output_dim']}")
    print(f"  GRU:           hidden={cfg['gru_hidden_size']}")
    print(f"  Common dim:    {cfg['common_dim']}")
    print(f"  LR: {cfg['learning_rate']} | Epochs: {cfg['total_train_epochs']} | "
          f"Batch: {cfg['batch_size']}")
    print(f"  Freeze:        BERT={cfg['freeze_bert']}, GCN={cfg['freeze_gcn']}, "
          f"GRU={cfg['freeze_gru']}")
    print(f"  Device:        {DEVICE}")
    print(f"  Model file:    {cfg['model_file']}")
    print("=" * 60 + "\n")


# ============================================================
# DATA
# ============================================================
def load_pickle(path):
    with open(path, "rb") as f:
        return pkl.load(f, encoding="latin1")


def load_data(cfg):
    data_dir = cfg["data_dir"]
    ds = cfg["dataset"]
    print("[Data] Loading...")

    names = ["labels", "train_y", "train_y_prob", "valid_y", "valid_y_prob",
             "test_y", "test_y_prob", "shuffled_clean_docs", "address_to_index"]
    objects = {}
    for name in names:
        objects[name] = load_pickle(os.path.join(data_dir, f"data_{ds}.{name}"))

    npz = np.load(os.path.join(data_dir, "norm_adj_coo.npz"))
    a_hat = sp.coo_matrix(
        (npz["data"], (npz["row"], npz["col"])), shape=tuple(npz["shape"]),
    )
    gcn_adj_list = [sparse_scipy2torch(a_hat).to(DEVICE)]

    ts_dir = cfg["timeseries_dir"]
    tp = os.path.join(ts_dir, "X_timeseries_train.npy")
    if os.path.exists(tp):
        X_tr = np.load(tp)
        X_va = np.load(os.path.join(ts_dir, "X_timeseries_valid.npy"))
        X_te = np.load(os.path.join(ts_dir, "X_timeseries_test.npy"))
    else:
        X_all = np.load(os.path.join(ts_dir, "X_timeseries.npy"))
        ts_ = len(objects["train_y"])
        vs_ = len(objects["valid_y"])
        X_tr, X_va, X_te = X_all[:ts_], X_all[ts_:ts_+vs_], X_all[ts_+vs_:]

    print(f"  Train: {len(objects['train_y'])} | Valid: {len(objects['valid_y'])} | "
          f"Test: {len(objects['test_y'])}")
    return objects, gcn_adj_list, X_tr, X_va, X_te


def build_examples(objects):
    label2idx = objects["labels"][0]
    train_y, valid_y, test_y = objects["train_y"], objects["valid_y"], objects["test_y"]
    y = np.hstack((train_y, valid_y, test_y))
    y_prob = np.vstack((objects["train_y_prob"], objects["valid_y_prob"], objects["test_y_prob"]))
    docs = objects["shuffled_clean_docs"]
    examples = [InputExample(i, docs[i].strip(), confidence=y_prob[i], label=y[i])
                for i in range(len(docs))]
    ts, vs = len(train_y), len(valid_y)
    return {
        "label2idx": label2idx,
        "train_examples": examples[:ts],
        "valid_examples": examples[ts:ts+vs],
        "test_examples": examples[ts+vs:],
        "num_classes": len(label2idx),
        "train_y": train_y,
    }


# ============================================================
# DATASET
# ============================================================
def tokenize_for_bert(text, tokenizer, max_seq_len):
    tokens = text.split()
    if len(tokens) > max_seq_len - 2:
        tokens = tokens[:max_seq_len - 2]
    tokens = ["[CLS]"] + tokens + ["[SEP]"]
    input_ids = tokenizer.convert_tokens_to_ids(tokens)
    return input_ids, [1]*len(input_ids), [0]*len(input_ids)


def get_gcn_vocab_ids(text, gcn_vocab_map, max_seq_len):
    tokens = text.split()
    if len(tokens) > max_seq_len - 2:
        tokens = tokens[:max_seq_len - 2]
    return [gcn_vocab_map.get(w, -1) for w in tokens]


class ThreeBranchDataset(Dataset):
    def __init__(self, examples, X_ts, tokenizer, gcn_vocab_map, max_seq_len):
        assert len(examples) == len(X_ts)
        self.examples, self.X_ts = examples, X_ts
        self.tokenizer, self.gcn_vocab_map = tokenizer, gcn_vocab_map
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        ids, mask, segs = tokenize_for_bert(ex.text_a, self.tokenizer, self.max_seq_len)
        gcn_ids = get_gcn_vocab_ids(ex.text_a, self.gcn_vocab_map, self.max_seq_len)
        return ids, mask, segs, ex.confidence, ex.label, gcn_ids, self.X_ts[idx]

    def pad(self, batch):
        gcn_vocab_size = len(self.gcn_vocab_map)
        max_len = max(len(s[0]) for s in batch)

        def pad1d(i, tl):
            return [s[i]+[0]*(tl-len(s[i])) for s in batch]

        input_ids = torch.tensor(pad1d(0, max_len), dtype=torch.long)
        input_mask = torch.tensor(pad1d(1, max_len), dtype=torch.long)
        segment_ids = torch.tensor(pad1d(2, max_len), dtype=torch.long)
        confidences = torch.tensor([s[3] for s in batch], dtype=torch.float)
        label_ids = torch.tensor([s[4] for s in batch], dtype=torch.long)

        gcn_padded = [[-1]+s[5]+[-1]*(max_len-len(s[5])-1) for s in batch]
        gcn_flat = np.array(gcn_padded).reshape(-1)
        gcn_eye = torch.eye(gcn_vocab_size+1)[gcn_flat][:, :-1]
        gcn_eye = gcn_eye.view(len(batch), -1, gcn_vocab_size).transpose(1, 2)

        timeseries = torch.tensor(np.array([s[6] for s in batch]), dtype=torch.float32)

        return input_ids, input_mask, segment_ids, confidences, label_ids, gcn_eye, timeseries


def build_dataloader(examples, X_ts, tokenizer, a2i, max_sl, bs, shuffle=False):
    ds = ThreeBranchDataset(examples, X_ts, tokenizer, a2i, max_sl)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=4, collate_fn=ds.pad)


# ============================================================
# MODEL
# ============================================================
def build_model(cfg, label2idx, gcn_vocab_size):
    print("\n[Model] Building ThreeBranchConcatModel...")
    bert_model = BertModel.from_pretrained(cfg["bert_model_scale"])
    bert_branch = BERTBranch(bert_model)
    print(f"  BERT: {bert_branch.output_dim}-dim")

    gcn_branch = GCNBranch(
        vocab_size=gcn_vocab_size, embed_dim=cfg["gcn_embed_dim"],
        gcn_hidden_dim=cfg["gcn_hidden_dim"], gcn_output_dim=cfg["gcn_output_dim"],
        num_gcn_layers=cfg["gcn_num_layers"], dropout=cfg["dropout_rate"],
    )
    print(f"  GCN: {gcn_branch.output_dim}-dim")

    gru_branch = GRUBranch(
        input_size=cfg["gru_input_size"], hidden_size=cfg["gru_hidden_size"],
        num_layers=cfg["gru_num_layers"], dropout=cfg["dropout_rate"],
    )
    print(f"  GRU: {gru_branch.output_dim}-dim")

    model = ThreeBranchConcatModel(
        bert_branch, gcn_branch, gru_branch,
        num_classes=len(label2idx), common_dim=cfg["common_dim"],
        dropout=cfg["dropout_rate"], freeze_bert=cfg["freeze_bert"],
        freeze_gcn=cfg["freeze_gcn"], freeze_gru=cfg["freeze_gru"],
    )

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Params: {total:,} (trainable: {trainable:,})")
    model.to(DEVICE)
    return model


# ============================================================
# EVALUATE
# ============================================================
def evaluate(model, gcn_adj_list, loader, loss_weight, num_classes, epoch, name="Valid"):
    model.eval()
    all_preds, all_labels = [], []
    total_loss, total_correct, total_samples = 0.0, 0, 0

    with torch.no_grad():
        for batch in loader:
            batch = tuple(t.to(DEVICE) for t in batch)
            input_ids, input_mask, segment_ids, _, label_ids, gcn_eye, ts = batch

            logits = model(
                {"input_ids": input_ids, "token_type_ids": segment_ids,
                 "attention_mask": input_mask},
                {"vocab_adj_list": gcn_adj_list, "gcn_swop_eye": gcn_eye,
                 "input_ids": input_ids},
                ts,
            )

            loss = F.cross_entropy(logits.view(-1, num_classes), label_ids, weight=loss_weight)
            total_loss += loss.item()
            _, pred = torch.max(logits, -1)
            all_preds.extend(pred.cpu().tolist())
            all_labels.extend(label_ids.cpu().tolist())
            total_correct += pred.eq(label_ids).sum().item()
            total_samples += len(label_ids)

    y_true, y_pred = np.array(all_labels), np.array(all_preds)
    wf1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    acc = total_correct / total_samples

    print(f"\n--- {name} (Epoch {epoch}) ---")
    print(classification_report(y_true, y_pred, digits=4, zero_division=0))
    print(f"  Loss: {total_loss:.4f} | Acc: {acc*100:.2f}% | wF1: {wf1*100:.2f}%")

    return total_loss, acc, wf1


# ============================================================
# TRAIN
# ============================================================
def train():
    args = parse_args()
    cfg = build_config(args)
    print_config(cfg)

    objects, gcn_adj_list, X_tr, X_va, X_te = load_data(cfg)
    info = build_examples(objects)
    label2idx = info["label2idx"]
    num_classes = info["num_classes"]
    a2i = objects["address_to_index"]
    gcn_vocab_size = len(a2i)

    actual_feat = X_tr.shape[-1]
    if actual_feat != cfg["gru_input_size"]:
        cfg["gru_input_size"] = actual_feat

    if args.validate_program:
        info["train_examples"] = [info["train_examples"][0]]
        info["valid_examples"] = [info["valid_examples"][0]]
        info["test_examples"] = [info["test_examples"][0]]
        X_tr, X_va, X_te = X_tr[:1], X_va[:1], X_te[:1]

    tokenizer = BertTokenizer.from_pretrained(
        cfg["bert_model_scale"], do_lower_case=cfg["do_lower_case"]
    )

    train_loader = build_dataloader(
        info["train_examples"], X_tr, tokenizer, a2i,
        cfg["max_seq_length"], cfg["batch_size"], shuffle=True,
    )
    valid_loader = build_dataloader(
        info["valid_examples"], X_va, tokenizer, a2i,
        cfg["max_seq_length"], cfg["batch_size"],
    )
    test_loader = build_dataloader(
        info["test_examples"], X_te, tokenizer, a2i,
        cfg["max_seq_length"], cfg["batch_size"],
    )

    cn, cw = get_class_count_and_weight(info["train_y"], num_classes)
    loss_weight = torch.tensor(cw, dtype=torch.float).to(DEVICE)

    gc.collect()
    model = build_model(cfg, label2idx, gcn_vocab_size)

    # Optimizer
    param_groups = []
    if not cfg["freeze_bert"]:
        param_groups.append({"params": [p for p in model.bert_branch.parameters() if p.requires_grad],
                             "lr": cfg["learning_rate"]})
    if not cfg["freeze_gcn"]:
        param_groups.append({"params": [p for p in model.gcn_branch.parameters() if p.requires_grad],
                             "lr": cfg["learning_rate"] * 10})
    if not cfg["freeze_gru"]:
        param_groups.append({"params": [p for p in model.gru_branch.parameters() if p.requires_grad],
                             "lr": cfg["learning_rate"] * 10})
    param_groups.append({
        "params": list(model.fusion.parameters()) + list(model.classifier.parameters()),
        "lr": cfg["learning_rate"] * 5,
    })

    total_steps = int(len(train_loader) / cfg["gradient_accumulation_steps"] * cfg["total_train_epochs"])
    optimizer = BertAdam(param_groups, lr=cfg["learning_rate"],
                         warmup=cfg["warmup_proportion"], t_total=total_steps,
                         weight_decay=cfg["weight_decay"])

    print(f"\n  Train: {len(info['train_examples'])} | Valid: {len(info['valid_examples'])} | "
          f"Test: {len(info['test_examples'])}")
    print(f"  Steps: {total_steps}")
    print("\n" + "=" * 60 + "\n  TRAINING\n" + "=" * 60)

    start = time.time()
    best_vf1, best_vep = 0.0, -1
    best_tf1, best_tep = 0.0, -1
    tf1_when_vbest = 0.0

    for epoch in range(cfg["total_train_epochs"]):
        model.train()
        tr_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            batch = tuple(t.to(DEVICE) for t in batch)
            input_ids, input_mask, segment_ids, _, label_ids, gcn_eye, ts = batch

            logits = model(
                {"input_ids": input_ids, "token_type_ids": segment_ids,
                 "attention_mask": input_mask},
                {"vocab_adj_list": gcn_adj_list, "gcn_swop_eye": gcn_eye,
                 "input_ids": input_ids},
                ts,
            )

            loss = F.cross_entropy(logits.view(-1, num_classes), label_ids, weight=loss_weight)
            if cfg["gradient_accumulation_steps"] > 1:
                loss = loss / cfg["gradient_accumulation_steps"]
            loss.backward()
            tr_loss += loss.item()

            if (step+1) % cfg["gradient_accumulation_steps"] == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

            if step % 40 == 0:
                print(f"Epoch {epoch} [{step}/{len(train_loader)}] | "
                      f"Loss: {loss.item():.4f} | Time: {(time.time()-start)/60:.1f}m")

        print("\n" + "=" * 60)
        _, _, vf1 = evaluate(model, gcn_adj_list, valid_loader, loss_weight, num_classes, epoch, "Valid")
        _, _, tf1 = evaluate(model, gcn_adj_list, test_loader, loss_weight, num_classes, epoch, "Test")

        elapsed = (time.time()-start)/60
        print(f"\nEpoch {epoch} | Loss: {tr_loss:.4f} | "
              f"Valid wF1: {vf1*100:.2f}% | Test wF1: {tf1*100:.2f}% | {elapsed:.1f}m")

        if tf1 > best_tf1:
            best_tf1, best_tep = tf1, epoch

        if vf1 > best_vf1:
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                         "valid_f1": vf1, "test_f1": tf1, "config": cfg},
                        os.path.join(cfg["output_dir"], cfg["model_file"]))
            best_vf1, best_vep = vf1, epoch
            tf1_when_vbest = tf1
            print(f"  >>> Saved best (Valid wF1={vf1*100:.2f}%)")

        print("=" * 60)

    total_time = (time.time()-start)/60
    print("\n" + "#" * 60)
    print("  TRAINING COMPLETE")
    print("#" * 60)
    print(f"  Total time:               {total_time:.1f} min")
    print(f"  Best Valid wF1:           {best_vf1*100:.2f}% (epoch {best_vep})")
    print(f"  Test wF1 (valid best):    {tf1_when_vbest*100:.2f}%")
    print(f"  Test wF1 (absolute best): {best_tf1*100:.2f}% (epoch {best_tep})")
    print("#" * 60)


if __name__ == "__main__":
    train()