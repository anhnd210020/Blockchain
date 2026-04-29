"""
train_bert_gru_concat.py

BERT + GRU → Concat Fusion → Classifier

Cách chạy:
    python train_bert_gru_concat.py --ds Dataset
    python train_bert_gru_concat.py --ds Dataset --bert_dir ./mlm_output/
"""

import argparse, gc, os, pickle as pkl, random, time, warnings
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
from BertGruConcat import BERTBranch, GRUBranch, BertGruConcatModel
from utils import InputExample, get_class_count_and_weight, sparse_scipy2torch

random.seed(env_config.GLOBAL_SEED)
np.random.seed(env_config.GLOBAL_SEED)
torch.manual_seed(env_config.GLOBAL_SEED)
CUDA_AVAILABLE = torch.cuda.is_available()
if CUDA_AVAILABLE:
    torch.cuda.manual_seed_all(env_config.GLOBAL_SEED)
DEVICE = torch.device("cuda:0" if CUDA_AVAILABLE else "cpu")
warnings.filterwarnings("ignore", category=UserWarning)


def parse_args():
    p = argparse.ArgumentParser(description="BERT + GRU Concat Fusion")
    p.add_argument("--ds", type=str, default="Dataset")
    p.add_argument("--timeseries_dir", type=str, default="")
    p.add_argument("--bert_dir", type=str, default="")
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
    p.add_argument("--freeze_gru", action="store_true")
    p.add_argument("--validate_program", action="store_true")
    p.add_argument("--output_dir", type=str, default="./output_bert_gru_concat/")
    return p.parse_args()


def build_config(args):
    cfg = {
        "dataset": args.ds,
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
    cfg["model_file"] = f"BertGruConcat_gru{cfg['gru_hidden_size']}_{args.ds}.pt"
    os.makedirs(cfg["output_dir"], exist_ok=True)
    return cfg


def print_config(cfg):
    print("\n" + "=" * 60)
    print("  BERT + GRU → CONCAT FUSION")
    print("=" * 60)
    print(f"  Dataset:     {cfg['dataset']}")
    print(f"  BERT:        {cfg['bert_model_scale']}")
    print(f"  GRU:         hidden={cfg['gru_hidden_size']}")
    print(f"  Common dim:  {cfg['common_dim']}")
    print(f"  LR: {cfg['learning_rate']} | Epochs: {cfg['total_train_epochs']}")
    print(f"  Freeze:      BERT={cfg['freeze_bert']}, GRU={cfg['freeze_gru']}")
    print(f"  Device:      {DEVICE}")
    print("=" * 60 + "\n")


# ---- DATA ----
def load_pickle(path):
    with open(path, "rb") as f:
        return pkl.load(f, encoding="latin1")


def load_data(cfg):
    dd, ds = cfg["data_dir"], cfg["dataset"]
    print("[Data] Loading...")
    names = ["labels", "train_y", "train_y_prob", "valid_y", "valid_y_prob",
             "test_y", "test_y_prob", "shuffled_clean_docs"]
    obj = {n: load_pickle(os.path.join(dd, f"data_{ds}.{n}")) for n in names}

    td = cfg["timeseries_dir"]
    tp = os.path.join(td, "X_timeseries_train.npy")
    if os.path.exists(tp):
        X_tr = np.load(tp)
        X_va = np.load(os.path.join(td, "X_timeseries_valid.npy"))
        X_te = np.load(os.path.join(td, "X_timeseries_test.npy"))
    else:
        X = np.load(os.path.join(td, "X_timeseries.npy"))
        t, v = len(obj["train_y"]), len(obj["valid_y"])
        X_tr, X_va, X_te = X[:t], X[t:t+v], X[t+v:]

    print(f"  Train: {len(obj['train_y'])} | Valid: {len(obj['valid_y'])} | Test: {len(obj['test_y'])}")
    return obj, X_tr, X_va, X_te


def build_examples(obj):
    l2i = obj["labels"][0]
    ty, vy, tey = obj["train_y"], obj["valid_y"], obj["test_y"]
    y = np.hstack((ty, vy, tey))
    yp = np.vstack((obj["train_y_prob"], obj["valid_y_prob"], obj["test_y_prob"]))
    docs = obj["shuffled_clean_docs"]
    exs = [InputExample(i, docs[i].strip(), confidence=yp[i], label=y[i]) for i in range(len(docs))]
    t, v = len(ty), len(vy)
    return {"label2idx": l2i, "train": exs[:t], "valid": exs[t:t+v],
            "test": exs[t+v:], "nc": len(l2i), "train_y": ty}


# ---- DATASET ----
def tokenize(text, tok, msl):
    tokens = text.split()
    if len(tokens) > msl - 2:
        tokens = tokens[:msl - 2]
    tokens = ["[CLS]"] + tokens + ["[SEP]"]
    ids = tok.convert_tokens_to_ids(tokens)
    return ids, [1]*len(ids), [0]*len(ids)


class BertGruDataset(Dataset):
    def __init__(self, examples, X_ts, tokenizer, max_seq_len):
        assert len(examples) == len(X_ts)
        self.examples, self.X_ts = examples, X_ts
        self.tokenizer, self.msl = tokenizer, max_seq_len

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        ids, mask, segs = tokenize(ex.text_a, self.tokenizer, self.msl)
        return ids, mask, segs, ex.confidence, ex.label, self.X_ts[idx]

    def pad(self, batch):
        ml = max(len(s[0]) for s in batch)
        def p1d(i, tl):
            return [s[i]+[0]*(tl-len(s[i])) for s in batch]
        return (
            torch.tensor(p1d(0, ml), dtype=torch.long),
            torch.tensor(p1d(1, ml), dtype=torch.long),
            torch.tensor(p1d(2, ml), dtype=torch.long),
            torch.tensor([s[3] for s in batch], dtype=torch.float),
            torch.tensor([s[4] for s in batch], dtype=torch.long),
            torch.tensor(np.array([s[5] for s in batch]), dtype=torch.float32),
        )


def make_loader(exs, X, tok, msl, bs, shuffle=False):
    ds = BertGruDataset(exs, X, tok, msl)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=4, collate_fn=ds.pad)


# ---- EVAL ----
def evaluate(model, loader, lw, nc, epoch, name="Valid"):
    model.eval()
    preds, labels = [], []
    tloss, tc, tn = 0.0, 0, 0
    with torch.no_grad():
        for batch in loader:
            batch = tuple(t.to(DEVICE) for t in batch)
            ids, mask, segs, _, lbl, ts = batch
            logits = model({"input_ids": ids, "token_type_ids": segs,
                            "attention_mask": mask}, ts)
            tloss += F.cross_entropy(logits.view(-1, nc), lbl, weight=lw).item()
            _, p = torch.max(logits, -1)
            preds.extend(p.cpu().tolist())
            labels.extend(lbl.cpu().tolist())
            tc += p.eq(lbl).sum().item()
            tn += len(lbl)

    yt, yp = np.array(labels), np.array(preds)
    wf1 = f1_score(yt, yp, average="weighted", zero_division=0)
    print(f"\n--- {name} (Epoch {epoch}) ---")
    print(classification_report(yt, yp, digits=4, zero_division=0))
    print(f"  Loss: {tloss:.4f} | Acc: {tc/tn*100:.2f}% | wF1: {wf1*100:.2f}%")
    return tloss, tc/tn, wf1


# ---- TRAIN ----
def train():
    args = parse_args()
    cfg = build_config(args)
    print_config(cfg)

    obj, X_tr, X_va, X_te = load_data(cfg)
    info = build_examples(obj)
    nc = info["nc"]

    if X_tr.shape[-1] != cfg["gru_input_size"]:
        cfg["gru_input_size"] = X_tr.shape[-1]

    if args.validate_program:
        info["train"] = [info["train"][0]]
        info["valid"] = [info["valid"][0]]
        info["test"] = [info["test"][0]]
        X_tr, X_va, X_te = X_tr[:1], X_va[:1], X_te[:1]

    tok = BertTokenizer.from_pretrained(cfg["bert_model_scale"], do_lower_case=True)
    trl = make_loader(info["train"], X_tr, tok, cfg["max_seq_length"], cfg["batch_size"], True)
    val = make_loader(info["valid"], X_va, tok, cfg["max_seq_length"], cfg["batch_size"])
    tel = make_loader(info["test"], X_te, tok, cfg["max_seq_length"], cfg["batch_size"])

    cn, cw = get_class_count_and_weight(info["train_y"], nc)
    lw = torch.tensor(cw, dtype=torch.float).to(DEVICE)

    gc.collect()
    print("\n[Model] Building BertGruConcatModel...")
    bert = BERTBranch(BertModel.from_pretrained(cfg["bert_model_scale"]))
    gru = GRUBranch(cfg["gru_input_size"], cfg["gru_hidden_size"],
                    cfg["gru_num_layers"], cfg["dropout_rate"])
    model = BertGruConcatModel(bert, gru, nc, cfg["common_dim"], cfg["dropout_rate"],
                               cfg["freeze_bert"], cfg["freeze_gru"]).to(DEVICE)
    tp = sum(p.numel() for p in model.parameters())
    trp = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  BERT: {bert.output_dim}-dim | GRU: {gru.output_dim}-dim")
    print(f"  Params: {tp:,} (trainable: {trp:,})")

    pg = []
    if not cfg["freeze_bert"]:
        pg.append({"params": [p for p in model.bert_branch.parameters() if p.requires_grad],
                   "lr": cfg["learning_rate"]})
    if not cfg["freeze_gru"]:
        pg.append({"params": [p for p in model.gru_branch.parameters() if p.requires_grad],
                   "lr": cfg["learning_rate"] * 10})
    pg.append({"params": list(model.fusion.parameters()) + list(model.classifier.parameters()),
               "lr": cfg["learning_rate"] * 5})

    ts = int(len(trl) / cfg["gradient_accumulation_steps"] * cfg["total_train_epochs"])
    opt = BertAdam(pg, lr=cfg["learning_rate"], warmup=cfg["warmup_proportion"],
                   t_total=ts, weight_decay=cfg["weight_decay"])

    print(f"\n  Train: {len(info['train'])} | Steps: {ts}")
    print("=" * 60 + "\n  TRAINING\n" + "=" * 60)

    start = time.time()
    bvf1, bvep, btf1, btep, tf1vb = 0., -1, 0., -1, 0.

    for epoch in range(cfg["total_train_epochs"]):
        model.train()
        trl_loss = 0.0
        opt.zero_grad()
        for step, batch in enumerate(trl):
            batch = tuple(t.to(DEVICE) for t in batch)
            ids, mask, segs, _, lbl, tss = batch
            logits = model({"input_ids": ids, "token_type_ids": segs,
                            "attention_mask": mask}, tss)
            loss = F.cross_entropy(logits.view(-1, nc), lbl, weight=lw)
            if cfg["gradient_accumulation_steps"] > 1:
                loss = loss / cfg["gradient_accumulation_steps"]
            loss.backward()
            trl_loss += loss.item()
            if (step+1) % cfg["gradient_accumulation_steps"] == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
            if step % 40 == 0:
                print(f"Epoch {epoch} [{step}/{len(trl)}] | Loss: {loss.item():.4f} | "
                      f"Time: {(time.time()-start)/60:.1f}m")

        print("\n" + "=" * 60)
        _, _, vf1 = evaluate(model, val, lw, nc, epoch, "Valid")
        _, _, tf1 = evaluate(model, tel, lw, nc, epoch, "Test")
        print(f"\nEpoch {epoch} | Loss: {trl_loss:.4f} | Valid: {vf1*100:.2f}% | "
              f"Test: {tf1*100:.2f}% | {(time.time()-start)/60:.1f}m")

        if tf1 > btf1:
            btf1, btep = tf1, epoch
        if vf1 > bvf1:
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                         "valid_f1": vf1, "test_f1": tf1},
                        os.path.join(cfg["output_dir"], cfg["model_file"]))
            bvf1, bvep, tf1vb = vf1, epoch, tf1
            print(f"  >>> Saved best (Valid wF1={vf1*100:.2f}%)")
        print("=" * 60)

    print("\n" + "#" * 60)
    print("  TRAINING COMPLETE (BERT + GRU Concat)")
    print("#" * 60)
    print(f"  Time:                     {(time.time()-start)/60:.1f} min")
    print(f"  Best Valid wF1:           {bvf1*100:.2f}% (epoch {bvep})")
    print(f"  Test wF1 (valid best):    {tf1vb*100:.2f}%")
    print(f"  Test wF1 (absolute best): {btf1*100:.2f}% (epoch {btep})")
    print("#" * 60)


if __name__ == "__main__":
    train()