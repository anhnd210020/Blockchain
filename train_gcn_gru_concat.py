"""
train_gcn_gru_concat.py

GCN + GRU → Concat Fusion → Classifier

Cách chạy:
    python train_gcn_gru_concat.py --ds Dataset
    python train_gcn_gru_concat.py --ds Dataset --gcn_output_dim 128
"""

import argparse, gc, os, pickle as pkl, random, time, warnings
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader, Dataset

from env_config import env_config
from GcnGruConcat import GCNBranch, GRUBranch, GcnGruConcatModel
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
    p = argparse.ArgumentParser(description="GCN + GRU Concat Fusion")
    p.add_argument("--ds", type=str, default="Dataset")
    p.add_argument("--timeseries_dir", type=str, default="")
    p.add_argument("--gcn_embed_dim", type=int, default=128)
    p.add_argument("--gcn_hidden_dim", type=int, default=128)
    p.add_argument("--gcn_output_dim", type=int, default=64)
    p.add_argument("--gcn_num_layers", type=int, default=2)
    p.add_argument("--gru_input_size", type=int, default=10)
    p.add_argument("--gru_hidden_size", type=int, default=64)
    p.add_argument("--gru_num_layers", type=int, default=2)
    p.add_argument("--common_dim", type=int, default=256)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--l2", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--freeze_gcn", action="store_true")
    p.add_argument("--freeze_gru", action="store_true")
    p.add_argument("--validate_program", action="store_true")
    p.add_argument("--output_dir", type=str, default="./output_gcn_gru_concat/")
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
        "total_train_epochs": args.epochs,
        "freeze_gcn": args.freeze_gcn,
        "freeze_gru": args.freeze_gru,
        "output_dir": args.output_dir,
    }
    cfg["data_dir"] = f"data/preprocessed/{args.ds}"
    cfg["timeseries_dir"] = args.timeseries_dir or cfg["data_dir"]
    if args.validate_program:
        cfg["total_train_epochs"] = 1
    cfg["model_file"] = f"GcnGruConcat_gcn{cfg['gcn_output_dim']}_gru{cfg['gru_hidden_size']}_{args.ds}.pt"
    os.makedirs(cfg["output_dir"], exist_ok=True)
    return cfg


def print_config(cfg):
    print("\n" + "=" * 60)
    print("  GCN + GRU → CONCAT FUSION")
    print("=" * 60)
    print(f"  Dataset:    {cfg['dataset']}")
    print(f"  GCN:        embed={cfg['gcn_embed_dim']}, hidden={cfg['gcn_hidden_dim']}, "
          f"output={cfg['gcn_output_dim']}")
    print(f"  GRU:        hidden={cfg['gru_hidden_size']}")
    print(f"  Common dim: {cfg['common_dim']}")
    print(f"  LR: {cfg['learning_rate']} | Epochs: {cfg['total_train_epochs']}")
    print(f"  Device:     {DEVICE}")
    print("=" * 60 + "\n")


# ---- DATA ----
def load_pickle(path):
    with open(path, "rb") as f:
        return pkl.load(f, encoding="latin1")


def load_data(cfg):
    dd, ds = cfg["data_dir"], cfg["dataset"]
    print("[Data] Loading...")
    names = ["labels", "train_y", "train_y_prob", "valid_y", "valid_y_prob",
             "test_y", "test_y_prob", "shuffled_clean_docs", "address_to_index"]
    obj = {n: load_pickle(os.path.join(dd, f"data_{ds}.{n}")) for n in names}

    npz = np.load(os.path.join(dd, "norm_adj_coo.npz"))
    a_hat = sp.coo_matrix(
        (npz["data"], (npz["row"], npz["col"])), shape=tuple(npz["shape"]),
    )
    gcn_adj_list = [sparse_scipy2torch(a_hat).to(DEVICE)]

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
    print(f"  GCN adj: {a_hat.shape} | Timeseries: {X_tr.shape}")
    return obj, gcn_adj_list, X_tr, X_va, X_te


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
def get_gcn_vocab_ids(text, gcn_vocab_map, max_seq_len=200):
    tokens = text.split()
    if len(tokens) > max_seq_len - 2:
        tokens = tokens[:max_seq_len - 2]
    return [gcn_vocab_map.get(w, -1) for w in tokens]


class GcnGruDataset(Dataset):
    def __init__(self, examples, X_ts, gcn_vocab_map, max_seq_len=200):
        assert len(examples) == len(X_ts)
        self.examples, self.X_ts = examples, X_ts
        self.gcn_vocab_map = gcn_vocab_map
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        # Tạo input_ids giả (chỉ dùng cho GCN mapping, không qua BERT)
        tokens = ex.text_a.split()
        if len(tokens) > self.max_seq_len - 2:
            tokens = tokens[:self.max_seq_len - 2]
        # Dùng range(1, len+1) làm input_ids giả (>0 để mask hoạt động)
        input_ids = [1] + [1]*len(tokens) + [1]  # [CLS] tokens [SEP] tất cả > 0

        gcn_ids = get_gcn_vocab_ids(ex.text_a, self.gcn_vocab_map, self.max_seq_len)

        return input_ids, ex.confidence, ex.label, gcn_ids, self.X_ts[idx]

    def pad(self, batch):
        gcn_vs = len(self.gcn_vocab_map)
        ml = max(len(s[0]) for s in batch)

        # Pad input_ids
        input_ids = torch.tensor(
            [s[0]+[0]*(ml-len(s[0])) for s in batch], dtype=torch.long
        )
        confidences = torch.tensor([s[1] for s in batch], dtype=torch.float)
        label_ids = torch.tensor([s[2] for s in batch], dtype=torch.long)

        # GCN swap eye
        gcn_padded = [[-1]+s[3]+[-1]*(ml-len(s[3])-1) for s in batch]
        gcn_flat = np.array(gcn_padded).reshape(-1)
        gcn_eye = torch.eye(gcn_vs+1)[gcn_flat][:, :-1]
        gcn_eye = gcn_eye.view(len(batch), -1, gcn_vs).transpose(1, 2)

        timeseries = torch.tensor(np.array([s[4] for s in batch]), dtype=torch.float32)

        return input_ids, confidences, label_ids, gcn_eye, timeseries


def make_loader(exs, X, a2i, msl, bs, shuffle=False):
    ds = GcnGruDataset(exs, X, a2i, msl)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=4, collate_fn=ds.pad)


# ---- EVAL ----
def evaluate(model, gcn_adj_list, loader, lw, nc, epoch, name="Valid"):
    model.eval()
    preds, labels = [], []
    tloss, tc, tn = 0.0, 0, 0
    with torch.no_grad():
        for batch in loader:
            batch = tuple(t.to(DEVICE) for t in batch)
            input_ids, _, lbl, gcn_eye, ts = batch
            logits = model(
                {"vocab_adj_list": gcn_adj_list, "gcn_swop_eye": gcn_eye,
                 "input_ids": input_ids},
                ts,
            )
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

    obj, gcn_adj_list, X_tr, X_va, X_te = load_data(cfg)
    info = build_examples(obj)
    nc = info["nc"]
    a2i = obj["address_to_index"]
    gcn_vs = len(a2i)

    if X_tr.shape[-1] != cfg["gru_input_size"]:
        cfg["gru_input_size"] = X_tr.shape[-1]

    if args.validate_program:
        info["train"] = [info["train"][0]]
        info["valid"] = [info["valid"][0]]
        info["test"] = [info["test"][0]]
        X_tr, X_va, X_te = X_tr[:1], X_va[:1], X_te[:1]

    trl = make_loader(info["train"], X_tr, a2i, 200, cfg["batch_size"], True)
    val = make_loader(info["valid"], X_va, a2i, 200, cfg["batch_size"])
    tel = make_loader(info["test"], X_te, a2i, 200, cfg["batch_size"])

    cn, cw = get_class_count_and_weight(info["train_y"], nc)
    lw = torch.tensor(cw, dtype=torch.float).to(DEVICE)

    gc.collect()
    print("\n[Model] Building GcnGruConcatModel...")
    gcn = GCNBranch(gcn_vs, cfg["gcn_embed_dim"], cfg["gcn_hidden_dim"],
                    cfg["gcn_output_dim"], cfg["gcn_num_layers"], cfg["dropout_rate"])
    gru = GRUBranch(cfg["gru_input_size"], cfg["gru_hidden_size"],
                    cfg["gru_num_layers"], cfg["dropout_rate"])
    model = GcnGruConcatModel(gcn, gru, nc, cfg["common_dim"], cfg["dropout_rate"],
                              cfg["freeze_gcn"], cfg["freeze_gru"]).to(DEVICE)
    tp = sum(p.numel() for p in model.parameters())
    print(f"  GCN: {gcn.output_dim}-dim | GRU: {gru.output_dim}-dim | Params: {tp:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                            weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=3, factor=0.5)

    print(f"\n  Train: {len(info['train'])} | Steps/epoch: {len(trl)}")
    print("=" * 60 + "\n  TRAINING\n" + "=" * 60)

    start = time.time()
    bvf1, bvep, btf1, btep, tf1vb = 0., -1, 0., -1, 0.

    for epoch in range(cfg["total_train_epochs"]):
        model.train()
        trl_loss = 0.0
        for step, batch in enumerate(trl):
            batch = tuple(t.to(DEVICE) for t in batch)
            input_ids, _, lbl, gcn_eye, ts = batch
            opt.zero_grad()
            logits = model(
                {"vocab_adj_list": gcn_adj_list, "gcn_swop_eye": gcn_eye,
                 "input_ids": input_ids},
                ts,
            )
            loss = F.cross_entropy(logits.view(-1, nc), lbl, weight=lw)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            trl_loss += loss.item()

            if step % 40 == 0:
                print(f"Epoch {epoch} [{step}/{len(trl)}] | Loss: {loss.item():.4f} | "
                      f"Time: {(time.time()-start)/60:.1f}m")

        print("\n" + "=" * 60)
        _, _, vf1 = evaluate(model, gcn_adj_list, val, lw, nc, epoch, "Valid")
        _, _, tf1 = evaluate(model, gcn_adj_list, tel, lw, nc, epoch, "Test")
        sched.step(vf1)

        print(f"\nEpoch {epoch} | Loss: {trl_loss/len(trl):.4f} | Valid: {vf1*100:.2f}% | "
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
    print("  TRAINING COMPLETE (GCN + GRU Concat)")
    print("#" * 60)
    print(f"  Time:                     {(time.time()-start)/60:.1f} min")
    print(f"  Best Valid wF1:           {bvf1*100:.2f}% (epoch {bvep})")
    print(f"  Test wF1 (valid best):    {tf1vb*100:.2f}%")
    print(f"  Test wF1 (absolute best): {btf1*100:.2f}% (epoch {btep})")
    print("#" * 60)


if __name__ == "__main__":
    train()