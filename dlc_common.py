"""
Shared helpers for DLC Assignment 1 (CIC-IDS2017 leakage-free IDS).

Design rule: this file holds plumbing only (paths, seeds, file loading, metric
formulas, picklable transformers). Every decision that affects the data is made
visibly in the notebooks, with its reason.

Environment variables (all optional):
    DLC_DATA_DIR          folder with the eight CSV files  (default data/MachineLearningCSV)
    DLC_ARTIFACTS         where results are written          (default artifacts)
    DLC_BENIGN_FRACTION   keep this fraction of BENIGN rows  (default 1.0 = full data)
    DLC_MAX_EPOCHS        MLP epoch cap                      (default 40)
"""
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import precision_recall_curve

SEED = 42
SEEDS = [0, 1, 2]  # seeds for the MLP repeats

DATA_DIR = Path(os.environ.get("DLC_DATA_DIR", "data/MachineLearningCSV"))
ARTIFACTS = Path(os.environ.get("DLC_ARTIFACTS", "artifacts"))
FIGURES = ARTIFACTS / "figures"
BENIGN_FRACTION = float(os.environ.get("DLC_BENIGN_FRACTION", "1.0"))
MAX_EPOCHS = int(os.environ.get("DLC_MAX_EPOCHS", "40"))
for _p in (ARTIFACTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

FILES = {
    "Mon": "Monday-WorkingHours.pcap_ISCX.csv",
    "Tue": "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wed": "Wednesday-workingHours.pcap_ISCX.csv",
    "Thu-AM": "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thu-PM": "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Fri-AM": "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Fri-PM-PortScan": "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Fri-PM-DDoS": "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
}

# Attack labels with only a few examples: report as counts, no conclusions.
RARE_LABELS = ["Heartbleed", "Web Attack - Sql Injection", "Infiltration"]


# --------------------------------------------------------------------------- seeds
def set_seed(seed: int = SEED):
    """Fix the seeds of Python, NumPy and PyTorch (scikit-learn gets random_state=seed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(False)
    except ImportError:
        pass


# --------------------------------------------------------------------------- io
class _Enc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def save_json(name: str, obj):
    with open(ARTIFACTS / name, "w") as f:
        json.dump(obj, f, indent=2, cls=_Enc)


def load_json(name: str):
    with open(ARTIFACTS / name) as f:
        return json.load(f)


def fix_label(s: pd.Series) -> pd.Series:
    """Repair broken characters in label strings.
    The web-attack labels contain a Windows-1252 en dash (byte 0x96) that shows up as
    a control character or a replacement character depending on the reader."""
    s = s.astype(str).str.replace(r"\s*[^\x20-\x7E]+\s*", " - ", regex=True)  # "Web Attack - Brute Force"
    return s.str.replace(r"\s+", " ", regex=True).str.strip()


def load_raw(data_dir: Path = DATA_DIR, benign_fraction: float = BENIGN_FRACTION,
             seed: int = SEED) -> pd.DataFrame:
    """Load the eight CSV files as float32, strip column names, add `day` and `src_row`.
    Labels are returned exactly as stored (not repaired): the audit needs to see them."""
    rng = np.random.default_rng(seed)
    frames = []
    for day, fname in FILES.items():
        path = Path(data_dir) / fname
        header = pd.read_csv(path, nrows=0, encoding="latin-1").columns
        dtypes = {c: np.float32 for c in header if c.strip() != "Label"}
        d = pd.read_csv(path, encoding="latin-1", dtype=dtypes)
        d.columns = [c.strip() for c in d.columns]
        d.insert(0, "day", day)
        d.insert(1, "src_row", np.arange(len(d), dtype=np.int64))
        if benign_fraction < 1.0:  # optional reduced copy for small-RAM machines
            keep = (d["Label"].str.strip() != "BENIGN") | (rng.random(len(d)) < benign_fraction)
            d = d[keep]
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["day"] = df["day"].astype("category")
    return df


def row_hashes(X: pd.DataFrame) -> np.ndarray:
    """64-bit hash of every feature vector (index ignored)."""
    return pd.util.hash_pandas_object(X, index=False).to_numpy()


def stratified_split(labels, seed=SEED, fractions=(0.70, 0.15, 0.15)):
    """Split row positions into train/val/test, stratified by the (fine-grained) label.
    Works per class, so even a class with 3 rows is present in every split.
    Returns three sorted index arrays."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for lab in np.unique(labels):
        idx = np.flatnonzero(labels == lab)
        rng.shuffle(idx)
        n = len(idx)
        n_va = max(1, int(round(n * fractions[1]))) if n >= 3 else 0
        n_te = max(1, int(round(n * fractions[2]))) if n >= 3 else 0
        n_tr = n - n_va - n_te
        tr.append(idx[:n_tr])
        va.append(idx[n_tr:n_tr + n_va])
        te.append(idx[n_tr + n_va:])
    return tuple(np.sort(np.concatenate(p)) for p in (tr, va, te))


# --------------------------------------------------------------------------- preprocessing
def inf_to_nan(X):
    X = np.array(X, dtype=np.float32, copy=True)
    X[~np.isfinite(X)] = np.nan
    return X


def signed_log1p(X):
    X = np.asarray(X, dtype=np.float32)
    return np.sign(X) * np.log1p(np.abs(X))


class NegClipFlag(BaseEstimator, TransformerMixin):
    """fit: find the columns that contain negative values IN THE TRAINING SET.
    transform: clip every column at 0 and append a `<col>__neg` flag for those columns."""

    def fit(self, X, y=None):
        X = np.asarray(X)
        self.n_in_ = X.shape[1]
        self.neg_cols_ = np.flatnonzero((X < 0).any(axis=0))
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float32)
        flags = (X[:, self.neg_cols_] < 0).astype(np.float32)
        X = np.where(X < 0, np.float32(0), X)  # NaN stays NaN
        return np.hstack([X, flags])

    def get_feature_names_out(self, input_features=None):
        names = [str(c) for c in input_features]
        return np.array(names + [f"{names[i]}__neg" for i in self.neg_cols_], dtype=object)


# --------------------------------------------------------------------------- metrics
def binary_metrics(y, score, thr):
    """Threshold metrics. y in {0,1}; flagged if score >= thr."""
    y = np.asarray(y).astype(bool)
    pred = np.asarray(score) >= thr
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    tn = int((~pred & ~y).sum())

    def div(a, b):
        return a / b if b else 0.0

    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    return {
        "accuracy": div(tp + tn, tp + tn + fp + fn),
        "precision": precision,
        "recall": recall,
        "f1": div(2 * precision * recall, precision + recall),
        "fpr": div(fp, fp + tn),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def threshold_max_f1(y, score):
    """Decision threshold chosen on the VALIDATION set: the score that maximises F1."""
    p, r, t = precision_recall_curve(y, score)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[int(np.argmax(f1))])
