# Leakage and duplication audit of public UAV intrusion-detection datasets
# Code for: "How Leakage and Duplication Distort Intrusion Detection Results on Public UAV Datasets:
#            An Audit with Controlled Re-training" (Iraqi Journal for Computers and Informatics).
# Run the notebook leakage_audit.ipynb; it imports everything from this file.

# pip install numpy pandas scikit-learn scipy matplotlib xgboost lightgbm torch
import os, re, sys, json, time, glob, copy, random, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from dataclasses import dataclass, field, asdict
from types import SimpleNamespace
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
try:
    from lightgbm.basic import LGBMDeprecationWarning
    warnings.filterwarnings("ignore", category=LGBMDeprecationWarning)
except ImportError:
    pass
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available())


# Folder that contains the four dataset folders. Leave it empty ("") to search automatically:
# the notebook's folder, ./data, ./datasets, the parent folder, two levels below the notebook and its sibling folders.
# It can also be set from outside with the environment variable UAV_DATA_ROOT.
DEFAULT_ROOT = os.environ.get("UAV_DATA_ROOT", "")

# Fixed seed for data sampling / splitting, so every model and every training
# seed is evaluated on exactly the same train / val / test rows.
DATA_SEED = 2024


@dataclass
class ExpConfig:
    # ---- data ----
    max_per_class: int = 100_000      # cap per class (before split); None = no cap
    val_size: float = 0.10
    test_size: float = 0.20
    min_class_samples: int = 20       # multi-class: drop classes smaller than this (after de-dup)
    keep_ip: bool = False             # IP addresses identify hosts -> leakage; dropped by default
    onehot_max: int = 32              # categorical with <= this many values -> one-hot, else frequency enc.
    # ---- deep learning ----
    epochs: int = 40
    batch_size: int = 512
    lr: float = 2e-3
    weight_decay: float = 1e-4
    patience: int = 7
    device: str = "auto"
    # ---- classical ML ----
    knn_max_train: int = 50_000
    n_jobs: int = -1
    # ---- experiment ----
    seeds: list = field(default_factory=lambda: [42, 43, 44])
    ablation_seeds: int = 1           # how many of the seeds also run the ablation study

    def to_dict(self):
        return asdict(self)


import os
import re
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


IP_RE = re.compile(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$")
HEX_RE = re.compile(r"^0x[0-9a-fA-F]+$")
NULL_STR = {"", "nan", "none", "null", "na", "n/a", "?"}

# Columns that are time stamps / counters / identifiers in Wireshark-style packet
# captures. They identify *when* a packet was captured, not *what* it is.
PACKET_DROP_PATTERNS = [
    r"^frame\.number$", r"^frame\.time", r"mactime", r"tsf", r"timestamp",
    r"^wlan\.seq$", r"^tcp\.ack$", r"^ip\.(src|dst)$", r"^wlan\.bssid$",
]

SPECS = {
    # ---------------- UAV-NIDDS (three scenarios, different feature sets) -------
    "NIDDS-Case1-UAV": dict(files=["UAV-Case1-Label.csv"], label="Label", packet=True, drop=[]),
    "NIDDS-Case2-AP": dict(files=["Access Point Case2 Label.csv"], label="label", packet=True, drop=[]),
    # Sample.csv is a sub-sample of the GSC file (same columns, same class ratios)
    # -> it is NOT used as an independent dataset.
    "NIDDS-Case3-GSC": dict(files=["GSC Case3 Label .csv", "GSC Case3 Label.csv"], label="label",
                            packet=False, drop=[]),
    # ---------------- UAVIDS-2025 ----------------------------------------------
    "UAVIDS-2025": dict(files=[], signature=["FlowID", "AverageHopCount", "PacketDropRate"],
                        label="label", packet=False,
                        drop=["FlowID", "SrcAddr", "DstAddr", "Protocol"]),
    # ---------------- UNSW-NB15 (official train / test files) ------------------
    "UNSW-NB15": dict(files=["UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv"],
                      label="attack_cat", packet=False, drop=["id", "label"], official_split=True),
    # ---------------- ISOT / UAV-XAI-Forensics drone master --------------------
    # ts, *_duration (absolute epoch values) and flow_idle/active_time identify the
    # capture moment: each value alone predicts the class with purity 1.0.
    "ISOT-Drone": dict(files=["isot_drone_master_dataset.csv"], label="Class", packet=False,
                       drop=["ts", "max_duration", "min_duration", "average_duration",
                             "sum_duration", "flow_idle_time", "flow_active_time"]),
}

LABEL_SYNONYMS = {
    "normal": "Normal", "benign": "Normal", "normal traffic": "Normal", "0": "Normal",
    "brute-force": "BruteForce", "bruteforce": "BruteForce", "brute force": "BruteForce",
    "de-authentication": "Deauthentication", "deauthentication": "Deauthentication",
    "deauth": "Deauthentication",
    "ewil twin": "EvilTwin", "evil twin": "EvilTwin", "evil": "EvilTwin", "eviltwin": "EvilTwin",
    "replay": "Replay", "reply": "Replay",
    "reco": "Reconnaissance", "recon": "Reconnaissance", "reconnaissance": "Reconnaissance",
    "reconnassiance": "Reconnaissance",
    "fake landing": "FakeLanding", "fakelanding": "FakeLanding",
    "ddos": "DDoS", "dos": "DoS", "mitm": "MITM", "scanning": "Scanning",
    "udp flooding": "UDPFlooding", "icmp flooding": "ICMPFlooding", "jamming": "Jamming",
    "ip-spoofing": "IPSpoofing", "password-cracking": "PasswordCracking",
}


# --------------------------------------------------------------------------- utils
def _norm_name(s):
    return re.sub(r"\s+", "", s).lower()


def canon_label(v):
    t = re.sub(r"[^\x20-\x7E]", "", str(v)).strip()   # drop stray non-ASCII bytes
    k = re.sub(r"\s+", " ", t.lower())
    if k in NULL_STR:
        return None
    k2 = re.sub(r"\s*attack$", "", k).strip()
    if k2 in LABEL_SYNONYMS:
        return LABEL_SYNONYMS[k2]
    if k in LABEL_SYNONYMS:
        return LABEL_SYNONYMS[k]
    parts = [p for p in re.split(r"[\s_\-]+", k2) if p]
    return "".join(p[:1].upper() + p[1:] for p in parts) or None


# The four dataset folders inside ROOT, and how each dataset's file is recognised
# inside its own folder (case-insensitive, spaces ignored).
DATA_FOLDERS = {
    "NIDDS-Case1-UAV": ("UAV-NIDDS", ["case1"]),
    "NIDDS-Case2-AP": ("UAV-NIDDS", ["case2", "accesspoint"]),
    "NIDDS-Case3-GSC": ("UAV-NIDDS", ["case3", "gsc"]),
    "UAVIDS-2025": ("UAVIDS-2025", None),                       # any CSV in the folder
    "UNSW-NB15": ("UNSW-NB15", ["training-set", "testing-set"]),
    "ISOT-Drone": ("UAV-XAI-Forensics Drone Master Dataset", None),
}


def _to_local_path(p):
    """D:\\x\\y -> /mnt/d/x/y when the kernel runs inside WSL/Linux."""
    if os.path.isdir(p) or os.name == "nt":
        return p
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", p)
    if m:
        q = f"/mnt/{m.group(1).lower()}/" + m.group(2).replace("\\", "/")
        if os.path.isdir(q):
            return q
    return p


def resolve_root(root, log=print):
    """Find the folder that contains the dataset folders, on any computer.

    Order: the given root (if any), UAV_DATA_ROOT, the working folder, ./data, ./datasets,
    the parent folder (and its data / datasets), up to two levels below the working folder, then the sibling
    folders of the working folder (e.g. data in ...\\2 and notebook in ...\\3).
    The folder with the most dataset folders wins."""
    names = {_norm_name(f) for f, _ in DATA_FOLDERS.values()}
    cwd = os.getcwd()
    cands = []
    for c in (root, os.environ.get("UAV_DATA_ROOT", ""), cwd, os.path.join(cwd, "data"), os.path.join(cwd, "datasets"),
              os.path.dirname(cwd), os.path.join(os.path.dirname(cwd), "data"),
              os.path.join(os.path.dirname(cwd), "datasets")):
        if c:
            c = os.path.abspath(_to_local_path(os.path.expanduser(str(c))))
            if c not in cands:
                cands.append(c)
    skip = {"results_scopus", "results_leakage", "checkpoints", ".git", "__pycache__", ".ipynb_checkpoints"}
    for base in (cwd,):
        for d1 in sorted(os.listdir(base)) if os.path.isdir(base) else []:
            p1 = os.path.join(base, d1)
            if not os.path.isdir(p1) or d1 in skip or d1.startswith("."):
                continue
            cands.append(p1)
            for d2 in sorted(os.listdir(p1)):
                p2 = os.path.join(p1, d2)
                if os.path.isdir(p2) and d2 not in skip and not d2.startswith("."):
                    cands.append(p2)
    parent = os.path.dirname(cwd)                   # sibling folders of the notebook folder
    try:
        for d1 in sorted(os.listdir(parent)):
            p1 = os.path.join(parent, d1)
            if os.path.isdir(p1) and d1 not in skip and not d1.startswith(".") and p1 != cwd:
                cands.append(p1)
    except OSError:
        pass

    def hits(c):
        try:
            return [d for d in os.listdir(c) if os.path.isdir(os.path.join(c, d)) and _norm_name(d) in names]
        except OSError:
            return []

    best, best_hit = None, []
    for c in dict.fromkeys(cands):
        h = hits(c)
        if len(h) > len(best_hit):
            best, best_hit = c, h
        if len(h) == len(names):
            break
    if best:
        log(f"[root] data folder: {best}  -> dataset folders found: {best_hit}")
        return best
    log(f"!! no dataset folders found (working folder = {cwd}). Put the folders UNSW-NB15, UAV-NIDDS, UAVIDS-2025 "
        "and 'UAV-XAI-Forensics Drone Master Dataset' next to the notebook or in ./data, or set DEFAULT_ROOT.")
    return root or cwd


def _csvs(folder):
    out = []
    for d, _, fs in os.walk(folder):
        out += [os.path.join(d, f) for f in fs if f.lower().endswith(".csv")]
    return out


def find_files(root, overrides=None, log=print):
    """Locate each dataset's CSV inside its own folder (see DATA_FOLDERS)."""
    overrides = overrides or {}
    subs = {_norm_name(d): os.path.join(root, d) for d in os.listdir(root)
            if os.path.isdir(os.path.join(root, d))} if os.path.isdir(root) else {}
    found = {}
    for ds, (folder, keys) in DATA_FOLDERS.items():
        if ds in overrides:
            v = overrides[ds]
            found[ds] = v if isinstance(v, list) else [v]
            continue
        fdir = subs.get(_norm_name(folder))
        if fdir is None:
            log(f"   {ds}: folder '{folder}' not found in {root}")
            continue
        files = _csvs(fdir)
        base = lambda p: _norm_name(os.path.basename(p))
        if ds == "UNSW-NB15":
            tr = [p for p in files if "training-set" in base(p)]
            te = [p for p in files if "testing-set" in base(p)]
            if tr and te:
                found[ds] = [tr[0], te[0]]
            else:
                log(f"   {ds}: training-set / testing-set csv not found in {fdir}: {[os.path.basename(p) for p in files]}")
            continue
        if keys:
            hits = [p for p in files if any(k in base(p) for k in keys) and "sample" not in base(p)]
        else:
            sig = SPECS[ds].get("signature")
            hits = []
            for p in sorted(files, key=os.path.getsize, reverse=True):   # largest csv first
                if sig:
                    try:
                        cols = set(pd.read_csv(p, nrows=0, encoding="latin-1").columns.str.strip())
                    except Exception:
                        continue
                    if not set(sig).issubset(cols):
                        continue
                hits.append(p)
        if hits:
            found[ds] = [hits[0]]
        else:
            log(f"   {ds}: no matching csv in {fdir}: {[os.path.basename(p) for p in files]}")
    return found


# --------------------------------------------------------------------- cleaning
def _convert_object(s, keep_ip):
    """Return (converted_series or None, reason)."""
    st = s.astype(str).str.strip()
    low = st.str.lower()
    informative = st[~low.isin(NULL_STR | {"0", "0.0"})]
    if len(informative):
        sample = informative.sample(min(len(informative), 20000), random_state=0)
        ip_frac = sample.str.match(IP_RE).mean()
        if ip_frac > 0.30 and not keep_ip:
            return None, f"ip_address_identifier ({ip_frac:.0%} IP strings)"
    # hex -> int
    is_hex = st.str.match(HEX_RE)
    num = pd.to_numeric(st.where(~is_hex), errors="coerce")
    if is_hex.any():
        num[is_hex] = st[is_hex].map(lambda x: int(x, 16)).astype(float)
    valid = ~low.isin(NULL_STR)
    ok = num[valid].notna().mean() if valid.any() else 0.0
    if ok >= 0.95:
        return num.astype("float64"), f"numeric_text->float ({ok:.1%} parsable)"
    nun = st.nunique()
    if nun <= 64:
        return st.where(valid, "NA"), f"categorical ({nun} values)"
    return None, f"high_cardinality_text ({nun} values)"


def _is_epoch(col):
    v = col.to_numpy(dtype="float64", na_value=np.nan)
    v = v[np.isfinite(v) & (v != 0)]
    if len(v) < 0.2 * len(col) or len(v) == 0:
        return False
    v = np.abs(v)
    return np.mean((v > 9e8) & (v < 2.1e9)) > 0.5  # unix seconds 1998..2036


def clean_frame(df, spec, keep_ip=False):
    rep = {"rows_raw": int(len(df)), "cols_raw": int(df.shape[1]), "dropped_columns": {}}
    df.columns = [str(c).strip() for c in df.columns]
    unnamed = [c for c in df.columns if c.lower().startswith("unnamed")]
    for c in unnamed:
        rep["dropped_columns"][c] = "saved_index"
    df = df.drop(columns=unnamed)

    lab = spec["label"]
    y = df[lab].map(canon_label)
    keep = y.notna()
    rep["rows_missing_label"] = int((~keep).sum())
    df, y = df.loc[keep].reset_index(drop=True), y[keep].reset_index(drop=True)

    drop = set([lab] + [c for c in spec.get("drop", []) if c in df.columns])
    for c in drop:
        if c != lab:
            rep["dropped_columns"][c] = "identifier/time/leakage (dataset spec)"
    if spec.get("packet"):
        for c in df.columns:
            if c not in drop and any(re.search(p, c) for p in PACKET_DROP_PATTERNS):
                drop.add(c)
                rep["dropped_columns"][c] = "packet time/counter/address field"
    X = df.drop(columns=list(drop))

    out = {}
    for c in X.columns:
        s = X[c]
        if not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            conv, why = _convert_object(s, keep_ip)
            if conv is None:
                rep["dropped_columns"][c] = why
                continue
            s = conv
        if pd.api.types.is_numeric_dtype(s):
            s = s.astype("float64").replace([np.inf, -np.inf], np.nan)
            if _is_epoch(s):
                rep["dropped_columns"][c] = "unix-epoch timestamp values"
                continue
            if s.nunique(dropna=True) <= 1:
                rep["dropped_columns"][c] = "constant"
                continue
            s = s.fillna(0.0)
        else:
            if s.nunique() <= 1:
                rep["dropped_columns"][c] = "constant"
                continue
        out[c] = s
    X = pd.DataFrame(out)
    num = X.select_dtypes("number").columns
    X[num] = X[num].astype("float32")
    rep["features_after_cleaning"] = list(X.columns)
    rep["n_features_after_cleaning"] = int(X.shape[1])
    return X, y, rep


def raw_frame(df, spec):
    """'As distributed' view used by the leakage study: every column is kept
    (time stamps, IDs, IP addresses); text columns are label-encoded on the
    whole file, which is what many published pipelines do."""
    rep = {"rows_raw": int(len(df)), "cols_raw": int(df.shape[1]), "dropped_columns": {}, "mode": "raw"}
    df.columns = [str(c).strip() for c in df.columns]
    df = df.drop(columns=[c for c in df.columns if c.lower().startswith("unnamed")])
    lab = spec["label"]
    y = df[lab].map(canon_label)
    keep = y.notna()
    rep["rows_missing_label"] = int((~keep).sum())
    df, y = df.loc[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
    targets = {lab} | ({"label", "attack_cat"} & set(df.columns) if spec.get("official_split") else set())
    X = df.drop(columns=[c for c in targets if c in df.columns])
    out = {}
    for c in X.columns:
        s = X[c]
        if not pd.api.types.is_numeric_dtype(s):
            st = s.astype(str).str.strip()
            is_hex = st.str.match(HEX_RE)
            num = pd.to_numeric(st.where(~is_hex), errors="coerce")
            if is_hex.any():
                num[is_hex] = st[is_hex].map(lambda x: int(x, 16)).astype(float)
            valid = ~st.str.lower().isin(NULL_STR)
            if valid.any() and num[valid].notna().mean() >= 0.95:
                s = num
            else:
                s = pd.Series(pd.factorize(st)[0], index=st.index).astype(float)
        s = s.astype("float64").replace([np.inf, -np.inf], np.nan).fillna(0.0)
        if s.nunique() <= 1:
            continue
        out[c] = s
    X = pd.DataFrame(out).astype("float32")
    rep["n_features_after_cleaning"] = int(X.shape[1])
    rep["features_after_cleaning"] = list(X.columns)
    return X, y, rep


RADIO_PREFIXES = ("radiotap.", "wlan_radio.")


# ------------------------------------------------------------ dedup / conflicts
def dedup_and_resolve(X, y, rep, prefix=""):
    """Remove exact duplicates and resolve rows whose features are identical but
    whose labels differ (label noise / feature collisions).

    * if two classes collide on > 50 % of the smaller class, they are not
      separable with these features -> they are merged ("A+B") and reported.
    * remaining collisions -> majority label is kept, ties are dropped.
    """
    h = pd.util.hash_pandas_object(X, index=False).to_numpy()
    df = pd.DataFrame({"h": h, "y": y.to_numpy()})
    rep[prefix + "rows_before_dedup"] = int(len(df))

    for _ in range(3):  # merging can create new collisions -> iterate
        uniq = df.drop_duplicates(["h", "y"])
        nlab = uniq.groupby("h")["y"].nunique()
        conf_h = nlab[nlab > 1].index
        if len(conf_h) == 0:
            break
        cu = uniq[uniq["h"].isin(conf_h)]
        per_class_unique = uniq["y"].value_counts()
        pairs = {}
        for _, grp in cu.groupby("h")["y"]:
            labs = sorted(grp.tolist())
            for i in range(len(labs)):
                for j in range(i + 1, len(labs)):
                    pairs[(labs[i], labs[j])] = pairs.get((labs[i], labs[j]), 0) + 1
        merges = {}
        for (a, b), n in sorted(pairs.items(), key=lambda t: -t[1]):
            if a in merges or b in merges or a == "Normal" or b == "Normal":
                continue
            if n / min(per_class_unique[a], per_class_unique[b]) > 0.5:
                merges[a] = merges[b] = f"{a}+{b}"
        rep.setdefault(prefix + "conflict_pairs", {}).update(
            {f"{a}|{b}": int(n) for (a, b), n in pairs.items()})
        if not merges:
            break
        rep.setdefault(prefix + "merged_classes", {}).update(merges)
        df["y"] = df["y"].replace(merges)

    n_dup = int(df.duplicated(["h", "y"]).sum())
    cnt = df.groupby(["h", "y"]).size().rename("n").reset_index()
    mx = cnt.groupby("h")["n"].transform("max")
    is_max = cnt["n"] == mx
    n_max = is_max.groupby(cnt["h"]).transform("sum")
    winners = cnt[is_max & (n_max == 1)][["h", "y"]]
    first = df.reset_index().drop_duplicates(["h", "y"])
    kept = np.sort(first.merge(winners, on=["h", "y"], how="inner")["index"].to_numpy())
    rep[prefix + "exact_duplicates_removed"] = n_dup
    rep[prefix + "conflicting_rows_removed"] = int(len(first) - len(kept))
    rep[prefix + "rows_after_dedup"] = int(len(kept))
    y_new = pd.Series(df["y"].to_numpy()[kept])
    return X.iloc[kept].reset_index(drop=True), y_new


def cap_per_class(X, y, cap, rep):
    if not cap:
        return X, y
    idx = []
    rng = np.random.RandomState(DATA_SEED)
    for c, ix in y.groupby(y).groups.items():
        ix = np.asarray(ix)
        if len(ix) > cap:
            ix = rng.choice(ix, cap, replace=False)
        idx.append(ix)
    idx = np.sort(np.concatenate(idx))
    rep["max_per_class"] = cap
    rep["rows_after_cap"] = int(len(idx))
    return X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)


def _stratify_key(y, min_n=10):
    vc = y.value_counts()
    rare = vc[vc < min_n].index
    return y.where(~y.isin(rare), "__rare__")


def _read(path):
    """Robust CSV reader: tries utf-8 / utf-8-sig / cp1256 / latin-1; never fails on a bad byte."""
    for enc in ("utf-8", "utf-8-sig", "cp1256", "latin-1"):
        try:
            return pd.read_csv(path, low_memory=False, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, low_memory=False, encoding="utf-8", encoding_errors="replace")


# ----------------------------------------------------------------- main loader
def load_dataset(name, paths, cfg, mode="clean"):
    """Returns dict with X_train/X_val/X_test (DataFrames), y_* (canonical string
    labels) and a report dict.

    mode: 'clean'   - leakage audit + de-duplication (main protocol)
          'raw'     - all columns kept, no de-duplication (as distributed)
          'dedup'   - all columns kept, de-duplicated before splitting
          'noradio' - clean, then radiotap.* / wlan_radio.* fields removed"""
    spec = SPECS[name]
    rep = {"dataset": name, "files": paths, "mode": mode}
    raw_mode = mode in ("raw", "dedup")

    if spec.get("official_split"):
        a, b = _read(paths[0]), _read(paths[1])
        # The official UNSW-NB15 training partition has 175,341 rows and the
        # testing partition 82,332. Some downloads swap the file names, so the
        # larger file is used for training.
        tr, te = (a, b) if len(a) >= len(b) else (b, a)
        rep["note"] = "UNSW-NB15: larger file (175,341) used as training set, smaller (82,332) as test set"
        if raw_mode:   # encode train and test together so that codes agree
            n_tr = len(tr)
            both = pd.concat([tr, te], ignore_index=True)
            part = np.r_[np.zeros(n_tr, bool), np.ones(len(te), bool)]
            yraw = both[spec["label"]].map(canon_label)
            part = part[yraw.notna().to_numpy()]
            Xall, yall, r1 = raw_frame(both, spec)
            rep.update(r1)
            Xtr, ytr = Xall[~part].reset_index(drop=True), yall[~part].reset_index(drop=True)
            Xte, yte = Xall[part].reset_index(drop=True), yall[part].reset_index(drop=True)
            if mode == "dedup":
                Xtr, ytr = dedup_and_resolve(Xtr, ytr, rep, prefix="train_")
                if rep.get("train_merged_classes"):
                    yte = yte.replace(rep["train_merged_classes"])
            Xtr, ytr = cap_per_class(Xtr, ytr, cfg.max_per_class, rep)
            strat = _stratify_key(ytr)
            i_tr, i_va = train_test_split(np.arange(len(ytr)), test_size=cfg.val_size,
                                          stratify=strat, random_state=DATA_SEED)
            out = dict(X_train=Xtr.iloc[i_tr].reset_index(drop=True), y_train=ytr.iloc[i_tr].reset_index(drop=True),
                       X_val=Xtr.iloc[i_va].reset_index(drop=True), y_val=ytr.iloc[i_va].reset_index(drop=True),
                       X_test=Xte, y_test=yte)
            return _finish(out, rep, mode)
        Xtr, ytr, r1 = clean_frame(tr, spec, cfg.keep_ip)
        cols = list(Xtr.columns)
        Xte, yte, _ = clean_frame(te, spec, cfg.keep_ip)
        Xte = Xte.reindex(columns=cols, fill_value=0)
        for c in cols:  # align dtypes (categorical stays str)
            if not pd.api.types.is_numeric_dtype(Xtr[c]):
                Xte[c] = Xte[c].astype(str)
        rep.update({k: v for k, v in r1.items()})
        Xtr, ytr = dedup_and_resolve(Xtr, ytr, rep, prefix="train_")
        # classes merged on the training data must be merged on the test data as well
        if rep.get("train_merged_classes"):
            yte = yte.replace(rep["train_merged_classes"])
        Xtr, ytr = cap_per_class(Xtr, ytr, cfg.max_per_class, rep)
        strat = _stratify_key(ytr)
        i_tr, i_va = train_test_split(np.arange(len(ytr)), test_size=cfg.val_size,
                                      stratify=strat, random_state=DATA_SEED)
        out = dict(X_train=Xtr.iloc[i_tr].reset_index(drop=True), y_train=ytr.iloc[i_tr].reset_index(drop=True),
                   X_val=Xtr.iloc[i_va].reset_index(drop=True), y_val=ytr.iloc[i_va].reset_index(drop=True),
                   X_test=Xte, y_test=yte)
    else:
        df = _read(paths[0])
        X, y, r = raw_frame(df, spec) if raw_mode else clean_frame(df, spec, cfg.keep_ip)
        del df
        rep.update(r)
        if mode != "raw":
            X, y = dedup_and_resolve(X, y, rep)
        X, y = cap_per_class(X, y, cfg.max_per_class, rep)
        strat = _stratify_key(y)
        idx = np.arange(len(y))
        i_tmp, i_te = train_test_split(idx, test_size=cfg.test_size, stratify=strat, random_state=DATA_SEED)
        rel_val = cfg.val_size / (1 - cfg.test_size)
        i_tr, i_va = train_test_split(i_tmp, test_size=rel_val, stratify=strat.iloc[i_tmp],
                                      random_state=DATA_SEED)
        take = lambda ii: (X.iloc[ii].reset_index(drop=True), y.iloc[ii].reset_index(drop=True))
        (Xtr, ytr), (Xva, yva), (Xte, yte) = take(i_tr), take(i_va), take(i_te)
        out = dict(X_train=Xtr, y_train=ytr, X_val=Xva, y_val=yva, X_test=Xte, y_test=yte)

    return _finish(out, rep, mode)


def _finish(out, rep, mode):
    if mode == "noradio":
        radio = [c for c in out["X_train"].columns if c.startswith(RADIO_PREFIXES)]
        rep["radio_columns_removed"] = radio
        for p in ("train", "val", "test"):
            out[f"X_{p}"] = out[f"X_{p}"].drop(columns=radio)
        rep["n_features_after_cleaning"] = int(out["X_train"].shape[1])
    for part in ("train", "val", "test"):
        rep[f"class_distribution_{part}"] = out[f"y_{part}"].value_counts().to_dict()
        rep[f"n_{part}"] = int(len(out[f"y_{part}"]))
    out["report"] = rep
    return out


def task_labels(data, task, min_class_samples=20):
    """Build integer targets for 'binary' or 'multi'. Returns
    (masks per split, y per split, class_names, normal_idx)."""
    ytr, yva, yte = data["y_train"], data["y_val"], data["y_test"]
    if task == "binary":
        f = lambda s: (s != "Normal").astype(int).to_numpy()
        m = [np.ones(len(s), bool) for s in (ytr, yva, yte)]
        return m, [f(ytr), f(yva), f(yte)], ["Normal", "Attack"], 0
    counts = ytr.value_counts()
    full = pd.concat([ytr, yva, yte]).value_counts()
    classes = [c for c in full.index if full[c] >= min_class_samples and counts.get(c, 0) >= 2]
    classes = sorted(classes, key=lambda c: (c != "Normal", c))
    cmap = {c: i for i, c in enumerate(classes)}
    m = [s.isin(classes).to_numpy() for s in (ytr, yva, yte)]
    ys = [s[mm].map(cmap).to_numpy() for s, mm in zip((ytr, yva, yte), m)]
    normal_idx = cmap.get("Normal", -1)
    return m, ys, classes, normal_idx


def save_report(rep, path):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        return str(o)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False, default=conv)


import numpy as np
import pandas as pd


class TabularPreprocessor:
    """signed-log1p + standardisation for numeric columns; one-hot for low-cardinality
    categoricals and frequency encoding for high-cardinality ones. Unknown
    categories at test time map to all-zeros / frequency 0."""

    def __init__(self, onehot_max=32, clip=8.0):
        self.onehot_max = onehot_max
        self.clip = clip

    @staticmethod
    def _slog(v):
        return np.sign(v) * np.log1p(np.abs(v))

    def fit(self, df):
        self.num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        self.cat_cols = [c for c in df.columns if c not in self.num_cols]
        v = self._slog(df[self.num_cols].to_numpy(np.float64))
        std = v.std(0)
        keep = std > 1e-9
        self.num_cols = [c for c, k in zip(self.num_cols, keep) if k]
        self.mean, self.std = v.mean(0)[keep], std[keep]
        self.onehot, self.freq = {}, {}
        for c in self.cat_cols:
            vc = df[c].astype(str).value_counts()
            if len(vc) <= self.onehot_max:
                self.onehot[c] = list(vc.index)
            else:
                self.freq[c] = (vc / len(df)).to_dict()
        names = list(self.num_cols)
        for c, cats in self.onehot.items():
            names += [f"{c}={k}" for k in cats]
        names += [f"{c}_freq" for c in self.freq]
        self.feature_names = names
        return self

    def transform(self, df):
        parts = []
        if self.num_cols:
            v = self._slog(df[self.num_cols].to_numpy(np.float64))
            v = np.clip((v - self.mean) / self.std, -self.clip, self.clip)
            parts.append(v)
        for c, cats in self.onehot.items():
            s = df[c].astype(str).to_numpy()
            parts.append(np.stack([(s == k) for k in cats], 1).astype(np.float64))
        for c, fm in self.freq.items():
            f = df[c].astype(str).map(fm).fillna(0.0).to_numpy()[:, None]
            parts.append(f * 10.0)
        X = np.concatenate(parts, 1) if parts else np.zeros((len(df), 0))
        return np.nan_to_num(X).astype(np.float32)


import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionPooling(nn.Module):
    """Additive (Bahdanau) attention over the sequence -> context vector + weights."""

    def __init__(self, d, h=None):
        super().__init__()
        h = h or d
        self.proj, self.v = nn.Linear(d, h), nn.Linear(h, 1, bias=False)

    def forward(self, s):                       # [B,L,d]
        a = torch.softmax(self.v(torch.tanh(self.proj(s))).squeeze(-1), dim=1)
        return (a.unsqueeze(-1) * s).sum(1), a


# ============================================================ CNN-BiGRU-Att baseline
class CNNBiGRUAtt(nn.Module):
    """CNN + BiGRU + additive-attention baseline (CNN-BiGRU-Att in the paper).
    Raw features are read as a 1-channel sequence."""

    def __init__(self, n_features, n_classes, dropout=0.3):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(2, ceil_mode=True), nn.Dropout(dropout))
        self.gru = nn.GRU(128, 64, batch_first=True, bidirectional=True)
        self.attn = AttentionPooling(128)
        self.head = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(128, n_classes))

    def forward(self, x, return_attn=False):
        h = self.cnn(x.unsqueeze(1)).transpose(1, 2)    # [B,L,128]
        h, _ = self.gru(h)
        ctx, a = self.attn(h)
        out = self.head(ctx)
        return (out, a) if return_attn else out


# ================================================================ DL baselines
class DNN(nn.Module):
    def __init__(self, n_features, n_classes, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n_classes))

    def forward(self, x):
        return self.net(x)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
try:
    from lightgbm import LGBMClassifier, early_stopping, log_evaluation
except ImportError:
    LGBMClassifier = None


def _full_proba(model, X, n_classes):
    p = model.predict_proba(X)
    if p.shape[1] == n_classes:
        return p
    out = np.zeros((len(X), n_classes))
    out[:, model.classes_.astype(int)] = p
    return out


def fit_ml(name, Xtr, ytr, Xva, yva, n_classes, seed, cfg):
    """Returns (fitted model, train_time)."""
    nj = cfg.n_jobs
    t0 = time.time()
    if name == "LR":
        m = LogisticRegression(max_iter=300)
        m.fit(Xtr, ytr)
    elif name == "DT":
        m = DecisionTreeClassifier(random_state=seed)
        m.fit(Xtr, ytr)
    elif name == "RF":
        m = RandomForestClassifier(n_estimators=200, n_jobs=nj, random_state=seed)
        m.fit(Xtr, ytr)
    elif name == "ExtraTrees":
        m = ExtraTreesClassifier(n_estimators=200, n_jobs=nj, random_state=seed)
        m.fit(Xtr, ytr)
    elif name == "KNN":
        m = KNeighborsClassifier(n_neighbors=5, n_jobs=nj)
        if len(Xtr) > cfg.knn_max_train:
            idx = np.random.RandomState(seed).choice(len(Xtr), cfg.knn_max_train, replace=False)
            m.fit(Xtr[idx], ytr[idx])
        else:
            m.fit(Xtr, ytr)
    elif name == "XGBoost":
        if XGBClassifier is None:
            raise ImportError("xgboost not installed")
        m = XGBClassifier(n_estimators=600, max_depth=8, learning_rate=0.1, subsample=0.9,
                          colsample_bytree=0.9, tree_method="hist", n_jobs=nj, random_state=seed,
                          early_stopping_rounds=30,
                          eval_metric="logloss" if n_classes == 2 else "mlogloss")
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    elif name == "LightGBM":
        if LGBMClassifier is None:
            raise ImportError("lightgbm not installed")
        m = LGBMClassifier(n_estimators=1000, learning_rate=0.05, num_leaves=63, subsample=0.9,
                           subsample_freq=1, colsample_bytree=0.9, n_jobs=nj, random_state=seed,
                           verbose=-1)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)],
              callbacks=[early_stopping(30, verbose=False), log_evaluation(0)])
    else:
        raise ValueError(name)
    return m, time.time() - t0


def predict_ml(model, X, n_classes):
    return _full_proba(model, X, n_classes)


import time
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score


def get_device(pref="auto"):
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def class_weights(y, n_classes):
    """Inverse square-root frequency, normalised to mean 1 (milder than 1/freq)."""
    cnt = np.bincount(y, minlength=n_classes).astype(float)
    w = 1.0 / np.sqrt(np.maximum(cnt, 1))
    return torch.tensor(w / w.mean(), dtype=torch.float32)


class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("w", weight if weight is not None else None)

    def forward(self, logits, y):
        logp = F.log_softmax(logits.float(), 1)
        logp_t = logp.gather(1, y[:, None]).squeeze(1)
        p_t = logp_t.exp()
        loss = -((1 - p_t) ** self.gamma) * logp_t
        if self.w is not None:
            loss = loss * self.w[y]
        return loss.mean()


@torch.no_grad()
def predict_proba(model, X, device, batch=4096):
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch]).to(device)
        out.append(torch.softmax(model(xb).float(), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1))


def train_model(model, Xtr, ytr, Xva, yva, n_classes, cfg, seed, loss="ce", log=print):
    device = get_device(cfg.device)
    set_seed(seed)
    if hasattr(model, "fit_bins"):
        model.fit_bins(Xtr)
    model = model.to(device)
    w = class_weights(ytr, n_classes).to(device)
    crit = FocalLoss(w, gamma=2.0) if loss == "focal" else nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    crit = crit.to(device)

    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.int64))),
                    batch_size=cfg.batch_size, shuffle=True, drop_last=len(Xtr) > cfg.batch_size,
                    generator=g, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = max(1, len(dl)) * cfg.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.15)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best, best_f1, bad, hist = None, -1.0, 0, []
    t0 = time.time()
    for ep in range(cfg.epochs):
        model.train()
        tot, n = 0.0, 0
        for xb, yb in dl:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = model(xb)
            l = crit(out.float(), yb)
            scaler.scale(l).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += l.item() * len(xb)
            n += len(xb)
        pv = predict_proba(model, Xva, device)
        f1 = f1_score(yva, pv.argmax(1), average="macro", zero_division=0)
        vloss = float(-np.mean(np.log(pv[np.arange(len(yva)), yva] + 1e-9)))
        hist.append(dict(epoch=ep + 1, train_loss=tot / max(n, 1), val_loss=vloss, val_f1_macro=f1,
                         val_acc=float((pv.argmax(1) == yva).mean())))
        if f1 > best_f1 + 1e-5:
            best_f1, best, bad = f1, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if bad >= cfg.patience:
            break
    train_time = time.time() - t0
    if best is not None:
        model.load_state_dict(best)
    log(f"      epochs={len(hist)} best_val_f1={best_f1:.4f} time={train_time:.1f}s")
    return model, hist, train_time


import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, matthews_corrcoef,
                             cohen_kappa_score, roc_auc_score, confusion_matrix, roc_curve,
                             classification_report)


def compute_metrics(y, proba, n_classes, normal_idx=0):
    pred = proba.argmax(1)
    m = {"accuracy": accuracy_score(y, pred)}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y, pred, average=avg, zero_division=0)
        m[f"precision_{avg}"], m[f"recall_{avg}"], m[f"f1_{avg}"] = p, r, f
    m["mcc"] = matthews_corrcoef(y, pred)
    m["kappa"] = cohen_kappa_score(y, pred)
    try:
        if n_classes == 2:
            m["roc_auc"] = roc_auc_score(y, proba[:, 1])
        else:
            pr = proba / np.clip(proba.sum(1, keepdims=True), 1e-12, None)
            m["roc_auc"] = roc_auc_score(y, pr, multi_class="ovr", average="macro",
                                         labels=list(range(n_classes)))
    except ValueError:
        m["roc_auc"] = np.nan
    if normal_idx is not None and normal_idx >= 0:
        att_t, att_p = y != normal_idx, pred != normal_idx
        m["detection_rate"] = (att_t & att_p).sum() / max(att_t.sum(), 1)       # attack recall
        m["false_alarm_rate"] = (~att_t & att_p).sum() / max((~att_t).sum(), 1)  # normal -> attack
    return {k: float(v) for k, v in m.items()}


import os
import glob
import argparse
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
import matplotlib.pyplot as plt


class Tee:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


def show_saved_run(sd, log, files=("results.csv",), header="", names=None):
    """Print the stored results of a finished run (same format as live training).
    Nothing is re-trained: metrics, training time and the epoch history are read from disk."""
    dfs = [pd.read_csv(os.path.join(sd, f)) for f in files if os.path.exists(os.path.join(sd, f))]
    if not dfs:
        return
    df = pd.concat(dfs, ignore_index=True)
    if names is not None:
        df = df[df.model.isin(names)]
    stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(os.path.join(sd, files[0])))) \
        if os.path.exists(os.path.join(sd, files[0])) else ""
    log(f"  {header}(results of the completed run, {stamp})")
    for _, r in df.iterrows():
        h = os.path.join(sd, f"history_{safe(r.model)}.csv")
        if os.path.exists(h):
            hist = pd.read_csv(h)
            log(f"      epochs={len(hist)} best_val_f1={hist.val_f1_macro.max():.4f} time={r.train_time_s:.1f}s")
        val = f" | val F1m={r.val_f1_macro:.4f}" if "val_f1_macro" in r and pd.notna(r.val_f1_macro) else ""
        mcc = f" MCC={r.mcc:.4f}" if "mcc" in r and pd.notna(r.mcc) else ""
        log(f"    {r.model:28s} test acc={r.accuracy:.4f} F1m={r.f1_macro:.4f}{mcc}{val} | {r.train_time_s:.1f}s")


def safe(s):
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", s).strip("_")


import os
import json
import time
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score


LEAK_MODELS_ML = ["LR", "DT", "RF", "XGBoost", "LightGBM"]
LEAK_MODELS_DL = {"DNN": (DNN, "ce"), "CNN-BiGRU-Att": (CNNBiGRUAtt, "ce")}
LEAK_REASONS = ("time", "identifier", "ip_address", "epoch", "address", "packet")


def _row_hash(X):
    return pd.util.hash_pandas_object(X.reset_index(drop=True), index=False).to_numpy()


def _run_models(ds, cond, task, data, cfg, seeds, out_dir, log):
    masks, (ytr, yva, yte), classes, normal_idx = task_labels(data, task, cfg.min_class_samples)
    nc = len(classes)
    if nc < 2:
        return
    Xtr_df, Xva_df, Xte_df = (data[f"X_{p}"][m] for p, m in zip(("train", "val", "test"), masks))
    pre = TabularPreprocessor(cfg.onehot_max).fit(Xtr_df)
    Xtr, Xva, Xte = pre.transform(Xtr_df), pre.transform(Xva_df), pre.transform(Xte_df)
    nf = Xtr.shape[1]
    log(f"  [{cond}] {task}: classes={nc} features={nf} train={len(ytr)} test={len(yte)}")
    for seed in seeds:
        sd = os.path.join(out_dir, safe(ds), cond, task, f"seed{seed}")
        if os.path.exists(os.path.join(sd, "results.csv")) and not getattr(cfg, "overwrite", False):
            show_saved_run(sd, log, header=f"seed {seed} ")
            continue
        os.makedirs(sd, exist_ok=True)
        rows = []

        def rec(name, group, pva, pte, tt, n_params=None):
            mt = compute_metrics(yte, pte, nc, normal_idx)
            mv = compute_metrics(yva, pva, nc, normal_idx)
            rows.append(dict(dataset=ds, condition=cond, task=task, seed=seed, model=name, group=group,
                             n_features=nf, n_params=n_params, train_time_s=round(tt, 2),
                             val_f1_macro=mv["f1_macro"], **mt))
            log(f"    seed {seed} {name:16s} F1m={mt['f1_macro']:.4f} acc={mt['accuracy']:.4f}")

        for name in LEAK_MODELS_ML:
            try:
                m, tt = fit_ml(name, Xtr, ytr, Xva, yva, nc, seed, cfg)
                rec(name, "ML", predict_ml(m, Xva, nc), predict_ml(m, Xte, nc), tt)
            except Exception as e:
                log(f"    !! {name}: {e}")
        dev = get_device(cfg.device)
        for name, (builder, loss) in LEAK_MODELS_DL.items():
            set_seed(seed)
            model = builder(nf, nc)
            model, hist, tt = train_model(model, Xtr, ytr, Xva, yva, nc, cfg, seed, loss=loss, log=lambda *a: None)
            rec(name, "DL", predict_proba(model, Xva, dev), predict_proba(model, Xte, dev), tt, count_params(model))
        pd.DataFrame(rows).to_csv(os.path.join(sd, "results.csv"), index=False)


def _shortcut_and_overlap(ds, raw, clean_rep, out_dir, log):
    """Single-column decision trees on the raw split + train/test overlap."""
    d = os.path.join(out_dir, safe(ds))
    leaked = [c for c, why in clean_rep["dropped_columns"].items()
              if any(k in why for k in LEAK_REASONS) and c in raw["X_train"].columns]
    masks, (ytr, yva, yte), classes, _ = task_labels(raw, "multi", 20)
    Xtr, Xte = raw["X_train"][masks[0]], raw["X_test"][masks[2]]
    rows = []
    for c in leaked:
        dt = DecisionTreeClassifier(random_state=0).fit(Xtr[[c]].to_numpy(), ytr)
        p = dt.predict(Xte[[c]].to_numpy())
        rows.append(dict(dataset=ds, column=c, reason=clean_rep["dropped_columns"][c],
                         test_accuracy=float((p == yte).mean()),
                         test_f1_macro=float(f1_score(yte, p, average="macro"))))
    sc = pd.DataFrame(rows).sort_values("test_f1_macro", ascending=False) if rows else pd.DataFrame()
    sc.to_csv(os.path.join(d, "shortcut_single_column.csv"), index=False)
    if len(sc):
        log("  single-column shortcuts (multi-class, raw split):")
        for _, r in sc.head(8).iterrows():
            log(f"     {r.column:34s} acc={r.test_accuracy:.4f} F1m={r.test_f1_macro:.4f}")
    htr = set(_row_hash(raw["X_train"]))
    hte = _row_hash(raw["X_test"])
    ov = float(np.mean([h in htr for h in hte]))
    json.dump({"dataset": ds, "test_rows_also_in_train_raw": ov}, open(os.path.join(d, "overlap.json"), "w"), indent=1)
    log(f"  test records that also occur in the training set (raw split): {ov:.1%}")


def run_leakage_study(S):
    cfg = ExpConfig()
    cfg.seeds, cfg.epochs, cfg.max_per_class = list(S["seeds"]), S["epochs"], S["max_per_class"]
    cfg.batch_size, cfg.device = S["batch_size"], S["device"]
    cfg.overwrite = S.get("overwrite", False)
    out = S["out"]
    os.makedirs(out, exist_ok=True)
    log = Tee(os.path.join(out, "run_log.txt"))
    log("=" * 90)
    log(time.strftime("%Y-%m-%d %H:%M:%S"), "| LEAKAGE STUDY | device:", get_device(cfg.device))
    root = resolve_root(S["root"], log)
    found = find_files(root, S.get("paths", {}), log)
    datasets = list(SPECS) if "all" in S["datasets"] else S["datasets"]
    for ds in datasets:
        if ds not in found:
            log(f"!! {ds}: not found")
            continue
        log("\n" + "#" * 90 + f"\n# {ds}\n" + "#" * 90)
        conds = ["raw", "dedup", "clean"] + (["noradio"] if ds in ("NIDDS-Case1-UAV", "NIDDS-Case2-AP") else [])
        clean_rep = None
        for cond in conds:
            data = load_dataset(ds, found[ds], cfg, mode=cond)
            rep = data["report"]
            os.makedirs(os.path.join(out, safe(ds)), exist_ok=True)
            save_report(rep, os.path.join(out, safe(ds), f"data_report_{cond}.json"))
            log(f" condition={cond}: features={rep['n_features_after_cleaning']} "
                f"train/val/test={rep['n_train']}/{rep['n_val']}/{rep['n_test']}")
            if cond == "clean":
                clean_rep = rep
            if cond == "raw":
                raw = data
            for task in S["tasks"]:
                _run_models(ds, cond, task, data, cfg, cfg.seeds, out, log)
        try:
            _shortcut_and_overlap(ds, raw, clean_rep, out, log)
        except Exception as e:
            log(f"  !! shortcut/overlap analysis failed: {e}")
        del raw
    build_leakage_report(out, log)


def build_leakage_report(out, log=print):
    import glob
    import matplotlib.pyplot as plt
    fs = glob.glob(os.path.join(out, "**", "results.csv"), recursive=True)
    if not fs:
        log("no results")
        return
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    rd = os.path.join(out, "paper_tables")
    os.makedirs(rd, exist_ok=True)
    df.to_csv(os.path.join(rd, "leakage_runs_raw.csv"), index=False)
    g = df.groupby(["dataset", "task", "model", "condition"])["f1_macro"].agg(["mean", "std"]).reset_index()
    piv = g.pivot_table(index=["dataset", "task", "model"], columns="condition", values="mean")
    piv = piv[[c for c in ["raw", "dedup", "clean", "noradio"] if c in piv.columns]] * 100
    if "raw" in piv and "clean" in piv:
        piv["inflation_raw_minus_clean"] = piv["raw"] - piv["clean"]
    piv.round(2).to_csv(os.path.join(rd, "leakage_f1_by_condition.csv"))
    sc = [pd.read_csv(f) for f in glob.glob(os.path.join(out, "*", "shortcut_single_column.csv")) if os.path.getsize(f) > 5]
    if sc:
        pd.concat(sc).to_csv(os.path.join(rd, "shortcut_single_column_all.csv"), index=False)
    ov = [json.load(open(f)) for f in glob.glob(os.path.join(out, "*", "overlap.json"))]
    if ov:
        pd.DataFrame(ov).to_csv(os.path.join(rd, "train_test_overlap_raw.csv"), index=False)
    for task in df.task.unique():
        sub = g[(g.task == task) & g.model.isin(["LightGBM", "CNN-BiGRU-Att"])]
        if sub.empty:
            continue
        p = sub.pivot_table(index=["dataset", "model"], columns="condition", values="mean") * 100
        p = p[[c for c in ["raw", "dedup", "clean", "noradio"] if c in p.columns]]
        ax = p.plot.bar(figsize=(10, 4), width=0.8)
        ax.set_ylabel("macro-F1 (%)")
        ax.set_title(f"Effect of leakage removal ({task})")
        ax.set_ylim(max(0, np.nanmin(p.values) - 5), 100.5)
        plt.xticks(rotation=40, ha="right", fontsize=7)
        plt.tight_layout()
        plt.savefig(os.path.join(rd, f"leakage_effect_{task}.png"), dpi=200)
        plt.close()
    log(f"\n[leakage report] written to {rd}")
    if "inflation_raw_minus_clean" in piv:
        log(piv[["raw", "clean", "inflation_raw_minus_clean"]].round(2).to_string())


import os
import time
import numpy as np
import pandas as pd

from sklearn.metrics import f1_score


import os
import json
import time
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import f1_score


def show_leakage_results(out):
    from IPython.display import Image, Markdown, display
    pd.set_option("display.max_rows", 1000); pd.set_option("display.max_columns", 60)
    rd = os.path.join(out, "paper_tables")
    for f, t in (("leakage_f1_by_condition.csv", "macro-F1 (%) by condition"),
                 ("shortcut_single_column_all.csv", "Single-column shortcut test (multi-class, raw split)"),
                 ("train_test_overlap_raw.csv", "Test records also present in training (raw split)")):
        p = os.path.join(rd, f)
        if os.path.exists(p):
            display(Markdown(f"### {t}")); display(pd.read_csv(p))
    for f in sorted(glob.glob(os.path.join(rd, "leakage_effect_*.png"))):
        display(Image(f, width=800))
    print("All runs:", os.path.join(rd, "leakage_runs_raw.csv"))
