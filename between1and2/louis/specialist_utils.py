"""Shared helpers for Notebook 2 (single-illness specialists on multi-label groups).

Contents
* Label parsing and the master table loader.
* The 6 metadata features used by the specialists.
* The specialist architecture (DenseNet-121 + metadata MLP + fusion head) and checkpoint loader.
* ParquetImageSource: random access to Hugging Face parquet shards (local folder or remote hf://).
* Metric helpers (ROC-AUC, Wilson confidence interval).
"""
from __future__ import annotations

import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------------------------
HF_REPOS = {"NIH": "BahaaEldin0/NIH-Chest-Xray-14", "CheXpert": "danjacobellis/chexpert"}
# original_index in merged_with_manual_split.csv counts rows across the HF splits in this order
HF_SPLIT_ORDER = {"NIH": ["train", "valid", "test"], "CheXpert": ["train", "validation"]}
SCOPE_SOURCES = {"ALL": ["NIH", "CheXpert"], "NIH": ["NIH"], "CheXpert": ["CheXpert"]}
CARD_ORDER = ["Pairs (n=2)", "Trios (n=3)", "Quads (n=4)", "5+ (n>=5)"]
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def parse_labels(s) -> list[str]:
    """Sorted list of confirmed illnesses ('No Finding' and empty values are dropped)."""
    if pd.isna(s):
        return []
    return sorted({t.strip() for t in str(s).split("|") if t.strip() and t.strip() != "No Finding"})


def cardinality_name(n: int) -> str:
    return CARD_ORDER[min(n, 5) - 2] if n >= 2 else ("Solo (n=1)" if n == 1 else "Healthy")


def load_master(docs_dir: Path) -> pd.DataFrame:
    cols = ["record_id", "source_dataset", "positive_labels", "label_count", "has_no_finding", "manual_split",
            "original_index", "original_path", "age", "age_raw", "sex", "view_position", "is_frontal"]
    df = pd.read_csv(Path(docs_dir) / "merged_with_manual_split.csv", usecols=cols, low_memory=False)
    df["labels"] = df["positive_labels"].map(parse_labels)
    df["n_labels"] = df["labels"].map(len)
    df["combo"] = df["labels"].map(" | ".join)
    return df


def load_specialist_table(docs_dir: Path, ckpt_dir: Path | None = None, verbose: bool = True) -> pd.DataFrame:
    """Specialist metrics/thresholds; with ckpt_dir, keep only specialists whose checkpoint file exists."""
    spec = pd.read_csv(Path(docs_dir) / "SINGLE ON SINGLE.csv")
    spec["slug"] = spec["label"].str.lower().str.replace(" ", "_")
    spec["ckpt_file"] = spec["slug"] + "_" + spec["source_scope"].str.lower() + "_best.pt"
    if ckpt_dir is not None:
        exists = spec["ckpt_file"].map(lambda f: (Path(ckpt_dir) / f).exists())
        if verbose and (~exists).any():
            print(f"WARNING: missing checkpoint(s), specialist(s) skipped: {spec.loc[~exists, 'ckpt_file'].tolist()}")
        spec = spec[exists].reset_index(drop=True)
    return spec


# ----------------------------------------------------------------------------------------------
# Metadata features (6 inputs of the metadata branch)
# ----------------------------------------------------------------------------------------------
def age_stats(df: pd.DataFrame) -> tuple[float, float]:
    """Mean / std of age on the train split (used to standardise age)."""
    a = df.loc[df["manual_split"] == "train", "age"].astype(float)
    return float(a.mean()), float(a.std())


# The 6 inputs are built exactly as in the training Dataset (ChestXrayBinaryDataset in carolina/SINGLE.ipynb):
#   [age, sex (Male 1 / Female 0 / other 0.5), is CheXpert, is_frontal, view is AP, view is PA]
# Training divides age by the max age of the specialist's own training set, so the divisor depends on the
# specialist scope (max age of the train split: 95 for ALL and NIH, 90 for CheXpert). metadata_features
# therefore returns age in years, and predict_batch divides it for each specialist.
AGE_MAX_BY_SCOPE = {"ALL": 95.0, "NIH": 95.0, "CheXpert": 90.0}
AGE_FILL = 57.0  # median age of the train split; the master table has no missing age, so it is never used here
AGE_MODES = ("training",)


def metadata_features(rows: pd.DataFrame, age_mean=None, age_std=None, age_mode: str = "training") -> np.ndarray:
    # age_mean / age_std / age_mode are not used any more. TODO: remove them with the Notebook 2 clean-up.
    n = len(rows)
    # every row of the master table is frontal; fall back to 1 if an older eval_images.csv has no such column
    frontal = rows["is_frontal"].fillna(0).astype(float).to_numpy() if "is_frontal" in rows else np.ones(n)
    return np.stack([
        rows["age"].astype(float).fillna(AGE_FILL).to_numpy(),
        rows["sex"].map({"Male": 1.0, "Female": 0.0}).fillna(0.5).to_numpy(),
        (rows["source_dataset"] == "CheXpert").astype(float).to_numpy(),
        frontal,
        (rows["view_position"] == "AP").astype(float).to_numpy(),
        (rows["view_position"] == "PA").astype(float).to_numpy(),
    ], axis=1).astype(np.float32)


# ----------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------
def build_specialist_class():
    import torch
    import torch.nn as nn
    import torchvision

    class SpecialistNet(nn.Module):
        """DenseNet-121 image branch (1024) + metadata MLP (32) -> fusion head -> 1 logit.

        Same layers as the training class (ChestXrayDenseNetMetadata in carolina/SINGLE.ipynb):
        meta_net = [Linear(6,32), BatchNorm1d, SiLU, Dropout, Linear(32,32), SiLU]
        head     = [Linear(1056,256), BatchNorm1d, SiLU, Dropout, Linear(256,1)]
        The activations have no weights, so they are not in the checkpoints: they must be copied
        from the training code. An earlier version of this class used ReLU by mistake.
        """

        def __init__(self):
            super().__init__()
            self.backbone = torchvision.models.densenet121(weights=None)
            self.backbone.classifier = nn.Identity()
            self.meta_net = nn.Sequential(nn.Linear(6, 32), nn.BatchNorm1d(32), nn.SiLU(), nn.Dropout(0.2),
                                          nn.Linear(32, 32), nn.SiLU())
            self.head = nn.Sequential(nn.Linear(1056, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.3), nn.Linear(256, 1))

        def forward(self, x, meta, meta_final_relu: bool | None = False):
            # meta_final_relu is ignored: training always ends meta_net with SiLU. The argument is
            # kept only so Notebook 2 still runs; None returns the same logits twice.
            # TODO: remove it together with the ReLU "architecture check" in Notebook 2.
            img = self.backbone(x)
            logits = self.head(torch.cat([img, self.meta_net(meta)], 1)).squeeze(1)
            if meta_final_relu is None:
                return logits, logits
            return logits

    return SpecialistNet


def load_specialists(ckpt_dir: Path, spec: pd.DataFrame, device, labels=None) -> dict:
    import torch
    SpecialistNet = build_specialist_class()
    models = {}
    for _, r in spec.iterrows():
        if labels is not None and r["label"] not in labels:
            continue
        ck = torch.load(Path(ckpt_dir) / r["ckpt_file"], map_location="cpu", weights_only=True)
        assert ck["label"] == r["label"], (ck["label"], r["label"])
        net = SpecialistNet()
        net.load_state_dict(ck["model_state"], strict=True)
        net.age_max = AGE_MAX_BY_SCOPE[r["source_scope"]]  # age divisor of this specialist (see metadata_features)
        models[r["label"]] = net.to(device).eval()
    return models


def image_transform():
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def pick_device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def predict_batch(models: dict, x, meta, meta_final_relu) -> dict:
    """Run every specialist on one batch. `meta` holds age in years; each specialist scales it itself."""
    import torch
    out = {}
    use_amp = x.device.type == "cuda"
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        for label, net in models.items():
            m = meta.clone()
            m[:, 0] = m[:, 0] / net.age_max
            logits = net(x, m, meta_final_relu)
            if isinstance(logits, tuple):
                out[label] = tuple(torch.sigmoid(l.float()).cpu().numpy() for l in logits)
            else:
                out[label] = torch.sigmoid(logits.float()).cpu().numpy()
    return out


# ----------------------------------------------------------------------------------------------
# Image access: Hugging Face parquet shards, local folder or remote
# ----------------------------------------------------------------------------------------------
class ParquetImageSource:
    """Random access to images by `original_index` without loading the whole dataset.

    root=None  -> read remotely from the Hugging Face Hub (hf://datasets/<repo>/data/*.parquet)
    root=path  -> read local parquet files downloaded with `hf download <repo> --repo-type dataset --local-dir <path>`
    The shard/row-group layout is cached to `layout_cache` (JSON) after the first scan.
    """

    def __init__(self, source: str, root: str | Path | None = None, layout_cache: Path | None = None):
        import pyarrow.parquet as pq  # noqa: F401
        self.source, self.repo = source, HF_REPOS[source]
        self.root = Path(root) if root else None
        if self.root is None:
            from huggingface_hub import HfFileSystem
            self.fs = HfFileSystem()
        self.files = self._list_files()
        self.layout = self._load_layout(layout_cache)

    def _list_files(self) -> list[str]:
        if self.root is not None:
            names = sorted(p.name for p in (self.root / "data").glob("*.parquet"))
        else:
            names = sorted(Path(p).name for p in self.fs.glob(f"datasets/{self.repo}/data/*.parquet"))
        files = []
        for split in HF_SPLIT_ORDER[self.source]:
            shard = sorted((n for n in names if re.match(rf"{split}-\d+-of-\d+\.parquet$", n)),
                           key=lambda n: int(n.split("-")[1]))
            files += shard
        assert files, f"No parquet files found for {self.source} (root={self.root})"
        return files

    def _open(self, name: str):
        if self.root is not None:
            return open(self.root / "data" / name, "rb")
        return self.fs.open(f"datasets/{self.repo}/data/{name}", "rb", block_size=2 ** 20)

    def _load_layout(self, cache: Path | None) -> pd.DataFrame:
        import pyarrow.parquet as pq
        if cache is not None and Path(cache).exists():
            lay = pd.read_csv(cache)
            if lay["file"].tolist() and set(lay["file"]) == set(self.files):
                return lay
        rows, start = [], 0
        for f in self.files:
            with self._open(f) as fh:
                md = pq.ParquetFile(fh).metadata
            for rg in range(md.num_row_groups):
                n = md.row_group(rg).num_rows
                rows.append(dict(file=f, row_group=rg, start=start, n_rows=n))
                start += n
        lay = pd.DataFrame(rows)
        if cache is not None:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            lay.to_csv(cache, index=False)
        return lay

    @property
    def n_rows(self) -> int:
        return int(self.layout["start"].iloc[-1] + self.layout["n_rows"].iloc[-1])

    def locate(self, indices) -> pd.DataFrame:
        idx = np.asarray(indices, dtype=np.int64)
        starts = self.layout["start"].to_numpy()
        pos = np.searchsorted(starts, idx, side="right") - 1
        out = self.layout.iloc[pos][["file", "row_group", "start"]].reset_index(drop=True)
        out["original_index"] = idx
        out["row_in_group"] = idx - out["start"].to_numpy()
        return out

    def read_rows(self, file: str, row_groups: dict, columns=None):
        """row_groups: {rg: [row_in_group, ...]} -> list of dicts (one per requested row), keyed by position."""
        import pyarrow.parquet as pq
        out = []
        with self._open(file) as fh:
            pf = pq.ParquetFile(fh)
            for rg, rows in sorted(row_groups.items()):
                tb = pf.read_row_group(int(rg), columns=columns)
                tb = tb.take(np.asarray(rows, dtype=np.int64))
                out += tb.to_pylist()
        return out

    def iter_images(self, indices, threads: int = 8):
        """Yield (original_index, PIL.Image RGB) grouped shard by shard (each row group is read once)."""
        from PIL import Image
        loc = self.locate(indices)
        for file, g in loc.groupby("file", sort=False):
            rgs = {rg: gg.sort_values("row_in_group")["row_in_group"].tolist() for rg, gg in g.groupby("row_group")}
            order = [oi for rg in sorted(rgs) for oi in g[g.row_group == rg].sort_values("row_in_group")["original_index"]]
            recs = self.read_rows(file, rgs, columns=["image"])
            with ThreadPoolExecutor(threads) as ex:
                imgs = list(ex.map(lambda r: Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB"), recs))
            yield file, list(zip(order, imgs))

    def check_alignment(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Compare HF metadata with the master table for the given rows (no image bytes are read)."""
        cols = ["Patient Age", "Patient Gender", "View Position"] if self.source == "NIH" else ["Path", "Age"]
        loc = self.locate(rows["original_index"]).merge(rows, on="original_index")
        res = []
        for file, g in loc.groupby("file"):
            g = g.sort_values(["row_group", "row_in_group"])
            rgs = {rg: gg["row_in_group"].tolist() for rg, gg in g.groupby("row_group")}
            recs = self.read_rows(file, rgs, columns=cols)
            for (_, r), h in zip(g.iterrows(), recs):
                if self.source == "NIH":
                    ok = (int(h["Patient Age"]) == int(r["age_raw"])) and (h["View Position"] == r["view_position"]) \
                         and (h["Patient Gender"][0] == str(r["sex"])[0])
                    hf_value = f"{h['Patient Age']}/{h['Patient Gender']}/{h['View Position']}"
                    csv_value = f"{r['age_raw']}/{r['sex']}/{r['view_position']}"
                else:
                    ok = h["Path"] == r["original_path"]
                    hf_value, csv_value = h["Path"], r["original_path"]
                res.append(dict(source_dataset=self.source, record_id=r["record_id"], original_index=r["original_index"],
                                hf_value=hf_value, csv_value=csv_value, match=ok))
        return pd.DataFrame(res)


def run_inference(rows: pd.DataFrame, models: dict, spec: pd.DataFrame, sources: dict, age_mean: float, age_std: float,
                  chunk_dir: Path, meta_final_relu, batch_size: int = 64, threads: int = 8, log=print,
                  age_mode: str = "training") -> pd.DataFrame:
    """Run every in-scope specialist on every image of `rows`, one parquet shard at a time.

    One CSV per shard is written to `chunk_dir`; shards already on disk are skipped (resume after a disconnect).
    Out-of-scope specialists (e.g. an NIH-only model on a CheXpert image) give NaN.
    meta_final_relu=None writes two columns per specialist: p_<label> (no ReLU) and p_<label>__relu.
    """
    import time
    import torch
    chunk_dir = Path(chunk_dir)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    device = next(next(iter(models.values())).parameters()).device
    tf = image_transform()
    scope = dict(zip(spec["label"], spec["source_scope"]))
    t0, done_imgs = time.time(), 0
    for src, g in rows.groupby("source_dataset"):
        g = g.drop_duplicates("original_index").set_index("original_index")
        meta_all = pd.DataFrame(metadata_features(g, age_mean, age_std, age_mode), index=g.index)
        in_scope = {l: m for l, m in models.items() if src in SCOPE_SOURCES[scope[l]]}
        loc = sources[src].locate(g.index.to_numpy())
        files = loc["file"].unique().tolist()
        for i, file in enumerate(files, 1):
            out = chunk_dir / f"{src}__{file.replace('.parquet', '')}.csv"
            if out.exists():
                continue
            idx = loc.loc[loc.file == file, "original_index"].to_numpy()
            recs = []
            for _, items in sources[src].iter_images(idx, threads=threads):
                for b in range(0, len(items), batch_size):
                    chunk = items[b:b + batch_size]
                    oi = [o for o, _ in chunk]
                    x = torch.stack([tf(im) for _, im in chunk]).to(device)
                    m = torch.tensor(meta_all.loc[oi].to_numpy(), dtype=torch.float32, device=device)
                    probs = predict_batch(in_scope, x, m, meta_final_relu)
                    for j, o in enumerate(oi):
                        r = {"record_id": g.at[o, "record_id"]}
                        for l in models:
                            if l not in probs:
                                r[f"p_{l}"] = np.nan
                                if meta_final_relu is None:
                                    r[f"p_{l}__relu"] = np.nan
                            elif meta_final_relu is None:
                                r[f"p_{l}"], r[f"p_{l}__relu"] = float(probs[l][0][j]), float(probs[l][1][j])
                            else:
                                r[f"p_{l}"] = float(probs[l][j])
                        recs.append(r)
            pd.DataFrame(recs).to_csv(out, index=False)
            done_imgs += len(recs)
            el = time.time() - t0
            log(f"[{src}] shard {i}/{len(files)} {file}: {len(recs)} images | total {done_imgs} | "
                f"{el / 60:.1f} min | {done_imgs / max(el, 1e-9):.1f} img/s")
    parts = [pd.read_csv(p) for p in sorted(chunk_dir.glob("*.csv"))]
    res = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["record_id"])
    return res[res["record_id"].isin(rows["record_id"])].drop_duplicates("record_id").reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------
def roc_auc(y_true, scores) -> float:
    y, s = np.asarray(y_true).astype(bool), np.asarray(scores, dtype=float)
    keep = ~np.isnan(s)
    y, s = y[keep], s[keep]
    n_pos, n_neg = y.sum(), (~y).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(s).rank(method="average").to_numpy()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def wilson_ci(k, n, z: float = 1.96):
    """95% Wilson score interval for a proportion k/n (returns (low, high) in [0, 1])."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = k / n
        den = 1 + z ** 2 / n
        centre = (p + z ** 2 / (2 * n)) / den
        half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return centre - half, centre + half


def save_json(obj, path: Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2))


def load_json(path: Path):
    return json.loads(Path(path).read_text())
