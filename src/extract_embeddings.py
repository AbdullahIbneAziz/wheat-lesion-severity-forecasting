#!/usr/bin/env python3
"""
Stream aligned wheat leaf crops from ETH libdrive, compute frozen
DINOv2 ViT-S/14 embeddings, checkpoint per leaf, delete raw crops.

Design:
- One leaf at a time: download only that leaf's trait-matched crops
  (processed/reg/<leaf_UID>/crop/<file_id stem>.JPG), embed, checkpoint
  embeddings/<leaf_UID>.npz atomically, then delete the crops.
- Resumable: a leaf whose checkpoint validates against the trait table
  (same filenames, shape (n, 384)) is skipped on restart. Partial
  checkpoints (from --max-frames-per-leaf smoke tests) are redone.
- Windows-compatible: pure PyTorch + PIL preprocessing, no mamba-ssm,
  no torchvision dependency. CUDA used automatically if available,
  CPU otherwise.
- Preprocessing (fixed, versioned): crops are 8192x2048 (4:1, verified);
  resize directly to 448x112 (aspect preserved exactly, no padding or
  stretching, same pixel count as 224x224), ImageNet mean/std
  normalisation. DINOv2 CLS embedding, 384-d, stored float16.

Examples
--------
Smoke test (3 frames of one leaf, CPU or GPU):
    python src/extract_embeddings.py --limit-leaves 1 --max-frames-per-leaf 3 --out embeddings_smoke

Full run:
    python src/extract_embeddings.py --batch-size 32

Dry run (verify trait/inventory matching, download nothing):
    python src/extract_embeddings.py --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
WEBDAV_BASE = "https://libdrive.ethz.ch/public.php/webdav"
SHARE_TOKEN = "Agn94FpGxtKyLkd"  # public-share token from the ETH record (v5)
PREPROCESS_VERSION = "rect-448x112-v1"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
EMBED_DIM = 384  # DINOv2 ViT-S/14 CLS


# ---------------------------------------------------------------- trait table
def load_trait_frames(rds_path: Path) -> pd.DataFrame:
    """One row per trait frame with the exact crop filename it maps to."""
    import pyreadr

    df = list(pyreadr.read_r(str(rds_path)).values())[0]
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["crop_filename"] = df["file_id"].str.replace(r"\.txt$", ".JPG", regex=True)
    df = df.sort_values(["leaf_UID", "timestamp"]).reset_index(drop=True)
    assert df["crop_filename"].is_unique, "crop filenames must be unique"
    return df[["leaf_UID", "timestamp", "crop_filename"]]


def crop_url(leaf: str, filename: str) -> str:
    return f"{WEBDAV_BASE}/processed/reg/{leaf}/crop/{filename}"


# ------------------------------------------------------------------ downloads
def download_file(session: requests.Session, url: str, dest: Path,
                  expected_bytes: int | None, retries: int = 4) -> int:
    """Stream-download with retries; verify size when the inventory knows it."""
    for attempt in range(retries):
        try:
            with session.get(url, auth=(SHARE_TOKEN, ""), stream=True,
                             timeout=120) as r:
                r.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                n = 0
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        fh.write(chunk)
                        n += len(chunk)
            if expected_bytes is not None and n != expected_bytes:
                raise IOError(f"size mismatch for {dest.name}: {n} != {expected_bytes}")
            tmp.replace(dest)
            return n
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


# ----------------------------------------------------------------- embeddings
def load_model(device: str, hub_cache: Path | None):
    import torch

    if hub_cache is not None:
        torch.hub.set_dir(str(hub_cache))
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14",
                           trust_repo=True)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def preprocess(path: Path, width: int, height: int) -> np.ndarray:
    """Resize to width x height (448x112 default = crop aspect), normalise."""
    img = Image.open(path).convert("RGB")
    img = img.resize((width, height), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr.transpose(2, 0, 1)


def embed_paths(model, paths: list[Path], width: int, height: int,
                batch_size: int, device: str) -> np.ndarray:
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            batch = np.stack([preprocess(p, width, height)
                              for p in paths[i:i + batch_size]])
            x = torch.from_numpy(batch).to(device)
            emb = model(x)  # CLS embedding, (B, 384)
            out.append(emb.float().cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float16)


# ---------------------------------------------------------------- checkpoints
def checkpoint_path(out_dir: Path, leaf: str) -> Path:
    return out_dir / f"{leaf}.npz"


def checkpoint_valid(path: Path, expected_filenames: list[str]) -> bool:
    """True only if the checkpoint covers exactly the expected frames."""
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            emb = z["embeddings"]
            names = [str(s) for s in z["crop_filenames"]]
            meta = json.loads(str(z["meta_json"]))
        return (names == expected_filenames
                and emb.shape == (len(expected_filenames), EMBED_DIM)
                and not meta.get("partial", False)
                and meta.get("preprocess") == PREPROCESS_VERSION)
    except Exception:
        return False


def write_checkpoint(path: Path, leaf: str, filenames: list[str],
                     timestamps: list[str], embeddings: np.ndarray,
                     partial: bool, width: int, height: int, device: str) -> None:
    meta = {
        "leaf_UID": leaf,
        "model": "dinov2_vits14",
        "embed_dim": EMBED_DIM,
        "input_width": width, "input_height": height,
        "preprocess": PREPROCESS_VERSION,
        "partial": partial,
        "device": device,
        "created_unix": int(time.time()),
        "filenames_sha256": hashlib.sha256(
            "\n".join(filenames).encode()).hexdigest(),
    }
    tmp = path.with_suffix(".npz.tmp")
    np.savez_compressed(
        tmp,
        embeddings=embeddings,
        crop_filenames=np.array(filenames),
        timestamps=np.array(timestamps),
        meta_json=np.array(json.dumps(meta)),
    )
    # np.savez_compressed appends .npz if missing; normalise then atomic-replace
    produced = tmp if tmp.exists() else Path(str(tmp) + ".npz")
    produced.replace(path)


# ----------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trait-rds", type=Path,
                    default=ROOT / "data" / "data_leaf.rds",
                    help="data_leaf.rds (pools both years; do not concatenate years)")
    ap.add_argument("--inventory", type=Path,
                    default=ROOT / "data" / "crop_inventory.csv.gz",
                    help="optional crop inventory for size verification")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "embeddings",
                    help="embedding checkpoint directory")
    ap.add_argument("--work", type=Path, default=Path("crop_work"),
                    help="temporary crop download directory (deleted per leaf)")
    ap.add_argument("--leaves", nargs="*", default=None,
                    help="specific leaf_UIDs (default: all trait leaves)")
    ap.add_argument("--limit-leaves", type=int, default=None)
    ap.add_argument("--max-frames-per-leaf", type=int, default=None,
                    help="smoke-test cap; checkpoints are marked partial and redone later")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--input-width", type=int, default=448)
    ap.add_argument("--input-height", type=int, default=112)
    ap.add_argument("--download-workers", type=int, default=4,
                    help="parallel crop downloads within a leaf")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--hub-cache", type=Path, default=None,
                    help="torch.hub cache dir for DINOv2 weights")
    ap.add_argument("--keep-crops", action="store_true",
                    help="do not delete downloaded crops (default: delete)")
    ap.add_argument("--force", action="store_true",
                    help="redo leaves even if a valid checkpoint exists")
    ap.add_argument("--dry-run", action="store_true",
                    help="verify matching and report volumes; download nothing")
    args = ap.parse_args()

    frames = load_trait_frames(args.trait_rds)
    sizes: dict[str, int] = {}
    if args.inventory and args.inventory.exists():
        inv = pd.read_csv(args.inventory)
        sizes = dict(zip(inv["filename"], inv["bytes"]))
        matched = frames["crop_filename"].isin(sizes).sum()
        print(f"inventory: {matched}/{len(frames)} trait frames have a listed crop; "
              f"matched volume {frames['crop_filename'].map(sizes).sum()/1e9:.2f} GB")

    leaves = args.leaves or sorted(frames["leaf_UID"].unique())
    if args.limit_leaves:
        leaves = leaves[:args.limit_leaves]
    print(f"leaves: {len(leaves)}  trait frames total: {len(frames)}")

    if args.dry_run:
        sel = frames[frames["leaf_UID"].isin(leaves)]
        vol = sel["crop_filename"].map(sizes).sum() if sizes else float("nan")
        print(f"dry-run: {len(sel)} frames for selected leaves, "
              f"download volume {vol/1e9:.3f} GB; nothing downloaded")
        return 0

    import torch
    device = ("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else args.device
    print(f"device: {device}  torch {torch.__version__}")
    model = load_model(device, args.hub_cache)
    print("DINOv2 ViT-S/14 loaded (frozen)")

    args.out.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    done = skipped = 0
    t0 = time.time()
    for li, leaf in enumerate(leaves, 1):
        rows = frames[frames["leaf_UID"] == leaf]
        expected = rows["crop_filename"].tolist()
        ckpt = checkpoint_path(args.out, leaf)
        if not args.force and args.max_frames_per_leaf is None \
                and checkpoint_valid(ckpt, expected):
            skipped += 1
            print(f"[{li}/{len(leaves)}] {leaf}: checkpoint valid, skip")
            continue
        use = rows.head(args.max_frames_per_leaf) \
            if args.max_frames_per_leaf else rows
        leaf_work = args.work / leaf
        leaf_work.mkdir(parents=True, exist_ok=True)
        try:
            from concurrent.futures import ThreadPoolExecutor
            paths = [leaf_work / fn for fn in use["crop_filename"]]
            todo = [(fn, dest) for fn, dest in
                    zip(use["crop_filename"], paths) if not dest.exists()]
            def _dl(item):
                fn, dest = item
                return download_file(requests.Session(), crop_url(leaf, fn),
                                     dest, sizes.get(fn))
            with ThreadPoolExecutor(max_workers=args.download_workers) as ex:
                nbytes = sum(ex.map(_dl, todo)) if todo else 0
            emb = embed_paths(model, paths, args.input_width, args.input_height,
                              args.batch_size, device)
            assert emb.shape == (len(paths), EMBED_DIM), emb.shape
            write_checkpoint(
                ckpt, leaf, use["crop_filename"].tolist(),
                [str(t) for t in use["timestamp"]], emb,
                partial=len(use) < len(rows),
                width=args.input_width, height=args.input_height, device=device)
            done += 1
            print(f"[{li}/{len(leaves)}] {leaf}: {len(paths)} frames, "
                  f"{nbytes/1e6:.1f} MB downloaded, emb {emb.shape} "
                  f"{emb.dtype}, elapsed {time.time()-t0:.0f}s")
        finally:
            if not args.keep_crops and leaf_work.exists():
                shutil.rmtree(leaf_work)
    print(f"done: {done} leaves embedded, {skipped} skipped, "
          f"{time.time()-t0:.0f}s total; checkpoints in {args.out.name}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
