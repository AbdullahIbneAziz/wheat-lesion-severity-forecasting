#!/usr/bin/env python3
"""Train models under leave-year-out and leave-batch-out splits.

d=64 late-fusion models (TCN, dt-scaled SSM), their traits-only controls,
and an alpha=0 (no physical-time scaling) twin of the SSM late-fusion
model. 2 year folds + 3 start-date batch folds, 5 seeds: 125 trainings.
Same origins as train_loco.py (asserted). One checkpoint per training in
results/generalisation/units/; --resume skips completed units.
Target: pipeline-measured severity increment (pp) at 24/72/120 h.
"""
import argparse, json, math, pathlib, time, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parent.parent
HORIZONS = [24, 72, 120]
WX_IDX = list(range(24, 31)); TIME_IDX = [16, 17]

# ---------------------------------------------------------------- data
def load_data(emb_dir):
    z = np.load(ROOT / "data" / "data_arrays.npz")
    X, DT, LEN, Y = z["X"], z["DT"], z["LEN"], z["Y"]
    origins = pd.read_csv(ROOT / "data" / "origins.csv")
    splits_df = pd.read_csv(ROOT / "data" / "splits.csv")
    assert len(origins) == 8531, len(origins)
    for hi, h in enumerate(HORIZONS):
        n = int(np.isfinite(Y[:, hi]).sum())
        assert n == {24: 7003, 72: 5704, 120: 4507}[h], (h, n)
        pers = float(np.nanmean(np.abs(Y[:, hi])))
        assert abs(pers - {24: 2.139, 72: 4.267, 120: 8.346}[h]) < 0.01, (h, pers)
    splits = {}
    for y in sorted(splits_df.year.unique()):
        splits[f"year={y}"] = set(splits_df.loc[splits_df.year == y, "leaf_UID"])
    for b in sorted(splits_df.batch.unique()):
        splits[f"batch={b}"] = set(splits_df.loc[splits_df.batch == b, "leaf_UID"])
    assert list(splits) == ["year=2023", "year=2024", "batch=1", "batch=2", "batch=3"], list(splits)
    # each split_type partitions the trait leaves exactly 
    trait_set = set(splits_df.leaf_UID)
    assert splits["year=2023"] | splits["year=2024"] == trait_set
    assert not (splits["year=2023"] & splits["year=2024"])
    assert splits["batch=1"] | splits["batch=2"] | splits["batch=3"] == trait_set
    assert not (splits["batch=1"] & splits["batch=2"])
    assert not (splits["batch=1"] & splits["batch=3"])
    assert not (splits["batch=2"] & splits["batch=3"])
    # embeddings: one .npz per leaf (1029 files, 11768 frames)
    emb_dir = pathlib.Path(emb_dir)
    files = sorted(p.stem for p in emb_dir.glob("*.npz"))
    leaves = sorted(origins.leaf_UID.unique())
    # trait leaves = splits leaves (1029); origins cover subset
    trait_leaves = sorted(splits_df.leaf_UID.unique())
    assert files == trait_leaves, f"embedding leaf mismatch {len(files)} vs {len(trait_leaves)}"
    leaf_emb, frames = {}, 0
    for leaf in trait_leaves:
        e = np.load(emb_dir / f"{leaf}.npz")["embeddings"].astype(np.float32)
        assert e.shape[1] == 384 and np.isfinite(e).all()
        leaf_emb[leaf] = e; frames += len(e)
    assert frames == 11768, frames
    EMB = np.zeros((len(origins), X.shape[1], 384), dtype=np.float32)
    for r, row in origins.iterrows():
        e = leaf_emb[row.leaf_UID]; Lfull = int(row.origin_idx) + 1
        L = min(Lfull, X.shape[1]); EMB[r, :L] = e[Lfull - L:Lfull]
        assert LEN[r] == L
    print(f"data OK: {len(origins)} origins, {frames} embedding frames, "
          f"5 generalisation folds (year x2, batch x3)", flush=True)
    return X, EMB, DT, LEN, Y, origins, splits, leaf_emb

# ---------------------------------------------------------------- models
class Head(nn.Module):
    def __init__(self, d_in, bias, d=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d), nn.SiLU(),
                                 nn.Dropout(0.15), nn.Linear(d, 3))
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.tensor(bias, dtype=torch.float32))
    def forward(self, h): return self.net(h)

class TCNBranch(nn.Module):
    def __init__(self, nf, d):
        super().__init__()
        self.proj = nn.Linear(nf, d); self.blocks = nn.ModuleList()
        for dil in [1, 2, 4]:
            self.blocks.append(nn.ModuleDict({
                "conv": nn.Conv1d(d, d, 3, dilation=dil),
                "norm": nn.GroupNorm(8, d)}))
        self.drop = nn.Dropout(0.15)
    def forward(self, x, dt, lengths):
        h = self.proj(x).transpose(1, 2)
        for b in self.blocks:
            pad = b["conv"].dilation[0] * 2
            y = b["conv"](F.pad(h, (pad, 0)))
            h = h + self.drop(F.silu(b["norm"](y)))
        return h.transpose(1, 2)[torch.arange(x.size(0), device=x.device), lengths - 1]

class SSMBranch(nn.Module):
    """Pure-PyTorch selective SSM, dt-scaled (width d).
    fixed_alpha=0.0 gives the vanilla twin (no physical-time scaling)."""
    def __init__(self, nf, d, fixed_alpha=None):
        self.fixed_alpha = fixed_alpha
        super().__init__()
        self.d = d; self.N = 2
        self.proj = nn.Linear(nf, d)
        self.norm = nn.RMSNorm(d); self.in_proj = nn.Linear(d, 2 * d)
        self.conv = nn.Conv1d(d, d, 4, groups=d)
        self.bc_proj = nn.Linear(d, 2 * self.N); self.dt_proj = nn.Linear(d, d)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, self.N + 1).float()).repeat(d, 1))
        self.Dpar = nn.Parameter(torch.ones(d)); self.out_proj = nn.Linear(d, d)
        self.drop = nn.Dropout(0.15)
        with torch.no_grad(): self.dt_proj.bias.fill_(-2.0)
        self.alpha_raw = nn.Parameter(torch.tensor(0.6931))
    @property
    def alpha(self):
        if self.fixed_alpha is not None: return float(self.fixed_alpha)
        return float(1.5 * torch.sigmoid(self.alpha_raw))
    def forward(self, x, dt, lengths):
        d, N = self.d, self.N
        inp = self.norm(self.proj(x))
        xb, z = self.in_proj(inp).chunk(2, dim=-1)
        xb = F.silu(self.conv(F.pad(xb.transpose(1, 2), (3, 0))).transpose(1, 2))
        bc = self.bc_proj(xb); B, C = bc[..., :N], bc[..., N:]
        delta = F.softplus(self.dt_proj(xb))
        alpha = (torch.tensor(float(self.fixed_alpha), device=x.device)
                 if self.fixed_alpha is not None
                 else 1.5 * torch.sigmoid(self.alpha_raw))
        delta = delta * (dt.clamp(1, 240) / 24.0).unsqueeze(-1) ** alpha
        A = -torch.exp(self.A_log)
        logAbar = delta.unsqueeze(-1) * A.view(1, 1, d, N)
        valid = (torch.arange(x.size(1), device=x.device).unsqueeze(0) < lengths.unsqueeze(1))
        logAbar = torch.where(valid.view(-1, x.size(1), 1, 1), logAbar, torch.zeros_like(logAbar))
        cum = torch.clamp(torch.cumsum(logAbar, dim=1), min=-20.0)
        u = (delta.unsqueeze(-1) * B.unsqueeze(2)) * xb.unsqueeze(-1)
        u = torch.where(valid.view(-1, x.size(1), 1, 1), u, torch.zeros_like(u))
        h_all = torch.exp(cum) * torch.cumsum(u * torch.exp(-cum), dim=1)
        ys = (h_all * C.unsqueeze(2)).sum(-1) + xb * self.Dpar
        ys = self.out_proj(self.drop(ys * F.silu(z)))
        return ys[torch.arange(x.size(0), device=x.device), lengths - 1]

def branch(kind, nf, d, fixed_alpha=None):
    return TCNBranch(nf, d) if kind == "TCN" else SSMBranch(nf, d, fixed_alpha)

class Model(nn.Module):
    """config: traits | image | late (gated two-branch, modality dropout)."""
    def __init__(self, kind, config, d, bias, mod_drop=0.10, fixed_alpha=None):
        super().__init__()
        self.config, self.mod_drop = config, mod_drop
        if config in ("traits", "late"):
            self.trait_branch = branch(kind, 31, d, fixed_alpha)
        if config in ("image", "late"):
            self.image_branch = branch(kind, 384 + len(TIME_IDX), d, fixed_alpha)
            self.emb_drop = nn.Dropout(0.15)
        if config == "late":
            self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d))
            self.head = Head(2 * d, bias, d)
        else:
            self.head = Head(d, bias, d)
    def forward(self, xt, xi, dt, lengths):
        if self.config == "traits":
            return self.head(self.trait_branch(xt, dt, lengths))
        if self.config == "image":
            return self.head(self.image_branch(self.emb_drop(xi), dt, lengths))
        ht = self.trait_branch(xt, dt, lengths)
        hi = self.image_branch(self.emb_drop(xi), dt, lengths)
        if self.training and self.mod_drop > 0:
            r = torch.rand(ht.size(0), 1, device=ht.device)
            ht = torch.where(r < self.mod_drop, torch.zeros_like(ht), ht)
            hi = torch.where((r >= self.mod_drop) & (r < 2 * self.mod_drop),
                             torch.zeros_like(hi), hi)
        g = torch.sigmoid(self.gate(torch.cat([ht, hi], dim=-1)))
        return self.head(torch.cat([g * ht, (1 - g) * hi], dim=-1))

CONFIGS = [  # (label, kind, config, d, fixed_alpha)
    ("TCN_late_d64", "TCN", "late", 64, None),
    ("SSM_dt_late_d64", "SSM", "late", 64, None),
    ("TCN_traits_d64", "TCN", "traits", 64, None),
    ("SSM_dt_traits_d64", "SSM", "traits", 64, None),
    ("SSM_alpha0_late_d64", "SSM", "late", 64, 0.0),
]

# ---------------------------------------------------------------- training
class Data:
    def __init__(self, emb_dir):
        (self.X, self.EMB, self.DT, self.LEN, self.Y,
         self.origins, self.splits, self.leaf_emb) = load_data(emb_dir)
        self._prep = {}
    def fold_inputs(self, fold, train_leaves):
        if fold in self._prep: return self._prep[fold]
        self._prep.clear()  # one fold at a time (memory)
        # trait standardisation, train-fold leaves only (no test leaves)
        leaf_arr = self.origins.leaf_UID.values
        tr = np.isin(leaf_arr, list(train_leaves))
        xt = self.X.copy()
        flat = xt[tr].reshape(-1, xt.shape[2])
        mu = np.nanmean(flat, 0); sd = np.nanstd(flat, 0); sd[sd < 1e-6] = 1.0
        xt = np.clip(np.nan_to_num((xt - mu) / sd), -6, 6).astype(np.float32)
        frames = np.concatenate([self.leaf_emb[l] for l in train_leaves])
        emu, esd = frames.mean(0), frames.std(0); esd[esd < 1e-6] = 1.0
        emb = np.clip((self.EMB - emu) / esd, -6, 6).astype(np.float32)
        xi = np.concatenate([emb, xt[:, :, TIME_IDX]], axis=2).astype(np.float32)
        self._prep[fold] = (xt, xi)
        return xt, xi

def run_unit(data, cfg, fold, seed, device, max_epochs=60, quick=False):
    label, kind, config, d, fixed_alpha = cfg
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    leaf_arr = data.origins.leaf_UID.values
    test_leaves = data.splits[fold]
    te = np.where(np.isin(leaf_arr, list(test_leaves)))[0]
    tr_all = np.where(~np.isin(leaf_arr, list(test_leaves)))[0]
    train_leaves = sorted(set(leaf_arr[tr_all]))
    val_leaves = set(rng.choice(train_leaves,
                     size=max(20, int(0.15 * len(train_leaves))), replace=False))
    va = np.array([i for i in tr_all if leaf_arr[i] in val_leaves])
    tr = np.array([i for i in tr_all if leaf_arr[i] not in val_leaves])
    if quick:
        tr, va = tr[:512], va[:256]; max_epochs = 3
    bias = np.nanmean(data.Y[tr], axis=0)
    XT, XI = data.fold_inputs(fold, train_leaves)
    def tensors(idx):
        xt, xi = XT[idx].copy(), XI[idx].copy()
        if kind == "SSM":  # physical time only via dt-scaling
            xt[:, :, TIME_IDX] = 0.0; xi[:, :, 384:] = 0.0
        return (torch.tensor(xt, device=device), torch.tensor(xi, device=device),
                torch.tensor(data.DT[idx], device=device),
                torch.tensor(data.LEN[idx], device=device),
                torch.tensor(data.Y[idx], device=device))
    Xtr, Xitr, DTtr, Ltr, Ytr = tensors(tr)
    Xva, Xiva, DTva, Lva, Yva = tensors(va)
    Xte, Xite, DTte, Lte, Yte = tensors(te)
    model = Model(kind, config, d, bias, fixed_alpha=fixed_alpha).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    best, best_state, bad, epoch = 1e9, None, 0, 0
    for epoch in range(max_epochs):
        model.train(); perm = torch.randperm(len(tr), device=device)
        for s in range(0, len(tr), 512):
            b = perm[s:s + 512]
            pred = model(Xtr[b], Xitr[b], DTtr[b], Ltr[b])
            m = torch.isfinite(Ytr[b])
            loss = F.smooth_l1_loss(pred[m], Ytr[b][m], beta=1.0)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step(); model.eval()
        with torch.no_grad():
            pv = model(Xva, Xiva, DTva, Lva); m = torch.isfinite(Yva)
            mae = (pv[m] - Yva[m]).abs().mean().item()
        if mae < best - 1e-4:
            best, bad = mae, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 10: break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        pred = model(Xte, Xite, DTte, Lte).cpu().numpy()
        # shuffled-weather check (traits present) + shuffled-time sanity
        pred_swx = np.full_like(pred, np.nan); pred_stime = np.full_like(pred, np.nan)
        if config in ("traits", "late"):
            xsh = Xte.clone(); p = torch.tensor(rng.permutation(len(te)), device=device)
            xsh[:, :, WX_IDX] = Xte[p][:, :, WX_IDX]
            pred_swx = model(xsh, Xite, DTte, Lte).cpu().numpy()
        keys = torch.rand(len(te), Xte.size(1), device=device)
        keys = torch.where(torch.arange(Xte.size(1), device=device).unsqueeze(0) < Lte.unsqueeze(1),
                           keys, torch.full_like(keys, 2.0))
        pidx = keys.argsort(dim=1)
        xt2 = torch.gather(Xte, 1, pidx.unsqueeze(-1).expand_as(Xte))
        xi2 = torch.gather(Xite, 1, pidx.unsqueeze(-1).expand_as(Xite))
        pred_stime = model(xt2, xi2, DTte, Lte).cpu().numpy()
    alphas = []
    for br in [getattr(model, "trait_branch", None), getattr(model, "image_branch", None)]:
        if isinstance(br, SSMBranch): alphas.append(round(br.alpha, 4))
    rows = []
    org = data.origins.iloc[te]
    for hi, h in enumerate(HORIZONS):
        y = data.Y[te, hi]; m = np.isfinite(y)
        rows.append(pd.DataFrame({
            "fold": fold, "model": label, "seed": seed,
            "leaf_UID": org.leaf_UID.values[m], "origin_idx": org.origin_idx.values[m],
            "horizon_h": h, "y_origin_pp": org.y_origin.values[m] * 100,
            "increment_pp": y[m], "pred_increment_pp": pred[m, hi],
            "pred_shuffled_wx_pp": pred_swx[m, hi],
            "pred_shuffled_time_pp": pred_stime[m, hi]}))
    meta = dict(model=label, fold=fold, seed=seed, val_mae=best,
                epochs=epoch + 1, n_params=n_params, alphas=alphas,
                device=str(device))
    return pd.concat(rows), meta

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", default=str(ROOT / "data" / "embeddings"),
                    help="folder with the 1029 per-leaf embedding .npz files")
    ap.add_argument("--quick", action="store_true", help="smoke test only")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--only", default="", help="substring filter on model label")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device,
          torch.cuda.get_device_name(0) if device.type == "cuda" else "", flush=True)
    data = Data(args.embeddings)
    units = ROOT / "results" / "generalisation" / "units"; units.mkdir(parents=True, exist_ok=True)
    if args.quick:
        for cfg, fold in [(CONFIGS[0], "year=2024"), (CONFIGS[1], "batch=1"),
                          (CONFIGS[4], "year=2023")]:
            t0 = time.time()
            df, meta = run_unit(data, cfg, fold, 0, device, quick=True)
            print("SMOKE", cfg[0], meta, f"{time.time()-t0:.1f}s", flush=True)
            assert len(df) > 0 and np.isfinite(df.pred_increment_pp).all()
        print("SMOKE OK")
        return
    jobs = [(cfg, fold, seed) for cfg in CONFIGS if args.only in cfg[0]
            for fold in data.splits
            for seed in range(args.seeds)]
    print(f"{len(jobs)} trainings", flush=True)
    done = 0
    for cfg, fold, seed in jobs:
        name = f"{cfg[0]}__{fold.replace('=', '-')}__seed{seed}"
        out = units / f"{name}.csv.gz"; meta_out = units / f"{name}.json"
        if args.resume and out.exists() and meta_out.exists():
            done += 1; continue
        t0 = time.time()
        df, meta = run_unit(data, cfg, fold, seed, device)
        df.to_csv(out, index=False)
        meta["seconds"] = round(time.time() - t0, 1)
        meta_out.write_text(json.dumps(meta, indent=1))
        done += 1
        print(f"[{done}/{len(jobs)}] {name} valMAE {meta['val_mae']:.3f} "
              f"ep{meta['epochs']} {meta['seconds']}s", flush=True)
    print("ALL DONE", done)

if __name__ == "__main__":
    main()
