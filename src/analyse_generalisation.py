#!/usr/bin/env python3
"""Analyse leave-year-out and leave-batch-out results.

Pooled and per-fold MAE/RMSE/bias, severity-stratified MAE, shuffled
weather/time checks, and leaf-cluster bootstrap of the late-fusion models
against the trait random forest and their traits-only controls.
"""
import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
rng = np.random.default_rng(0)

units = sorted((ROOT / "results" / "generalisation" / "units").glob("*.csv.gz"))
assert units, "no unit predictions found - run train_generalisation.py first"
pred = pd.concat([pd.read_csv(u) for u in units], ignore_index=True)
# clip predicted severity to [0,100]pp
for c in ["pred_increment_pp", "pred_shuffled_wx_pp", "pred_shuffled_time_pp"]:
    pred[c] = np.clip(pred.y_origin_pp + pred[c], 0, 100) - pred.y_origin_pp
seedavg = (pred.groupby(["fold", "model", "leaf_UID", "origin_idx", "horizon_h",
                         "y_origin_pp", "increment_pp"], as_index=False)
           [["pred_increment_pp", "pred_shuffled_wx_pp",
             "pred_shuffled_time_pp"]].mean())
seedavg["split_type"] = np.where(seedavg.fold.str.startswith("year="),
                                 "leave-year-out", "leave-batch-out")
seedavg.to_csv(ROOT / "results" / "generalisation" / "predictions_seedavg.csv.gz",
               index=False)

refs = pd.read_csv(ROOT / "data" / "reference_predictions_generalisation.csv.gz")
refs["pred_increment_pp"] = np.clip(refs.y_origin_pp + refs.pred_increment_pp,
                                    0, 100) - refs.y_origin_pp
refs["pred_shuffled_wx_pp"] = np.nan
refs["pred_shuffled_time_pp"] = np.nan
allp = pd.concat([seedavg, refs[seedavg.columns]], ignore_index=True)
allp["abs_err"] = (allp.increment_pp - allp.pred_increment_pp).abs()
allp["err"] = allp.pred_increment_pp - allp.increment_pp

def agg(df, keys):
    return (df.groupby(keys)
            .agg(n=("abs_err", "size"), mae_pp=("abs_err", "mean"),
                 rmse_pp=("err", lambda e: float(np.sqrt((e ** 2).mean()))),
                 bias_pp=("err", "mean")).reset_index())

pooled = agg(allp, ["split_type", "model", "horizon_h"])
pooled.to_csv(ROOT / "results" / "generalisation" / "pooled.csv", index=False)
print(pooled[pooled.horizon_h == 72].pivot(
    index="model", columns="split_type", values="mae_pp").round(3))

by_fold = agg(allp, ["split_type", "fold", "model", "horizon_h"])
by_fold.to_csv(ROOT / "results" / "generalisation" / "by_fold.csv", index=False)

bins = [-0.01, 0.1, 1, 5, 20, 101]
allp["sev_bin"] = pd.cut(allp.y_origin_pp, bins)
strat = (allp.groupby(["split_type", "model", "horizon_h", "sev_bin"],
                      observed=True)
         .agg(n=("abs_err", "size"), mae_pp=("abs_err", "mean")).reset_index())
strat.to_csv(ROOT / "results" / "generalisation" / "stratified.csv", index=False)

# shuffled-input checks (seed-averaged), headline + controls
sh = seedavg.copy()
rows = []
for (st, model, h), g in sh.groupby(["split_type", "model", "horizon_h"]):
    r = dict(split_type=st, model=model, horizon_h=h, n=len(g),
             mae_pp=float((g.increment_pp - g.pred_increment_pp).abs().mean()))
    for c, name in [("pred_shuffled_wx_pp", "mae_shuffled_wx_pp"),
                    ("pred_shuffled_time_pp", "mae_shuffled_time_pp")]:
        r[name] = (float((g.increment_pp - g[c]).abs().mean())
                   if g[c].notna().any() else np.nan)
    rows.append(r)
pd.DataFrame(rows).to_csv(ROOT / "results" / "generalisation" / "shuffle_checks.csv",
                          index=False)

# leaf-cluster bootstrap, pooled within split_type
def boot(df, split_type, model, ref, h, B=2000):
    g = df[(df.split_type == split_type) & (df.horizon_h == h)]
    a = g[g.model == model].set_index(["leaf_UID", "origin_idx"]).abs_err
    b = g[g.model == ref].set_index(["leaf_UID", "origin_idx"]).abs_err
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1,
                  join="inner").reset_index()
    assert len(j) > 0, (split_type, model, ref, h)
    ag = j.groupby("leaf_UID").agg(sa=("a", "sum"), sb=("b", "sum"),
                                   n=("a", "size"))
    pick = rng.integers(0, len(ag), size=(B, len(ag)))
    diffs = (ag.sa.values[pick].sum(1) - ag.sb.values[pick].sum(1)) \
        / ag.n.values[pick].sum(1)
    return (float(j.a.mean() - j.b.mean()),
            float(np.percentile(diffs, 2.5)),
            float(np.percentile(diffs, 97.5)), len(j))

comparisons = [("TCN_late_d64", "trait_RF"), ("SSM_dt_late_d64", "trait_RF"),
               ("TCN_late_d64", "TCN_traits_d64"),
               ("SSM_dt_late_d64", "SSM_dt_traits_d64"),
               ("SSM_dt_late_d64", "SSM_alpha0_late_d64"),
               ("TCN_late_d64", "SSM_dt_late_d64")]
rows = []
for st in ["leave-year-out", "leave-batch-out"]:
    for model, ref in comparisons:
        if model not in set(allp.model) or ref not in set(allp.model):
            continue
        for h in [24, 72, 120]:
            d, lo, hi, n = boot(allp, st, model, ref, h)
            rows.append(dict(split_type=st, model=model, reference=ref,
                             horizon_h=h, n=n, mae_diff_pp=d,
                             ci_lo=lo, ci_hi=hi))
boot_df = pd.DataFrame(rows)
boot_df.to_csv(ROOT / "results" / "generalisation" / "bootstrap.csv", index=False)
print(boot_df[boot_df.horizon_h == 72].round(3).to_string(index=False))
print("analysis done -> results/generalisation/")
