#!/usr/bin/env python3
"""Analyse leave-cultivar-out results.

Pooled and severity-stratified MAE, plus leaf-cluster bootstrap against the
reference traits TCN, trait random forest and baseline late-fusion blend.
Post-hoc blend weights are chosen on the other folds only.
"""
import pathlib, json
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
rng = np.random.default_rng(0)

units = sorted((ROOT / "results" / "loco" / "units").glob("*.csv.gz"))
assert units, "no unit predictions found - run train_loco.py first"
pred = pd.concat([pd.read_csv(u) for u in units], ignore_index=True)
# clip predicted severity to [0,100]pp
pred["pred_increment_pp"] = np.clip(pred.y_origin_pp + pred.pred_increment_pp,
                                    0, 100) - pred.y_origin_pp
seedavg = (pred.groupby(["fold", "model", "leaf_UID", "origin_idx", "horizon_h",
                         "y_origin_pp", "increment_pp"], as_index=False)
           .pred_increment_pp.mean())
seedavg.to_csv(ROOT / "results" / "loco" / "predictions_seedavg.csv.gz", index=False)

refs = pd.read_csv(ROOT / "data" / "reference_predictions_loco.csv.gz")
org = seedavg[["leaf_UID", "origin_idx", "horizon_h", "y_origin_pp",
               "increment_pp", "fold"]].drop_duplicates()
refs = refs.merge(org, on=["leaf_UID", "origin_idx", "horizon_h"], how="inner")
refs["pred_increment_pp"] = np.clip(refs.y_origin_pp + refs.pred_increment_pp,
                                    0, 100) - refs.y_origin_pp
allp = pd.concat([seedavg, refs[seedavg.columns]], ignore_index=True)

# baseline late-fusion blend (earlier TCN traits + early-fusion SSM),
# weight per fold chosen on other folds only
def nested_blend(df, a, b, label):
    out = []
    for h, g in df.groupby("horizon_h"):
        pa = g[g.model == a].set_index(["leaf_UID", "origin_idx"])
        pb = g[g.model == b].set_index(["leaf_UID", "origin_idx"])
        j = pa.join(pb[["pred_increment_pp"]], suffixes=("", "_b"), how="inner").reset_index()
        j["pred"] = np.nan; j["w"] = np.nan
        for fold in j.fold.unique():
            tr, te = j[j.fold != fold], j[j.fold == fold]
            ws = np.linspace(0, 1, 41)
            errs = [np.abs(tr.increment_pp - ((1 - w) * tr.pred_increment_pp
                    + w * tr.pred_increment_pp_b)).mean() for w in ws]
            w = ws[int(np.argmin(errs))]
            j.loc[j.fold == fold, "w"] = w
            j.loc[j.fold == fold, "pred"] = ((1 - w) * te.pred_increment_pp
                                             + w * te.pred_increment_pp_b)
        j["model"] = label; j["pred_increment_pp"] = j["pred"]
        out.append(j[list(seedavg.columns) + ["w"]])
    return pd.concat(out, ignore_index=True)

blends = [nested_blend(allp, "TCN_traits_stage2a", "SSM_dt_fused_stage2b",
                       "blend_current_late_fusion")]
for a, b, label in [("TCN_traits_d64", "TCN_image_d64", "blend_TCN_branches_d64"),
                    ("SSM_dt_traits_d64", "SSM_dt_image_d64", "blend_SSM_branches_d64"),
                    ("TCN_traits_d64", "SSM_dt_late_d64", "blend_TCNtraits_SSMlate_d64")]:
    if a in set(allp.model) and b in set(allp.model):
        blends.append(nested_blend(allp, a, b, label))
blend_df = pd.concat(blends, ignore_index=True)
blend_df.to_csv(ROOT / "results" / "loco" / "blends.csv.gz", index=False)
allp = pd.concat([allp, blend_df[seedavg.columns]], ignore_index=True)
allp["abs_err"] = (allp.increment_pp - allp.pred_increment_pp).abs()
allp["err"] = allp.pred_increment_pp - allp.increment_pp

pooled = (allp.groupby(["model", "horizon_h"])
          .agg(n=("abs_err", "size"), mae_pp=("abs_err", "mean"),
               rmse_pp=("err", lambda e: float(np.sqrt((e ** 2).mean()))),
               bias_pp=("err", "mean")).reset_index())
pooled.to_csv(ROOT / "results" / "loco" / "pooled.csv", index=False)
print(pooled.pivot(index="model", columns="horizon_h", values="mae_pp").round(3))

bins = [-0.01, 0.1, 1, 5, 20, 101]
allp["sev_bin"] = pd.cut(allp.y_origin_pp, bins)
strat = (allp.groupby(["model", "horizon_h", "sev_bin"], observed=True)
         .agg(n=("abs_err", "size"), mae_pp=("abs_err", "mean")).reset_index())
strat.to_csv(ROOT / "results" / "loco" / "stratified.csv", index=False)

# leaf-cluster bootstrap vs references
def boot(df, model, ref, h, B=2000):
    g = df[df.horizon_h == h]
    a = g[g.model == model].set_index(["leaf_UID", "origin_idx"]).abs_err
    b = g[g.model == ref].set_index(["leaf_UID", "origin_idx"]).abs_err
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner").reset_index()
    agg = j.groupby("leaf_UID").agg(sa=("a", "sum"), sb=("b", "sum"), n=("a", "size"))
    pick = rng.integers(0, len(agg), size=(B, len(agg)))
    sa = agg.sa.values[pick].sum(1); sb = agg.sb.values[pick].sum(1)
    n = agg.n.values[pick].sum(1); diffs = (sa - sb) / n
    return float(j.a.mean() - j.b.mean()), float(np.percentile(diffs, 2.5)), \
        float(np.percentile(diffs, 97.5))

rows = []
for model in sorted(set(allp.model) - {"persistence"}):
    for ref in ["TCN_traits_stage2a", "trait_RF", "blend_current_late_fusion"]:
        if model == ref: continue
        for h in [24, 72, 120]:
            d, lo, hi = boot(allp, model, ref, h)
            rows.append(dict(model=model, reference=ref, horizon_h=h,
                             mae_diff_pp=d, ci_lo=lo, ci_hi=hi))
boot_df = pd.DataFrame(rows)
boot_df.to_csv(ROOT / "results" / "loco" / "bootstrap.csv", index=False)
print(boot_df[(boot_df.horizon_h == 72) &
              (boot_df.reference == "blend_current_late_fusion")].round(3).to_string(index=False))
print("analysis done -> results/loco/")
