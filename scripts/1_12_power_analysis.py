"""Statistical power of the method comparisons, from the stage 1 report (no fitting).

Every comparison of SORBET with another method is tested by the corrected resampled t-test (Nadeau & Bengio 2003) on the
paired split-mean AUROC differences of the J stored splits (1_3_summarize_ablation.py):

    SE_c = sqrt((1 / J + rho) * Var(d_j)),    rho = n_test / n_train

rho is the mean of n_test / n_train over k folds of the cohort with sizes differing by at most one. This approximates
the value 1_3_summarize_ablation.py computes from the stored splits (which are not exactly balanced: e.g. 0.2504 here
against 0.2513 there for the 29 NSCLC tissues); it equals 1 / (k - 1) when k divides the cohort size.

With k = 5, rho = 0.25 against 1 / J = 0.02 for J = 50, so about 93% of SE_c^2 is the rho term: more repeats of the
cross-validation barely shrink SE_c, and only more patients do. This script turns each comparison's SE_c into

    sd_fold      the standard deviation of the per-split AUROC differences, SE_c / sqrt(1 / J + rho)
    mdd          the minimum detectable difference at the given power, two-sided alpha:  (t_{1-alpha/2} + t_{power}) SE_c,
                 t with J - 1 degrees of freedom
    mdd_holm     the same at the first Holm step over the m published methods, alpha / m
    n_needed     the cohort size at which the observed difference would reach the given power at alpha, assuming SE_c
                 shrinks as 1 / sqrt(N) and the difference stays the same: N (mdd / delta)^2. Indicative only (it treats the
                 observed difference as the true one); mdd is the design property

and per cohort the expected composition of a test fold (patients per class / k), the number of positive-negative pairs a
fold AUROC rests on and the resulting AUROC step (1 / pairs).

Inputs: outputs/report/performance.csv (1_6: d_auroc_split, sec_auroc, n_split_diffs, p_auroc, p_auroc_holm, delong_p)
and outputs/report/datasets.csv (graphs, label_1, label_0).

Outputs (--out_dir, default outputs/report/):
    power_comparisons.csv   per cohort and compared method (published, generic, clinical): delta, SE_c, sd_fold, p, mdd,
                            mdd_holm, n_needed
    power_summary.csv       per cohort: patients, classes, expected test fold, pairs, AUROC step, rho and its share of
                            SE_c^2, and the median and range of SE_c, sd_fold, mdd and mdd_holm over the published methods

Usage (from the repository root):
    python3 scripts/1_12_power_analysis.py [--folds 5] [--alpha 0.05] [--power 0.8] [--out_dir outputs/report/]
"""
import os, argparse

import numpy as np
import pandas as pd
from scipy import stats

ROLES = ["published", "generic", "clinical"]

def fold_rho(n: int, folds: int) -> float:
    """The mean of n_test / n_train over k folds of n graphs whose sizes differ by at most one
    """
    sizes = [n // folds + (i < n % folds) for i in range(folds)]
    return float(np.mean([s / (n - s) for s in sizes]))

def per_comparison(perf: pd.DataFrame, sizes: pd.DataFrame, folds: int, alpha: float, power: float) -> pd.DataFrame:
    """One row per cohort and compared method with a finite SE_c (module docstring)
    """
    rows = []
    for ds, g in perf.groupby("dataset", sort=False):
        n = int(sizes.loc[ds, "graphs"]); m = int((g.role == "published").sum()); rho = fold_rho(n, folds)
        for _, r in g[g.role.isin(ROLES)].iterrows():
            se, J = float(r.sec_auroc), r.n_split_diffs
            if not (np.isfinite(se) and se > 0 and np.isfinite(J)): continue
            J = int(J); df = J - 1
            tb = stats.t.ppf(power, df)
            mdd = (stats.t.ppf(1 - alpha / 2, df) + tb) * se
            mdd_holm = (stats.t.ppf(1 - alpha / (2 * m), df) + tb) * se if m else np.nan
            delta = -float(r.d_auroc_split) # SORBET minus the method
            rows.append(dict(dataset=ds, method=r.method, role=r.role, splits=J, rho=rho, delta=delta, se_c=se,
                             sd_fold=se / np.sqrt(1 / J + rho), p=r.p_auroc, p_holm=r.get("p_auroc_holm", np.nan),
                             delong_p=r.get("delong_p", np.nan), mdd=mdd, mdd_holm=mdd_holm,
                             n=n, n_needed=n * (mdd / delta) ** 2 if delta > 0 else np.inf))
    return pd.DataFrame(rows)

def per_cohort(comp: pd.DataFrame, sizes: pd.DataFrame, folds: int, alpha: float = 0.05) -> pd.DataFrame:
    """One row per cohort: the expected test fold and the spread of the published comparisons (module docstring)
    """
    rows = []
    for ds, g in comp.groupby("dataset", sort=False):
        s = sizes.loc[ds]; pub = g[g.role == "published"]
        if not len(pub): print(f'{ds}: no published comparison in the performance table; left out of the per-cohort summary'); continue
        n1, n0 = s.label_1 / folds, s.label_0 / folds
        # the published comparisons can rest on different numbers of splits: the median, with the range alongside
        J = float(pub.splits.median()); rho = fold_rho(int(s.graphs), folds)
        row = dict(dataset=ds, patients=int(s.graphs), label_1=int(s.label_1), label_0=int(s.label_0),
                   fold_patients=s.graphs / folds, fold_label_1=n1, fold_label_0=n0, fold_pairs=n1 * n0,
                   auroc_step=1 / (n1 * n0), splits=int(J) if J == int(J) else J, splits_min=int(pub.splits.min()), splits_max=int(pub.splits.max()),
                   rho=rho, rho_share=rho / (1 / J + rho),
                   published=len(pub), significant=int((pub.p < alpha).sum()), significant_holm=int((pub.p_holm < alpha).sum()))
        for c in ["se_c", "sd_fold", "mdd", "mdd_holm", "delta"]:
            row[f"{c}_median"], row[f"{c}_min"], row[f"{c}_max"] = pub[c].median(), pub[c].min(), pub[c].max()
        rows.append(row)
    return pd.DataFrame(rows)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--performance", default="outputs/report/performance.csv")
    p.add_argument("--datasets", default="outputs/report/datasets.csv")
    p.add_argument("--folds", type=int, default=5, help="k of the k-fold cross-validation (rho: the mean n_test / n_train of its folds)")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--power", type=float, default=0.8)
    p.add_argument("--out_dir", default="outputs/report/")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    perf = pd.read_csv(a.performance)
    sizes = pd.read_csv(a.datasets).set_index("dataset")
    comp = per_comparison(perf, sizes, a.folds, a.alpha, a.power)
    summ = per_cohort(comp, sizes, a.folds, a.alpha)
    comp.to_csv(os.path.join(a.out_dir, "power_comparisons.csv"), index=False)
    summ.to_csv(os.path.join(a.out_dir, "power_summary.csv"), index=False)

    pd.set_option("display.width", 200)
    print(f"alpha {a.alpha}; power {a.power}; rho per cohort: " + ", ".join(f"{r.dataset} {r.rho:.3f}" for r in summ.itertuples()))
    print(summ[["dataset", "patients", "fold_patients", "fold_pairs", "auroc_step", "rho_share", "sd_fold_median",
                "se_c_median", "mdd_median", "mdd_min", "mdd_max", "mdd_holm_median", "significant", "significant_holm"]].round(3).to_string(index=False))
    print(comp[comp.role == "published"][["dataset", "method", "delta", "se_c", "p", "mdd", "mdd_holm", "n_needed"]].round(3).to_string(index=False))
    print("wrote", os.path.join(a.out_dir, "power_comparisons.csv"), "and power_summary.csv")
