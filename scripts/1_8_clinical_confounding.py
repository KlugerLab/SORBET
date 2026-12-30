"""Clinical covariates and batch: are the response groups balanced, does SORBET's prediction add to the covariates,
does it track them, and could it be using the slide? From the reference's cross-validation runs
(no fitting; SORBET's score: each graph's out-of-fold probability, the mean over seeds and repeats).

Covariates: cosmx builds them from the patient table (--patients, cosmx_patient_metadata.csv; patients mapped to FOVs as the preprocessing,
0_preprocess_cosmx_melanoma.load_fov_labels): sex, race (white / other), age at diagnosis, stage (I-IV), specimen
(metastasis / node / primary), prior checkpoint blockade, treatment, mutation (BRAF / NRAS / none / other), and the
slide (the run; the batch); the best response (CR / PR / SD / PD) is kept for 1_7 (--categories). Any dataset: a
--covariates CSV with a graph column (columns with numbers only and more than 5 values are continuous); --batch names
its batch column.

Analyses (units: graphs; CosMx: one graph per patient):
    table 1     per covariate by label: n (%) or median [IQR]; Fisher's exact test (2 x 2) or a permutation chi-square
                test (--n_perm), Mann-Whitney for continuous ones; Cramer's V / Cliff's delta; BH q over the covariates
    adjusted    per covariate: logistic regression of the label on the covariate with and without SORBET's score
                (standardized logit): the likelihood-ratio statistic (1 df) and p of the score, its odds ratio per SD with a 95% CI, with and
                without the covariate; the in-sample AUROC of the covariate alone and with the score (the covariate's
                is optimistic: fitted on the units it scores); SORBET's AUROC within the covariate's levels (pairs of
                units of one level only: does it discriminate within stage?), and the score's association with the
                covariate within each label (Kruskal-Wallis / Spearman: does the score track the covariate?)
    batch       the batch by label (in table 1); the score's AUROC for the batch within each label (pairs within a
                label; 0.5: no batch signal in the predictions) with a permutation p (batch permuted within labels; at most
                5,000 of --n_perm permutations, the number used in the n_perm column of clinical_batch_<dataset>.csv);
                and the model fitted to the batch itself: writes batch_labels_<dataset>.csv for 1_1_fit_sgc_model.py
                --label_file; with those runs (--batch_run) their AUROC (can the model tell the slides apart?)

Outputs (--out_dir, default outputs/report/): clinical_<dataset>.csv (per graph: label, score, covariates, best
response), clinical_table1_<dataset>.csv / table_clinical_<dataset>.tex, clinical_adjusted_<dataset>.csv,
clinical_batch_<dataset>.csv, batch_labels_<dataset>.csv, clinical_<dataset>.{png,svg} (the score by covariate and
label; panel titles: the stratified AUROC, the concordance over the label-1 / label-0 pairs within the same level of the
covariate, pooled across levels, i.e. the per-level AUROCs weighted by their pairs; auroc_score_within).

Usage (from the repository root):
    python3 scripts/1_8_clinical_confounding.py cosmx [--patients data/CosMx/processed_data/cosmx_patient_metadata.csv]
    # the batch model (then rerun this script for its AUROC):
    DATASET=cosmx NAME=batch_cosmx SEEDS="0 1 2" ARGS="--label_file outputs/report/batch_labels_cosmx.csv" GPUS="..." bash scripts/1_1_fit_sgc_model.sh
    python3 scripts/1_8_clinical_confounding.py imc --covariates imc_covariates.csv --batch slide
"""
import os, re, csv, argparse, importlib.util
from collections import defaultdict

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams.update({'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42}) # SVG text as text (as _style.py)

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = {"imc": ("outputs/IMC/learning/", "abl_imc_ref_f_s{seed}_C0.1"), "cosmx": ("outputs/CosMx/learning/", "abl_cosmx_ref_f_s{seed}_C0.1"),
            "codex": ("outputs/CODEX/learning/", "abl_codex_ref_f_s{seed}_C0.1")}

def module(fname, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

COVARIATE_TITLES = {"prior_icb": "prior checkpoint blockade"} # panel titles where the column name is a code
LABEL_NAMES = {"cosmx": {1: "Responder", 0: "Non-responder"}} # the labels' names in the plot (others: label 0 / 1)

def cosmx_covariates(processed_dir: str, patients_fpath: str = None) -> dict:
    """graph -> covariates (see module docstring), from the patient table (0_preprocess_cosmx_melanoma: one row per
    patient, the row number the patient; default <processed_dir>/cosmx_patient_metadata.csv)
    """
    pre = module("0_preprocess_cosmx_melanoma.py", "pre_cosmx")
    table = pre.load_patient_table(patients_fpath or os.path.join(processed_dir, pre.PATIENTS_FILE))
    patient = pre.fov_patients(table)
    rows = {int(r["patient"]): {k: (np.nan if v == "" else v) for k, v in r.items()} for _, r in table.iterrows()}
    def stage(v):
        m = re.match(r'^(IV|III|II|I)', str(v).upper()); return m.group(1) if m else np.nan
    def mutation(v):
        v = str(v).upper()
        return np.nan if v in ('NAN', '') else 'BRAF' if 'BRAF' in v else 'NRAS' if 'NRAS' in v else 'none' if v == 'NONE' else 'other'
    def specimen(v):
        v = str(v).upper(); return np.nan if v in ('NAN', '') else 'primary' if 'PRIMA' in v else v.lower()
    def num(v):
        try: return float(v)
        except (TypeError, ValueError): return np.nan
    out = dict()
    for (run, fov), p in patient.items():
        r = rows[p]
        out[f'run_{run}_fov_{fov}'] = {"patient": p, "slide": run, "sex": r.get('SEX'), "race": np.nan if r.get('RACE') is np.nan or
            str(r.get('RACE')) == 'nan' else ('white' if str(r.get('RACE')).upper() == 'WHITE' else 'other'), "age": num(r.get('AGE_AT_DX')),
            "stage": stage(r.get('Stage at Diagnosis')), "specimen": specimen(r.get('SPECIMEN TYPE')), "prior_icb": r.get('Prior_Checkpoint_Blockade'),
            "treatment": r.get('TREATMENT'), "mutation": mutation(r.get('BRAF or NRAS MUTATION')), "best_response": r.get(pre.RESPONSE_COLUMN)}
    return out

def is_missing(v): return v is None or (isinstance(v, float) and np.isnan(v)) or str(v) in ('', 'nan')

def continuous(values) -> bool:
    vals = [v for v in values if not is_missing(v)]
    try: f = [float(v) for v in vals]
    except (TypeError, ValueError): return False
    return len(set(f)) > 5

def cramers_v(table: np.ndarray) -> float:
    chi2 = stats.chi2_contingency(table, correction=False)[0] if table.min(initial=1) >= 0 and table.shape[0] > 1 else np.nan
    return float(np.sqrt(chi2 / table.sum() / (min(table.shape) - 1))) if min(table.shape) > 1 else np.nan

BATCH_MAX_PERM = 5000 # the batch permutation refits nothing but scores a stratified AUROC per draw: capped (docstring)

def perm_chi2(x: list, y: np.ndarray, n_perm: int, rng) -> float:
    levels = sorted(set(x)); xi = np.array([levels.index(v) for v in x])
    def chi(yy):
        t = np.array([[np.sum((xi == i) & (yy == l)) for l in (0, 1)] for i in range(len(levels))])
        e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
        return float(np.sum((t - e) ** 2 / np.where(e > 0, e, 1)))
    obs = chi(y)
    return float((1 + sum(chi(rng.permutation(y)) >= obs - 1e-12 for _ in range(n_perm))) / (1 + n_perm))

def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    if len(set(y)) < 2: return np.nan
    return float(stats.mannwhitneyu(s[y == 1], s[y == 0]).statistic / ((y == 1).sum() * (y == 0).sum()))

def stratified_auroc(s, y, strata):
    """Concordance of s with y over the pairs within a stratum only (ties 1/2); nan without such pairs
    """
    num = den = 0.0
    for g in set(strata):
        m = np.array([t == g for t in strata]); a, b = s[m & (y == 1)], s[m & (y == 0)]
        if len(a) and len(b):
            d = a[:, None] - b[None, :]; num += (d > 0).sum() + 0.5 * (d == 0).sum(); den += d.size
    return num / den if den else np.nan

def design(values, cont: bool):
    """Covariate columns (continuous: standardized; categorical: dummies of all but the most frequent level; levels of
    fewer than 3 units merged into it)
    """
    if cont:
        v = np.array(values, float); return ((v - v.mean()) / (v.std() or 1))[:, None], ['(per SD)']
    levels = sorted(set(values), key=lambda l: (-values.count(l), str(l)))
    rare = {l for l in levels[1:] if values.count(l) < 3} # into the reference level: single units make the fit unstable (separation)
    values = [levels[0] if v in rare else v for v in values]
    levels = [l for l in levels if l not in rare]
    return np.array([[float(v == l) for l in levels[1:]] for v in values]).reshape(len(values), -1), levels[1:]

def logit_fit(X, y):
    import statsmodels.api as sm
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            res = sm.Logit(y, sm.add_constant(X, has_constant='add')).fit(disp=0, maxiter=200)
            return res if np.all(np.isfinite(res.params)) else None
        except Exception: return None

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=list(DATASETS))
    p.add_argument("--patients", default=None, help="cosmx: the patient table (default <processed_dir>/cosmx_patient_metadata.csv)")
    p.add_argument("--processed_dir", default="data/CosMx/processed_data")
    p.add_argument("--covariates", default=None, help="CSV graph,<covariates> (instead of the CosMx table)")
    p.add_argument("--batch", default="slide", help="The batch column")
    p.add_argument("--learning_dir", default=None)
    p.add_argument("--reference", default=None, help="SORBET's runs (default abl_<dataset>_ref_f_s{seed}_C0.1)")
    p.add_argument("--batch_run", default="batch_{dataset}_f_s{{seed}}_C0.1", help="The runs fitted to the batch labels")
    p.add_argument("--n_perm", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", default="outputs/report/")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    S = module("1_3_summarize_ablation.py", "summarize_ablation")
    L, ref = DATASETS[a.dataset]; L = a.learning_dir or L; ref = a.reference or ref
    ds = a.dataset

    if a.covariates:
        with open(a.covariates) as f: cov = {r.pop("graph"): r for r in csv.DictReader(f)}
    else:
        assert ds == 'cosmx', '--covariates: the covariates of datasets other than cosmx'
        cov = cosmx_covariates(a.processed_dir, a.patients)
    runs = S.collect(L, ref, None, 0.5)
    assert runs, f'no runs {ref} in {L}'
    oof = defaultdict(list); labels = dict()
    for v in runs.values():
        for gi, (yi, pi) in v["oof"].items(): oof[gi].append(pi); labels[gi] = int(yi)
    graphs = sorted(g for g in oof if g in cov)
    missing = sorted(set(oof) - set(cov))
    if missing: print(f'warning: {len(missing)} graphs without covariates left out (e.g. {missing[:3]})')
    y = np.array([labels[g] for g in graphs])
    prob = np.array([np.mean(oof[g]) for g in graphs])
    z = np.log(np.clip(prob, 1e-4, 1 - 1e-4) / (1 - np.clip(prob, 1e-4, 1 - 1e-4))); z = (z - z.mean()) / z.std()
    names = [c for c in next(iter(cov.values())) if c not in ("patient", "best_response")]
    cont = {c: continuous([cov[g][c] for g in graphs]) for c in names}
    print(f'{len(graphs)} graphs ({int(y.sum())} label 1); SORBET AUROC (out-of-fold, mean over {len(runs)} runs) {auroc(prob, y):.3f}; '
          f'covariates: ' + ', '.join(f'{c} ({"continuous" if cont[c] else "categorical"})' for c in names))
    with open(os.path.join(a.out_dir, f'clinical_{ds}.csv'), 'w', newline='') as f:
        cols = ["graph", "label", "prob"] + list(next(iter(cov.values())))
        w = csv.writer(f); w.writerow(cols)
        for g, pr in zip(graphs, prob): w.writerow([g, labels[g], f'{pr:.4f}'] + [cov[g][c] for c in cols[3:]])

    # table 1
    t1, pvals = [], []
    for c in names:
        vals = [cov[g][c] for g in graphs]; ok = np.array([not is_missing(v) for v in vals])
        row = {"covariate": c, "type": "continuous" if cont[c] else "categorical", "missing": int((~ok).sum())}
        if cont[c]:
            v = np.array([float(x) if o else np.nan for x, o in zip(vals, ok)])
            for l in (0, 1):
                q = np.nanpercentile(v[y == l], [25, 50, 75]); row[f'label{l}'] = f'{q[1]:.3g} [{q[0]:.3g}, {q[2]:.3g}]'
            row["p"] = stats.mannwhitneyu(v[ok & (y == 1)], v[ok & (y == 0)]).pvalue; row["effect"] = f'Cliff delta {2 * auroc(v[ok], y[ok]) - 1:+.2f}'
        else:
            vv = [str(x) for x, o in zip(vals, ok) if o]; yy = y[ok]; levels = sorted(set(vv))
            tab = np.array([[sum(1 for x, l in zip(vv, yy) if x == lv and l == k) for k in (0, 1)] for lv in levels])
            for k in (0, 1): row[f'label{k}'] = '; '.join(f'{lv} {tab[i, k]} ({100 * tab[i, k] / max(tab[:, k].sum(), 1):.0f}%)' for i, lv in enumerate(levels))
            row["p"] = stats.fisher_exact(tab)[1] if tab.shape == (2, 2) else (perm_chi2(vv, yy, a.n_perm, rng) if len(levels) > 1 else np.nan)
            row["effect"] = f'Cramer V {cramers_v(tab):.2f}' if len(levels) > 1 else ''
        t1.append(row); pvals.append(row["p"])
    from SORBET.reasoning.enrichment import bh
    for row, qq in zip(t1, bh(pvals)): row["q"] = qq
    with open(os.path.join(a.out_dir, f'clinical_table1_{ds}.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=["covariate", "type", "missing", "label0", "label1", "p", "q", "effect"]); w.writeheader(); w.writerows(t1)
    print('\n== table 1 (by label)')
    for r in t1: print(f'  {r["covariate"]:10s} label 0: {r["label0"]}\n  {"":10s} label 1: {r["label1"]}\n  {"":10s} p {r["p"]:.3g}, q {r["q"]:.3g}, {r["effect"]}'
                       + (f', missing {r["missing"]}' if r["missing"] else ''))
    esc = lambda s: ''.join('\\' + c if c in '_%&#$' else c for c in str(s))
    lines = ['\\begin{table}[ht]', '\\centering', '\\small', f'\\caption{{Clinical covariates by response ({esc(ds)}).}}', f'\\label{{tab:clinical_{ds}}}',
             '\\begin{tabular}{lp{4.6cm}p{4.6cm}ccl}', '\\toprule', 'Covariate & Label 0 & Label 1 & $p$ & $q$ & Effect \\\\', '\\midrule']
    lines += [f'{esc(r["covariate"])} & {esc(r["label0"])} & {esc(r["label1"])} & {r["p"]:.3g} & {r["q"]:.3g} & {esc(r["effect"])} \\\\' for r in t1]
    lines += ['\\bottomrule', '\\end{tabular}', '\\par\\footnotesize Continuous: median [IQR], Mann-Whitney; categorical: n (\\%), '
              f'Fisher\'s exact test (2 levels) or a permutation chi-square test ({a.n_perm} permutations); BH q over the covariates.', '\\end{table}']
    with open(os.path.join(a.out_dir, f'table_clinical_{ds}.tex'), 'w') as f: f.write('\n'.join(lines) + '\n')

    # adjusted
    adj = []
    for c in names:
        vals = [cov[g][c] for g in graphs]; ok = np.array([not is_missing(v) for v in vals])
        vv = [float(v) for v, o in zip(vals, ok) if o] if cont[c] else [str(v) for v, o in zip(vals, ok) if o]
        yy, zz, pp = y[ok], z[ok], prob[ok]
        Xc, _ = design(vv, cont[c])
        m0, m1, ms = logit_fit(Xc, yy), logit_fit(np.column_stack([Xc, zz]), yy), logit_fit(zz[:, None], yy)
        row = {"covariate": c, "units": int(ok.sum())}
        row["lr_chi2_score"] = float(2 * (m1.llf - m0.llf)) if m0 is not None and m1 is not None else np.nan # 1 df: the score
        row["lr_p_score"] = float(stats.chi2.sf(row["lr_chi2_score"], 1)) if np.isfinite(row["lr_chi2_score"]) else np.nan
        for tag, m in (("adjusted", m1), ("unadjusted", ms)):
            if m is not None:
                b, se = m.params[-1], m.bse[-1]
                row[f'or_{tag}'], row[f'or_{tag}_lo'], row[f'or_{tag}_hi'] = np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se)
        row["auroc_covariate"] = auroc(m0.predict(), yy) if m0 is not None else np.nan
        row["auroc_covariate_score"] = auroc(m1.predict(), yy) if m1 is not None else np.nan
        row["auroc_score"] = auroc(pp, yy)
        strata = [str(v) for v in vv] if not cont[c] else list(np.array(vv) > np.median(vv)) # continuous: above / below the median
        row["auroc_score_within"] = stratified_auroc(pp, yy, strata)
        for l in (0, 1):
            m = yy == l
            if cont[c]: row[f'p_score_vs_cov_label{l}'] = stats.spearmanr(np.array(vv)[m], pp[m]).pvalue if m.sum() > 3 else np.nan
            else:
                gs = [pp[m & np.array([s == lv for s in vv])] for lv in sorted(set(vv))]; gs = [g_ for g_ in gs if len(g_) >= 2]
                row[f'p_score_vs_cov_label{l}'] = stats.kruskal(*gs).pvalue if len(gs) >= 2 else np.nan
        adj.append(row)
    keys = ["covariate", "units", "lr_chi2_score", "lr_p_score", "or_adjusted", "or_adjusted_lo", "or_adjusted_hi", "or_unadjusted", "or_unadjusted_lo", "or_unadjusted_hi",
            "auroc_covariate", "auroc_covariate_score", "auroc_score", "auroc_score_within", "p_score_vs_cov_label0", "p_score_vs_cov_label1"]
    with open(os.path.join(a.out_dir, f'clinical_adjusted_{ds}.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        w.writerows([{k: (f'{r.get(k):.4g}' if isinstance(r.get(k), float) else r.get(k, '')) for k in keys} for r in adj])
    fmt = lambda v, d=2: f'{v:.{d}f}' if isinstance(v, float) and np.isfinite(v) else '-'
    print('\n== SORBET adjusted for each covariate (score: standardized out-of-fold logit; OR per SD)')
    for r in adj:
        print(f'  {r["covariate"]:10s} n {r["units"]}: LR chi2(score | covariate) {r["lr_chi2_score"]:.2f}, p {r["lr_p_score"]:.3g}; OR {fmt(r.get("or_adjusted"))} '
              f'[{fmt(r.get("or_adjusted_lo"))}, {fmt(r.get("or_adjusted_hi"))}] (unadjusted {fmt(r.get("or_unadjusted"))}); AUROC covariate '
              f'{fmt(r["auroc_covariate"], 3)}, + score {fmt(r["auroc_covariate_score"], 3)}, score {fmt(r["auroc_score"], 3)}, score within levels '
              f'{fmt(r["auroc_score_within"], 3)}; score vs covariate within label 0 / 1: p {fmt(r["p_score_vs_cov_label0"], 3)} / {fmt(r["p_score_vs_cov_label1"], 3)}')

    # batch
    brows = []
    if a.batch in names:
        bv = [str(cov[g][a.batch]) for g in graphs]; levels = sorted(set(bv))
        if len(levels) == 2:
            b = np.array([float(v == levels[1]) for v in bv]).astype(int)
            with open(os.path.join(a.out_dir, f'batch_labels_{ds}.csv'), 'w', newline='') as f:
                w = csv.writer(f); w.writerow(["graph", "label"]); w.writerows([[g, int(v)] for g, v in zip(graphs, b)])
            obs = stratified_auroc(prob, b, list(y)) # the score for the batch, pairs within a label
            null = []
            for _ in range(min(a.n_perm, BATCH_MAX_PERM)):
                bp = b.copy()
                for l in (0, 1): idx = np.flatnonzero(y == l); bp[idx] = rng.permutation(b[idx])
                null.append(stratified_auroc(prob, bp, list(y)))
            null = np.array([v for v in null if np.isfinite(v)])
            p_b = (1 + np.sum(np.abs(null - 0.5) >= abs(obs - 0.5) - 1e-12)) / (1 + len(null)) if np.isfinite(obs) and len(null) else np.nan
            brows.append({"analysis": f"score AUROC for {a.batch} {levels[1]} within labels", "value": obs, "p": p_b, "n_perm": len(null)})
            print(f'\n== batch ({a.batch}: {levels[0]} {int((b == 0).sum())}, {levels[1]} {int(b.sum())} graphs)\n  SORBET score for the batch '
                  f'within labels: AUROC {obs:.3f} (permutation p {p_b:.3g}, {len(null)} permutations; 0.5: no batch signal in the predictions)')
            br = S.collect(L, a.batch_run.format(dataset=ds), None, 0.5)
            if br:
                bm = float(np.mean([v["auroc"] for v in br.values()])); bp_ = float(np.mean([v["auroc_pooled"] for v in br.values()]))
                brows += [{"analysis": f"model fitted to {a.batch}: split-mean AUROC", "value": bm, "p": np.nan, "n_perm": np.nan},
                          {"analysis": f"model fitted to {a.batch}: pooled AUROC", "value": bp_, "p": np.nan, "n_perm": np.nan}]
                print(f'  the model fitted to the batch ({len(br)} runs): AUROC {bm:.3f} (pooled {bp_:.3f}): how well the slides can be told apart')
            else:
                print(f'  the model fitted to the batch: no runs {a.batch_run.format(dataset=ds)} yet; fit them with 1_1 --label_file '
                      f'{os.path.join(a.out_dir, f"batch_labels_{ds}.csv")} (see the module docstring)')
    with open(os.path.join(a.out_dir, f'clinical_batch_{ds}.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=["analysis", "value", "p", "n_perm"]); w.writeheader(); w.writerows(brows)

    # the score by covariate and label
    shown = [c for c in names if not cont[c]]
    if shown:
        fig, axes = plt.subplots(1, len(shown), figsize=(2.2 * len(shown) + 0.5, 3), squeeze=False, sharey=True)
        for ax, c in zip(axes[0], shown):
            vals = [str(cov[g][c]) for g in graphs]; levels = sorted({v for v in vals if v != 'nan'})
            for i, lv in enumerate(levels):
                for l, col, dx in ((0, '#009ADE', -0.15), (1, '#FF1F5B', 0.15)): # GeoDataViz blue / red (label 0 / 1)
                    m = np.array([v == lv for v in vals]) & (y == l)
                    ax.scatter(np.full(m.sum(), i + dx) + rng.uniform(-0.06, 0.06, m.sum()), prob[m], s=12, color=col, alpha=0.8,
                               label=LABEL_NAMES.get(ds, {}).get(l, f'label {l}') if i == 0 else None)
            ax.axhline(0.5, color='0.6', lw=0.6, ls='--'); ax.set_xticks(range(len(levels))); ax.set_xticklabels(levels, rotation=45, ha='right', fontsize=7)
            r = next((r for r in adj if r["covariate"] == c), {})
            ax.set_title(f'{COVARIATE_TITLES.get(c, c)}\nStratified AUROC {fmt(r.get("auroc_score_within", np.nan), 2)}', fontsize=8); ax.spines[['top', 'right']].set_visible(False)
        axes[0][0].set_ylabel('Probability (mean, out of fold)')
        # one boxed legend for the figure, centred below the panels (below their rotated tick labels)
        fig.canvas.draw(); rend = fig.canvas.get_renderer()
        bottom = min(fig.transFigure.inverted().transform(ax.get_tightbbox(rend).p0)[1] for ax in axes[0])
        h, l = axes[0][0].get_legend_handles_labels()
        fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, bottom - 0.02), ncol=len(l), fontsize=7, frameon=True, edgecolor='0.6')
        for ext in ('png', 'svg'): fig.savefig(os.path.join(a.out_dir, f'clinical_{ds}.{ext}'), bbox_inches='tight', dpi=200)
        plt.close(fig)
    print(f'\n-> {a.out_dir}: clinical_{ds}.csv, clinical_table1_{ds}.csv, table_clinical_{ds}.tex, clinical_adjusted_{ds}.csv, clinical_batch_{ds}.csv, '
          f'batch_labels_{ds}.csv, clinical_{ds}.png')
