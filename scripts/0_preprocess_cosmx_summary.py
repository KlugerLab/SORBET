"""Cohort summary and quality control of the CosMx melanoma cohort (Supplementary Figs. 2 and 3), from the raw CosMx exports,
and the upstream processing of those exports into the tables that 0_preprocess_cosmx_melanoma.py reads.

Processing (per run; run 5612 = TMA 1, run 5619 = TMA 2):
    crop        cells of the adjacent TMA cores are removed: a cell is kept when its centre (CenterX_local_px,
                CenterY_local_px) lies within a circle of the FOV (CROP: one centre and radius per run, with per-FOV
                exceptions for run 5619). Extracellular transcripts (cell_ID 0) are not cells.
    counts      cells with fewer than --min_counts (100) transcripts (gene probes, negative probes excluded) are removed
    graph       radius graphs on the cropped cells (before the count filter), radius = 1.5 x (3x radius) and 2 x (4x)
                the run's mean cell width / height: an edge joins two cells of a FOV whose centres lie within the radius.
                0_preprocess_cosmx_melanoma.py keeps the edges between kept cells and drops cells without one: these
                are the cells of the graphs
    excluded    FOVs: run 5612 FOV 10 (duplicate core of a patient; FOV 15 kept), run 5619 FOV 18 (low sequencing
                depth) and FOV 23 (poor connectivity)
Cell accounting (printed and written to cohort_accounting.csv): per run and in total, over the analysed FOVs and over all
FOVs, in both orders (crop first, as processed; count filter first, as the Supplementary Information reports). A cell that
fails both rules is counted once, by the rule applied first.

Figure panels (--fig_dir; one file per panel of the cohort figure, each as .svg with text as text and as .png):
    qc_a_age, qc_b_stage, qc_c_response   age at diagnosis, stage at diagnosis with substage, best response by scan
                                 (the patient table's BEST_RESPONSE_BY_RECIST column: RECIST 1.1 on the scans)
    qc_d_pfs                     progression-free survival (Kaplan-Meier, censored at the last scan without progression)
    qc_e_counts_per_cell         transcripts per cell, per slide (cropped cells)
    qc_f_negative_probes_per_cell  negative-probe counts per cell, per slide (cropped cells)
    qc_g_filtering_steps         one core (run 5612 FOV 21): raw cells (red: adjacent core), cropped cells, and the
                                 transcripts per cell (log10; gray: fewer than --min_counts, removed)
    qc_h_fov18_excluded          the core excluded for depth (run 5619 FOV 18) next to a typical core (FOV 13)
    qc_i_fov23_excluded          the core excluded for connectivity (run 5619 FOV 23): neighbour counts, cells and the
                                 3x-radius graph
    qc_j_fov10_fov15_replicates  the two cores of one patient (run 5612 FOVs 10 and 15): S100B stain
Panels a-d use the 49 patients with a core in the exports (patients of the patient table, --patients); the survival statistics are
also printed for the 47 analysed patients.

Survival (panel d, pfs_km.csv): PFS in days, event PROGRESSION STATUS = 1 (progression), censored = 0; a
patient without a status or a duration is left out and reported. Kaplan-Meier median with the Brookmeyer-Crowley 95% CI
from the log-log pointwise band (Greenwood variance), as R's survfit(conf.type = "log-log"); NR, not reached. Log-rank
test, responders (PR / CR) against non-responders (SD / PD). --selftest checks these against R's survival package.

The processed tables (tma_<t>_run_<r>_processed.csv, metadata_tma_<t>_run<r>.csv,
graph_tma_<t>_run<r>_dist_{3x,4x}radius.csv) are written to --processed_data_dir (the default), or to --write_processed DIR;
--no_write writes none. --check (with --write_processed DIR) compares them (cells and edges, as sets) with the tables in
--processed_data_dir.

Usage (from the repository root, on the machine with data/):
    python3 scripts/0_preprocess_cosmx_summary.py [--raw_dir "data/CosMx/raw_data/3_raw_data"]
        [--patients data/CosMx/raw_data/4_metadata/cosmx_patient_metadata.csv]
        [--processed_data_dir data/CosMx/processed_data] [--fig_dir outputs/CosMx/qc]
        [--write_processed data/CosMx/processed_data_rebuilt [--check] | --no_write] [--selftest]
"""
import os, sys, argparse
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

RUNS = [("5612", "1"), ("5619", "2")] # (run, TMA)
CROP = { # run -> (default centre (px), radius (px), {fov: (centre, radius)})
    "5612": ((3500, 1750), 2500, {}),
    "5619": ((2750, 2000), 2500, {14: ((3500, 2000), 2500), 17: ((3500, 2000), 2500), 18: ((3500, 2000), 2500),
                                  19: ((3500, 2000), 2500), 20: ((3750, 2000), 2500), 21: ((3800, 2000), 2000)})}
EXCLUDED = {"5612": {10: "duplicate"}, "5619": {18: "low sequencing depth", 23: "poor connectivity"}}
RADII = {"3x": 1.5, "4x": 2.0} # graph radius as a multiple of the run's mean cell width / height
SI_EXPECTED = {"segmented": 101593, "below_min_counts": 21885, "after_counts": 79708, "adjacent": 4141, "kept": 75567,
               "in_graphs": 75160} # analysed FOVs, count filter first (Supplementary Information, cohort note)
RESPONDER, NON_RESPONDER = "#EE2B5E", "#1A99D5"
XY = ["CenterX_local_px", "CenterY_local_px"]

# --- survival -------------------------------------------------------------------------------------------------------

def km(t, e):
    """Kaplan-Meier at the distinct event times: (times, S, Greenwood sum of d / (n (n - d)))"""
    t, e = np.asarray(t, float), np.asarray(e, bool)
    times = np.unique(t[e])
    S, s, g, G = [], 1.0, 0.0, []
    for u in times:
        n = np.sum(t >= u); d = np.sum((t == u) & e)
        s *= 1 - d / n
        g = g + d / (n * (n - d)) if n > d else np.inf
        S.append(s); G.append(g)
    return times, np.array(S), np.array(G)

def km_median(t, e, z=1.959964, tol=1e-9):
    """KM median and Brookmeyer-Crowley log-log 95% CI (np.nan: not reached), as R's survival::survfit(conf.type =
    "log-log"): the first time a curve is at or below 0.5; where it equals 0.5 there (a flat step at exactly 0.5),
    the midpoint of that time and the next time the curve is below 0.5 (the last observed time if it never is). The
    comparison carries a tolerance: the running product gives 0.5000000000000001 for an exact 0.5. The bands are
    undefined (nan, never "at or below") where S is 0. Checked against R (survival 3.3.1) on 3,000 random data sets
    and on the patient table with one and two patients left out: equal except where the curve stays at 0.5 to the last
    observation after a product that is not exactly 0.5 in floating point (R then gives NA, this the midpoint, as R
    does for an exact 0.5)
    """
    t = np.asarray(t, float)
    times, S, G = km(t, e)
    def first(curve):
        at = np.flatnonzero(curve <= 0.5 + tol)
        if not len(at): return np.nan
        i = at[0]
        if curve[i] < 0.5 - tol: return times[i]
        below = np.flatnonzero(curve[i + 1:] < 0.5 - tol)
        return (times[i] + (times[i + 1 + below[0]] if len(below) else t.max())) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.sqrt(G) / np.abs(np.log(S))
        lo_band = np.where(S > 0, S ** np.exp(z * se), np.nan)
        hi_band = np.where(S > 0, S ** np.exp(-z * se), np.nan)
    return first(S), first(lo_band), first(hi_band)

def logrank(t, e, g):
    """Two-group log-rank test: chi-square (1 df) p"""
    t, e, g = np.asarray(t, float), np.asarray(e, bool), np.asarray(g, bool)
    O = E = V = 0.0
    for u in np.unique(t[e]):
        at = t >= u; n = at.sum(); n1 = (at & g).sum()
        d = ((t == u) & e).sum(); d1 = ((t == u) & e & g).sum()
        O += d1; E += d * n1 / n
        if n > 1: V += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    return float(stats.chi2.sf((O - E) ** 2 / V, 1)) if V > 0 else np.nan

def km_steps(t, e):
    """Step coordinates of the KM curve (from day 0) and the censoring times with their survival"""
    times, S, _ = km(t, e)
    xs, ys, s = [0.0], [1.0], 1.0
    for u, v in zip(times, S):
        xs += [u, u]; ys += [s, v]; s = v
    t, e = np.asarray(t, float), np.asarray(e, bool)
    cens = np.sort(t[~e])
    surv_at = lambda u: S[times <= u][-1] if np.any(times <= u) else 1.0
    return xs, ys, cens, np.array([surv_at(u) for u in cens])

def fmt(x): return "NR" if not np.isfinite(x) else f"{x:.0f}"

def fov_list(v) -> list:
    """The FOVs of one patient in one run, from the patient table's cell ("" none; several separated by ";")"""
    return [int(x) for x in str(v).replace(",", ";").split(";") if x.strip()]

def patient_table(fpath: str) -> pd.DataFrame:
    """The patient table (as 0_preprocess_cosmx_melanoma.load_patient_table: text values, the patient the 1-based row
    number); prints its MD5, so that the copies read by the preprocessing and by this script can be compared"""
    import hashlib
    t = pd.read_csv(fpath, dtype=str).fillna("").apply(lambda s: s.str.strip())
    print(f"patient table {fpath}: {len(t)} patients, md5 {hashlib.md5(open(fpath, 'rb').read()).hexdigest()}")
    return t.assign(patient=np.arange(1, len(t) + 1))

def selftest():
    # Freireich 6-MP and placebo arms (Gehan 1965); R survfit(conf.type = "log-log"): 23 [13, NA] and 8 [4, 11]
    t = [6, 6, 6, 6, 7, 9, 10, 10, 11, 13, 16, 17, 19, 20, 22, 23, 25, 32, 32, 34, 35]
    e = [1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0]
    m, lo, hi = km_median(t, e)
    assert (m, lo) == (23.0, 13.0) and not np.isfinite(hi), (m, lo, hi)
    tp = [1, 1, 2, 2, 3, 4, 4, 5, 5, 8, 8, 8, 8, 11, 11, 12, 12, 15, 17, 22, 23]
    assert km_median(tp, [1] * 21) == (8.0, 4.0, 11.0)
    # a step at exactly 0.5 (28 patients, 24 events, the last 4 censored: S = 14 / 28 after the 14th event): R gives the
    # midpoint of the 14th and 15th times; four uncensored events: R gives 2.5 [1, NA] (the band is undefined at S = 0)
    assert km_median(np.arange(1, 29), [1] * 24 + [0] * 4)[0] == 14.5
    m, lo, hi = km_median([1, 2, 3, 4], [1] * 4)
    assert (m, lo) == (2.5, 1.0) and not np.isfinite(hi), (m, lo, hi)
    assert km_median([1, 2, 5, 9], [1, 1, 0, 1])[0] == 5.5 and km_median([1, 2, 3, 7], [1, 1, 0, 0])[0] == 4.5 # R: 5.5, 4.5
    assert abs(logrank(t + tp, e + [1] * 21, [True] * 21 + [False] * 21) - 4.17e-5) < 1e-5 # R survdiff
    print("selftest passed (Kaplan-Meier medians, log-log CIs and log-rank p as R's survival package)")

# --- data -----------------------------------------------------------------------------------------------------------

def load_run(raw_dir, run, tma):
    """(counts, metadata) of a run's raw exports, without cell_ID 0 (extracellular transcripts)"""
    d = os.path.join(raw_dir, f"Run{run}_TMA{tma}")
    counts = pd.read_csv(os.path.join(d, f"Run{run}_TMA{tma}_exprMat_file.csv"))
    md = pd.read_csv(os.path.join(d, f"Run{run}_TMA{tma}_metadata_file.csv"))
    return counts[counts["cell_ID"] != 0].reset_index(drop=True), md[md["cell_ID"] != 0].reset_index(drop=True)

def probe_columns(counts):
    neg = [c for c in counts.columns if "NegPrb" in c]
    genes = [c for c in counts.columns[2:] if "NegPrb" not in c]
    if list(counts.columns[-len(neg):]) != neg or list(counts.columns[2:-len(neg)]) != genes:
        print(f"  note: the negative probes are not the last {len(neg)} columns; genes are taken by name")
    return genes, neg

def crop_mask(md, run):
    centre, radius, exceptions = CROP[run]
    keep = np.zeros(len(md), bool)
    xy = md[XY].to_numpy(float)
    for fov in md["fov"].unique():
        c, r = exceptions.get(int(fov), (centre, radius))
        f = (md["fov"] == fov).to_numpy()
        keep |= f & (np.linalg.norm(xy - np.asarray(c, float), axis=1) <= r)
    return keep

def mean_width(md):
    return float(np.mean(np.r_[md["Width"].to_numpy(float), md["Height"].to_numpy(float)]))

def radius_edges(md, radius):
    """(fov, cell_ID_1, cell_ID_2) with cell_ID_1 < cell_ID_2 for the cells of a FOV within the radius"""
    out = []
    for fov, dat in md.groupby("fov"):
        ids = dat["cell_ID"].to_numpy(int)
        for i, j in cKDTree(dat[XY].to_numpy(float)).query_pairs(radius):
            a, b = sorted((ids[i], ids[j]))
            out.append((int(fov), a, b))
    return pd.DataFrame(out, columns=["fov", "cell_ID_1", "cell_ID_2"]).sort_values(["fov", "cell_ID_1", "cell_ID_2"])

def graph_cells(kept_keys, edges):
    """(fov, cell) of the kept cells with at least one edge to another kept cell"""
    e = edges.to_numpy()
    a = [tuple(x) for x in e[:, [0, 1]]]; b = [tuple(x) for x in e[:, [0, 2]]]
    ok = [x in kept_keys and y in kept_keys for x, y in zip(a, b)]
    return {x for x, o in zip(a, ok) if o} | {y for y, o in zip(b, ok) if o}

# --- figure panels --------------------------------------------------------------------------------------------------

def save(fig, stem, dpi=200):
    """stem.svg (text as text) and stem.png (for the Supplementary Information build)"""
    import matplotlib.pyplot as plt
    for ext in ("svg", "png"): fig.savefig(f"{stem}.{ext}", bbox_inches="tight", transparent=(ext == "svg"), dpi=dpi)
    plt.close(fig)


def panels_abcd(cl, fig_dir):
    import matplotlib.pyplot as plt
    figs = [plt.subplots(figsize=(5, 5)) for _ in range(4)]
    axes = [a for _, a in figs]
    age = pd.to_numeric(cl["AGE_AT_DX"], errors="coerce")
    axes[0].hist(age, bins=np.linspace(10, 90, 17), color="k", edgecolor="w", zorder=4, label=f"Age (median {age.median():.0f})")
    axes[0].set(xlabel="Age (years)", ylabel="Patients", title="Age at diagnosis"); axes[0].legend(loc="upper left")
    cts = defaultdict(dict)
    for v, n in cl["Stage at Diagnosis"].astype(str).str.strip().value_counts().items():
        if v == "IVB (H&N)": cts["IV"]["B"] = cts["IV"].get("B", 0) + n
        elif v[-1] in "ABC" and v[:-1] in ("I", "II", "III", "IV"): cts[v[:-1]][v[-1]] = cts[v[:-1]].get(v[-1], 0) + n
        elif v in ("I", "II", "III", "IV"): cts[v]["no substage"] = cts[v].get("no substage", 0) + n
        else: cts["Unknown"]["no substage"] = cts["Unknown"].get("no substage", 0) + n
    order = [s for s in ("I", "II", "III", "IV", "Unknown") if s in cts]
    bottoms = np.zeros(len(order))
    for sub, col in zip(["no substage", "A", "B", "C"], ["#AF58BA", "#009ADE", "#FF1F5B", "#00CD6C"]):
        h = np.array([cts[s].get(sub, 0) for s in order])
        axes[1].bar(range(len(order)), h, 0.5, bottom=bottoms, color=col, label=sub, zorder=4); bottoms += h
    axes[1].set_xticks(range(len(order))); axes[1].set_xticklabels(order)
    axes[1].set(xlabel="Stage", ylabel="Patients", title="Stage at diagnosis"); axes[1].legend(loc="upper right")
    resp = cl["BEST_RESPONSE_BY_RECIST"].astype(str).str.strip().str.upper()
    classes = ["CR", "PR", "SD", "PD"]
    axes[2].bar(range(4), [(resp == c).sum() for c in classes], 0.5, color="k", zorder=4)
    axes[2].set_xticks(range(4)); axes[2].set_xticklabels(classes)
    axes[2].set(xlabel="Best response", ylabel="Patients", title="Best response by scan")
    ax = axes[3]
    for name, sel, col in [("Responders", resp.isin(["PR", "CR"]), RESPONDER), ("Non-responders", resp.isin(["SD", "PD"]), NON_RESPONDER)]:
        d = cl[sel & cl["_ok"]]
        t, e = pd.to_numeric(d["PFS"]).to_numpy(float), d["_event"].to_numpy(bool)
        xs, ys, ct, cs = km_steps(t, e)
        m, lo, hi = km_median(t, e)
        ax.plot(xs + [max(t.max(), xs[-1])], ys + [ys[-1]], c=col, lw=3,
                label=f"{name}: {fmt(m)} [{fmt(lo)}, {fmt(hi)}] ({int(e.sum())} of {len(t)} progressed)")
        ax.plot(ct, cs, "|", c=col, ms=10, mew=2)
    ax.set_xlim(0, 600); ax.set_ylim(0, 1.02)
    ax.set(xlabel="Days", ylabel="Progression-free fraction", title="Progression-free survival")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=11) # below the axes, clear of both curves
    for a in axes: a.grid(True)
    for (fig, _), stem in zip(figs, ["qc_a_age", "qc_b_stage", "qc_c_response", "qc_d_pfs"]): save(fig, os.path.join(fig_dir, stem))

def hist_per_slide(values, title, xlabel, path, log_x):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    for ax, (run, v) in zip(axes, values):
        v = np.asarray(v, float)
        lab = f"mean {v.mean():.1f} (SD {v.std():.2f})"
        if log_x:
            ax.hist(v[v > 0], bins=np.logspace(0, 3.5, 31), color="k", edgecolor="w", zorder=4, label=lab); ax.set_xscale("log")
            ax.annotate(f"+ {int((v == 0).sum())} zeros", (1.1, 4e3))
        else:
            ax.hist(v, bins=np.linspace(0, max(10, v.max()), 11), color="k", edgecolor="w", zorder=4, label=lab)
        ax.set_yscale("log"); ax.grid(True); ax.legend(loc="upper right")
        ax.set(xlabel=xlabel, ylabel="Cells", title=f"Slide {run}")
    fig.suptitle(title); save(fig, path)

def scatter(ax, xy, c=None, color="k", s=3, **kw):
    ax.scatter(xy[:, 0], xy[:, 1], s=s, c=c if c is not None else color, **kw); ax.set_aspect("equal"); ax.axis("off")

def panel_g(md, keep, tot, min_counts, path, fov=21):
    import matplotlib.pyplot as plt
    f = (md["fov"] == fov).to_numpy()
    xy = md[XY].to_numpy(float)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    scatter(axes[0], xy[f & keep]); scatter(axes[0], xy[f & ~keep], color="r"); axes[0].set_title("Raw cells\n(red: adjacent core)")
    scatter(axes[1], xy[f & keep]); axes[1].set_title("Adjacent core\nremoved")
    low = f & keep & (tot < min_counts); hi = f & keep & (tot >= min_counts)
    sc = axes[2].scatter(xy[hi, 0], xy[hi, 1], s=3, c=np.log10(tot[hi] + 1), cmap="coolwarm_r", vmin=0, vmax=3.5)
    scatter(axes[2], xy[low], color="0.35", s=6, zorder=3) # the removed cells, on top
    axes[2].set_title(f"Transcripts per cell\n(gray: < {min_counts}, removed)")
    fig.colorbar(sc, ax=axes[2], fraction=0.04, label="log10 transcripts")
    save(fig, path)

def panel_h(md, keep, tot, path, fov=18, ref=13):
    import matplotlib.pyplot as plt
    xy = md[XY].to_numpy(float)
    f, r = (md["fov"] == fov).to_numpy() & keep, (md["fov"] == ref).to_numpy() & keep
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    v = tot[f]
    axes[0].hist(v[v > 0], bins=np.logspace(0, 3.5, 31), color="k", edgecolor="w", zorder=4); axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].annotate(f"+ {int((v == 0).sum())} zeros", (1.1, 2e2)); axes[0].grid(True)
    axes[0].set(xlabel="Transcripts per cell", ylabel="Cells", title=f"Slide 5619, FOV {fov}")
    for ax, m, t in [(axes[1], f, f"Excluded core\n(FOV {fov})"), (axes[2], r, f"Typical core\n(FOV {ref})")]:
        sc = ax.scatter(xy[m, 0], xy[m, 1], s=3, c=np.log10(tot[m] + 1), cmap="coolwarm_r", vmin=0, vmax=3.5)
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(t)
    fig.colorbar(sc, ax=axes[2], fraction=0.04, label="log10 transcripts")
    save(fig, path)

def panel_i(md, keep, edges, path, fov=23):
    import matplotlib.pyplot as plt
    m = (md["fov"] == fov).to_numpy() & keep
    dat = md[m]
    xy = dat[XY].to_numpy(float); ids = dat["cell_ID"].to_numpy(int); pos = {c: i for i, c in enumerate(ids)}
    e = edges[edges["fov"] == fov][["cell_ID_1", "cell_ID_2"]].to_numpy()
    deg = np.zeros(len(ids), int)
    for a, b in e: deg[pos[a]] += 1; deg[pos[b]] += 1
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].hist(deg, bins=np.arange(0, max(12, deg.max() + 2)), color="k", edgecolor="w", zorder=4); axes[0].set_yscale("log"); axes[0].grid(True)
    axes[0].set(xlabel="Neighbors", ylabel="Cells", title=f"Neighbors per cell\n(slide 5619, FOV {fov})")
    scatter(axes[1], xy); axes[1].set_title("Cells")
    for a, b in e: axes[2].plot(*xy[[pos[a], pos[b]]].T, c="k", lw=0.3)
    axes[2].set_aspect("equal"); axes[2].axis("off"); axes[2].set_title("Radius graph")
    save(fig, path)

def panel_j(md, keep, path, fovs=(10, 15), marker="Mean.S100B"):
    import matplotlib.pyplot as plt, matplotlib.colors as pltc
    xy = md[XY].to_numpy(float)
    vals = [md.loc[((md["fov"] == f).to_numpy() & keep), marker].to_numpy(float) for f in fovs]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    bins = np.linspace(0, max(v.max() for v in vals), 21)
    for v, f, col in zip(vals, fovs, ["#AF58BA", "#00CD6C"]):
        axes[0].hist(v, bins=bins, color=col, edgecolor="w", alpha=0.8, zorder=4, label=f"FOV {f}")
    axes[0].set_yscale("log"); axes[0].grid(True); axes[0].legend(loc="upper right")
    axes[0].set(xlabel="S100B stain (mean intensity)", ylabel="Cells", title="Two cores of one patient\n(slide 5612)")
    c = round(max(np.median(v) for v in vals), -3)
    norm = pltc.CenteredNorm(c, halfrange=c, clip=True)
    for ax, f in zip(axes[1:], fovs):
        m = (md["fov"] == f).to_numpy() & keep
        sc = ax.scatter(xy[m, 0], xy[m, 1], s=3, c=md.loc[m, marker].to_numpy(float), cmap="coolwarm", norm=norm)
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(f"FOV {f}" + (" (excluded)" if f in EXCLUDED["5612"] else ""))
    fig.colorbar(sc, ax=axes[2], fraction=0.04, label="S100B")
    save(fig, path)

# --- main -----------------------------------------------------------------------------------------------------------

def compare(new, old, keys, what):
    a = set(map(tuple, new[keys].to_numpy().astype(int).tolist())); b = set(map(tuple, old[keys].to_numpy().astype(int).tolist()))
    print(f"  {what}: rebuilt {len(a)}, existing {len(b)}, only rebuilt {len(a - b)}, only existing {len(b - a)}"
          + ("  IDENTICAL" if a == b else "  DIFFERENT"))

def main(o):
    import matplotlib
    matplotlib.use("Agg"); matplotlib.rcParams.update({"svg.fonttype": "none", "font.size": 13, "axes.titlesize": 13})
    os.makedirs(o.fig_dir, exist_ok=True)
    cl = patient_table(o.patients) # the patients and their FOVs (the only clinical input)
    acc, per_run = [], {}
    for run, tma in RUNS:
        print(f"\n== run {run} (TMA {tma})")
        counts, md = load_run(o.raw_dir, run, tma)
        genes, neg = probe_columns(counts)
        print(f"  {len(genes)} gene probes, {len(neg)} negative probes; {len(md)} segmented cells in {md['fov'].nunique()} FOVs")
        counts = md[["fov", "cell_ID"]].merge(counts, on=["fov", "cell_ID"], how="left")
        assert counts[genes].notna().all().all(), "cells of the metadata without counts"
        tot, negc = counts[genes].sum(axis=1).to_numpy(), counts[neg].sum(axis=1).to_numpy()
        keep = crop_mask(md, run)
        w = mean_width(md[keep])
        edges = {k: radius_edges(md[keep], f * w) for k, f in RADII.items()}
        kept = keep & (tot >= o.min_counts)
        keys = list(zip(md["fov"].astype(int), md["cell_ID"].astype(int)))
        in_graph = graph_cells({k for k, m in zip(keys, kept) if m}, edges["3x"])
        print(f"  mean cell width / height {w:.1f} px; 3x-radius graph {len(edges['3x'])} edges, 4x {len(edges['4x'])}")
        for scope, fsel in [("analysed FOVs", ~md["fov"].isin(list(EXCLUDED[run])).to_numpy()), ("all FOVs", np.ones(len(md), bool))]:
            low = tot < o.min_counts
            row = {"run": run, "scope": scope, "fovs": int(md.loc[fsel, "fov"].nunique()), "segmented": int(fsel.sum()),
                   "crop_first_adjacent": int((fsel & ~keep).sum()), "crop_first_below_min_counts": int((fsel & keep & low).sum()),
                   "counts_first_below_min_counts": int((fsel & low).sum()), "counts_first_adjacent": int((fsel & ~low & ~keep).sum()),
                   "kept": int((fsel & kept).sum()),
                   "in_graphs": int(sum(1 for k, s in zip(keys, fsel) if s and k in in_graph))}
            row["isolated"] = row["kept"] - row["in_graphs"]
            acc.append(row)
            print(f"  {scope}: {row}")
        per_run[run] = dict(md=md, keep=keep, tot=tot, negc=negc, edges=edges, counts=counts, kept=kept)
        if o.write_processed:
            os.makedirs(o.write_processed, exist_ok=True)
            raw_cols = [c for c in counts.columns]
            out = {f"tma_{tma}_run_{run}_processed.csv": counts.loc[kept, raw_cols], f"metadata_tma_{tma}_run{run}.csv": md[keep]}
            out.update({f"graph_tma_{tma}_run{run}_dist_{k}radius.csv": e for k, e in edges.items()})
            for name, df in out.items():
                df.to_csv(os.path.join(o.write_processed, name), index=False); print(f"  wrote {name} ({len(df)} rows)")
                old = os.path.join(o.processed_data_dir, name)
                if o.check and os.path.exists(old):
                    ref = pd.read_csv(old)
                    compare(df, ref, ["fov", "cell_ID_1", "cell_ID_2"] if name.startswith("graph") else ["fov", "cell_ID"], name)
    acc = pd.DataFrame(acc)
    tot_rows = acc.groupby("scope").sum(numeric_only=True).reset_index(); tot_rows["run"] = "both"
    acc = pd.concat([acc, tot_rows], ignore_index=True)
    acc.to_csv(os.path.join(o.fig_dir, "cohort_accounting.csv"), index=False)
    a = acc[(acc["run"] == "both") & (acc["scope"] == "analysed FOVs")].iloc[0]
    got = {"segmented": a["segmented"], "below_min_counts": a["counts_first_below_min_counts"],
           "after_counts": a["segmented"] - a["counts_first_below_min_counts"], "adjacent": a["counts_first_adjacent"],
           "kept": a["kept"], "in_graphs": a["in_graphs"]}
    print("\n== cell accounting, analysed FOVs, count filter first (against the Supplementary Information)")
    for k, v in got.items(): print(f"  {k}: {int(v)} (SI {SI_EXPECTED[k]}){'' if int(v) == SI_EXPECTED[k] else '  DIFFERS'}")

    # patients: present (a core in the exports) and analysed (a core outside the excluded FOVs)
    present, analysed = set(), set()
    for run, tma in RUNS:
        fovs = set(int(f) for f in per_run[run]["md"]["fov"].unique())
        for p, fs in zip(cl["patient"], cl[f"TMA_{run}"]):
            for f in fov_list(fs):
                if f in fovs:
                    present.add(int(p))
                    if f not in EXCLUDED[run]: analysed.add(int(p))
    cl = cl[cl["patient"].isin(present)].copy()
    status = pd.to_numeric(cl["PROGRESSION STATUS"], errors="coerce"); dur = pd.to_numeric(cl["PFS"], errors="coerce")
    cl["_ok"] = status.isin([0, 1]) & dur.notna(); cl["_event"] = status == 1
    if (~cl["_ok"]).any(): print(f"\n  left out of the survival analysis (no status or duration): patients (table rows) {cl.loc[~cl['_ok'], 'patient'].tolist()}")
    print(f"\n== patients: {len(present)} with a core in the exports, {len(analysed)} analysed")
    resp = cl["BEST_RESPONSE_BY_RECIST"].astype(str).str.strip().str.upper()
    rows = []
    for scope, sel in [(f"{len(present)} patients", np.ones(len(cl), bool)), (f"{len(analysed)} analysed", cl["patient"].isin(analysed).to_numpy())]:
        groups = [("responders", resp.isin(["PR", "CR"]).to_numpy()), ("non-responders", resp.isin(["SD", "PD"]).to_numpy())]
        for name, g in groups:
            m = sel & g & cl["_ok"].to_numpy()
            t, e = dur[m].to_numpy(float), cl["_event"][m].to_numpy(bool)
            med, lo, hi = km_median(t, e)
            rows.append({"patients": scope, "group": name, "n": int(m.sum()), "progressions": int(e.sum()), "censored": int((~e).sum()),
                         "km_median": med, "ci_lo": lo, "ci_hi": hi})
            print(f"  {scope}, {name}: n {m.sum()}, progressions {e.sum()}, KM median {fmt(med)} days [95% CI {fmt(lo)}, {fmt(hi)}]")
        m = sel & cl["_ok"].to_numpy() & (groups[0][1] | groups[1][1])
        p = logrank(dur[m], cl["_event"][m], groups[0][1][m])
        rows.append({"patients": scope, "group": "log-rank p", "km_median": p}); print(f"  {scope}, log-rank p {p:.2g}")
    pd.DataFrame(rows).to_csv(os.path.join(o.fig_dir, "pfs_km.csv"), index=False)

    print("\n== figure panels")
    panels_abcd(cl, o.fig_dir)
    hist_per_slide([(r, per_run[r]["tot"][per_run[r]["keep"]]) for r, _ in RUNS], "Transcripts per cell", "Transcripts",
                   os.path.join(o.fig_dir, "qc_e_counts_per_cell"), log_x=True)
    hist_per_slide([(r, per_run[r]["negc"][per_run[r]["keep"]]) for r, _ in RUNS], "Negative probes per cell", "Negative-probe counts",
                   os.path.join(o.fig_dir, "qc_f_negative_probes_per_cell"), log_x=False)
    r1, r2 = per_run["5612"], per_run["5619"]
    panel_g(r1["md"], r1["keep"], r1["tot"], o.min_counts, os.path.join(o.fig_dir, "qc_g_filtering_steps"))
    panel_h(r2["md"], r2["keep"], r2["tot"], os.path.join(o.fig_dir, "qc_h_fov18_excluded"))
    panel_i(r2["md"], r2["keep"], r2["edges"]["3x"], os.path.join(o.fig_dir, "qc_i_fov23_excluded"))
    panel_j(r1["md"], r1["keep"], os.path.join(o.fig_dir, "qc_j_fov10_fov15_replicates"))
    print(f"  wrote the panels, cohort_accounting.csv and pfs_km.csv to {o.fig_dir}")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw_dir", default="data/CosMx/raw_data/3_raw_data")
    p.add_argument("--patients", default="data/CosMx/raw_data/4_metadata/cosmx_patient_metadata.csv",
                   help="The patient table (one row per patient: the clinical columns and the FOVs per run, TMA_5612 / TMA_5619)")
    p.add_argument("--processed_data_dir", default="data/CosMx/processed_data")
    p.add_argument("--fig_dir", default="outputs/CosMx/qc")
    p.add_argument("--min_counts", type=int, default=100)
    p.add_argument("--write_processed", default=None, help="Directory for the processed tables (default: --processed_data_dir)")
    p.add_argument("--no_write", action="store_true", help="Write no processed tables (cohort summary and figure panels only)")
    p.add_argument("--check", action="store_true", help="With --write_processed: compare with --processed_data_dir")
    p.add_argument("--selftest", action="store_true", help="Check the survival statistics against R and stop")
    o = p.parse_args()
    assert not (o.no_write and (o.write_processed or o.check)), '--no_write excludes --write_processed and --check'
    assert not (o.check and not o.write_processed), '--check needs --write_processed DIR (a directory other than --processed_data_dir)'
    if not o.no_write and not o.write_processed: o.write_processed = o.processed_data_dir
    assert not (o.check and o.write_processed and os.path.abspath(o.write_processed) == os.path.abspath(o.processed_data_dir)), \
        '--check compares with --processed_data_dir: write the rebuilt tables elsewhere'
    selftest()
    if not o.selftest: main(o)
