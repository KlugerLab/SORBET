"""Why the CPS of a cohort does or does not separate the labels: does the label-free map keep the model's score?

Read-only; runs on the reasoning directory's 2_2 / 2_3 / 3_1 outputs. Two explanations are checked side by side:
    A. the map loses the label: the CPS distances are on 2_3's PCs (kept by parallel analysis). The model's logit is
       the sum of the head-weighted columns, so the share of the subgraph-logit variance that the PCs carry (R2 of a
       linear fit of the logit on the PCs) says whether the label direction survives the projection
    B. tissue identity dominates the distances: per PC, the share of the subgraph variance between tissues (R2 of the
       tissue) against the share between labels; per tissue, its overall intensity level (mean of the standardized
       own-profile marker columns over its subgraphs; the technical channels left out), the PCs' tissue centroids
       against it, and the CPS weights: does a cell's weight on another tissue follow their similarity in intensity
       more than their agreement in label?
Also per tissue: its excess (3_1, statistics/idws_samples.csv) against its intensity level and label.

Outputs (in <reasoning_dir>/statistics/):
    cps_diagnostic_summary.csv   one row per quantity (section, quantity, pc, alpha, value): the PCs kept, their share
                                 of the head-weighted variance and of the logit variance, the in-sample AUROC of the full
                                 representation and of its part in the map, per PC the tissue and label shares and the
                                 centroid's correlation with the intensity level, per exponent the median correlation of
                                 the CPS weights with intensity similarity and with label agreement
    cps_diagnostic_tissues.csv   per tissue: label, intensity level, PC centroids, the share of its cells' weight on
                                 same-label tissue, excess per exponent

Usage (from the repository root):
    python3 scripts/3_6_cps_diagnostic.py outputs/IMC/reasoning/ [--technical DNA1 DNA2 HIST3 GAPDH]
"""
import os, argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("reasoning_dir")
p.add_argument("--technical", nargs='*', default=["DNA1", "DNA2", "HIST3", "GAPDH"], help="Own-profile columns left out of the intensity level (substrings)")
a = p.parse_args()
E, S = os.path.join(a.reasoning_dir, 'embeddings'), os.path.join(a.reasoning_dir, 'statistics')

P = np.load(os.path.join(E, 'sg_embeddings.npz'), allow_pickle=True)
C = np.load(os.path.join(E, 'cell_embeddings.npz'), allow_pickle=True)
Pm = np.load(os.path.join(E, 'subgraph_embedding_dimred_coords.npz'))["PCA"]
D = np.load(os.path.join(E, 'idw_scores.npz'), allow_pickle=False)
pg, py = P["graphs"].astype(str), P["labels"].astype(int)
Pe, Ps = P["embeddings"].astype(np.float64), P["standardized"].astype(np.float64) # 2_2 --float16
graphs = np.array(sorted(set(pg))); G = len(graphs)
lab = {g: int(py[pg == g][0]) for g in graphs}
y = np.array([lab[g] for g in graphs])
k = Pm.shape[1]
print(f'{a.reasoning_dir}: {G} tissues (labels {np.bincount(y).tolist()}), {len(pg)} subgraphs, map {k} PCs')

# A. does the map carry the model's logit?
logit = Pe.sum(1) + float(P["head_bias"]) # the head-weighted columns sum to the logit
X1 = np.c_[np.ones(len(Pm)), Pm]
fit = X1 @ np.linalg.lstsq(X1, logit, rcond=None)[0]
r2 = 1 - ((logit - fit) ** 2).sum() / ((logit - logit.mean()) ** 2).sum()
auc_full = roc_auc_score(y, [logit[pg == g].mean() for g in graphs])
auc_map = roc_auc_score(y, [fit[pg == g].mean() for g in graphs])
Ec = Pe - Pe.mean(0)
var_map = 1 - ((Ec - (np.c_[np.ones(len(Pm)), Pm] @ np.linalg.lstsq(np.c_[np.ones(len(Pm)), Pm], Ec, rcond=None)[0])) ** 2).sum() / (Ec ** 2).sum()
pr = P["predictions"].astype(np.float64)
summ = [('map', 'pcs_kept', np.nan, np.nan, k)]
print(f'\nA. the map and the label (check: the summed columns against the subgraph predictions, Spearman {spearmanr(logit, pr)[0]:+.3f})')
print(f'   the {k} PCs hold {var_map:.1%} of the head-weighted subgraph variance and {r2:.1%} of the variance of the subgraph logit')
print(f'   tissue mean logit separates the labels in-sample: AUROC {auc_full:.3f} (full representation), {auc_map:.3f} (its part in the map)')
summ += [('map', 'share_head_weighted_variance', np.nan, np.nan, var_map), ('map', 'share_logit_variance', np.nan, np.nan, r2),
         ('map', 'auroc_full_representation', np.nan, np.nan, auc_full), ('map', 'auroc_map_part', np.nan, np.nan, auc_map)]

# B. tissue identity and intensity
def r2_of(v, groups):
    m = pd.Series(v).groupby(groups).transform('mean').to_numpy()
    return ((m - v.mean()) ** 2).sum() / ((v - v.mean()) ** 2).sum()
print('\nB. share of each PC\'s subgraph variance between tissues / between labels')
for j in range(k):
    print(f'   PC{j + 1}: tissue {r2_of(Pm[:, j], pg):.1%}, label {r2_of(Pm[:, j], py):.1%}')
    summ += [('pc', 'share_between_tissues', j + 1, np.nan, r2_of(Pm[:, j], pg)), ('pc', 'share_between_labels', j + 1, np.nan, r2_of(Pm[:, j], py))]
cols = P["columns"].astype(str); own = ~P["graph_mask"].astype(bool)
own &= ~np.array([any(t in c for t in a.technical) for c in cols])
level = pd.Series(Ps[:, own].mean(1)).groupby(pg).mean().reindex(graphs).to_numpy()
cent = pd.DataFrame(Pm).groupby(pg).mean().reindex(graphs).to_numpy()
print(f'   intensity level (mean of {own.sum()} standardized own-profile columns per tissue): AUROC against the label {roc_auc_score(y, level):.3f}')
summ.append(('intensity', 'auroc_intensity_level', np.nan, np.nan, roc_auc_score(y, level)))
for j in range(k):
    rho, pv = spearmanr(cent[:, j], level)
    print(f'   PC{j + 1} tissue centroid vs intensity level: Spearman {rho:+.2f} (p {pv:.2g}); vs label: AUROC {roc_auc_score(y, cent[:, j]):.3f}')
    summ += [('pc', 'centroid_vs_intensity_spearman', j + 1, np.nan, rho), ('pc', 'centroid_vs_intensity_p', j + 1, np.nan, pv),
             ('pc', 'centroid_auroc_label', j + 1, np.nan, roc_auc_score(y, cent[:, j]))]

# the CPS weights: share of a cell's weight on each other tissue (own excluded), per exponent
cg = C["graphs"].astype(str)
anchors = D["anchor_graphs"].astype(str)
lev = dict(zip(graphs, level))
rows = {g: {"graph": g, "label": lab[g], "intensity_level": lev[g], **{f'PC{j + 1}': cent[i, j] for j in range(k)}} for i, g in enumerate(graphs)}
X = pd.read_csv(os.path.join(S, 'idws_samples.csv'))
print('\n   CPS weights (own tissue excluded): per exponent, over tissues')
for pp in D["p"]:
    sh = D[f'share_p_{pp:g}']
    M = pd.DataFrame(sh, columns=anchors).groupby(cg).mean().reindex(graphs) # per own tissue: mean share on each anchor
    eff = np.median(1 / (sh ** 2).sum(1))
    r_int, r_lab, same = [], [], []
    for g in graphs:
        o = [h for h in anchors if h != g]; s = M.loc[g, o].to_numpy()
        sim = -np.abs(np.array([lev[h] for h in o]) - lev[g]); agree = np.array([lab[h] == lab[g] for h in o], float)
        r_int.append(spearmanr(s, sim)[0]); r_lab.append(spearmanr(s, agree)[0])
        exp = agree.mean() # the same-label share if the weight ignored the label
        same.append(s[agree == 1].sum() / exp if exp else np.nan)
        rows[g][f'same_label_share_ratio_p{pp:g}'] = same[-1]
    print(f'   alpha {pp:g}: effective anchor tissues per cell {eff:.1f} of {G - 1}; weight vs intensity similarity '
          f'Spearman median {np.nanmedian(r_int):+.2f}, vs label agreement {np.nanmedian(r_lab):+.2f}; '
          f'same-label share / expected median {np.nanmedian(same):.2f} '
          f'(DCB/label 1 {np.nanmedian(np.array(same)[y == 1]):.2f}, label 0 {np.nanmedian(np.array(same)[y == 0]):.2f})')
    summ += [('weights', 'effective_anchor_tissues', np.nan, pp, eff), ('weights', 'median_spearman_intensity_similarity', np.nan, pp, np.nanmedian(r_int)),
             ('weights', 'median_spearman_label_agreement', np.nan, pp, np.nanmedian(r_lab)), ('weights', 'median_same_label_share_ratio', np.nan, pp, np.nanmedian(same))]
    ex = X[X.p == pp].set_index('sample').excess.reindex(graphs).to_numpy()
    for g, e in zip(graphs, ex): rows[g][f'excess_p{pp:g}'] = e
    rho, pv = spearmanr(ex, level)
    print(f'      excess vs intensity level: Spearman {rho:+.2f} (p {pv:.2g})')
    summ += [('excess', 'excess_vs_intensity_spearman', np.nan, pp, rho), ('excess', 'excess_vs_intensity_p', np.nan, pp, pv)]

T = pd.DataFrame(rows.values())
T.to_csv(os.path.join(S, 'cps_diagnostic_tissues.csv'), index=False, float_format='%.4g')
pd.DataFrame(summ, columns=['section', 'quantity', 'pc', 'alpha', 'value']).to_csv(os.path.join(S, 'cps_diagnostic_summary.csv'), index=False, float_format='%.4g')
print(f'\n-> {S}/cps_diagnostic_summary.csv, cps_diagnostic_tissues.csv')
