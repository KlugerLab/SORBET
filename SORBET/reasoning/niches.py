"""Cell states, niche types and their patient-level association with the label (stage 4; scripts 4_0-4_3).

Replaces the typed cell niche (TCN) analysis (archived: exact binary presence patterns of cell types per hop, tested
with cell-level Fisher / Mann-Whitney tests). Here, for every dataset:
    A. cell states (4_0): annotated cell types (CosMx: scVI mapping; IMC / CODEX: marker gates, gate_cells), or
       label-free model states (k-means of the cells' standardized model inputs)
    B. niches (4_1): each cell's surroundings as the fractions of each state in the exact 1..K-hop rings around it
       (ring_matrices, niche_composition), clustered into niche types (k-means); stability: agreement between seeds for each k. Each
       niche's expected abundance under within-graph permutation of the states (composition kept, arrangement
       removed) gives observed / expected ratios
    C. association (4_2): per patient (graph, or a group of graphs) the abundance of each niche type and log2 observed
       / expected (Mann-Whitney p, Cliff's delta with a bootstrap CI, BH within each family; patient_tests), and each
       niche type's composition (its center states' shares; a PERMANOVA per niche type, then the states of the selected
       niche types, Benjamini-Bogomolov; SORBET.reasoning.testing), with the expected number of discoveries under
       permuted patient labels
    D. the model (4_2): the readout of each graph decomposed over niche types (patch logits weighted as in the readout,
       each patch split by the niche types of its cells)
    E. markers (4_3): pseudobulk profiles per patient x niche type x cell state, compared across patients (limma's
       moderated t; a permutation omnibus per group, Benjamini-Bogomolov); GSEA against patient-label permutations
Patients, not cells, are the unit of every test.

Graph files are read directly (read_graph_h5: vertices, edges, node data blocks), so no networkx is needed here.
"""
import re
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import scipy.sparse as sp

from .enrichment import bh # Benjamini-Hochberg (shared)

# ---------------------------------------------------------------------------------------------------------------- graphs
def read_graph_h5(fpath: str, keys: Sequence[str] = ()) -> dict:
    """An OmicsGraph file (HDF5), read directly: "vertices", "adjacency" (cells x cells, symmetric, binary CSR in the
    vertex order; built from the file's edges, pairs of vertex ids), "label", and per requested node data key (e.g. "non_normalized", a normalization key) (markers, cells x markers)
    """
    with h5py.File(fpath, "r") as f:
        vertices = f["vertices"][:]
        edges = f["edges"][:]
        out = {"vertices": vertices, "label": int(np.ravel(f["graph_label"][:])[0])}
        for k in keys:
            if f"node_data/{k}" not in f: raise KeyError(f"{fpath}: no node data {k!r} (has {list(f['node_data'].keys())})")
            out[k] = ([m.decode() if isinstance(m, bytes) else str(m) for m in f[f"node_data/{k}/markers"][:]], f[f"node_data/{k}/data"][:])
    n = len(vertices)
    if len(edges):
        order = np.argsort(vertices, kind="stable")
        pos = np.searchsorted(vertices[order], np.asarray(edges).ravel())
        e = order[np.clip(pos, 0, n - 1)].reshape(-1, 2)
        assert np.array_equal(vertices[e].ravel(), np.asarray(edges).ravel()), f"{fpath}: edges name unknown vertices"
        A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
        A = ((A + A.T) > 0).astype(np.float64).tocsr()
        A.setdiag(0); A.eliminate_zeros()
    else:
        A = sp.csr_matrix((n, n))
    out["adjacency"] = A
    return out

def ring_matrices(adjacency: sp.spmatrix, hops: int) -> List[sp.csr_matrix]:
    """Exact k-hop rings, k = 1..hops: R_k[i, j] = 1 when the shortest path from i to j has k edges
    """
    n = adjacency.shape[0]
    step = (sp.csr_matrix(adjacency) + sp.identity(n, format="csr")).astype(bool).astype(np.float64).tocsr()
    reach = sp.identity(n, format="csr")
    rings = list()
    for _ in range(hops):
        nxt = (reach @ step).astype(bool).astype(np.float64).tocsr()
        ring = (nxt - reach).tocsr(); ring.eliminate_zeros()
        rings.append(ring); reach = nxt
    return rings

# ---------------------------------------------------------------------------------------------------------------- states
def otsu(values: np.ndarray, bins: int = 256) -> float:
    """Otsu's threshold (maximal between-class variance) of a histogram of the values
    """
    hist, edges = np.histogram(values, bins=bins)
    mids = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist); w1 = w0[-1] - w0
    m0 = np.cumsum(hist * mids) / np.maximum(w0, 1); m1 = (np.sum(hist * mids) - np.cumsum(hist * mids)) / np.maximum(w1, 1)
    return float(mids[np.argmax(w0 * w1 * (m0 - m1) ** 2)])

def gate_quality(values: np.ndarray, seed: int = 0, max_n: int = 100000) -> Tuple[float, float]:
    """Ashman's D of a two-component Gaussian mixture of the values, sqrt(2) |m1 - m2| / sqrt(s1^2 + s2^2), and the weight
    of the higher component. D > 2: two separated populations (a gate splits real positives from negatives); D < 2:
    the values are one population (e.g. a Gaussian 1.5, a lognormal 1.4, log(1 + lognormal) 1.9), so the gate cuts noise.
    (Otsu's between-class variance does not tell these apart: ~0.64 for a Gaussian and for a clean 10% population)
    """
    from sklearn.mixture import GaussianMixture
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=np.float64)
    v = v[rng.choice(len(v), min(max_n, len(v)), replace=False)][:, None]
    if np.ptp(v) == 0: return 0.0, 0.0
    g = GaussianMixture(2, random_state=seed, n_init=3).fit(v)
    m, s, w = g.means_.ravel(), np.sqrt(g.covariances_.ravel()), g.weights_
    return float(np.sqrt(2) * abs(m[0] - m[1]) / np.sqrt(s[0] ** 2 + s[1] ** 2)), float(w[int(np.argmax(m))])

def find_marker(markers: Sequence[str], name: str) -> Optional[int]:
    """Index of a marker by its full name or its last _ / . separated part (case-insensitive); None if absent
    """
    for i, m in enumerate(markers):
        if m.lower() == name.lower(): return i
    for i, m in enumerate(markers):
        if re.split(r"[_.]", m)[-1].lower() == name.lower(): return i
    return None

def parse_gates(rows: Sequence[dict], markers: Sequence[str]) -> List[dict]:
    """Gates from rows with columns type, parent (empty: a first-level lineage) and rule: ';'-separated clauses, all
    required; a clause is one marker, alternatives "A|B" (any) or a negation "-A" (the marker below its threshold; "-A|B":
A or B below its threshold). Two levels: first-level lineages (no parent) and their children
    """
    gates = list()
    for r in rows:
        clauses = list()
        for clause in r["rule"].split(";"):
            clause = clause.strip()
            neg = clause.startswith("-")
            names = clause.lstrip("-").split("|")
            idx = [find_marker(markers, n.strip()) for n in names]
            missing = [n for n, i in zip(names, idx) if i is None]
            assert not missing, f'gate {r["type"]}: markers {missing} not in the panel'
            clauses.append((neg, idx))
        gates.append({"type": r["type"].strip(), "parent": (r.get("parent") or "").strip(), "clauses": clauses})
    names = {g["type"] for g in gates}
    parent = {g["type"]: g["parent"] for g in gates}
    for g in gates:
        assert not g["parent"] or g["parent"] in names, f'gate {g["type"]}: unknown parent {g["parent"]}'
        assert not g["parent"] or not parent[g["parent"]], f'gate {g["type"]}: parent {g["parent"]} has a parent itself (two levels only)'
    return gates

def gate_cells(values: Dict[str, np.ndarray], markers: Sequence[str], gates: List[dict], unassigned: str = "unassigned"
        ) -> Tuple[Dict[str, np.ndarray], Dict[int, float], Dict[int, float]]:
    """Cell types from marker gates (thresholds: Otsu over every cell of every graph, label-free). Each gate's margin
    is its weakest clause in pooled-sd units ((value - threshold) / sd; negations reversed; alternatives: the best);
    a cell gets the first-level type with the largest positive margin, then, within it, the child type with the
    largest positive margin (else it keeps the parent type); no positive first-level gate: unassigned

    Args:
        values: graph -> cells x markers (a normalization key)
    Returns:
        graph -> type per cell, the threshold and the gate quality (gate_quality: Ashman's D, weight of the higher
        component) per used marker index
    """
    pooled = np.concatenate(list(values.values()))
    used = sorted({i for g in gates for _, idx in g["clauses"] for i in idx})
    thr = {i: otsu(pooled[:, i]) for i in used}
    sep = {i: gate_quality(pooled[:, i]) for i in used}
    sd = {i: max(float(pooled[:, i].std()), 1e-12) for i in used}
    def margins(X):
        out = dict()
        for g in gates:
            cl = list()
            for neg, idx in g["clauses"]:
                z = np.stack([(X[:, i] - thr[i]) / sd[i] for i in idx], 1)
                cl.append(-z.min(1) if neg else z.max(1))
            out[g["type"]] = np.min(np.stack(cl, 1), 1)
        return out
    top = [g["type"] for g in gates if not g["parent"]]
    children = {p: [g["type"] for g in gates if g["parent"] == p] for p in top}
    out = dict()
    for gid, X in values.items():
        m = margins(X)
        lab = np.full(X.shape[0], unassigned, dtype=object)
        M = np.stack([m[t] for t in top], 1)
        best = M.argmax(1); ok = M.max(1) > 0
        lab[ok] = np.array(top, dtype=object)[best[ok]]
        for p, ch in children.items():
            if not ch: continue
            rows = lab == p
            C = np.stack([m[t][rows] for t in ch], 1)
            cb, cok = C.argmax(1), C.max(1) > 0
            sub = lab[rows]; sub[cok] = np.array(ch, dtype=object)[cb[cok]]; lab[rows] = sub
        out[gid] = lab
    return out, thr, sep

def coherence(adjacency: sp.spmatrix, member: np.ndarray) -> float:
    """P(neighbour in S | cell in S) / P(S): > 1 when the members cluster in space (as cell types do); ~1 for gating
    noise scattered over the tissue
    """
    member = member.astype(np.float64)
    if member.sum() == 0 or adjacency.nnz == 0: return np.nan
    nb = adjacency @ member
    deg = np.asarray(adjacency.sum(1)).ravel()
    p_nb = nb[member > 0].sum() / max(deg[member > 0].sum(), 1)
    return float(p_nb / member.mean())

# ---------------------------------------------------------------------------------------------------------------- niches
def niche_composition(rings: List[sp.csr_matrix], codes: np.ndarray, n_states: int) -> Tuple[np.ndarray, np.ndarray]:
    """Per cell, the fraction of each state among the typed cells (code >= 0) of each ring: cells x (rings x states),
    ring-major; empty rings are 0. Also the number of typed cells per ring (cells x rings)
    """
    n = len(codes)
    typed = codes >= 0
    onehot = sp.csr_matrix((np.ones(typed.sum()), (np.where(typed)[0], codes[typed])), shape=(n, n_states))
    F, sizes = list(), list()
    for R in rings:
        C = np.asarray((R @ onehot).todense())
        s = C.sum(1, keepdims=True)
        F.append(C / np.maximum(s, 1)); sizes.append(s[:, 0])
    return np.hstack(F), np.stack(sizes, 1)

def fit_niche_types(F: np.ndarray, k: int, seed: int = 0, max_fit: int = 200000):
    """k-means of the compositions (fit on up to max_fit sampled cells): the fitted model (predict assigns niches)
    """
    from sklearn.cluster import MiniBatchKMeans
    rng = np.random.default_rng(seed)
    fit = F[rng.choice(len(F), min(max_fit, len(F)), replace=False)]
    return MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=5, batch_size=4096).fit(fit)

def niche_stability(F: np.ndarray, ks: Sequence[int], seeds: Sequence[int], max_fit: int = 50000) -> List[dict]:
    """Adjusted Rand index between the niche types of different seeds (same k), on a common sample of cells
    """
    from sklearn.metrics import adjusted_rand_score
    rng = np.random.default_rng(12345)
    S = F[rng.choice(len(F), min(max_fit, len(F)), replace=False)]
    out = list()
    for k in ks:
        labs = [fit_niche_types(S, k, s, max_fit).predict(S) for s in seeds]
        aris = [adjusted_rand_score(labs[i], labs[j]) for i in range(len(labs)) for j in range(i + 1, len(labs))]
        out.append({"k": k, "ari_mean": float(np.mean(aris)), "ari_min": float(np.min(aris))})
    return out

def expected_niche_counts(rings: List[sp.csr_matrix], codes: np.ndarray, n_states: int, model, n_niches: int, n_perm: int,
        rng: np.random.Generator) -> np.ndarray:
    """Mean niche-type counts of a graph under permutations of the states among its typed cells (the composition is
    kept, the arrangement removed); niches assigned by the fitted model
    """
    typed = np.where(codes >= 0)[0]
    acc = np.zeros(n_niches)
    for _ in range(n_perm):
        c = codes.copy(); c[typed] = codes[rng.permutation(typed)]
        F, _ = niche_composition(rings, c, n_states)
        acc += np.bincount(model.predict(F), minlength=n_niches)
    return acc / max(n_perm, 1)

# ---------------------------------------------------------------------------------------------------------------- tests
def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """P(a > b) - P(a < b) (a: label 1, b: label 0)
    """
    if not len(a) or not len(b): return np.nan
    d = a[:, None] - b[None, :]
    return float(((d > 0).sum() - (d < 0).sum()) / d.size)

def patient_tests(X: np.ndarray, y: np.ndarray, n_boot: int = 2000, n_perm: int = 200, q: float = 0.05, seed: int = 0, test: bool = True) -> dict:
    """Per column of X (units x features; NaN: unit without a value): means per label, Cliff's delta (label 1 vs 0)
    with a percentile bootstrap CI (units resampled within each label), the Mann-Whitney p and BH q over the columns;
    and the number of columns with q < q under n_perm permutations of the unit labels (mean, 95th percentile): the
    false discoveries to expect from this family. test False: effect sizes and CIs only (p, q NaN; no permutations),
    for values that already depend on the labels (e.g. the scores of a model fitted on them)
    """
    from scipy.stats import mannwhitneyu
    rng = np.random.default_rng(seed)
    def one(yy):
        p = np.full(X.shape[1], np.nan)
        for j in range(X.shape[1]):
            ok = ~np.isnan(X[:, j]); a, b = X[ok & (yy == 1), j], X[ok & (yy == 0), j]
            if len(a) >= 2 and len(b) >= 2 and np.ptp(np.r_[a, b]) > 0: p[j] = mannwhitneyu(a, b).pvalue
        return p
    p = one(y) if test else np.full(X.shape[1], np.nan)
    res = {"mean_0": [], "mean_1": [], "delta": [], "delta_lo": [], "delta_hi": [], "n_0": [], "n_1": [], "p": p, "q": bh(p)}
    for j in range(X.shape[1]):
        ok = ~np.isnan(X[:, j]); a, b = X[ok & (y == 1), j], X[ok & (y == 0), j]
        res["mean_0"].append(b.mean() if len(b) else np.nan); res["mean_1"].append(a.mean() if len(a) else np.nan)
        res["n_0"].append(len(b)); res["n_1"].append(len(a)); res["delta"].append(cliffs_delta(a, b))
        if len(a) >= 2 and len(b) >= 2 and n_boot > 0:
            boots = [cliffs_delta(a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))]) for _ in range(n_boot)]
            res["delta_lo"].append(float(np.percentile(boots, 2.5))); res["delta_hi"].append(float(np.percentile(boots, 97.5)))
        else:
            res["delta_lo"].append(np.nan); res["delta_hi"].append(np.nan)
    null = [int(np.sum(bh(one(rng.permutation(y))) < q)) for _ in range(n_perm if test else 0)]
    res["null_discoveries_mean"] = float(np.mean(null)) if null else np.nan
    res["null_discoveries_q95"] = float(np.percentile(null, 95)) if null else np.nan
    res["discoveries"] = int(np.sum(res["q"] < q))
    return {k: (np.asarray(v) if isinstance(v, list) else v) for k, v in res.items()}

# ---------------------------------------------------------------------------------------------------------------- tables
def graph_id(fname: str) -> str:
    """A graph id from a graph file name (the name without its extension)
    """
    return fname.rsplit(".", 1)[0] if "." in fname else fname

def write_states(fpath: str, states: Dict[str, Tuple[np.ndarray, np.ndarray]]):
    """Writes graph -> (vertices, states) as a CSV graph,vertex,state (the format of load_states and of
    patch_cca.load_cell_types: --cell_types of 5_2)
    """
    import csv
    with open(fpath, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["graph", "vertex", "state"])
        for g in sorted(states):
            for v, s in zip(*states[g]): w.writerow([g, vertex_key(v), s])

def load_states(fpath: str) -> Dict[str, Dict[str, str]]:
    """graph -> {vertex (str): state} from a CSV with columns graph, vertex and state (or type)
    """
    import csv
    out: Dict[str, Dict[str, str]] = dict()
    with open(fpath) as f:
        for r in csv.DictReader(f):
            out.setdefault(r["graph"], dict())[str(r["vertex"])] = r.get("state", r.get("type"))
    return out

def vertex_key(v) -> str:
    """A vertex id as the string the state tables use (numpy scalars and bytes unwrapped)
    """
    v = v.item() if hasattr(v, "item") else v
    return v.decode() if isinstance(v, bytes) else str(v)

def state_codes(vertices: np.ndarray, states: Dict[str, str], names: Sequence[str], unassigned: str = "unassigned") -> np.ndarray:
    """Per vertex, the index of its state in names; -1 for unassigned / unknown cells
    """
    index = {s: i for i, s in enumerate(names)}
    return np.array([index.get(states.get(vertex_key(v), unassigned), -1) for v in vertices])

def units(graph_ids: Sequence[str], groups_csv: Optional[str] = None) -> Dict[str, str]:
    """graph -> unit (patient): the graph itself, or its group from a CSV graph,group (e.g. the ROIs of one patient)
    """
    if not groups_csv: return {g: g for g in graph_ids}
    import csv
    with open(groups_csv) as f: m = {r["graph"]: r["group"] for r in csv.DictReader(f)}
    check_groups(graph_ids, m, groups_csv)
    return {g: m.get(g, g) for g in graph_ids}

def check_groups(graph_ids: Sequence[str], groups: Dict[str, str], source: str = "--groups"):
    """Stops if no graph id is in the groups table (e.g. other id spellings: '.pt' suffixes); warns about graphs that
    are not (they stay their own unit)
    """
    missing = [g for g in graph_ids if g not in groups]
    assert len(missing) < len(graph_ids), f'{source}: none of the graph ids is in the table (e.g. {list(graph_ids)[:2]} vs {list(groups)[:2]})'
    if missing: print(f'warning: {source}: {len(missing)} of {len(graph_ids)} graphs not in the table, each its own unit (e.g. {missing[:3]})')
