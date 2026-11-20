"""Define cell states and spatial niches and test them across units.

The functions cover four steps.

Graphs: read_graph_h5 reads an OmicsGraph HDF5 file directly (cell IDs,
edges and per-cell data blocks), so networkx is not needed.
ring_matrices gives the exact k-hop rings around each cell.

Cell states: parse_gates and gate_cells assign cell types from marker
gates, with otsu thresholds, gate_quality and coherence as checks. Any
other per-cell labels, such as annotated cell types or clusters of the
cells' model inputs, can be used as states through state_codes.

Niches: niche_composition describes each cell's surroundings as the
fraction of each state in the exact 1..K-hop rings around it.
fit_niche_types clusters these compositions into niche types by
k-means, and niche_stability reports the agreement between seeds for
each k. expected_niche_counts gives each niche type's expected
abundance when the states are permuted within a graph, which keeps the
composition and removes the arrangement, for observed / expected
ratios.

Tests: patient_tests compares per-unit features between two labels
(Mann-Whitney p, Cliff's delta with a bootstrap confidence interval,
BH within the family) and reports the number of discoveries expected
under permuted unit labels. A unit is a graph or a group of graphs
(e.g. a patient), and units maps graphs to units. Every test compares
units, never cells. Composition and marker tests across units are in
SORBET.reasoning.testing.

Identifiers named vertex or vertices refer to the cell IDs stored in
the graph files and state tables.
"""
import re
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import scipy.sparse as sp

from .enrichment import bh # Benjamini-Hochberg (shared)

# ---------------------------------------------------------------------- graphs
def read_graph_h5(fpath: str, keys: Sequence[str] = ()) -> dict:
    """Read an OmicsGraph HDF5 file into arrays.

    Args:
        fpath: Path of the HDF5 file.
        keys: Keys of the per-cell data blocks (node_data) to read, such
            as "non_normalized" or a normalization key.

    Returns:
        A dictionary with the following entries. "vertices" holds the
        cell IDs in file order. "adjacency" is a symmetric binary CSR
        matrix of shape (n_cells, n_cells) in the order of vertices,
        without self-loops, built from the file's edges, which are
        pairs of cell IDs. "label" is the graph label as an int. Each
        requested key maps to a tuple (markers, data) of the marker
        names and an array of shape (n_cells, n_markers).

    Raises:
        KeyError: If a requested key is not in the file's node_data.
        AssertionError: If an edge names an ID that is not in vertices.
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
    """Return the exact k-hop rings of a graph for k = 1..hops.

    Args:
        adjacency: Adjacency matrix of shape (n_cells, n_cells).
        hops: Number of rings.

    Returns:
        A list of hops CSR matrices of shape (n_cells, n_cells), where
        R_k[i, j] = 1 when the shortest path from cell i to cell j has
        k edges.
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

# ---------------------------------------------------------------------- states
def otsu(values: np.ndarray, bins: int = 256) -> float:
    """Return Otsu's threshold of the values.

    The threshold maximizes the between-class variance of a histogram of
    the values with the given number of bins. It is a bin midpoint.
    """
    hist, edges = np.histogram(values, bins=bins)
    mids = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist); w1 = w0[-1] - w0
    m0 = np.cumsum(hist * mids) / np.maximum(w0, 1); m1 = (np.sum(hist * mids) - np.cumsum(hist * mids)) / np.maximum(w1, 1)
    return float(mids[np.argmax(w0 * w1 * (m0 - m1) ** 2)])

def gate_quality(values: np.ndarray, seed: int = 0, max_n: int = 100000) -> Tuple[float, float]:
    """Measure how well a two-component mixture separates the values.

    Fits a two-component Gaussian mixture and returns Ashman's D,
    sqrt(2) |m1 - m2| / sqrt(s1^2 + s2^2). D > 2 indicates two separated
    populations, so a gate splits real positives from negatives. D < 2
    indicates one population, so the gate cuts noise: D is about 1.5 for
    a Gaussian, 1.4 for a lognormal and 1.9 for log(1 + lognormal).
    Otsu's between-class variance, as a fraction of the total variance,
    does not tell these cases apart. It is about 0.64 for a Gaussian
    and can be the same for a clean 10% population.

    Args:
        values: Values of one marker over cells.
        seed: Seed of the subsample and of the mixture fit.
        max_n: Maximum number of values used, sampled without
            replacement.

    Returns:
        Ashman's D and the mixture weight of the component with the
        higher mean. Constant values give (0.0, 0.0).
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
    """Return the index of a marker by name, or None if it is absent.

    The name is matched case-insensitively, first against the full marker
    names, then against the last part of each marker name after
    splitting at "_" and ".".
    """
    for i, m in enumerate(markers):
        if m.lower() == name.lower(): return i
    for i, m in enumerate(markers):
        if re.split(r"[_.]", m)[-1].lower() == name.lower(): return i
    return None

def parse_gates(rows: Sequence[dict], markers: Sequence[str]) -> List[dict]:
    """Parse gate definitions into clauses of marker indices.

    Each row has the columns type, parent and rule. An empty parent
    marks a first-level lineage. Otherwise parent names the first-level
    gate that the type refines. Only these two levels are allowed. A
    rule is a list of clauses separated by ";", all of which are
    required. A clause is one marker, alternatives "A|B" (any of them),
    or a negation "-A" (the marker below its threshold). "-A|B" requires
    A or B to be below its threshold.

    Args:
        rows: Dictionaries with the keys type, parent and rule.
        markers: Marker names of the panel, matched with find_marker.

    Returns:
        One dictionary per gate with "type", "parent" and "clauses", a
        list of (negated, marker indices) tuples.

    Raises:
        AssertionError: If a rule names a marker that is not in the
            panel, a parent is not a gate, or a parent has a parent
            itself.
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
        ) -> Tuple[Dict[str, np.ndarray], Dict[int, float], Dict[int, Tuple[float, float]]]:
    """Assign cell types from marker gates.

    The thresholds are Otsu thresholds over every cell of every graph
    and do not use labels. The margin of a gate is that of its weakest
    clause in units of the pooled SD, (value - threshold) / sd, with
    negations reversed and the best alternative taken within a clause.
    A cell gets the first-level type with the largest positive margin.
    Within that type it gets the child type with the largest positive
    margin, or keeps the parent type when no child margin is positive.
    A cell without a positive first-level margin is unassigned.

    Args:
        values: Mapping from graph to an array of shape
            (n_cells, n_markers), for example one normalization key.
        markers: Marker names of the columns. Not used: the gates
            already hold marker indices.
        gates: Gates from parse_gates.
        unassigned: Type given to cells without a positive gate.

    Returns:
        Three dictionaries. The first maps each graph to the type of
        each cell. The second maps each used marker index to its
        threshold. The third maps each used marker index to its gate
        quality, the tuple returned by gate_quality (Ashman's D and the
        weight of the higher component).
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
    """Return the spatial coherence of a set S of cells.

    The value is P(neighbor in S | cell in S) / P(S). It is above 1 when
    the members cluster in space, as cell types do, and about 1 for
    gating noise scattered over the tissue.

    Args:
        adjacency: Adjacency matrix of shape (n_cells, n_cells).
        member: Boolean membership of S per cell.

    Returns:
        The ratio, or NaN when S is empty or the graph has no edges.
    """
    member = member.astype(np.float64)
    if member.sum() == 0 or adjacency.nnz == 0: return np.nan
    nb = adjacency @ member
    deg = np.asarray(adjacency.sum(1)).ravel()
    p_nb = nb[member > 0].sum() / max(deg[member > 0].sum(), 1)
    return float(p_nb / member.mean())

# ---------------------------------------------------------------------- niches
def niche_composition(rings: List[sp.csr_matrix], codes: np.ndarray, n_states: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return the state composition of the rings around each cell.

    Args:
        rings: Ring matrices from ring_matrices.
        codes: State index per cell. Negative codes mark untyped cells.
        n_states: Number of states.

    Returns:
        Two arrays. The first has shape (n_cells, n_rings * n_states),
        ordered by ring and then by state, and holds the fraction of
        each state among the typed cells (code >= 0) of each ring. A
        ring without typed cells gives zeros. The second has shape
        (n_cells, n_rings) and holds the number of typed cells per ring.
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
    """Fit k-means niche types on ring compositions.

    Args:
        F: Compositions from niche_composition, one row per cell.
        k: Number of niche types.
        seed: Seed of the subsample and of k-means.
        max_fit: Maximum number of rows used for the fit, sampled
            without replacement.

    Returns:
        The fitted MiniBatchKMeans model. Its predict method assigns a
        niche type to each composition row.
    """
    from sklearn.cluster import MiniBatchKMeans
    rng = np.random.default_rng(seed)
    fit = F[rng.choice(len(F), min(max_fit, len(F)), replace=False)]
    return MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=5, batch_size=4096).fit(fit)

def niche_stability(F: np.ndarray, ks: Sequence[int], seeds: Sequence[int], max_fit: int = 50000) -> List[dict]:
    """Measure the agreement of niche types between seeds for each k.

    For each k, niche types are fit once per seed on a common sample of
    up to max_fit rows of F and compared by the adjusted Rand index over
    all pairs of seeds.

    Returns:
        One dictionary per k with k, ari_mean and ari_min.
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
    """Return mean niche-type counts under permuted states within a graph.

    Each permutation shuffles the states among the typed cells
    (code >= 0) of the graph, which keeps the composition and removes
    the arrangement. Niche types are assigned by the fitted model.

    Args:
        rings: Ring matrices of the graph from ring_matrices.
        codes: State index per cell. Negative codes mark untyped cells.
        n_states: Number of states.
        model: Fitted model from fit_niche_types.
        n_niches: Number of niche types.
        n_perm: Number of permutations.
        rng: Random generator of the permutations.

    Returns:
        Mean count of each niche type over the permutations, of shape
        (n_niches,).
    """
    typed = np.where(codes >= 0)[0]
    acc = np.zeros(n_niches)
    for _ in range(n_perm):
        c = codes.copy(); c[typed] = codes[rng.permutation(typed)]
        F, _ = niche_composition(rings, c, n_states)
        acc += np.bincount(model.predict(F), minlength=n_niches)
    return acc / max(n_perm, 1)

# ----------------------------------------------------------------------- tests
def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Return Cliff's delta, P(a > b) - P(a < b).

    a holds the values of label 1 and b those of label 0. The result is
    NaN when either is empty.
    """
    if not len(a) or not len(b): return np.nan
    d = a[:, None] - b[None, :]
    return float(((d > 0).sum() - (d < 0).sum()) / d.size)

def patient_tests(X: np.ndarray, y: np.ndarray, n_boot: int = 2000, n_perm: int = 200, q: float = 0.05, seed: int = 0, test: bool = True) -> dict:
    """Compare each feature between two labels across units.

    Args:
        X: Features of shape (n_units, n_features). NaN marks a unit
            without a value for a feature.
        y: Label 0 or 1 per unit.
        n_boot: Number of bootstrap resamples for the confidence
            interval of Cliff's delta.
        n_perm: Number of label permutations for the expected number of
            false discoveries.
        q: FDR level at which discoveries are counted.
        seed: Seed of the bootstrap and of the permutations.
        test: If False, return effect sizes and confidence intervals
            only, with NaN p and q and no permutations. Use this for
            values that already depend on the labels, such as the
            scores of a model fitted on them.

    Returns:
        A dictionary. The following entries have one value per feature,
        computed over the units with a value. mean_0, mean_1, n_0 and
        n_1 are the mean and the number of units per label. delta is
        Cliff's delta of label 1 versus label 0. delta_lo and delta_hi
        are its 95% percentile bootstrap interval, with units resampled
        with replacement within each label. p is the two-sided
        Mann-Whitney p-value and q its BH q-value over the features.
        The interval and p are NaN when a label has fewer than two
        units. The interval is also NaN when n_boot is 0, and p when
        all values are equal.

        discoveries is the number of features with a q-value below q.
        null_discoveries_mean and null_discoveries_q95 are the mean and
        the 95th percentile of that number over n_perm permutations of
        the labels across all units: the false discoveries to expect
        from this family.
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

# ---------------------------------------------------------------------- tables
def graph_id(fname: str) -> str:
    """Return the graph ID of a graph file name.

    The ID is the file name without its extension.
    """
    return fname.rsplit(".", 1)[0] if "." in fname else fname

def write_states(fpath: str, states: Dict[str, Tuple[np.ndarray, np.ndarray]]):
    """Write per-graph cell IDs and states as a graph,vertex,state CSV.

    Both load_states and SORBET.reasoning.patch_cca.load_cell_types
    accept this format.

    Args:
        fpath: Output path.
        states: Mapping from graph to a tuple (cell IDs, states) of
            equal length.
    """
    import csv
    with open(fpath, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["graph", "vertex", "state"])
        for g in sorted(states):
            for v, s in zip(*states[g]): w.writerow([g, vertex_key(v), s])

def load_states(fpath: str) -> Dict[str, Dict[str, str]]:
    """Read cell states from a CSV file.

    The file has the columns graph, vertex and state. A column named
    type is read when state is absent.

    Returns:
        A mapping from graph to {cell ID as a string: state}.
    """
    import csv
    out: Dict[str, Dict[str, str]] = dict()
    with open(fpath) as f:
        for r in csv.DictReader(f):
            out.setdefault(r["graph"], dict())[str(r["vertex"])] = r.get("state", r.get("type"))
    return out

def vertex_key(v) -> str:
    """Return a cell ID as the string used in the state tables.

    NumPy scalars are unwrapped and bytes are decoded.
    """
    v = v.item() if hasattr(v, "item") else v
    return v.decode() if isinstance(v, bytes) else str(v)

def state_codes(vertices: np.ndarray, states: Dict[str, str], names: Sequence[str], unassigned: str = "unassigned") -> np.ndarray:
    """Return the index in names of each cell's state.

    Args:
        vertices: Cell IDs.
        states: Mapping from cell ID (see vertex_key) to state.
        names: State names in index order.
        unassigned: State given to cells missing from states.

    Returns:
        One integer per cell: the index of its state in names, or -1
        for a cell whose state is unassigned or not in names.
    """
    index = {s: i for i, s in enumerate(names)}
    return np.array([index.get(states.get(vertex_key(v), unassigned), -1) for v in vertices])

def units(graph_ids: Sequence[str], groups_csv: Optional[str] = None) -> Dict[str, str]:
    """Map each graph to its unit.

    Args:
        graph_ids: Graph IDs.
        groups_csv: Optional CSV file with the columns graph and group,
            for example to group the graphs of one patient. Without it,
            each graph is its own unit.

    Returns:
        A mapping from graph ID to unit. Graphs missing from the file
        stay their own unit (see check_groups).

    Raises:
        AssertionError: If none of the graph IDs is in the file.
    """
    if not groups_csv: return {g: g for g in graph_ids}
    import csv
    with open(groups_csv) as f: m = {r["graph"]: r["group"] for r in csv.DictReader(f)}
    check_groups(graph_ids, m, groups_csv)
    return {g: m.get(g, g) for g in graph_ids}

def check_groups(graph_ids: Sequence[str], groups: Dict[str, str], source: str = "groups"):
    """Check that a group table covers the graph IDs.

    Graphs that are missing from the table are reported in a printed
    warning. Each of them stays its own unit.

    Args:
        graph_ids: Graph IDs to look up.
        groups: Mapping from graph ID to group.
        source: Name of the table in the messages.

    Raises:
        AssertionError: If no graph ID is in the table, for example
            because the IDs are spelled differently (such as with a
            ".pt" suffix).
    """
    missing = [g for g in graph_ids if g not in groups]
    assert len(missing) < len(graph_ids), f'{source}: none of the graph ids is in the table (e.g. {list(graph_ids)[:2]} vs {list(groups)[:2]})'
    if missing: print(f'warning: {source}: {len(missing)} of {len(graph_ids)} graphs not in the table, each its own unit (e.g. {missing[:3]})')
