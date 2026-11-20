"""Read gene-set collections and compute enrichment statistics.

The helpers cover GMT parsing, the weighted GSEA running-sum score
(exponent 1), its leading edge, a random-gene-set null, and
Benjamini-Hochberg correction. COLLECTIONS maps collection names to
file patterns. read_gmt uses SORBET.data_handling.gene_symbols to
harmonize gene symbols before matching them to panel features.
load_collections can split the curated collection into primary and
secondary sets so callers can correct each group separately.
"""
from typing import Optional
import os, glob
import numpy as np
from SORBET.data_handling import SYMBOL_MAP, load_symbol_map, harmonize

COLLECTIONS = {"hallmark": "h.all.v*.symbols.gmt", "curated": "curated/*.gmt", "reactome": "c2.cp.reactome.v*.symbols.gmt",
        "gobp": "c5.go.bp.v*.symbols.gmt", "celltypes": "c8.all.v*.symbols.gmt"}
# Names of control probes (matched as prefixes), which are not genes.
NON_GENES = ("NegPrb", "Negative", "SystemControl", "Blank")
# SYMBOL_MAP, load_symbol_map and harmonize are defined in
# SORBET.data_handling.gene_symbols and can be imported from here.
# Path, relative to gene_sets_dir, of the list of curated sets that
# load_collections returns as "curated_primary".
PRIMARY = os.path.join("curated", "primary.txt")

def collection_files(gene_sets_dir: str, collection: str):
    """Return the sorted GMT files of a collection in gene_sets_dir.

    Args:
        gene_sets_dir: Directory holding the gene-set files.
        collection: A key of COLLECTIONS.

    Raises:
        KeyError: If the collection is not in COLLECTIONS.
    """
    return sorted(glob.glob(os.path.join(gene_sets_dir, COLLECTIONS[collection])))

def read_primary(fpath: str) -> list:
    """Read the set names of a primary list.

    The file has one set name per line. Text after "#" is a comment.

    Returns:
        The names in file order. A missing file is reported in a
        printed message and gives [].
    """
    if not os.path.exists(fpath): print(f'{fpath} missing: the curated collection is tested as one'); return []
    names = list()
    with open(fpath) as f:
        for line in f:
            s = line.split('#')[0].strip()
            if s: names.append(s)
    return names

def load_collections(gene_sets_dir: str, collections, symbol_map: Optional[dict] = None, primary: str = PRIMARY) -> dict:
    """Load the named gene-set collections with harmonized symbols.

    The curated collection is split by the primary list into
    "curated_primary", the listed sets (the pre-specified hypotheses),
    and "curated_secondary", every other curated set. Callers can
    compute q-values within each collection to correct the primary and
    descriptive tests separately. Listed names that are not in the
    curated files are reported and skipped. The collection is kept
    whole, as "curated", when the list is missing or empty.

    Args:
        gene_sets_dir: Directory holding the gene-set files.
        collections: Collection names, keys of COLLECTIONS. A collection
            without files is reported and skipped.
        symbol_map: Symbol map passed to read_gmt.
        primary: Path of the primary list relative to gene_sets_dir
            (PRIMARY by default). "" or None keeps the curated
            collection whole.

    Returns:
        A dictionary {collection: {set name: sorted gene symbols}}.

    Raises:
        KeyError: If a collection is not in COLLECTIONS.
        AssertionError: If a set name appears twice in the files of one
            collection.
    """
    out = dict()
    for col in collections:
        files = collection_files(gene_sets_dir, col)
        if not files: print(f'{col}: no {COLLECTIONS[col]} in {gene_sets_dir}'); continue
        sets = read_gmt(files, symbol_map)
        if col == "curated" and primary:
            names = read_primary(os.path.join(gene_sets_dir, primary))
            missing = [n for n in names if n not in sets]
            if missing: print(f'{primary}: not in the curated files: {", ".join(missing)}')
            if names:
                out["curated_primary"] = {n: sets[n] for n in names if n in sets}
                out["curated_secondary"] = {n: g for n, g in sets.items() if n not in set(names)}
                print(f'curated: {len(out["curated_primary"])} primary sets ({primary}) and {len(out["curated_secondary"])} secondary, corrected separately')
                continue
        out[col] = sets
    return out

def read_gmt(fpaths, symbol_map: Optional[dict] = None):
    """Read gene sets from GMT files.

    Lines without genes are skipped. Symbols are harmonized with
    SORBET.data_handling.harmonize.

    Args:
        fpaths: Paths of the GMT files.
        symbol_map: Symbol map passed to harmonize.

    Returns:
        A dictionary {set name: sorted unique symbols}.

    Raises:
        AssertionError: If a set name appears more than once over the
            files.
    """
    sets, source = dict(), dict()
    for fp in fpaths:
        with open(fp) as f:
            for line in f:
                parts = line.rstrip('\n').split('\t')
                if len(parts) > 2:
                    assert parts[0] not in sets, f'gene set {parts[0]} appears twice ({source[parts[0]]}, {fp})'
                    sets[parts[0]] = sorted(set(harmonize([g for g in parts[2:] if g.strip()], symbol_map))); source[parts[0]] = fp
    return sets

def bh(p):
    """Return Benjamini-Hochberg q-values of the p-values.

    NaN entries stay NaN and are not counted in the number of tests.
    """
    p = np.asarray(p, dtype=float); q = np.full(len(p), np.nan); ok = ~np.isnan(p)
    if ok.any():
        ps = p[ok]; o = np.argsort(ps); r = ps[o] * len(ps) / np.arange(1, len(ps) + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]; qq = np.empty(len(ps)); qq[o] = np.minimum(r, 1); q[ok] = qq
    return q

def enrichment_scores(scores: np.ndarray, member: np.ndarray) -> np.ndarray:
    """Return the GSEA enrichment score (ES) of each gene set.

    Genes are ranked by descending score, and the running sum uses
    weight 1 on the absolute scores. The ES is the value of the running
    sum with the largest absolute value.

    The scores need few ties. Tied genes fall in an arbitrary order
    because the sort is not stable, so sparse scores (e.g. sparse
    canonical weight vectors, mostly 0) give arbitrary ES. Pass dense
    scores such as structure correlations or t statistics.

    Args:
        scores: Scores of shape (n_genes,).
        member: Boolean membership of shape (n_sets, n_genes).

    Returns:
        ES of shape (n_sets,).
    """
    order = np.argsort(-scores)
    s, m = np.abs(scores[order]), member[:, order]
    hit = m * s; hit = hit / np.maximum(hit.sum(1, keepdims=True), 1e-300)
    miss = (~m) / np.maximum((~m).sum(1, keepdims=True), 1)
    run = np.cumsum(hit - miss, 1)
    i = np.argmax(np.abs(run), 1)
    return run[np.arange(len(run)), i]

def running_sum(scores, member):
    """Return the GSEA running sum of one gene set and the gene ranking.

    Args:
        scores: Scores of shape (n_genes,).
        member: Boolean membership of shape (n_genes,).

    Returns:
        The running sum (weight 1) along the ranking by descending
        score, and the gene indices in ranking order.
    """
    order = np.argsort(-scores); s, m = np.abs(scores[order]), member[order]
    hit = m * s / max((m * s).sum(), 1e-300); miss = (~m) / max((~m).sum(), 1)
    return np.cumsum(hit - miss), order

def leading_edge(scores, member, genes, es):
    """Return the leading-edge genes of one gene set.

    These are the set's genes up to the extreme of the running sum,
    counted from the top of the ranking for es >= 0 and from the bottom
    otherwise.

    Args:
        scores: Scores of shape (n_genes,).
        member: Boolean membership of shape (n_genes,).
        genes: Gene names in the order of scores.
        es: Enrichment score of the set. Only its sign is used.

    Returns:
        The gene names in ranking order.
    """
    run, order = running_sum(scores, member)
    k = int(np.argmax(run)) if es >= 0 else int(np.argmin(run))
    idx = order[:k + 1] if es >= 0 else order[k:]
    return [genes[j] for j in idx if member[j]]

def gene_null(scores, size, n_perm, rng, cache):
    """Return the ES of random gene sets of a given size.

    Each of the n_perm sets draws size genes uniformly without
    replacement. Results are cached by set size only, so use one cache
    dictionary per score vector and per n_perm. A cache filled for one
    score vector would return that vector's null for another.

    Args:
        scores: Scores of shape (n_genes,).
        size: Number of genes per random set.
        n_perm: Number of random sets.
        rng: Random generator.
        cache: Dictionary from size to null ES, filled in place.

    Returns:
        ES of shape (n_perm,).
    """
    if size not in cache:
        member = np.zeros((n_perm, len(scores)), dtype=bool)
        for r in range(n_perm): member[r, rng.choice(len(scores), size, replace=False)] = True
        cache[size] = enrichment_scores(scores, member)
    return cache[size]
