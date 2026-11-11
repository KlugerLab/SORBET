"""Gene-set enrichment helpers shared by the sCCA (5_4) and niche (4_3) analyses: GMT reading, Benjamini-Hochberg, the
GSEA running-sum enrichment score (weighted Kolmogorov-Smirnov, weight 1), its leading edge and a random-gene-set null.
Gene sets: resources/gene_sets/ (COLLECTIONS: collection name -> file pattern there). Gene symbols: read_gmt here and the
scripts pass every symbol through harmonize (SORBET.data_handling), which maps previous and alias symbols to the current
HGNC symbol (SYMBOL_MAP, built by scripts/build_hgnc_symbol_map.pl), so a set and a panel match whatever symbol generation
each uses; symbols without a map entry are kept (upper case).
load_collections reads the collections for the scripts and splits the curated one into the pre-specified primary sets
(PRIMARY, a names file) and the secondary rest, two collections corrected separately.
"""
import os, glob
import numpy as np
from SORBET.data_handling import SYMBOL_MAP, load_symbol_map, harmonize

COLLECTIONS = {"hallmark": "h.all.v*.symbols.gmt", "curated": "curated/*.gmt", "reactome": "c2.cp.reactome.v*.symbols.gmt",
        "gobp": "c5.go.bp.v*.symbols.gmt", "celltypes": "c8.all.v*.symbols.gmt"}
NON_GENES = ("NegPrb", "Negative", "SystemControl", "Blank") # CosMx control probes (as 1_4_clinical_biomarker.py)
# SYMBOL_MAP, load_symbol_map, harmonize live in SORBET.data_handling (gene_symbols.py; 1_4_clinical_biomarker.py uses them too)
PRIMARY = os.path.join("curated", "primary.txt") # in gene_sets_dir: the curated sets tested as "curated_primary" (load_collections)

def collection_files(gene_sets_dir: str, collection: str):
    """The GMT files of a collection (COLLECTIONS) in gene_sets_dir
    """
    return sorted(glob.glob(os.path.join(gene_sets_dir, COLLECTIONS[collection])))

def read_primary(fpath: str) -> list:
    """The set names of a primary list (one per line, # starts a comment); [] (with a message) if the file is missing
    """
    if not os.path.exists(fpath): print(f'{fpath} missing: the curated collection is tested as one'); return []
    names = list()
    with open(fpath) as f:
        for line in f:
            s = line.split('#')[0].strip()
            if s: names.append(s)
    return names

def load_collections(gene_sets_dir: str, collections, symbol_map: dict = None, primary: str = PRIMARY) -> dict:
    """{collection: {set: genes}} of the named collections (COLLECTIONS; a collection without files is reported and
    skipped), symbols harmonized. The curated collection is split by the primary list (primary: a path relative to
    gene_sets_dir, PRIMARY by default; '' or None keeps the collection whole) into "curated_primary", the listed sets (the
    pre-specified hypotheses), and "curated_secondary", every other curated set: two collections, so the scripts' q values
    (within collection) correct the few primary tests on their own and the many descriptive ones on their own
    """
    out = dict()
    for col in collections:
        files = collection_files(gene_sets_dir, col)
        if not files: print(f'{col}: no {COLLECTIONS[col]} in {gene_sets_dir} (resources/gene_sets/README.md)'); continue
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

def read_gmt(fpaths, symbol_map: dict = None):
    """{set name: sorted unique symbols} of the GMT files (lines with at least one gene), symbols harmonized (harmonize)
    """
    sets = dict()
    for fp in fpaths:
        with open(fp) as f:
            for line in f:
                parts = line.rstrip('\n').split('\t')
                if len(parts) > 2: sets[parts[0]] = sorted(set(harmonize([g for g in parts[2:] if g.strip()], symbol_map)))
    return sets

def bh(p):
    """Benjamini-Hochberg q values of p (NaN entries left NaN and not counted)
    """
    p = np.asarray(p, dtype=float); q = np.full(len(p), np.nan); ok = ~np.isnan(p)
    if ok.any():
        ps = p[ok]; o = np.argsort(ps); r = ps[o] * len(ps) / np.arange(1, len(ps) + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]; qq = np.empty(len(ps)); qq[o] = np.minimum(r, 1); q[ok] = qq
    return q

def enrichment_scores(scores: np.ndarray, member: np.ndarray) -> np.ndarray:
    """GSEA ES (weight 1) for each row of member (sets x genes, boolean) in the ranking of scores (descending)
    """
    order = np.argsort(-scores)
    s, m = np.abs(scores[order]), member[:, order]
    hit = m * s; hit = hit / np.maximum(hit.sum(1, keepdims=True), 1e-300)
    miss = (~m) / np.maximum((~m).sum(1, keepdims=True), 1)
    run = np.cumsum(hit - miss, 1)
    i = np.argmax(np.abs(run), 1)
    return run[np.arange(len(run)), i]

def running_sum(scores, member):
    """The GSEA running sum (weight 1) of one set (member: boolean over genes) in the ranking of scores (descending), and
    that ranking
    """
    order = np.argsort(-scores); s, m = np.abs(scores[order]), member[order]
    hit = m * s / max((m * s).sum(), 1e-300); miss = (~m) / max((~m).sum(), 1)
    return np.cumsum(hit - miss), order

def leading_edge(scores, member, genes, es):
    """The set's genes up to the running sum's extreme (from the top for es >= 0, from the bottom otherwise)
    """
    run, order = running_sum(scores, member)
    k = int(np.argmax(run)) if es >= 0 else int(np.argmin(run))
    idx = order[:k + 1] if es >= 0 else order[k:]
    return [genes[j] for j in idx if member[j]]

def gene_null(scores, size, n_perm, rng, cache):
    """ES of random sets of the given size (cached per size)
    """
    if size not in cache:
        member = np.zeros((n_perm, len(scores)), dtype=bool)
        for r in range(n_perm): member[r, rng.choice(len(scores), size, replace=False)] = True
        cache[size] = enrichment_scores(scores, member)
    return cache[size]
