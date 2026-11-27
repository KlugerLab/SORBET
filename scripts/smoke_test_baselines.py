"""Smoke test of the generic baselines (SORBET/baselines, scripts/1_2_fit_generic_baselines.py) on synthetic OmicsGraphs
(a temporary directory; about a minute on a CPU). Prints PASS / FAIL per check; exits 1 if any check fails.

Data: 16 graphs of 160-240 cells and 6 genes plus a control probe (NegPrb1): Poisson counts as the raw data
(non_normalized) and log1p counts per 100 as the key "norm"; label-1 graphs have gene g0 raised in every cell.

Checks:
    driver      1_0 splits (2 repeats x 3 folds), then 1_2 with every baseline (--counts): a perf run per baseline, every
                graph tested once per repeat, probabilities in [0, 1]; a second 1_2 call on one baseline keeps the other
                entries of the summary JSON; pseudobulk_counts refuses a non-count key; per fold a train_<fold>.json
                (in-sample AUROC, log loss, n_parameters: none for prior, the logistic coefficients + intercept for
                pseudobulk_mean)
    pseudobulk  Pseudobulk features = the per-graph marker means; CountPseudobulk features = log2 CPM (voom's offsets) of
                the summed counts without the control probe
    subgraph    khop_balls = OmicsGraph.get_khop_neighborhood (k hops, the anchor included); the mean pooling = the ball
                means; anchors the same whatever the graph order; the graph prediction = the mean subgraph probability
    shuffled    the permutation is the same in fitting and prediction and is a row permutation; Pseudobulk (mean) is
                unchanged by it
    cell_mil    the graph prediction = the mean cell probability; at most max_cells_per_graph training cells per graph
    composition cluster fractions sum to 1; cellular-neighborhood windows = 1-hop balls, rows summing to 1
    prior       the training label rate
    test graphs every baseline's prediction for a graph does not depend on the other test graphs, and a refit gives the
                same predictions (determinism)
    clinical    1_4_clinical_biomarker.py: the Otsu threshold of the protein _frac scores and the signature z-scores
                fitted on every graph reproduce the pooled step; fitted on training graphs they do not move with the
                test graphs' cells; run_splits refits them per fold, and shifting one test graph's cells leaves the
                other predictions of its fold unchanged
    signal      pseudobulk_mean separates the labels (AUROC > 0.8); prior AUROC 0.5

Usage (from the repository root): python3 scripts/smoke_test_baselines.py [--keep DIR]
    SMOKE_PYTHON: the interpreter command for the subprocesses (default: this one)
"""
import os, sys, json, glob, shlex, tempfile, subprocess, time, argparse
import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

import SORBET.data_handling as data_handling
import SORBET.baselines as baselines
from SORBET.baselines._base import khop_balls, adjacency, pool_rows
from SORBET.baselines.composition import _fractions

RESULTS = list()
HERE = os.path.dirname(os.path.abspath(__file__)) # scripts/
ROOT = os.path.dirname(HERE) # the repository root (the scripts run from it, with it on PYTHONPATH)
PY = shlex.split(os.environ.get("SMOKE_PYTHON", "")) or [sys.executable]
GENES = [f'g{k}' for k in range(6)]

def check(name, fn):
    t0 = time.time()
    try:
        msg = fn()
        RESULTS.append((name, True)); print(f'PASS  {name}' + (f': {msg}' if msg else '') + f' ({time.time() - t0:.1f}s)')
    except Exception as e:
        RESULTS.append((name, False)); print(f'FAIL  {name}: {type(e).__name__}: {e}')

def run(args, log, expect_ok=True):
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run(PY + [os.path.join(HERE, args[0])] + args[1:], cwd=ROOT, capture_output=True, text=True, env=env)
    with open(log, 'w') as f: f.write(r.stdout + r.stderr)
    if expect_ok:
        assert r.returncode == 0, f'{os.path.basename(args[0])} exited {r.returncode}; last output: ' + ' | '.join((r.stdout + r.stderr).strip().splitlines()[-3:])
    return r

def make_data(root, n_graphs=16, seed=0):
    """OmicsGraphs graph_<i> (hdf5): raw Poisson counts of GENES + NegPrb1 (non_normalized), log1p counts per 100 of the
    genes as "norm"; label-1 graphs: g0 raised in every cell. Edges: kNN-6 of uniform positions
    """
    rng = np.random.default_rng(seed)
    gdir = os.path.join(root, 'graphs'); os.makedirs(gdir)
    markers = GENES + ['NegPrb1']
    for g in range(n_graphs):
        n, y = int(rng.integers(160, 240)), g % 2
        c = rng.uniform(0, 300, (n, 2))
        rate = rng.gamma(4, 1, (n, len(markers)))
        if y: rate[:, 0] *= 1.6
        counts = rng.poisson(rate).astype(float)
        _, nb = cKDTree(c).query(c, 7)
        vertices = np.arange(500, 500 + n) # vertex ids != row indices
        edges = list({(int(vertices[i]), int(vertices[j])) for i in range(n) for j in nb[i, 1:]})
        og = data_handling.OmicsGraph(list(vertices), edges, counts, markers, y)
        lib = counts[:, :len(GENES)].sum(1, keepdims=True)
        og.set_node_data(np.log1p(counts[:, :len(GENES)] / np.maximum(lib, 1) * 100), 'norm', GENES)
        data_handling.dump_omicsgraph(og, os.path.join(gdir, f'graph_{g}.hdf5'))
    return gdir

def all_baselines():
    """name -> unfitted baseline, small settings
    """
    sub = lambda: baselines.SubgraphLinear('norm', n_hops=2, n_subgraphs=15, test_draws=3, C=0.1, random_state=0)
    return {"prior": baselines.Prior('norm'), "pseudobulk_mean": baselines.Pseudobulk('norm', C=0.1),
            "pseudobulk_counts": baselines.CountPseudobulk('non_normalized', C=0.1), "subgraph_mean": sub(),
            "subgraph_mean_shuffled": baselines.ShuffledCells(sub(), shuffle_seed=0),
            "cell_mil": baselines.CellMIL('norm', max_cells_per_graph=100, C=0.1),
            "attention_mil": baselines.AttentionMIL('norm', n_epochs=3, hidden=8, attention_dim=4),
            "composition": baselines.ClusterComposition('norm', n_clusters=4, C=0.1),
            "cellular_neighborhoods": baselines.CellularNeighborhoods('norm', n_cell_clusters=4, n_neighborhoods=3, C=0.1)}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keep", type=str, default=None, help="Work in this directory (kept) instead of a temporary one")
    opts = parser.parse_args()
    root = opts.keep or tempfile.mkdtemp(prefix='sorbet_baselines_smoke_')
    os.makedirs(root, exist_ok=True)
    print(f'Baselines smoke test in {root} (subprocesses: {" ".join(PY)})')
    gdir = make_data(root)
    ldir = os.path.join(root, 'learning')
    graphs = baselines.load_graphs(gdir)
    gids = sorted(graphs)
    y_all = np.array([int(np.ravel(graphs[g].graph_label)[0]) for g in gids])
    train, test = [g for i, g in enumerate(gids) if i % 4], [g for i, g in enumerate(gids) if i % 4 == 0]

    def driver():
        run(['1_0_setup_model.py', gdir, ldir, '--n_folds', '3', '--n_repeats', '2', '--seed', '0'], os.path.join(root, 'setup.log'))
        run(['1_2_fit_generic_baselines.py', gdir, ldir, 'norm', '--C', '0.1', '--counts', '--n_hops', '2', '--n_subgraphs_per_graph', '15',
             '--test_draws', '3', '--mil_epochs', '3', '--n_clusters', '4', '--n_cell_clusters', '4', '--n_neighborhoods', '3'],
            os.path.join(root, 'fit.log'))
        names = ["prior", "pseudobulk_mean", "pseudobulk_counts", "subgraph_mean", "subgraph_mean_shuffled", "cell_mil", "attention_mil",
                 "composition", "cellular_neighborhoods"]
        runs = {n: f'bl_{n}_norm' + ('' if n in ('prior', 'attention_mil') else '_C0.1') for n in names}
        for n, r in runs.items():
            for rd in sorted(glob.glob(os.path.join(ldir, 'repeat_*'))):
                files = sorted(glob.glob(os.path.join(rd, 'perf', r, 'split_*.json')))
                assert len(files) == 3, f'{r} {os.path.basename(rd)}: {len(files)} split files'
                ids, probs = [], []
                for f in files:
                    d = json.load(open(f))[0]; ids += d[0]; probs += d[2]
                assert sorted(ids) == gids, f'{r}: graphs not tested exactly once per repeat'
                assert all(0 <= p <= 1 for p in probs), f'{r}: probabilities outside [0, 1]'
                tr = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(rd, 'perf', r, 'train_*.json')))]
                assert len(tr) == 3 and all(t["train_data_loss"] >= 0 for t in tr), f'{r} {os.path.basename(rd)}: train files'
                np_ = {t["n_parameters"] for t in tr}
                if n == 'prior': assert np_ == {None}, np_
                if n == 'pseudobulk_mean': assert np_ == {len(GENES) + 1}, np_
                if n != 'prior': assert all(t["n_parameters"] and t["train_auroc"] is not None for t in tr), f'{r}: {tr[0]}'
        sfp = os.path.join(ldir, 'bl_summary_norm.json')
        assert set(json.load(open(sfp))) == set(runs.values()), sorted(json.load(open(sfp)))
        run(['1_2_fit_generic_baselines.py', gdir, ldir, 'norm', '--C', '0.1', '--baselines', 'prior'], os.path.join(root, 'fit_partial.log'))
        assert set(json.load(open(sfp))) == set(runs.values()), 'a partial refit dropped summary entries'
        r = run(['1_2_fit_generic_baselines.py', gdir, ldir, 'norm', '--C', '0.1', '--baselines', 'pseudobulk_counts', '--count_key', 'norm'],
                os.path.join(root, 'fit_bad_counts.log'), expect_ok=False)
        assert r.returncode != 0 and 'not raw counts' in (r.stdout + r.stderr), 'pseudobulk_counts accepted a non-count key'
        return f'{len(runs)} baselines x 2 repeats x 3 folds, train files; summary kept on a partial refit; non-count key refused'
    check('driver (1_0, 1_2)', driver)

    def pseudobulk():
        m = baselines.Pseudobulk('norm'); s = m._samples([graphs[g] for g in gids])
        ref = np.vstack([graphs[g].get_node_data('norm')[1].mean(0) for g in gids])
        assert np.allclose(m.features(s), ref), 'Pseudobulk != the per-graph means'
        c = baselines.CountPseudobulk(); sc = c._samples([graphs[g] for g in gids])
        names, X0 = graphs[gids[0]].get_node_data('non_normalized')
        keep = [i for i, n in enumerate(names) if n != 'NegPrb1']
        S = np.vstack([graphs[g].get_node_data('non_normalized')[1][:, keep].sum(0) for g in gids])
        assert np.allclose(c.features(sc), np.log2((S + 0.5) / (S.sum(1, keepdims=True) + 1) * 1e6)), 'CountPseudobulk != log2 CPM'
        assert sc[0].x.shape[1] == len(GENES), f'control probe kept: {sc[0].x.shape[1]} columns'
        return 'means; log2 CPM without the control probe'
    check('pseudobulk features', pseudobulk)

    def subgraph():
        og = graphs[gids[0]]; m = baselines.SubgraphLinear('norm', n_hops=2, n_subgraphs=15, test_draws=3)
        s = m._samples([og])[0]
        anchors = m.anchors(s, 1, stream=1)
        B = khop_balls(s, anchors, 2, adjacency(s))
        vid = {v: i for i, v in enumerate(og.vertices)}
        for r, a in enumerate(anchors[:5]):
            ref = {vid[v] for v in og.get_khop_neighborhood(og.vertices[a], 2)} | {int(a)}
            assert set(B.indices[B.indptr[r]:B.indptr[r + 1]].tolist()) == ref, f'anchor {a}: ball != OmicsGraph 2-hop neighborhood'
        X = og.get_node_data('norm')[1]
        assert np.allclose(pool_rows(X, B, ["mean"]), np.vstack([X[B.indices[B.indptr[r]:B.indptr[r + 1]]].mean(0) for r in range(len(anchors))]))
        s_rev = m._samples([graphs[g] for g in gids[::-1]])[-1] # the same graph, last in another order
        assert np.array_equal(m.anchors(s_rev, 1, stream=1), anchors), 'anchors depend on the graph order'
        m.fit([graphs[g] for g in train])
        inst = m.predict_instances([graphs[g] for g in test])
        assert np.allclose(m.predict_proba([graphs[g] for g in test])[:, 1], [p.mean() for _, p in inst]), 'prediction != mean subgraph probability'
        return 'balls = OmicsGraph k-hop neighborhoods; mean pooling; order-independent anchors; mean of subgraph probabilities'
    check('subgraph baseline', subgraph)

    def shuffled():
        sh = baselines.ShuffledCells(baselines.Pseudobulk('norm'), shuffle_seed=0)
        s = sh._samples([graphs[gids[0]]])
        a, b = sh._shuffle(s)[0].x, sh._shuffle(s)[0].x
        assert np.array_equal(a, b), 'the shuffle differs between calls'
        assert np.allclose(np.sort(a, 0), np.sort(s[0].x, 0)) and not np.array_equal(a, s[0].x), 'not a row permutation'
        p1 = sh.fit([graphs[g] for g in train]).predict_proba([graphs[g] for g in test])[:, 1]
        p0 = baselines.Pseudobulk('norm').fit([graphs[g] for g in train]).predict_proba([graphs[g] for g in test])[:, 1]
        assert np.allclose(p0, p1), 'a shuffle changed the (permutation-invariant) pseudobulk'
        return 'fixed row permutation; pseudobulk invariant'
    check('shuffled cells', shuffled)

    def cell_mil():
        m = baselines.CellMIL('norm', max_cells_per_graph=100).fit([graphs[g] for g in train])
        ref = [m.model_.predict_proba(graphs[g].get_node_data('norm')[1])[:, 1].mean() for g in test]
        assert np.allclose(m.predict_proba([graphs[g] for g in test])[:, 1], ref), 'prediction != mean cell probability'
        n_fit = int(m.model_[0].n_samples_seen_) # the scaler saw exactly the training cells
        assert n_fit <= 100 * len(train), f'{n_fit} training cells > {100 * len(train)}'
        return f'mean cell probability; {n_fit} training cells'
    check('cell MIL', cell_mil)

    def composition():
        m = baselines.ClusterComposition('norm', n_clusters=4).fit([graphs[g] for g in train])
        F = m.features(m._samples([graphs[g] for g in test]))
        assert F.shape == (len(test), 4) and np.allclose(F.sum(1), 1), 'cluster fractions do not sum to 1'
        cn = baselines.CellularNeighborhoods('norm', n_cell_clusters=4, n_neighborhoods=3).fit([graphs[g] for g in train])
        s = cn._samples([graphs[test[0]]])[0]
        W = cn.windows(s)
        assert np.allclose(W.sum(1), 1), 'window fractions do not sum to 1'
        B = khop_balls(s, np.arange(s.n_cells), 1)
        onehot = np.eye(4)[cn.clusters_.predict(s.x)]
        i = 7; cells = B.indices[B.indptr[i]:B.indptr[i + 1]]
        assert np.allclose(W[i], onehot[cells].mean(0)), 'window != the 1-hop ball composition'
        assert np.allclose(_fractions(cn.neighborhoods_.predict(W), 3), cn.features([s])[0])
        return 'fractions sum to 1; windows = 1-hop balls'
    check('composition baselines', composition)

    def prior():
        m = baselines.Prior('norm').fit([graphs[g] for g in train])
        yt = np.array([int(np.ravel(graphs[g].graph_label)[0]) for g in train])
        assert np.allclose(m.predict_proba([graphs[g] for g in test])[:, 1], yt.mean())
        return f'training rate {yt.mean():.2f}'
    check('prior', prior)

    def test_graph_independence():
        bad = []
        for name, b in all_baselines().items():
            m = b.fit([graphs[g] for g in train])
            full = m.predict_proba([graphs[g] for g in test])[:, 1]
            alone = np.array([m.predict_proba([graphs[g]])[0, 1] for g in test])
            again = all_baselines()[name].fit([graphs[g] for g in train]).predict_proba([graphs[g] for g in test])[:, 1]
            if not np.allclose(full, alone, atol=1e-6): bad.append(f'{name}: depends on the other test graphs')
            if not np.allclose(full, again, atol=1e-6): bad.append(f'{name}: refit differs')
        assert not bad, '; '.join(bad)
        return f'{len(all_baselines())} baselines: per-graph predictions, deterministic refits'
    check('test-graph independence and determinism', test_graph_independence)

    def clinical_biomarkers():
        import importlib.util as iu
        sp = iu.spec_from_file_location('cb', os.path.join(HERE, '1_4_clinical_biomarker.py'))
        cb = iu.module_from_spec(sp); sp.loader.exec_module(cb)
        rng = np.random.default_rng(5)
        vals = {g: rng.normal(1.0 * (i % 2), 1, int(rng.integers(50, 150))) for i, g in enumerate(gids)}
        moved = {**vals, **{g: vals[g] + 50 for g in test}} # test graphs' cells shifted far beyond the others
        # _frac fitted on every graph = the pooled Otsu threshold (the rows before the refit per fold)
        frac_all, t_all = cb.fit_frac(vals, gids)
        t_pooled = cb.otsu(np.concatenate(list(vals.values())))
        assert t_all == t_pooled and all(frac_all[g] == float(np.mean(vals[g] > t_pooled)) for g in gids)
        # fitted on the training graphs: the test graphs' cells move neither the threshold nor the training scores
        (a, ta), (b, tb) = cb.fit_frac(vals, train), cb.fit_frac(moved, train)
        assert ta == tb and all(a[g] == b[g] for g in train), 'the test graphs moved the training threshold'
        assert cb.fit_frac(moved, gids)[1] != ta, 'the pooled threshold should move with the test cells (the step removed)'
        # signatures: fitted on every graph = the gene z-scores across all graphs; on the training graphs, test-independent
        X = {g: rng.normal(0, 1, 5) * np.arange(1, 6) for g in gids}
        Xm = {**X, **{g: X[g] + 10 for g in test}}
        F = np.array([X[g] for g in gids]); Z = (F - F.mean(0)) / F.std(0)
        s_all, _ = cb.fit_signature(X, gids)
        assert np.allclose([s_all[g] for g in gids], Z.mean(1), atol=1e-12)
        (sa, _), (sb, _) = cb.fit_signature(X, train), cb.fit_signature(Xm, train)
        assert all(abs(sa[g] - sb[g]) < 1e-12 for g in train), 'the test graphs moved the signature z-scores'
        # run_splits: refit per fold; shifting one test graph's cells changes no other prediction of its fold
        labels = dict(zip(gids, y_all.tolist()))
        sc = cb.RefitScore(vals, cb.fit_frac, 'Otsu threshold')
        cb.run_splits(sc, labels, ldir, 'cb_smoke', None)
        split = json.load(open(os.path.join(ldir, 'repeat_0', 'data_split.json')))
        n_folds = sum(len(json.load(open(os.path.join(rd, 'data_split.json')))) for rd in glob.glob(os.path.join(ldir, 'repeat_*')))
        assert len(sc.steps) == n_folds and len(set(sc.steps)) > 1, f'{len(sc.steps)} fits for {n_folds} folds: {sc.steps}'
        g = split[0][2][0]
        sc2 = cb.RefitScore({**vals, g: vals[g] + 50}, cb.fit_frac, 'Otsu threshold')
        cb.run_splits(sc2, labels, ldir, 'cb_smoke_moved', [0])
        read = lambda r: dict(zip(*[json.load(open(os.path.join(ldir, 'repeat_0', 'perf', r, 'split_0.json')))[0][i] for i in (0, 2)]))
        p1, p2 = read('cb_smoke'), read('cb_smoke_moved')
        assert set(p1) == set(split[0][2]) and all(abs(p1[h] - p2[h]) < 1e-12 for h in p1 if h != g), 'a test graph moved its fold\'s other predictions'
        # the run's record (args.json) and the reports' guard (1_3 check_clinical_runs): the current runs pass; a run
        # without the record (an earlier version of the code), with a learned direction, or left with an earlier fit's
        # folds does not. A rerun removes the fold files of the earlier fit
        s3 = iu.spec_from_file_location('summarize', os.path.join(HERE, '1_3_summarize_ablation.py'))
        sm = iu.module_from_spec(s3); s3.loader.exec_module(sm)
        perf0 = os.path.join(ldir, 'repeat_0', 'perf', 'cb_smoke')
        rec = json.load(open(os.path.join(perf0, 'args.json')))
        assert rec["method"] == "clinical_biomarker" and rec["direction"] == "fixed" and rec["cohort_step"] == "fold", rec
        data = sm.collect(ldir, 'cb_smoke', None, 0.5)
        sm.check_clinical_runs('cb_smoke', data)
        def rejected(d, why):
            try: sm.check_clinical_runs('cb_smoke', d)
            except AssertionError: return
            raise RuntimeError(f'check_clinical_runs accepted {why}')
        rejected({k: {**v, "settings": None} for k, v in data.items()}, 'runs without args.json')
        cb.run_splits(sc, labels, ldir, 'cb_smoke_learned', [0], 'learned')
        rejected(sm.collect(ldir, 'cb_smoke_learned', None, 0.5, repeats=[0]), 'a learned direction')
        stale = os.path.join(perf0, 'split_99.json'); open(stale, 'w').write('[]')
        cb.run_splits(sc, labels, ldir, 'cb_smoke', [0])
        assert not os.path.exists(stale) and os.path.exists(os.path.join(perf0, 'split_0.json')), 'a rerun kept a fold file of the earlier fit'
        # An eligible clinical subset may have an empty fold. Its completion must be explicit.
        empty_test = set(json.load(open(os.path.join(ldir, 'repeat_0', 'data_split.json')))[0][-1])
        subset = {g: float(np.mean(v)) for g, v in vals.items() if g not in empty_test}
        cb.run_splits(subset, labels, ldir, 'cb_subset', [0])
        result = sm.collect(ldir, 'cb_subset', None, 0.5, repeats=[0])
        assert set(result[None, 0]['oof']) == set(subset)
        empty_file = os.path.join(ldir, 'repeat_0', 'perf', 'cb_subset', 'split_0.json')
        assert json.load(open(empty_file))[0][0] == []
        os.remove(empty_file)
        try: sm.collect(ldir, 'cb_subset', None, 0.5, repeats=[0])
        except AssertionError as e: assert 'no split file' in str(e)
        else: raise AssertionError('missing clinical fold passed as an eligible empty fold')
        # a fixed score (the _mean rows) passes through unchanged
        fixed = {h: float(np.mean(v)) for h, v in vals.items()}
        assert cb.score_on(fixed, train) is fixed and cb.score_graphs(fixed) == gids
        return f'Otsu threshold and signature z-scores refit on the training graphs ({n_folds} folds; thresholds {min(sc.steps):.2f}-{max(sc.steps):.2f})'
    if RESULTS and RESULTS[0][1]: check('clinical biomarkers (1_4: fold-wise refit)', clinical_biomarkers)

    def signal():
        out = {}
        for name in ("prior", "pseudobulk_mean"):
            run_dir = f'bl_{name}_norm' + ('' if name == 'prior' else '_C0.1')
            y, p = [], []
            for f in glob.glob(os.path.join(ldir, 'repeat_0', 'perf', run_dir, 'split_*.json')):
                d = json.load(open(f))[0]; y += d[1]; p += d[2]
            out[name] = roc_auc_score(y, p)
        assert out["pseudobulk_mean"] > 0.8 and abs(out["prior"] - 0.5) < 1e-9, out
        return ', '.join(f'{k} pooled AUROC {v:.2f}' for k, v in out.items())
    if RESULTS and RESULTS[0][1]: check('signal (pooled AUROC, repeat 0)', signal)

    n_fail = sum(not ok for _, ok in RESULTS)
    print(f'\n{len(RESULTS) - n_fail} / {len(RESULTS)} checks passed' + (f'; FAILED: {", ".join(n for n, ok in RESULTS if not ok)}' if n_fail else '') +
          f'; logs in {root}')
    sys.exit(1 if n_fail else 0)
