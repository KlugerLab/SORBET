"""Smoke test of the patch models (SORBET.learning SGCSorbet, KernelSorbet, their fast versions, ConvSorbet,
SGCProjSorbet) on synthetic
graphs: no data files, a few minutes on a CPU or a GPU. Prints PASS / FAIL per check; exits 1 if any check fails.

Checks:
    columns     the fixed cell columns against dense references: neighbour-mean hops (isolated cells keep their value),
                sgconv against torch_geometric's SGConv, the PPR block, max / min / std aggregators, kernel means
    slow==fast  SGCSorbet vs SGCSorbetFast and KernelSorbet vs KernelSorbetFast: trained parameters and predictions;
                state dicts load across the pairs; a cache refuses a model of another configuration
    conv        ConvSorbet with no layers == SGCSorbet with no hops; every conv type (sage, gcn, gin, gat, gatv2) trains
                with epoch selection and gives probabilities in [0, 1]
    sgcproj     SGCProjSorbet's columns = [X | S X T_1 | S^2 X T_2] and, project_input, [X T_0 | ...] (dense reference); with frozen identity
                projections it is SGCSorbet (the same test probabilities); it trains with epoch selection
    crossfit    fit_sgc_crossfit for each model: valid outputs, the calibration, the selected epochs
    learning    on graphs whose label is carried by the neighbourhoods (label-1 graphs: marker 0 high in cells whose
                neighbours have marker 1 high, both marginals unchanged), the SGC model's held-out AUROC is high and
                its graph-derived columns matter (f > a); with permuted labels (within the test folds) it is not high
    features    --features geometry / types: the cell inputs that replace the profiles
    null labels the label-permutation null (fold_permuted_labels): every test fold keeps its class counts; relabelling
                the dataset and a filled statistics cache in place (set_labels) fits as a fresh cache on the new labels
On a GPU, slow == fast is checked to a looser tolerance (CUDA scatter / index_add are not deterministic).

Usage (from the repository root): python3 scripts/smoke_test_patch_models.py [--device cpu|cuda] [--quick]
"""
import os, sys, time, argparse
import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score
from torch_geometric.data import Data

import SORBET.learning as learning
from SORBET.learning.models.sorbet_sgc import propagate
from SORBET.learning.models.sorbet_kernel import kernel_columns

RESULTS = list()

def check(name, fn):
    t0 = time.time()
    try:
        msg = fn()
        RESULTS.append((name, True))
        print(f'PASS  {name}' + (f': {msg}' if msg else '') + f' ({time.time() - t0:.1f}s)')
    except Exception as e:
        RESULTS.append((name, False))
        print(f'FAIL  {name}: {type(e).__name__}: {e}')

def synthetic(n_graphs, seed, signal=1.5, n_markers=6, isolated=True):
    """Graphs of 200-320 cells on a 300 x 300 um square, kNN-6 edges; label-1 graphs: marker 0 raised in cells whose
    neighbours (mean) have marker 1 above 0.5 (a neighbourhood signal)"""
    rng = np.random.default_rng(seed)
    graphs, coords, anchors = dict(), dict(), dict()
    for g in range(n_graphs):
        n, y = int(rng.integers(200, 320)), g % 2
        c = rng.uniform(0, 300, (n, 2))
        if isolated and g == 0: c[0] = [5000, 5000] # far from every cell (no kernel neighbours)
        x = rng.normal(size=(n, n_markers))
        _, nb = cKDTree(c).query(c, 7)
        e = np.stack([np.repeat(np.arange(n), 6), nb[:, 1:].ravel()])
        e = np.unique(np.concatenate([e, e[::-1]], 1), axis=1)
        if isolated and g == 0: e = e[:, (e[0] != 0) & (e[1] != 0)] # and no graph neighbours
        if y == 1:
            nm = np.array([x[nb[i, 1:], 1].mean() for i in range(n)])
            x[nm > 0.5, 0] += signal
        gf = f'g{g:02d}.pt'
        graphs[gf] = Data(x=torch.tensor(x, dtype=torch.float), edge_index=torch.tensor(e, dtype=torch.long), y=torch.tensor([y]))
        coords[gf], anchors[gf] = c, np.exp(0.5 * x[:, 2])
    ds = learning.HierarchicalGraphs(graphs, coords, [80, 320], anchors, 0.2, bank_size=6)
    return ds, sorted(graphs)

def youden_files(sm, sp: dict, inner: dict):
    """The inner out-of-fold files as collect reads them (1_3_summarize_ablation.py) and 1_6's check of their source:
    a run with every file is inner; with some, partial (kept through pair / restrict); a file holding a test graph of its
    split, or a graph outside the fold's train + val, stops collect; 1_6 stops on a reference row that is not inner
    """
    import json, tempfile, shutil, importlib.util as iu
    from SORBET.baselines.evaluation import write_perf
    tmp = tempfile.mkdtemp(prefix='sorbet_youden_')
    try:
        record = [[['e', 'f'], ['g', 'h'], ['a', 'b', 'c', 'd']], [['a', 'b'], ['c', 'd'], ['e', 'f', 'g', 'h']]]
        oof = {0: (['e', 'f', 'g', 'h'], *inner[0]), 1: (['a', 'c', 'b', 'd'], np.tile(inner[1][0], 2), np.tile(inner[1][1], 2))}
        def make(name, files):
            rd = os.path.join(tmp, name, 'repeat_0'); perf = os.path.join(rd, 'perf', 'abl_t_ref_f_s0_C0.1')
            os.makedirs(perf)
            json.dump(record, open(os.path.join(rd, 'data_split.json'), 'w'))
            for directory in (perf, perf.replace('_f_s', '_a_s')):
                os.makedirs(directory, exist_ok=True)
                json.dump({"learning_dirpath": rd}, open(os.path.join(directory, 'args.json'), 'w'))
                for k, (ids, y, p) in sp.items():
                    write_perf(directory, k, [f'{g}.pt' for g in ids], y.tolist(), p.tolist())
            for k, (ids, y, p) in files.items():
                json.dump([[f'{g}.pt' for g in ids], np.asarray(y).tolist(), np.asarray(p).tolist()], open(os.path.join(perf, f'oof_{k}.json'), 'w'))
            return os.path.join(tmp, name)
        collect = lambda L: sm.collect(L, 'abl_t_ref_f_s{seed}_C0.1', None, 0.5)
        full, part = collect(make('full', oof)), collect(make('partial', {0: oof[0]}))
        assert full[(0, 0)]['yj_source'] == 'inner' and sm.yj_fallback(full) == [], full[(0, 0)]['yj_source']
        assert part[(0, 0)]['yj_source'] == 'partial' and [t[2] for t in sm.yj_fallback(part)] == ['partial']
        keep = {0: {'a', 'b', 'c', 'e', 'f', 'g', 'h'}} # pair / restrict on fewer graphs: the source is kept
        # a run with a reweighted read-out: its oof files (fitted values, left by an earlier version of the code) are not read
        rw_dir = make('reweighted', oof)
        for kind in ('f', 'a'):
            json.dump({"learning_dirpath": rw_dir, "reweight": "gated"}, open(os.path.join(rw_dir, 'repeat_0', 'perf', f'abl_t_ref_{kind}_s0_C0.1', 'args.json'), 'w'))
        rw = collect(rw_dir)
        assert rw[(0, 0)]['yj_source'] == 'reweighted' and rw[(0, 0)]['yj_threshold'] == part[(0, 0)]['yj_threshold'] != full[(0, 0)]['yj_threshold']
        assert sm.yj_fallback(rw) == [] and sm.yj_source(rw) == 'reweighted' and sm.restrict(rw, keep, 0.5)[(0, 0)]['yj_source'] == 'reweighted'
        assert sm.restrict(part, keep, 0.5)[(0, 0)]['yj_source'] == 'partial' and sm.restrict(full, keep, 0.5)[(0, 0)]['yj_source'] == 'inner'
        for name, bad, why in [('leak', {**oof, 0: (['a', 'f', 'g', 'h'], *inner[0])}, 'test graphs of split 0'),
                               ('other', {**oof, 1: (['a', 'z'], *inner[1])}, 'outside the train + val')]:
            try: collect(make(name, bad)); raise RuntimeError(f'collect accepted an oof file with {why}')
            except AssertionError as e: assert why in str(e), e
        incomplete = dict(oof)
        incomplete[0] = tuple(np.asarray(values)[:-1] for values in oof[0])
        incomplete[0] = (incomplete[0][0].tolist(), *incomplete[0][1:])
        try: collect(make('missing_patient', incomplete))
        except AssertionError as e: assert 'cover the fitted training patients' in str(e)
        else: raise AssertionError('partial training patient coverage was labeled inner')
        r6 = iu.module_from_spec(s6 := iu.spec_from_file_location('rep', os.path.join(os.path.dirname(os.path.abspath(__file__)), '1_6_report_performance.py')))
        s6.loader.exec_module(r6)
        r6.check_youden_source('SORBET', 'reference', full)
        r6.check_youden_source('CellCnn', 'published', part) # published methods have no inner files: no check
        try: r6.check_youden_source('SORBET', 'reference', part); raise RuntimeError('1_6 reported a reference row without inner files')
        except SystemExit as e: assert 'not from the inner out-of-fold files in 1 of 1 runs' in str(e), e
        r6.check_youden_source('SORBET', 'reference', part, allow_fallback=True) # warns
        r6.check_youden_source('Permuted labels', 'null', part) # warns
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

def readout_parameter_count():
    """1_9_overfitting.readout_parameters against the buffers of real models: the gated read-out's count from the
    run's options and its trainable parameters equals the sizes of rw_V, rw_bV, rw_U, rw_bU and rw_w (learned and
    fixed mixture, sgc and kern-like option sets); the three cohorts' reference counts; a count that does not divide
    """
    import importlib.util as iu
    from SORBET.learning.models.sorbet_sgc import SGCSorbet
    spec = iu.spec_from_file_location('overfitting', os.path.join(os.path.dirname(os.path.abspath(__file__)), '1_9_overfitting.py'))
    of = iu.module_from_spec(spec); spec.loader.exec_module(of)
    for stats, fixed, hidden, hops in ((["max", "mean", "q90", "q75"], False, 8, 2), (["mean", "max"], False, 4, 1), (["max", "mean", "q90", "q75"], True, 8, 2)):
        m = SGCSorbet(7, hops=hops, stats=stats, learn_mixture=not fixed, reweight="gated", reweight_hidden=hidden)
        n = sum(p.numel() for p in m.parameters() if p.requires_grad)
        buffers = sum(b.numel() for name, b in m.named_buffers() if name in ("rw_V", "rw_bV", "rw_U", "rw_bU", "rw_w"))
        got = of.readout_parameters({"model": "sgc", "reweight": "gated", "reweight_hidden": hidden, "stats": stats, "fixed_mixture": fixed}, n)
        assert got == buffers > 0, (stats, fixed, hidden, n, got, buffers)
    gated = {"model": "sgc", "reweight": "gated", "reweight_hidden": 8, "stats": ["max", "mean", "q90", "q75"], "fixed_mixture": False}
    for n, total in ((436, 1852), (14401, 60505), (841, 3553)): # IMC, CosMx, CODEX reference models (F 87, 2880, 168)
        assert n + of.readout_parameters(gated, n) == total, (n, of.readout_parameters(gated, n))
    assert of.readout_parameters({**gated, "reweight": "softmax"}, 436) == 1 and of.readout_parameters({**gated, "reweight": "none"}, 436) == 0
    try: of.readout_parameters(gated, 437); raise RuntimeError('a count that is not 1 + 5 F was accepted')
    except AssertionError: pass

def fold_guard(sm):
    """1_3_summarize_ablation.check_folds: a run must hold a complete, consistent set of folds of its repeat's splits
    (every fold, unique graphs, finite probabilities, no graph of another fold), and its ablated run the same graphs
    and labels fold by fold; a reference with missing patients fails; SORBET_SKIP_FOLD_CHECK=1 (only 1) skips
    """
    import json, tempfile, shutil, os as _os
    from SORBET.baselines.evaluation import write_perf
    tmp = tempfile.mkdtemp(prefix='sorbet_folds_')
    try:
        record = [[['c', 'd', 'e', 'f'], [], ['a', 'b']], [['a', 'b', 'e', 'f'], [], ['c', 'd']], [['a', 'b', 'c', 'd'], [], ['e', 'f']]]
        good = {0: (['a', 'b'], [1, 0], [0.9, 0.2]), 1: (['c', 'd'], [1, 0], [0.7, 0.4]), 2: (['e', 'f'], [0, 1], [0.3, 0.6])}
        n = [0]
        def make(folds, ablated=None):
            n[0] += 1
            rd = _os.path.join(tmp, f'case{n[0]}', 'repeat_0'); perf = _os.path.join(rd, 'perf')
            _os.makedirs(perf); json.dump(record, open(_os.path.join(rd, 'data_split.json'), 'w'))
            for name, sp in (('abl_t_ref_f_s0_C0.1', folds), ('abl_t_ref_a_s0_C0.1', folds if ablated is None else ablated)):
                if sp is None: continue
                _os.makedirs(_os.path.join(perf, name))
                json.dump({"learning_dirpath": rd}, open(_os.path.join(perf, name, 'args.json'), 'w'))
                for k, (ids, y, pr) in sp.items(): write_perf(_os.path.join(perf, name), k, [f'{g}.pt' for g in ids], y, pr)
            return _os.path.join(tmp, f'case{n[0]}')
        collect = lambda L: sm.collect(L, 'abl_t_ref_f_s{seed}_C0.1', None, 0.5)
        def stops(L, why):
            try: collect(L)
            except AssertionError as e:
                assert why in str(e), f'{why!r} not in the message: {e}'; return
            raise RuntimeError(f'accepted a run with {why}')
        assert len(collect(make(good, good))) == 1
        stops(make({k: (v[0][:1], v[1][:1], v[2][:1]) for k, v in good.items()}), 'missing patients')
        whole = make(good)
        for plan in (dict(seeds=[0, 1]), dict(seeds=None, repeats=[0, 1])):
            try: sm.collect(whole, 'abl_t_ref_f_s{seed}_C0.1', threshold=0.5, **plan)
            except AssertionError as e: assert 'missing requested' in str(e)
            else: raise AssertionError(f'incomplete run grid accepted: {plan}')
        missing = make(good)
        shutil.rmtree(_os.path.join(missing, 'repeat_0', 'perf', 'abl_t_ref_a_s0_C0.1'))
        stops(missing, 'missing ablated companion')
        invalid = make(good)
        path = _os.path.join(invalid, 'repeat_0', 'perf', 'abl_t_ref_f_s0_C0.1', 'split_0.json')
        rows = json.load(open(path)); rows[0][1][0] = 0.2; json.dump(rows, open(path, 'w'))
        stops(invalid, 'labels must be binary')
        stops(make({**good, 0: (['a', 'b'], [1, 0], [-0.1, 1.1])}), 'probabilities must be finite')
        missing = make(good)
        _os.remove(_os.path.join(missing, 'repeat_0', 'data_split.json'))
        stops(missing, 'missing split manifest')
        stops(make({0: good[0], 1: good[1]}), 'no split file for fold(s) [2]') # an interrupted fit
        stops(make({**good, 3: good[0]}), 'split files [3]') # a run of other splits
        stops(make({**good, 0: (['a', 'b', 'b'], [1, 0, 0], [0.9, 0.2, 0.1])}), 'more than once')
        stops(make({**good, 0: (['a', 'c'], [1, 0], [0.9, 0.2])}), 'outside fold 0')
        stops(make(good, {**good, 0: (['a'], [1], [0.5])}), 'missing patients') # the ablated run on other graphs
        stops(make(good, {0: good[0], 1: good[1]}), 'no split file for fold(s) [2]') # the ablated run incomplete
        bad = make({0: good[0], 1: good[1]})
        for value, skipped in (('1', True), ('0', False)):
            _os.environ['SORBET_SKIP_FOLD_CHECK'] = value
            try:
                if skipped: assert len(collect(bad)) == 1
                else: stops(bad, 'no split file for fold(s) [2]')
            finally: del _os.environ['SORBET_SKIP_FOLD_CHECK']
    finally: shutil.rmtree(tmp)

def guarded_settings(sm):
    """1_3_summarize_ablation.check_guarded_settings: a row may differ from the reference in standardize / correct only
    when defined to (std_all, correct), and must then; runs of one row must agree in both; runs without settings are not
    checked, nor are the external runners' (HEIST, NePSTA). read_settings: a run recorded before --standardize existed
    counts as standardize all (LEGACY_SETTINGS)
    """
    import json, tempfile, shutil
    st = lambda std='train', cor=None: {"standardize": json.dumps(std), "correct": json.dumps(cor), "hops": "2"}
    runs = lambda *ss: {(k, 0): {"settings": s} for k, s in enumerate(ss)}
    ref = runs(st(), st())
    def stops(label, row, why, reference=ref):
        try: sm.check_guarded_settings(label, row, reference); raise RuntimeError(f'{label}: accepted ({why})')
        except AssertionError as e: assert why in str(e), e
    sm.check_guarded_settings('hops1', runs({**st(), "hops": "1"}), ref) # other settings may differ
    sm.check_guarded_settings('std_all', runs(st('all'), st('all')), ref)
    sm.check_guarded_settings('correct', runs(st(cor='total')), ref)
    sm.check_guarded_settings('pseudobulk', {(None, 0): {"settings": None}}, ref) # baselines: no settings
    stops('hops1', runs(st('all')), 'standardize "all" against the reference\'s "train"') # fitted with the input z-score over all graphs
    stops('hops1', runs(st(cor='total')), 'correct "total" against') # fitted with the intensity correction
    stops('hops1', runs(st(), st('all')), 'its runs differ in standardize') # a partial refit
    stops('hops1', runs(st()), 'the reference runs differ in standardize', runs(st(), st('all')))
    stops('std_all', runs(st()), 'defined to change standardize') # the row's option did not take effect
    import os as _os
    _os.environ['SORBET_SKIP_SETTINGS_CHECK'] = '1'
    try: sm.check_guarded_settings('hops1', runs(st('all')), ref)
    finally: del _os.environ['SORBET_SKIP_SETTINGS_CHECK']
    _os.environ['SORBET_SKIP_SETTINGS_CHECK'] = '0' # only the value 1 switches the check off
    try: stops('hops1', runs(st('all')), 'standardize "all" against')
    finally: del _os.environ['SORBET_SKIP_SETTINGS_CHECK']
    # a model run (1_1's run name) without args.json: fitted before the settings were recorded, not passed over
    old = {"settings": None, "run_dir": "/x/repeat_0/perf/abl_t_hops1_f_s0_C0.1"}
    stops('hops1', {(0, 0): old}, 'model runs without args.json')
    stops('hops1', {**runs(st()), (9, 0): old}, 'model runs without args.json') # beside refitted ones
    stops('hops1', runs(st()), 'model runs without args.json', {**ref, (9, 0): {**old, "run_dir": "/x/repeat_0/perf/abl_t_ref_f_s9_C0.1"}})
    sm.check_guarded_settings('pseudobulk', {(None, 0): {"settings": None, "run_dir": "/x/repeat_0/perf/bl_pseudobulk_mean_key_C0.1"}}, ref) # not a 1_1 run
    tmp = tempfile.mkdtemp(prefix='sorbet_settings_')
    try:
        json.dump({"learning_dirpath": "L", "hops": 2}, open(_os.path.join(tmp, 'args.json'), 'w')) # no standardize key
        assert sm.read_settings(tmp)["standardize"] == json.dumps("all"), sm.read_settings(tmp).get("standardize")
        json.dump({"learning_dirpath": "L", "hops": 2, "standardize": "train"}, open(_os.path.join(tmp, 'args.json'), 'w'))
        assert sm.read_settings(tmp)["standardize"] == json.dumps("train")
        # the external runners (HEIST, NePSTA) write args.json with learning_dirpath and method: not 1_1 runs, so no
        # 1_1 defaults are filled in and the check passes them
        json.dump({"learning_dirpath": "L", "input": "asinh_c5_rq995", "method": "heist"}, open(_os.path.join(tmp, 'args.json'), 'w'))
        h = sm.read_settings(tmp)
        assert "standardize" not in h, h
        sm.check_guarded_settings('heist_nonmarker_all', {(0, 0): {"settings": h}}, ref)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

def max_diff(a, b):
    return max(float((x - y).abs().max()) for x, y in zip(a.state_dict().values(), b.state_dict().values()) if x.is_floating_point())

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--quick", action="store_true", help="Fewer epochs and graphs (the learning checks are skipped)")
    opts = parser.parse_args()
    device = torch.device(opts.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tol = 1e-5 if device.type == 'cpu' else 1e-3
    E = 20 if opts.quick else 40
    print(f'Smoke test of the patch models on {device} (slow == fast tolerance {tol:g}; {E} epochs)')
    ds, ids = synthetic(10, 0)
    tr, te = ids[:7], ids[7:]
    mu, sd = learning.input_standardization(ds)
    base = dict(in_channel=6, input_mean=mu, input_sd=sd)
    l2 = learning.l2_from_C(0.1, ds, tr)

    def columns():
        g = ds.graphs['g00.pt']; x, ei = g.x, g.edge_index
        N = x.size(0)
        A = torch.zeros(N, N).index_put_((ei[1], ei[0]), torch.ones(ei.size(1)), accumulate=True)
        deg = A.sum(1, keepdim=True)
        S = lambda h: torch.where(deg > 0, A @ h / deg.clamp(min=1), h)
        h = x
        for _ in range(10): h = 0.9 * S(h) + 0.1 * x
        nbr = [x[A[i] > 0] for i in range(N)]
        ref = torch.cat([x, S(x), S(S(x)), h, torch.stack([v.max(0).values if len(v) else x[i] for i, v in enumerate(nbr)]),
                         torch.stack([v.min(0).values if len(v) else x[i] for i, v in enumerate(nbr)]),
                         torch.stack([v.std(0, unbiased=False) if len(v) else torch.zeros(6) for v in nbr])], 1)
        got = propagate(x, ei, 2, 'mean', True, 0.1, 10, ['max', 'min', 'std'])
        assert torch.allclose(got, ref, atol=1e-3), f'fixed columns differ by {float((got - ref).abs().max()):.1e}'
        assert torch.equal(got[0, 6:18], torch.cat([x[0], x[0]])), 'isolated cell: hops must keep its value'
        from torch_geometric.nn import SGConv
        sg = SGConv(6, 6, K=2, bias=False); sg.lin.weight.data = torch.eye(6)
        assert torch.allclose(propagate(x, ei, 2, 'sgconv')[:, 12:], sg(x, ei), atol=1e-5), 'sgconv != SGConv'
        P = torch.tensor(ds.coords['g00.pt'])
        D2 = ((P[:, None] - P[None]) ** 2).sum(-1).double()
        cols = [x]
        for b in (10.0, 25.0):
            W = torch.exp(-D2 / (2 * b * b)) * (D2 <= 50.0 ** 2) * (1 - torch.eye(N, dtype=torch.double))
            tot = W.sum(1, keepdim=True)
            cols.append(torch.where(tot <= 0, x, (W / tot.clamp(min=1e-300)).float() @ x))
        k = kernel_columns(x, P, None, [10.0, 25.0], 50.0)
        assert torch.allclose(k, torch.cat(cols, 1), atol=1e-4), f'kernel columns differ by {float((k - torch.cat(cols, 1)).abs().max()):.1e}'
        return 'hops, sgconv, PPR, max / min / std, kernel means'
    check('columns', columns)

    def slow_fast(slow, fast, arch, positions=False):
        ds.with_positions = positions
        p = dict(base, l2_penalty=l2, **arch)
        torch.manual_seed(5)
        ms, ls = learning.train_hierarchical_model(slow, p, ds, tr, epochs=E, rng=np.random.default_rng(3), device=device)
        cache = learning.SGCStatisticsCache(ds, device)
        torch.manual_seed(5)
        mf, lf = learning.train_sgc_fast(fast, p, ds, tr, cache, epochs=E, rng=np.random.default_rng(3), device=device)
        d = max_diff(ms, mf)
        ps = learning.predict_hierarchical(ms, ds, te, 3, device=device)[2]
        pf = learning.predict_sgc_fast(mf, cache, te, 3)[2]
        dp = float(np.max(np.abs(np.array(ps) - np.array(pf))))
        assert d < tol and dp < tol, f'parameters differ by {d:.1e}, predictions by {dp:.1e}'
        m2 = slow(**p).to(device); m2.load_state_dict(mf.state_dict())
        p2 = learning.predict_hierarchical(m2, ds, te, 3, device=device)[2]
        assert np.allclose(p2, pf, atol=tol), 'a fast-trained state dict does not reproduce its predictions in the slow model'
        other = fast(**dict(p, stats=['mean', 'max']))
        try: cache.entry(other, tr[0], 0); raise AssertionError('the cache accepted a model of another configuration')
        except AssertionError as e:
            if 'accepted' in str(e): raise
        ds.with_positions = False
        return f'parameters {d:.1e}, predictions {dp:.1e}; state dicts interchangeable; cache checks the configuration'
    check('slow==fast sgc', lambda: slow_fast(learning.SGCSorbet, learning.SGCSorbetFast, dict(hops=2, ppr=True, aggregators=['max'])))
    check('slow==fast kern', lambda: slow_fast(learning.KernelSorbet, learning.KernelSorbetFast, dict(bandwidths=[10.0, 25.0]), positions=True))

    def conv_zero():
        p = dict(base, l2_penalty=l2)
        torch.manual_seed(3); a, _ = learning.train_hierarchical_model(learning.SGCSorbet, dict(p, hops=0), ds, tr, epochs=E, rng=np.random.default_rng(0), device=device)
        torch.manual_seed(3); b, _ = learning.train_hierarchical_model(learning.ConvSorbet, dict(p, layers=0, bn_momentum=0.1), ds, tr, epochs=E, rng=np.random.default_rng(0), device=device)
        pa, pb = (learning.predict_hierarchical(m, ds, te, 3, device=device)[2] for m in (a, b))
        assert np.allclose(pa, pb, atol=tol), f'differ by {np.max(np.abs(np.array(pa) - np.array(pb))):.1e}'
        return 'ConvSorbet(layers 0) == SGCSorbet(hops 0)'
    check('conv layers 0', conv_zero)

    def sgcproj_columns():
        g = ds.graphs[tr[0]]
        n = g.x.shape[0]; A = torch.zeros(n, n); A[g.edge_index[1], g.edge_index[0]] = 1
        deg = A.sum(1, keepdim=True); Sd = torch.where(deg > 0, A / deg.clamp(min=1), torch.eye(n))
        X = g.x.float()
        m = learning.SGCProjSorbet(6, hops=2, hidden=5, input_mean=[0.] * 6, input_sd=[1.] * 6) # own markers passed through
        ref = torch.cat([X, Sd @ X @ m.proj[0].weight.T, Sd @ Sd @ X @ m.proj[1].weight.T], 1)
        h = m.cell_columns(g.x, g.edge_index)
        assert h.shape == (n, 16) and torch.allclose(h, ref, atol=1e-5), 'columns differ from the dense reference [X | S X T_1 | S^2 X T_2]'
        assert int(m.graph_mask.sum()) == 10 and not m.graph_mask[:6].any(), 'graph-derived columns: S X T_1, S^2 X T_2'
        m = learning.SGCProjSorbet(6, hops=2, hidden=5, project_input=True, input_mean=[0.] * 6, input_sd=[1.] * 6)
        ref = torch.cat([X @ m.proj[0].weight.T, Sd @ X @ m.proj[1].weight.T, Sd @ Sd @ X @ m.proj[2].weight.T], 1)
        h = m.cell_columns(g.x, g.edge_index)
        assert h.shape == (n, 15) and torch.allclose(h, ref, atol=1e-5), 'project_input: columns differ from [X T_0 | S X T_1 | S^2 X T_2]'
        assert int(m.graph_mask.sum()) == 10 and not m.graph_mask[:5].any(), 'project_input: graph-derived columns'
        p = dict(base, l2_penalty=l2, bn_momentum=0.1)
        torch.manual_seed(3); a, _ = learning.train_hierarchical_model(learning.SGCSorbet, dict(p, hops=2), ds, tr, epochs=E, rng=np.random.default_rng(0), device=device)
        torch.manual_seed(3); b, _ = learning.train_hierarchical_model(learning.SGCProjSorbet, dict(p, hops=2, proj_init='identity', freeze_proj=True), ds, tr,
                epochs=E, rng=np.random.default_rng(0), device=device)
        pa, pb = (learning.predict_hierarchical(mm, ds, te, 3, device=device)[2] for mm in (a, b))
        assert np.allclose(pa, pb, atol=tol), f'frozen identity differs from SGCSorbet by {np.max(np.abs(np.array(pa) - np.array(pb))):.1e}'
        return 'columns = dense reference (own markers passed through, and projected); frozen identity projections == SGCSorbet'
    check('sgcproj', sgcproj_columns)

    def crossfit(cls, arch, positions=False, **kw):
        ds.with_positions = positions
        torch.manual_seed(0)
        out = learning.fit_sgc_crossfit(cls, dict(base, **arch), ds, tr, te, C=0.1, epochs=E, test_draws=2, rng=np.random.default_rng(1),
                device=device, **kw)
        ds.with_positions = False
        for gf in te:
            for k in 'fpa':
                v = out['test'][gf][k]
                assert 0 <= v <= 1 and np.isfinite(v), f'{gf} {k} = {v}'
        alpha, beta, scale, _ = out['calibration']
        assert alpha > 0 and scale > 0 and np.isfinite(beta), f'calibration {out["calibration"]}'
        assert len(out['patches'][0]) == len(out['patches'][2]) > 0 and set(out['train']) == set(tr) and out['folds']
        assert 0 < out['epochs'] <= E
        if kw.get('select_epochs'):
            assert out['selection'] and all(0 < b <= E for b in out['selection']['fold_best']), 'no selection record'
        return f'epochs {out["epochs"]}, calibration alpha {alpha:.2f}, test f ' + ' '.join(f'{out["test"][gf]["f"]:.2f}' for gf in te)
    check('crossfit sgc', lambda: crossfit(learning.SGCSorbetFast, dict(hops=2)))
    check('crossfit sgc slow', lambda: crossfit(learning.SGCSorbet, dict(hops=2)))
    check('crossfit kern', lambda: crossfit(learning.KernelSorbetFast, dict(bandwidths=[10.0, 25.0, 60.0]), positions=True))
    for conv, kw in (('sage', dict(aggr='meanmax')), ('gcn', {}), ('gin', {}), ('gat', dict(heads=4)), ('gatv2', dict(heads=2))):
        check(f'crossfit {conv}', lambda conv=conv, kw=kw: crossfit(learning.ConvSorbet, dict(conv=conv, hidden=8, **kw), select_epochs=True,
                eval_step=5, patience=3, conv_C=0.05))
    check('crossfit sgcproj', lambda: crossfit(learning.SGCProjSorbet, dict(hops=2, hidden=8), select_epochs=True, eval_step=5, patience=3, conv_C=0.05))
    for name, cls in (('SAGEPatchSorbet', learning.SAGEPatchSorbet), ('GATPatchSorbet', learning.GATPatchSorbet)):
        check(f'alias {name}', lambda cls=cls: (lambda m: f'conv {m.conv}, {m.F} columns')(cls(6, hidden=8)))

    def cache_fingerprint():
        import tempfile, glob as _glob
        d = tempfile.mkdtemp(prefix='bank_cache_')
        mk = lambda: learning.HierarchicalGraphs(ds.graphs, ds.coords, [80, 320], ds.anchor_weights, 0.2, bank_size=2, cache_dirpath=d)
        a = mk(); b0 = a.bank(ids[0]); n0 = len(_glob.glob(f'{d}/*.npz'))
        b = mk(); assert all(np.array_equal(x, y) for x, y in zip(b.bank(ids[0])[0], b0[0])) and len(_glob.glob(f'{d}/*.npz')) == n0, 'cached bank not reused'
        g = ds.graphs[ids[0]]
        other = Data(x=g.x, edge_index=g.edge_index[:, :-2], y=g.y) # the same path and settings, other edges
        c = learning.HierarchicalGraphs({**ds.graphs, ids[0]: other}, ds.coords, [80, 320], ds.anchor_weights, 0.2, bank_size=2, cache_dirpath=d)
        c.bank(ids[0])
        assert len(_glob.glob(f'{d}/*.npz')) == n0 + 1 and c.fingerprint(ids[0]) != a.fingerprint(ids[0]), 'changed graph reused the old cache'
        return 'same inputs reuse the cached bank; changed edges get their own'
    check('partition cache fingerprint', cache_fingerprint)

    def ablation_pieces():
        import importlib.util as iu
        from SORBET.learning.models.sorbet_sgc import weighted_quantile, readout_statistics
        rng = np.random.default_rng(4)
        def ref_q(x, w, n_real, q):
            """Reference weighted quantile (interpolated between the weight midpoints; Hazen's rule for equal weights).
            x: U x N x F with padding above every real value, w: U x N (0 on padding, rows sum to 1), n_real: U"""
            xs, order = torch.sort(x, dim=1)
            ws = torch.gather(w[:, :, None].expand_as(x), 1, order)
            cum = torch.cumsum(ws, 1) - 0.5 * ws
            last = (n_real - 1)[:, None, None].expand(-1, 1, x.size(2))
            k = torch.minimum(((cum <= q).sum(1, keepdim=True) - 1).clamp(min=0), last)
            hi = torch.minimum(k + 1, last)
            lo_v, hi_v = torch.gather(xs, 1, k), torch.gather(xs, 1, hi)
            lo_c, hi_c = torch.gather(cum, 1, k), torch.gather(cum, 1, hi)
            t = ((q - lo_c) / (hi_c - lo_c).clamp(min=1e-12)).clamp(0, 1)
            t = torch.where(hi == k, torch.zeros_like(t), t)
            return (lo_v + t * (hi_v - lo_v))[:, 0]
        for n in (1, 2, 7, 40):
            v = torch.tensor(rng.normal(size=n)); w = torch.tensor(rng.uniform(0.1, 1, n)); w = w / w.sum()
            for q in (0.75, 0.9):
                got = weighted_quantile(v, w, q)
                assert torch.allclose(got, ref_q(v[None, :, None], w[None], torch.tensor([n]), q)[0, 0]), f'weighted quantile n={n} q={q}'
        # readout statistics, the mixture readout and its calibration
        model = learning.SGCSorbetFast(**base, hops=1, pool_stats=['mean', 'q75', 'q90', 'max'], l2_penalty=l2).eval()
        data = ds.batch(tr[:3], [0, 0, 0], 'cpu')
        with torch.no_grad():
            out = model.forward_full(data.x, data.edge_index, data.batch, **data.hierarchy_kwargs())
        rs = out['readout_stats']
        assert rs.shape == (3, 4) and torch.allclose(out['readout'], rs.mean(1)) and torch.all(rs[:, 3] >= rs[:, 2] - 1e-6)
        torch.manual_seed(0)
        cf = learning.fit_sgc_crossfit(learning.SGCSorbetFast, dict(base, hops=1, pool_stats=['mean', 'q75', 'q90', 'max']), ds, tr, te, C=0.1,
                epochs=10, test_draws=2, rng=np.random.default_rng(1), device=device)
        w = cf['calibration'][3]
        assert w is not None and abs(sum(w) - 1) < 1e-6 and torch.allclose(cf['model'].pool_weights.cpu(), torch.tensor(w, dtype=torch.float32)) # the model is on the fit's device
        # reweighted readout (--reweight softmax | gated): fitted with the calibration; the model fits are the reference's
        torch.manual_seed(0)
        plain = learning.fit_sgc_crossfit(learning.SGCSorbetFast, dict(base, hops=1), ds, tr, te, C=0.1, epochs=10, test_draws=2,
                rng=np.random.default_rng(1), device=device)
        assert plain['readout_weights'] is None and not [k for k in plain['model'].state_dict() if k.startswith('rw_')]
        for kind in ('softmax', 'gated'):
            torch.manual_seed(0)
            rw = learning.fit_sgc_crossfit(learning.SGCSorbetFast, dict(base, hops=1, reweight=kind, reweight_hidden=4), ds, tr, te, C=0.1,
                    epochs=10, test_draws=2, rng=np.random.default_rng(1), device=device)
            # up to the device tolerance: two identical fits differ in their last bits on a GPU (as slow == fast above)
            assert rw['folds'] == plain['folds'], f'{kind}: the inner folds changed'
            dw = float((rw['model'].head.weight - plain['model'].head.weight).abs().max())
            dp = max(abs(rw['test'][gf]['p'] - plain['test'][gf]['p']) for gf in te)
            assert dw < tol and dp < tol, f'{kind}: the refit changed (head weights by {dw:.1e}, p (fixed weights) by {dp:.1e})'
            assert rw['inner_oof'] is None, f'{kind}: fitted values returned as inner out-of-fold predictions'
            assert set(rw['inner_fitted']) == set(tr) and all(0 < v['p'] < 1 for v in rw['inner_fitted'].values())
            par = rw['model'].readout_weight_params()
            assert set(par) == ({'tau', 'scale'} if kind == 'softmax' else {'V', 'bV', 'U', 'bU', 'w'})
            assert all(torch.allclose(v.cpu(), torch.tensor(rw['readout_weights'][k]), atol=1e-6) for k, v in par.items()), f'{kind}: parameters not set'
            with torch.no_grad():
                o = rw['model'].eval().forward_full(data.x.to(device), data.edge_index.to(device), data.batch.to(device),
                        **{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in data.hierarchy_kwargs().items()})
            sums = torch.zeros(3, device=o['readout'].device).index_add_(0, o['patch_graph'], o['readout_weight'])
            assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5), f'{kind}: weights do not sum to 1 per graph'
            assert torch.allclose(o['readout'], torch.zeros_like(sums).index_add_(0, o['patch_graph'], o['readout_weight'] * o['instance']), atol=1e-5)
            assert all(np.isfinite(rw['test'][gf]['f']) for gf in te)
        # the fit script: --reweight reaches the model arguments only when set; gated is refused for the learned models
        fit = iu.module_from_spec(sp := iu.spec_from_file_location('fit', os.path.join(os.path.dirname(os.path.abspath(__file__)), '1_1_fit_sgc_model.py')))
        sp.loader.exec_module(fit)
        spec_of = lambda **kw: fit.model_spec(argparse.Namespace(**{**dict(model='sgc', slow=False, hops=2, propagation='mean', ppr=False, alpha=0.1,
                ppr_steps=10, aggregators=[], conv_C=None, select=None, calibration='crossfit', bn_momentum=None, stats=['mean'], readout='marker',
                instance_weight='marker', head_clip=5.0, fixed_mixture=False, pool_stats=['mean'], reweight='none', reweight_hidden=8,
                layers=2, hidden=32, conv_aggr='mean', heads=4, dropout=0.0, edge_dropout=0.0), **kw}))[1]
        assert 'reweight' not in spec_of() and spec_of(reweight='gated')['reweight'] == 'gated' and spec_of(reweight='softmax', model='sage')['reweight'] == 'softmax'
        for bad in (dict(reweight='gated', model='sage'), dict(reweight='softmax', calibration='none')):
            try: spec_of(**bad); raise RuntimeError(f'--reweight accepted with {bad}')
            except AssertionError: pass
        # fixed mixture: theta stays 0 (equal weights)
        m, _ = learning.train_sgc_fast(learning.SGCSorbetFast, dict(base, hops=1, learn_mixture=False, l2_penalty=l2), ds, tr, None, epochs=5,
                rng=np.random.default_rng(0), device=device)
        assert float(m.theta.abs().max()) == 0 and not m.theta.requires_grad
        # partition_edges: a rewired model graph keeps the spatial partitions
        g0 = ds.graphs[ids[0]]
        rw = fit.rewire_edges(g0.edge_index, g0.x.shape[0], [0, 1])
        deg = lambda ei: np.bincount(ei[0].numpy(), minlength=g0.x.shape[0])
        assert np.array_equal(deg(rw), deg(g0.edge_index)) and set(map(tuple, rw.numpy().T)) != set(map(tuple, g0.edge_index.numpy().T)), 'rewiring must keep degrees, change edges'
        kept = len(set(map(tuple, rw.numpy().T)) & set(map(tuple, g0.edge_index.numpy().T))) / g0.edge_index.shape[1]
        assert kept < 0.03, f'{kept:.1%} of the edges survive the rewiring (10 swaps per edge: ~0.2%)'
        a = learning.HierarchicalGraphs(dict(ds.graphs), ds.coords, [80, 320], ds.anchor_weights, 0.2, bank_size=1)
        b = learning.HierarchicalGraphs({**ds.graphs, ids[0]: Data(x=g0.x, edge_index=rw, y=g0.y)}, ds.coords, [80, 320], ds.anchor_weights, 0.2, bank_size=1)
        b.partition_edges = {gf: ds.graphs[gf].edge_index for gf in ds.graphs}
        assert all(np.array_equal(x, y) for x, y in zip(a.bank(ids[0])[0], b.bank(ids[0])[0])), 'partitions changed with the model graph'
        # stratified training subsample
        sub = fit.subsample_train(tr, [int(ds.graphs[g].y) for g in tr], 0.5, [0, 0, 0, 1])
        assert set(sub) <= set(tr) and min(np.bincount([int(ds.graphs[g].y) for g in sub])) >= 2
        # the summary's pooled metrics
        sm = iu.module_from_spec(sp2 := iu.spec_from_file_location('summ', os.path.join(os.path.dirname(os.path.abspath(__file__)), '1_3_summarize_ablation.py')))
        sp2.loader.exec_module(sm)
        y = np.array([1, 1, 0, 0, 1, 0]); p = np.array([0.9, 0.4, 0.2, 0.6, 0.7, 0.1])
        mt = sm.pooled_metrics(y, p, 0.5) # TP 2, FN 1, FP 1, TN 2
        ok = dict(sensitivity=2 / 3, specificity=2 / 3, ppv=2 / 3, npv=2 / 3, f1=2 / 3, accuracy=4 / 6, brier=float(np.mean((p - y) ** 2)))
        assert all(abs(mt[k] - v) < 1e-12 for k, v in ok.items()), mt
        from sklearn.metrics import average_precision_score, roc_auc_score
        assert abs(mt['aupr_pooled'] - average_precision_score(y, p)) < 1e-12 and abs(mt['auroc_pooled'] - roc_auc_score(y, p)) < 1e-12
        # the bootstrap's average precision == sklearn's on every draw (tied predictions included; no positive: nan)
        brng = np.random.default_rng(3)
        Pb, Yb = np.round(brng.random((3, 12)), 1), (brng.random((3, 12)) < 0.4).astype(int)
        bidx = brng.integers(0, 12, (50, 12))
        got = sm.boot_aps(Pb, Yb, bidx)
        for b in range(50):
            vals = [average_precision_score(y_[bidx[b]], p_[bidx[b]]) if y_[bidx[b]].any() else np.nan for p_, y_ in zip(Pb, Yb)]
            assert (np.isnan(got[b]) and np.isnan(vals).any()) or abs(got[b] - np.mean(vals)) < 1e-12, (b, got[b], vals)
        # Youden threshold: on the split's training graphs when their inner predictions are given, else on the other splits
        sp = {0: (['a', 'b', 'c', 'd'], np.array([1, 1, 0, 0]), np.array([0.9, 0.6, 0.55, 0.1])),
              1: (['e', 'f', 'g', 'h'], np.array([1, 0, 1, 0]), np.array([0.8, 0.3, 0.7, 0.2]))}
        other = sm.youden_metrics(sp) # split 0: threshold 0.5 (split 1), c a false positive; split 1: 0.575 (split 0), all right
        assert abs(other['yj_threshold'] - np.mean([0.5, 0.575])) < 1e-12 and abs(other['yj_specificity'] - 0.75) < 1e-12 and other['yj_sensitivity'] == 1.0, other
        inner = {0: (np.array([1, 0, 1, 0]), np.array([0.95, 0.7, 0.8, 0.3])), 1: (np.array([1, 0]), np.array([0.4, 0.1]))}
        inn = sm.youden_metrics(sp, inner) # split 0: 0.75 -> b missed; split 1: 0.25 -> f a false positive
        assert abs(inn['yj_threshold'] - np.mean([0.75, 0.25])) < 1e-12 and abs(inn['yj_sensitivity'] - 0.75) < 1e-12 and abs(inn['yj_specificity'] - 0.75) < 1e-12, inn
        e_in, e_out = sm.entry(sp, None, 0.5, inner), sm.entry(sp, None, 0.5, {0: inner[0]}) # an incomplete set of inner files: the other splits
        assert e_in['yj_source'] == 'inner' and e_out['yj_source'] == 'other_folds' and e_out['yj_threshold'] == other['yj_threshold']
        assert sm.yj_source({(0, 0): e_in, (1, 0): e_out}) == 'mixed' and sm.yj_source({(0, 0): e_in}) == 'inner'
        youden_files(sm, sp, inner)
        guarded_settings(sm)
        fold_guard(sm)
        readout_parameter_count()
        return 'weighted quantile == reference; mixture readout + calibration; reweighted readout (softmax, gated); fixed mixture; rewiring keeps degrees and partitions, replaces the edges; subsample; metrics'
    check('ablation pieces', ablation_pieces)

    def null_labels():
        from SORBET.learning.data_loading import fold_permuted_labels
        true = {gf: int(ds.graphs[gf].y) for gf in ids}
        folds = [ids[k::3] for k in range(3)]
        perm = fold_permuted_labels(true, folds, [0, 0, 7])
        assert all(sorted(perm[g] for g in f) == sorted(true[g] for g in f) for f in folds), 'fold class counts changed'
        assert perm != true and perm == fold_permuted_labels(true, folds, [0, 0, 7]) and perm != fold_permuted_labels(true, folds, [0, 1, 7])
        fit = lambda cache: learning.fit_sgc_crossfit(learning.SGCSorbetFast, dict(base, hops=1), ds, tr, te, C=0.1, epochs=10, test_draws=2,
                rng=np.random.default_rng(1), cache=cache, device=device)
        try:
            cache = learning.SGCStatisticsCache(ds, device)
            torch.manual_seed(0); fit(cache) # fills the cache and the device copies with the true labels
            ds.set_labels(perm); cache.set_labels(perm)
            torch.manual_seed(0); a = fit(cache)
            ds.clear_device_cache()
            torch.manual_seed(0); b = fit(learning.SGCStatisticsCache(ds, device))
        finally:
            ds.set_labels(true); ds.clear_device_cache()
        d = max(abs(a['test'][gf][k] - b['test'][gf][k]) for gf in te for k in 'fpa')
        assert d < 1e-5, f'relabelled cache != fresh cache: max difference {d:.2e}'
        return f'{sum(perm[g] != true[g] for g in ids)} of {len(ids)} relabelled, counts kept per fold; relabelled == fresh cache (max diff {d:.1e})'
    check('null labels', null_labels)

    def cell_features():
        import tempfile, csv as _csv
        from SORBET.learning.data_loading import cell_features as cf
        vids = {gf: np.arange(ds.graphs[gf].x.shape[0]) for gf in ids}
        geo, names = cf('geometry', ds.graphs, ds.coords, vids)
        g0 = ds.graphs[ids[0]]
        deg = np.bincount(g0.edge_index[0].numpy(), minlength=g0.x.shape[0])
        assert names == ['log_degree', 'log_density_25um', 'log_nn6_distance'] and np.allclose(geo[ids[0]][:, 0], np.log1p(deg))
        assert np.all(np.isfinite(np.vstack(list(geo.values())))), 'non-finite geometry features'
        fp = os.path.join(tempfile.mkdtemp(), 'types.csv')
        with open(fp, 'w', newline='') as f:
            w = _csv.writer(f); w.writerow(['graph', 'vertex', 'state'])
            for gf in ids:
                for v in vids[gf]: w.writerow([gf[:-3], v, ['a', 'b', 'unassigned'][v % 3]])
        ty, tn = cf('types', ds.graphs, ds.coords, vids, fp)
        x = ty[ids[0]]
        assert tn == ['type:a', 'type:b'] and np.all(x[0::3, 0] == 1) and np.all(x[1::3, 1] == 1) and np.all(x[2::3].sum(1) == 0)
        return 'geometry (degree = the cell graph\'s), one-hot types (unassigned: zero rows)'
    check('cell features', cell_features)

    if not opts.quick:
        def learning_signal(permute):
            dl, lid = synthetic(32, 1, isolated=False)
            if permute: # labels permuted within the test folds: nothing to learn
                from SORBET.learning.data_loading import fold_permuted_labels
                dl.set_labels(fold_permuted_labels({gf: int(dl.graphs[gf].y) for gf in lid}, [lid[s:s + 8] for s in (0, 8, 16, 24)], [7, 0, 7]))
            mu_, sd_ = learning.input_standardization(dl)
            aucs = {k: list() for k in 'fpa'}
            for k, start in enumerate((0, 8, 16, 24)): # 4 folds of 8 test graphs
                test = lid[start:start + 8]; train = [gf for gf in lid if gf not in test]
                torch.manual_seed(k)
                out = learning.fit_sgc_crossfit(learning.SGCSorbetFast, dict(in_channel=6, input_mean=mu_, input_sd=sd_, hops=2), dl, train, test,
                        C=0.1, epochs=150, test_draws=3, rng=np.random.default_rng(k), device=device)
                y = [int(dl.graphs[gf].y) for gf in test]
                for kk in 'fpa': aucs[kk].append(roc_auc_score(y, [out['test'][gf][kk] for gf in test]))
            m = {kk: float(np.mean(v)) for kk, v in aucs.items()}
            if permute: assert m['f'] < 0.8, f'permuted labels: AUROC f {m["f"]:.2f} (expected near 0.5)'
            else: assert m['f'] >= 0.85 and m['f'] - m['a'] >= 0.1, f'AUROC f {m["f"]:.2f}, a {m["a"]:.2f} (expected f >= 0.85, f - a >= 0.1)'
            return f'held-out AUROC f {m["f"]:.2f}, p {m["p"]:.2f}, a {m["a"]:.2f}'
        check('learning neighbourhood signal', lambda: learning_signal(False))
        check('learning permuted labels', lambda: learning_signal(True))

    n_fail = sum(not ok for _, ok in RESULTS)
    print(f'\n{len(RESULTS) - n_fail} / {len(RESULTS)} checks passed' + (f'; FAILED: {", ".join(n for n, ok in RESULTS if not ok)}' if n_fail else ''))
    sys.exit(1 if n_fail else 0)
