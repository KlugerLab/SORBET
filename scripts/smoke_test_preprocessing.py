"""Smoke test of the preprocessing scripts (0_preprocess_*.py) on fake raw inputs in each dataset's format (a
temporary directory; about a minute). Prints PASS / FAIL per check; exits 1 if any check fails.

Checks per dataset (IMC, CosMx, CODEX):
    run         the graph and location scripts run (default kNN graphs and --graph native)
    cells       the kNN graphs have exactly the native graphs' cells (cells without a native edge dropped)
    edges       their edges = 1_1_fit_sgc_model.py --graph knn:6 built from the locations file (and the fit's dataset
                gives the same edges with --graph knn:6 and --graph none)
    keys        the analysis keys: IMC asinh_c5_rq995(_ctot; = the fit's --correct total), CosMx pearson_c5 (the
                analytic Pearson residuals, checked against an inlined reference), CODEX log_p100_zc4; --legacy_keys adds the old keys
    data        labels, excluded FOVs (CosMx), metadata rows aligned with the cells (CosMx)
plus: the CODEX threshold graph = the original pdist / argsort / squareform construction; label round trips are stable.

Usage (from the repository root): python3 scripts/smoke_test_preprocessing.py [--keep DIR]
    SMOKE_PYTHON: the interpreter command for the subprocesses (default: this one)
"""
import os, sys, csv, shlex, pickle, tempfile, subprocess, time, types, importlib.util, argparse
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import scipy.spatial.distance as ssd

import SORBET.data_handling as data_handling

RESULTS = list()
HERE = os.path.dirname(os.path.abspath(__file__)) # scripts/
ROOT = os.path.dirname(HERE) # the repository root (the scripts run from it, with it on PYTHONPATH)
PY = shlex.split(os.environ.get("SMOKE_PYTHON", "")) or [sys.executable]

def check(name, fn):
    t0 = time.time()
    try:
        msg = fn()
        RESULTS.append((name, True)); print(f'PASS  {name}' + (f': {msg}' if msg else '') + f' ({time.time() - t0:.1f}s)')
    except Exception as e:
        RESULTS.append((name, False)); print(f'FAIL  {name}: {type(e).__name__}: {e}')

def run(script, args, cwd=ROOT):
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run(PY + [os.path.join(HERE, script)] + args, cwd=cwd, capture_output=True, text=True, env=env)
    assert r.returncode == 0, f'{script} exited {r.returncode}: ' + ' | '.join((r.stdout + r.stderr).strip().splitlines()[-3:])
    return r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ''

def module(fname, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

def load_dir(d):
    return {os.path.splitext(f)[0]: data_handling.load_omicsgraph(os.path.join(d, f)) for f in sorted(os.listdir(d))}

def edge_set(g):
    return set(tuple(sorted((int(a), int(b)))) for a, b in g.graph.edges())

def fit_edges(g, locs):
    """The edges 1_1_fit_sgc_model.py --graph knn:6 builds for g's cells from a locations entry"""
    v = list(g.vertices)
    ei = data_handling.spatial_edges(np.array([data_handling.point_mean(locs[x]) for x in v]), 'knn:6')
    return set(tuple(sorted((int(v[i]), int(v[j])))) for i, j in ei.T)

def points(rng, n, size=300.0, isolated=2):
    c = rng.uniform(0, size, (n, 2))
    c[-isolated:] = rng.uniform(5 * size, 6 * size, (isolated, 2)) + np.arange(isolated)[:, None] * size # far from all
    return c

def make_imc(root, rng):
    """DCB/NDB ROI CSVs: col 1 cell id, 2:35 markers (incl. the excluded channels), 44/45 centroid, touching neighbours"""
    raw = os.path.join(root, 'imc_raw')
    names = ['Cell_131Xe_131Xe', 'Cell_148Nd_PANCK'] + [f'Cell_{i}Nd_M{i}' for i in range(31)]
    for sub, n_roi in (('DCB', 3), ('NDB', 3)):
        os.makedirs(os.path.join(raw, sub))
        for r in range(n_roi):
            n = int(rng.integers(80, 120)); c = points(rng, n); ids = np.arange(1, n + 1)
            nb = [[ids[j] for j in cKDTree(c).query_ball_point(c[i], 14.0) if j != i][:8] for i in range(n)]
            with open(os.path.join(raw, sub, f'roi_{sub}_{r}.csv'), 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['Image', 'CellId'] + names + [f'f{i}' for i in range(9)] + ['X', 'Y', 'Number_Neighbors'] + [f'n{i}' for i in range(8)])
                for i in range(n):
                    w.writerow([0, ids[i]] + list(rng.gamma(2.0, 3.0, 33)) + [0] * 9 + list(c[i]) + [len(nb[i])] + nb[i] + [0] * (8 - len(nb[i])))
    return raw

def make_cosmx(root, rng):
    """Two runs: counts, metadata, 3x-radius edges, polygons; the patient table (cosmx_patient_metadata.csv: one row per
    patient, the best response and the FOVs per run; one patient on both runs, one with two FOVs on one run)"""
    raw = os.path.join(root, 'cosmx_raw'); os.makedirs(raw)
    genes = [f'G{i}' for i in range(20)]
    fovs = {('5612', '1'): [1, 2, 10], ('5619', '2'): [1, 3, 18]}
    meta_truth, fov_patient = dict(), dict() # (run, fov) -> patient (the table's row number)
    # patients: one per FOV, except that 5612 FOV 10 (excluded) is the second FOV of the patient of 5612 FOV 2, and
    # 5619 FOV 18 (excluded) belongs to the patient of 5612 FOV 1 (a patient on both runs)
    owner = {('5612', 1): 1, ('5612', 2): 2, ('5612', 10): 2, ('5619', 1): 3, ('5619', 3): 4, ('5619', 18): 1}
    response = {1: 'PR', 2: 'SD', 3: 'CR', 4: 'PD'}
    for (run, tma), fl in fovs.items():
        cnt, md, ed, poly = [], [], [], []
        for fov in fl:
            n = int(rng.integers(80, 120)); c = points(rng, n, size=2000.0); ids = np.arange(1, n + 1)
            x = rng.poisson(rng.gamma(1.0, 2.0, (1, 20)), (n, 20))
            for i in range(n):
                cnt.append([fov, ids[i], *x[i], *range(20)])
                meta = rng.normal(size=10); meta_truth[(run, fov, ids[i])] = meta
                md.append([fov, ids[i], 0, *meta])
                for dx, dy in ((-5, -5), (5, -5), (5, 5), (-5, 5)): poly.append([fov, ids[i], c[i, 0] + dx, c[i, 1] + dy])
            for i, j in cKDTree(c).query_pairs(90.0): ed.append([fov, ids[i], ids[j]])
            fov_patient[(run, fov)] = owner[(run, fov)]
        pd.DataFrame(cnt, columns=['fov', 'cell_ID', *genes, *[f't{i}' for i in range(20)]]).to_csv(os.path.join(raw, f'tma_{tma}_run_{run}_processed.csv'), index=False)
        pd.DataFrame(md, columns=['fov', 'cell_ID', 'Area', 'Mean.S100B', *[f'Meta{i}' for i in range(9)]]).to_csv(os.path.join(raw, f'metadata_tma_{tma}_run{run}.csv'), index=False)
        pd.DataFrame(ed, columns=['fov', 'cell_ID_1', 'cell_ID_2']).to_csv(os.path.join(raw, f'graph_tma_{tma}_run{run}_dist_3xradius.csv'), index=False)
        pd.DataFrame(poly, columns=['fov', 'cellID', 'x_global_px', 'y_global_px']).to_csv(os.path.join(raw, f'Run{run}_TMA{tma}-polygons.csv'), index=False)
    rows = [{"Core Type": "Tumor", "SEX": "F", "BEST_RESPONSE_BY_RECIST": response[p],
             **{f"TMA_{run}": ";".join(str(f) for (r, f), q in sorted(fov_patient.items()) if r == run and q == p) for run in ("5612", "5619")}}
            for p in sorted(response)]
    pd.DataFrame(rows).to_csv(os.path.join(raw, 'cosmx_patient_metadata.csv'), index=False)
    return raw, meta_truth, response, fov_patient

def make_codex(root, rng):
    """CRC_clusters_neighborhoods_markers.csv: CellID, patients, groups (1 / 2), X:X, Y:Y, spots (4 cores per patient,
    overlaid: each in its own image coordinates, as the real table); markers in 12:61 and 70:77"""
    raw = os.path.join(root, 'codex_raw'); os.makedirs(raw)
    cols = ['CellID', 'patients', 'groups', 'X:X', 'Y:Y', 'spots'] + [f'pre{i}' for i in range(6)] + [f'M{i} - x' for i in range(49)] + \
           [f'mid{i}' for i in range(9)] + [f'N{i} - y' for i in range(7)]
    rows = []
    for p in range(1, 7):
        n = int(rng.integers(80, 120)); c = points(rng, n, isolated=1); c[1] = c[0] # a duplicate position
        core = rng.integers(0, 4, n)
        for i in range(n):
            rows.append([p * 1000 + i, p, 1 + p % 2, c[i, 0], c[i, 1], f'{2 * p + core[i] // 2}_{"AB"[core[i] % 2]}'] + [0] * 6 +
                        list(rng.gamma(2, 50, 49)) + [0] * 9 + list(rng.gamma(2, 50, 7)))
    pd.DataFrame(rows, columns=cols).to_csv(os.path.join(raw, 'CRC_clusters_neighborhoods_markers.csv'), index=False)
    return raw

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keep", type=str, default=None, help="Work in this directory (kept) instead of a temporary one")
    opts = parser.parse_args()
    root = opts.keep or tempfile.mkdtemp(prefix='sorbet_preprocessing_smoke_')
    os.makedirs(root, exist_ok=True)
    rng = np.random.default_rng(0)
    fit = module('1_1_fit_sgc_model.py', 'fit_sgc_model')
    print(f'Preprocessing smoke test in {root}')

    # IMC
    imc = make_imc(root, rng)
    d_knn, d_nat, loc = (os.path.join(root, x) for x in ('imc_graphs', 'imc_native', 'imc_locations.p'))
    check('imc: run', lambda: run('0_preprocess_imc_nsclc.py', ['--processed_data_dir', imc, '--output_data_dir', d_knn, '--legacy_keys'])
          + ' | ' + run('0_preprocess_imc_nsclc.py', ['--processed_data_dir', imc, '--output_data_dir', d_nat, '--graph', 'native'])
          + ' | ' + run('0_preprocess_imc_locations.py', ['--processed_data_dir', imc, '--output_file', loc]))
    def imc_checks():
        K, N, L = load_dir(d_knn), load_dir(d_nat), pickle.load(open(loc, 'rb'))
        assert set(K) == set(N) == set(L) and len(K) == 6
        for g in K:
            assert list(K[g].vertices) == list(N[g].vertices), f'{g}: kNN cells != native cells'
            assert edge_set(K[g]) == fit_edges(K[g], L[g]), f'{g}: edges != the fit\'s knn:6'
            assert len(N[g].vertices) < len(L[g]), 'cells without touching neighbours should be dropped'
            for k in ('asinh', 'asinh_c5_rq995', 'asinh_c5_rq995_ctot', 'log_normalize', 'total_count', 'z-normalize', 'to-range'):
                assert k in K[g].node_attributes, f'{g}: no {k}'
            assert set(N[g].get_node_data_types()) == {'non_normalized', 'metadata', 'asinh', 'asinh_c5_rq995', 'asinh_c5_rq995_ctot'}
            assert 'Cell_131Xe_131Xe' not in K[g].get_node_data()[0] and len(K[g].get_node_data()[0]) == 32
            assert int(np.ravel(K[g].graph_label)[0]) == (1 if 'DCB' in g else 0)
        corr = fit.intensity_correction([K[g].get_node_data('asinh_c5_rq995')[1] for g in sorted(K)], 'total')
        err = max(np.abs(corr(K[g].get_node_data('asinh_c5_rq995')[1]) - K[g].get_node_data('asinh_c5_rq995_ctot')[1]).max() for g in K)
        assert err < 1e-8, f'asinh_c5_rq995_ctot != --correct total ({err:.1e})'
        return f'{sum(len(g.vertices) for g in K.values())} cells, edges = the fit\'s knn:6, ctot = --correct total ({err:.0e})'
    check('imc: cells, edges, keys', imc_checks)
    def fit_dataset():
        args = dict(normalization_key='asinh_c5_rq995', locations=loc, px_size=1.0, keep_edges=False, correct=None, correct_markers=None,
                    marker='Cell_148Nd_PANCK', anchor_raw=True, anchor_floor=0.2, partition=[80.0, 320.0], min_fragment=5, min_region_cells=20,
                    partition_bank=2, partition_cache='none', learning_dirpath=root, graphs_dirpath=d_knn, model='sgc')
        a = fit.load_dataset(types.SimpleNamespace(**args, graph='knn:6')); b = fit.load_dataset(types.SimpleNamespace(**args, graph=None))
        for gf in a.graphs:
            ea = set(map(tuple, a.graphs[gf].edge_index.numpy().T)); eb = set(map(tuple, b.graphs[gf].edge_index.numpy().T))
            assert ea == eb, f'{gf}: --graph knn:6 rebuilds other edges than the preprocessed graph'
        return 'the fit\'s dataset: --graph knn:6 == --graph none on the preprocessed graphs'
    check('imc: fit dataset', fit_dataset)
    def label_round_trip():
        g = load_dir(d_knn); name = sorted(g)[0]; fp = os.path.join(root, 'rt.h5py')
        data_handling.dump_omicsgraph(g[name], fp); g2 = data_handling.load_omicsgraph(fp)
        data_handling.dump_omicsgraph(g2, fp); g3 = data_handling.load_omicsgraph(fp)
        assert np.shape(g3.graph_label) == np.shape(g[name].graph_label) == (1, 1)
        return 'graph_label stays (1, 1)'
    check('graph_label round trip', label_round_trip)

    # CosMx
    cos, meta_truth, response, mapping = make_cosmx(root, rng)
    c_knn, c_nat, cpoly = (os.path.join(root, x) for x in ('cosmx_graphs', 'cosmx_native', 'cosmx_polygons.p'))
    common = ['--processed_data_dir', cos, '--polygons_files', os.path.join(cos, 'Run{0}_TMA{1}-polygons.csv')] # the patient table: <processed_data_dir>/cosmx_patient_metadata.csv
    check('cosmx: run', lambda: run('0_preprocess_cosmx_melanoma.py', common + ['--output_data_dir', c_knn, '--legacy_keys'])
          + ' | ' + run('0_preprocess_cosmx_melanoma.py', common + ['--output_data_dir', c_nat, '--graph', 'native'])
          + ' | ' + run('0_preprocess_cosmx_polygons.py', ['--graphs_directory', c_knn, '--polygons_files', os.path.join(cos, 'Run{0}_TMA{1}-polygons.csv'), '--output_file', cpoly]))
    def cosmx_checks():
        K, N, L = load_dir(c_knn), load_dir(c_nat), pickle.load(open(cpoly, 'rb'))
        assert set(K) == {'run_5612_fov_1', 'run_5612_fov_2', 'run_5619_fov_1', 'run_5619_fov_3'}, f'graphs {sorted(K)} (excluded FOVs: 5612/10, 5619/18)'
        def pearson_reference(x, theta=100.0): # reference analytic Pearson residuals (theta 100) of the pearson_c key
            mu = x.sum(axis=1, keepdims=True) * (x.sum(axis=0) / max(x.sum(), 1e-8))[None, :]
            return np.divide(x - mu, np.sqrt(mu + mu ** 2 / theta), out=np.zeros_like(mu), where=mu > 0)
        for g in K:
            run_, fov = g.split('_')[1], int(g.split('_')[3])
            assert list(K[g].vertices) == list(N[g].vertices) and edge_set(K[g]) == fit_edges(K[g], L[g])
            x = K[g].get_node_data()[1].astype(float)
            assert np.allclose(K[g].get_node_data('pearson_c5')[1], np.clip(pearson_reference(x), -5, 5)), f'{g}: pearson_c5 != the reference'
            for k in ('lognorm_t100', 'lognorm_t100_rq995', 'lognorm_t100_zc5', 'spanorm'): assert k in K[g].node_attributes
            mk, md = K[g].get_node_data('metadata')
            assert list(mk)[0] == 'Mean.S100B' and all(np.allclose(md[i], meta_truth[(run_, fov, int(v))]) for i, v in enumerate(K[g].vertices)), f'{g}: metadata rows not aligned with the cells'
            assert int(np.ravel(K[g].graph_label)[0]) == (1 if response[mapping[(run_, fov)]] in ('PR', 'CR') else 0)
        return f'{sum(len(g.vertices) for g in K.values())} cells; pearson_c5 == the reference Pearson residuals'
    check('cosmx: cells, edges, keys, labels, metadata', cosmx_checks)

    # CODEX
    cdx = make_codex(root, rng)
    x_knn, x_nat, xloc, x_ovl = (os.path.join(root, x) for x in ('codex_graphs', 'codex_native', 'codex_locations.p', 'codex_overlay'))
    check('codex: run', lambda: run('0_preprocess_codex_crc.py', ['--processed_data_dir', cdx, '--output_data_dir', x_knn, '--legacy_keys'])
          + ' | ' + run('0_preprocess_codex_crc.py', ['--processed_data_dir', cdx, '--output_data_dir', x_nat, '--graph', 'native'])
          + ' | ' + run('0_preprocess_codex_locations.py', ['--processed_data_dir', cdx, '--output_file', xloc])
          + ' | ' + run('0_preprocess_codex_crc.py', ['--processed_data_dir', cdx, '--output_data_dir', x_ovl, '--core_layout', 'overlay']))
    def codex_checks():
        K, N, L = load_dir(x_knn), load_dir(x_nat), pickle.load(open(xloc, 'rb'))
        assert set(K) == set(N) == set(L) and len(K) == 6
        pre = module('0_preprocess_codex_crc.py', 'codex_pre')
        table = pd.read_csv(os.path.join(cdx, 'CRC_clusters_neighborhoods_markers.csv'))
        core = dict(zip(table['CellID'], table['spots']))
        cross = lambda G: np.mean([core[int(a)] != core[int(b)] for a, b in G.graph.edges()])
        O = load_dir(x_ovl)
        assert all(cross(K[g]) == 0 for g in K), 'offset cores: kNN edges between cores'
        assert np.median([cross(O[g]) for g in O]) > 0.3, 'overlay: the cores should share edges (as the raw coordinates)'
        for g in K:
            assert list(K[g].vertices) == list(N[g].vertices) and edge_set(K[g]) == fit_edges(K[g], L[g])
            assert int(g.split('_label_')[1]) == int(np.ravel(K[g].graph_label)[0])
            for k in ('log_p100', 'log_p100_zc4', 'log_p20_rq995', 'log_p1_rq995', 'spanorm'): assert k in K[g].node_attributes
            assert np.abs(K[g].get_node_data('log_p100_zc4')[1]).max() <= 4 + 1e-12
        # the threshold graph == the original dense construction (pdist, argsort, squareform)
        for n in (25, 57, 120, 400): # (>= 21 cells: the original needs the ~10-neighbour order statistic to exist)
            c = np.round(rng.uniform(0, 50, (n, 2)), 1); c[-1] = c[0]
            Y = ssd.pdist(c); idx = np.argsort(Y)[int(len(Y) * 10 / n)]; S = ssd.squareform(Y)
            ref = set((min(i, j), max(i, j)) for i, j in np.argwhere(S <= Y[idx]) if i != j)
            got = set(map(tuple, pre.threshold_edges(c)))
            assert got == ref, f'threshold_edges differs for n = {n}'
        return 'cells = native, edges = the fit\'s knn:6, no edges between cores (overlay: ' + f'{np.median([cross(O[g]) for g in O]):.0%}' + \
               '); threshold graph = the original construction'
    check('codex: cells, edges, keys, threshold graph', codex_checks)

    n_fail = sum(not ok for _, ok in RESULTS)
    print(f'\n{len(RESULTS) - n_fail} / {len(RESULTS)} checks passed' + (f'; FAILED: {", ".join(n for n, ok in RESULTS if not ok)}' if n_fail else '') + f'; files in {root}')
    sys.exit(1 if n_fail else 0)
