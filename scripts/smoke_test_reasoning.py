"""Smoke test of the interpretability pipeline for the patch models, end to end on synthetic OmicsGraphs (a temporary
directory; a few minutes on a CPU). Prints PASS / FAIL per check; exits 1 if any check fails.

Pipeline: 1_1_fit_sgc_model.py --all_graphs (combined model) -> 2_2_sample_patch_embeddings.py (cell / patch files)
-> 3_4_patch_attributions.py, 2_3_plot_cell_subgraph_embeddings.py, 3_1_plot_idws_embeddings.py, 3_2_plot_idws_cell_plots.py,
5_1-5_4 sparse CCA, 4_0-4_3 niche analysis (as subprocesses); then in-process checks:
    files       the cell / patch files have the documented keys and row counts; names parse with graph_of
    logits      patch logits = head-weighted representation summed + bias (= the saved predictions)
    cells       a cell's row = its 2-hop niche (2_2's default) pooled as the model pools a patch (OmicsGraph rings);
                its neighbourhood = its 2-hop neighbourhood by OmicsGraph.get_khop_neighborhood without the cell, pooled
                as a patch through the model's statistics, mixture and standardization
    patch       a patch's representation = its cells pooled the same way
    sCCA        per-fold statistics cover every cell once; X = the standardized input, Y = the saved patches of
                each draw; a marker dropped from X (5_1 --drop_x_markers_file) is absent from the statistics, loadings
                and structure correlations, and select_x equals the statistics of the X subset; the 5_2 / 5_3 outputs exist
    IDWS        3_1's scores in [-1, 1], keys p_<p:g>; score = share . u_graph; each graph weighted by its patches' mean
                d^-p (against a brute-force loop on synthetic data, own graph excluded; its null mean); the null's z /
                p-values; probabilities as anchors (2p - 1)
    niches      4_0-4_3 on gated states: compositions = the states of OmicsGraph's exact k-hop rings; the readout
                shares = a recomputation from the model (patch loop), the readout = the model's; every family is written
    attribution 3_4's decompositions sum to the logits / readouts
    stability   3_5 on per-split models (1_0 splits, 1_1 --save_models, two seeds): head_marker_scores = the column
                weights summed per marker; the summary has every comparison
    concordance 5_5 on the readouts present: a model readout against itself agrees exactly; tissue mean t = moderated_t of the graph means,
                recomputed; the planted marker leads it
Models: sgc (default); --models sgc kern sgcproj sage to also run the kernel / the projection / a learned model through the pipeline.

Usage (from the repository root): python3 scripts/smoke_test_reasoning.py [--models sgc kern] [--keep DIR]
    SMOKE_PYTHON: the interpreter command for the subprocesses (default: this one)
"""
import os, csv, json, sys, re, shlex, pickle, tempfile, subprocess, time, argparse
import numpy as np
import torch
from scipy.spatial import cKDTree

import SORBET.data_handling as data_handling
import SORBET.learning as learning
import SORBET.reasoning as reasoning
from SORBET.learning.models._pooling import group_pool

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

def run(args, log):
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run(PY + [os.path.join(HERE, args[0])] + args[1:], cwd=ROOT, capture_output=True, text=True, env=env)
    with open(log, 'w') as f: f.write(r.stdout + r.stderr)
    assert r.returncode == 0, f'{os.path.basename(args[0])} exited {r.returncode}; last output: ' + ' | '.join((r.stdout + r.stderr).strip().splitlines()[-3:])
    return r.stdout

def make_data(root, n_graphs=16, seed=0):
    """OmicsGraphs run_5612_fov_<i> (hdf5), a locations pickle; label-1 graphs: marker
    m0 raised in cells whose neighbours have m1 high"""
    rng = np.random.default_rng(seed)
    gdir = os.path.join(root, 'graphs')
    os.makedirs(gdir)
    locs, markers = dict(), [f'm{k}' for k in range(6)]
    for g in range(n_graphs):
        n, y = int(rng.integers(220, 320)), g % 2
        c = rng.uniform(0, 300, (n, 2))
        x = rng.normal(size=(n, 6))
        _, nb = cKDTree(c).query(c, 7)
        if y: x[np.array([x[nb[i, 1:], 1].mean() for i in range(n)]) > 0.5, 0] += 1.5
        vertices = np.arange(1000, 1000 + n) # vertex ids != row indices
        edges = list({(int(vertices[i]), int(vertices[j])) for i in range(n) for j in nb[i, 1:]})
        og = data_handling.OmicsGraph(list(vertices), edges, np.exp(x), markers, y)
        og.set_node_data(x, 'norm')
        gid = f'run_5612_fov_{g}'
        data_handling.dump_omicsgraph(og, os.path.join(gdir, f'{gid}.hdf5'))
        locs[gid] = {int(v): tuple(p) for v, p in zip(vertices, c)}
    with open(os.path.join(root, 'locations.p'), 'wb') as f: pickle.dump(locs, f)
    return gdir, os.path.join(root, 'locations.p')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs='+', default=["sgc"], choices=["sgc", "kern", "sgcproj", "sage", "gcn", "gin", "gat", "gatv2"])
    parser.add_argument("--keep", type=str, default=None, help="Work in this directory (kept) instead of a temporary one")
    opts = parser.parse_args()
    root = opts.keep or tempfile.mkdtemp(prefix='sorbet_reasoning_smoke_')
    os.makedirs(root, exist_ok=True)
    print(f'Reasoning smoke test in {root} (models {opts.models}; subprocesses: {" ".join(PY)})')
    gdir, locs = make_data(root)
    gsets = os.path.join(root, 'gene_sets') # synthetic gene sets over the markers (upper-cased: M0 ... M5) for the enrichment plots
    os.makedirs(os.path.join(gsets, 'curated'), exist_ok=True)
    for fp, sets in (('h.all.v0.symbols.gmt', {"HALLMARK_A": "M0 M1 M2", "HALLMARK_B": "M2 M3 M4", "HALLMARK_C": "M0 M3 M4 M5"}),
                     ('curated/smoke.gmt', {"SET_P1": "M0 M1 M2", "SET_P2": "M3 M4 M5", "SET_S1": "M1 M2 M3"})):
        with open(os.path.join(gsets, fp), 'w') as f: f.write(''.join(f'{k}\tsmoke\t' + '\t'.join(v.split()) + '\n' for k, v in sets.items()))
    with open(os.path.join(gsets, 'curated', 'primary.txt'), 'w') as f: f.write('SET_P2\nSET_P1\n')
    with open(os.path.join(gsets, 'hgnc_symbol_map.tsv'), 'w') as f: f.write('symbol\thgnc_symbol\tkind\thgnc_id\nM0_OLD\tM0\tprevious\tHGNC:0\n') # the symbol map is required
    for model in opts.models:
        rdir = os.path.join(root, f'reasoning_{model}')
        fit = ['1_1_fit_sgc_model.py', os.path.join(root, 'learning'), gdir, 'norm', f'smoke_{model}', '--locations', locs, '--marker', 'm2',
               '--partition_cache', 'none', '--model', model, '--all_graphs', '--reasoning_dir', rdir, '--epochs', '60', '--test_draws', '2',
               '--device', 'cpu', '--seed', '0'] + (['--hidden', '8'] if model not in ('sgc', 'kern') else [])
        ok = {}
        def step(name, args):
            def f():
                out = run(args, os.path.join(root, f'{model}_{name}.log'))
                ok[name] = True
                return out.strip().splitlines()[-1][:150] if out.strip() else ''
            check(f'{model}: {name}', f)
        step('fit combined model', fit)
        if not ok.get('fit combined model'): continue
        step('2_2 embeddings', ['2_2_sample_patch_embeddings.py', rdir, '--draws', '3', '--neighbourhood_hops', '2', '--device', 'cpu'])
        if not ok.get('2_2 embeddings'): continue
        record = reasoning.load_data_split_record(rdir)
        C, P = reasoning.load_embeddings(record.cell_embedding_file), reasoning.load_embeddings(record.subgraph_embedding_file)
        mdl, info = learning.load_patch_model(os.path.join(record.model_dir, 'combined_model.pt'), torch.device('cpu'))

        def files():
            for k in ("embeddings", "standardized", "predictions", "neighbourhood", "neighbourhood_logit", "neighbourhood_empty", "labels",
                      "subgraphs", "vertices", "graphs", "positions", "columns", "head_weight", "graph_mask"):
                assert k in C, f'cell file: no {k}'
            for k in ("embeddings", "standardized", "predictions", "labels", "subgraphs", "graphs", "draws", "mass", "centroids"):
                assert k in P, f'patch file: no {k}'
            n = sum(len(data_handling.load_omicsgraph(os.path.join(gdir, f)).vertices) for f in os.listdir(gdir))
            assert len(C["labels"]) == n and C["embeddings"].shape[1] == mdl.F and C["neighbourhood"].shape[1] == int(mdl.graph_mask.sum())
            assert all(reasoning.graph_of(s) == g for s, g in zip(C["subgraphs"], C["graphs"])) and all(reasoning.graph_of(s) == g for s, g in zip(P["subgraphs"], P["graphs"]))
            assert reasoning.graph_of('run_1_fov_2_sg_3') == 'run_1_fov_2' and reasoning.graph_of('run_1_fov_2_vertex_7') == 'run_1_fov_2'
            assert len(reasoning.load_model_precomputed_embedding(record.cell_embedding_file)) == 5
            return f'{n} cells x {mdl.F} columns, {len(P["labels"])} patches (3 draws)'
        check(f'{model}: files', files)

        def logits():
            w, b = P["head_weight"], float(P["head_bias"])
            lg = P["standardized"].astype(np.float64) @ w + b
            assert np.allclose(P["embeddings"].sum(1) + b, lg, atol=1e-4), 'weighted representation does not sum to the logit'
            assert np.allclose(1 / (1 + np.exp(-lg)), P["predictions"], atol=1e-5), 'patch logits do not reproduce the predictions'
            lc = C["standardized"].astype(np.float64) @ w + b
            assert np.allclose(1 / (1 + np.exp(-lc)), C["predictions"], atol=1e-5), 'cell logits do not reproduce the cell predictions'
            return 'patch and cell logits = w . rn + b'
        check(f'{model}: logits', logits)

        def niche_patch():
            _, ds, _, _ = reasoning.load_combined(rdir, torch.device('cpu'))
            gf = sorted(ds.graphs)[1]; gid = gf[:-3]
            og = data_handling.load_omicsgraph(os.path.join(gdir, f'{gid}.hdf5'))
            data = ds.batch([gf], [0], 'cpu'); hk = data.hierarchy_kwargs()
            with torch.no_grad(): h = mdl.cell_columns(data.x, data.edge_index, data.batch, hk.get('pos'))
            rows = np.where(C["graphs"] == gid)[0]
            row_of = {v: i for i, v in enumerate(og.vertices)}
            nh, bh = int(C["niche_hops"]), int(C["neighbourhood_hops"])
            assert nh == 2 and bh == 2, f'2_2: niche_hops {nh} (default 2), neighbourhood_hops {bh} (passed 2)'
            ball = lambda v, r: sorted(row_of[u] for u in set().union(*[set(og.get_khop_neighborhood(v, k)) for k in range(1, r + 1)], {v}))
            for i in (0, 37, 101):
                v = og.vertices[i]
                if nh == 0: # the row is the patch standardization of h_i itself
                    with torch.no_grad():
                        direct = torch.nn.functional.batch_norm(h[i:i + 1], mdl.norm.running_mean, mdl.norm.running_var, training=False, eps=mdl.norm.eps)
                        if mdl.head_clip > 0: direct = direct.clamp(-mdl.head_clip, mdl.head_clip)
                    assert np.allclose(C["standardized"][rows[i]].astype(np.float64), direct[0].numpy(), atol=1e-4), f'cell {i}: row != BN(h_i)'
                for excl, key, r in ((False, "standardized", nh), (True, "neighbourhood", bh)):
                    members = [j for j in ball(v, r) if not (excl and j == i)]
                    st = group_pool(h[members], torch.zeros(len(members), dtype=torch.long), 1, mdl.stats).view(1, len(mdl.stats), mdl.F)
                    with torch.no_grad(): rn = mdl.represent(st)[1][0].numpy()
                    ref = rn[mdl.graph_mask.numpy()] if excl else rn
                    got = C[key][rows[i]].astype(np.float64)
                    assert np.allclose(got, ref, atol=1e-4), f'cell {i} {key}: differs by {np.abs(got - ref).max():.1e}'
            a1 = hk['assign_1']
            with torch.no_grad():
                pe = mdl.patch_embedding(data.x, data.edge_index, data.batch, **hk)
                for k in (0, int(a1.max())):
                    st = group_pool(h[a1 == k], torch.zeros(int((a1 == k).sum()), dtype=torch.long), 1, mdl.stats).view(1, len(mdl.stats), mdl.F)
                    assert torch.allclose(mdl.represent(st)[1][0], pe["standardized"][k], atol=1e-5), f'patch {k} differs'
            prow = np.where((P["graphs"] == gid) & (P["draws"] == 0))[0]
            assert np.allclose(P["standardized"][prow], pe["standardized"].numpy(), atol=1e-5), 'saved patches differ from the model'
            return f'cell rows ({nh}-hop niches, the cell included), neighbourhoods (OmicsGraph 2-hop, without the cell) and patches pooled as the model does'
        check(f'{model}: cell rows, neighbourhoods and patches', niche_patch)

        drop_x = os.path.join(root, 'drop_x.txt') # X without m5 (as resources/marker_groups/imc_technical.txt)
        with open(drop_x, 'w') as f: f.write('# technical\nm5\n')
        step('5_1 sCCA CV', ['5_1_fit_sparse_cca_cv.py', rdir, '--draws', '2', '-K', '4', '--lambdas', '0', '1e-3', '-i', '5', '--device', 'cpu',
                             '--drop_x_markers_file', drop_x])
        step('5_2 sCCA fit + null', ['5_2_fit_sparse_cca_combined.py', rdir, '-C', '2', '--n_null', '2', '--n_clusters', '3', '-i', '5', '--device', 'cpu',
                                     '--null_components', '2'])
        def null_parts():
            z0 = np.load(os.path.join(record.statistics_dir, 'scca_null.npz'))["null"] if os.path.exists(os.path.join(record.statistics_dir, 'scca_null.npz')) else None
            assert z0 is not None, 'no 5_2 null'
            base = ['5_2_fit_sparse_cca_combined.py', rdir, '-C', '2', '--n_clusters', '3', '-i', '5', '--device', 'cpu', '--null_components', '2']
            sfp = os.path.join(record.model_dir, 'scca_stability.json')
            with open(sfp) as f: st0 = json.load(f)
            run(base + ['--select_only'], os.path.join(root, f'{model}_select.log'))
            with open(sfp) as f: st1 = json.load(f)
            assert st0 == st1, f'--select_only differs from the full run (seeded fits): {st0} vs {st1}'
            for s_, e_ in ((0, 1), (1, 3)): run(base + ['--null_range', str(s_), str(e_)], os.path.join(root, f'{model}_null_{s_}.log'))
            out = run(base + ['--n_null', '3'], os.path.join(root, f'{model}_null_merge.log'))
            assert '3 permutations from' in out and '0 to compute' in out, 'the full run did not take the parts'
            z1 = np.load(os.path.join(record.statistics_dir, 'scca_null.npz'))["null"]
            assert z1.shape[0] == 3 and np.allclose(z1[:2], z0, equal_nan=True), f'parts != sequential null: {z1[:2]} vs {z0}'
            return 'the seeded fit: --select_only = the full run; null in parts (5_2 --null_range) = the sequential null; the full run merges them'
        check(f'{model}: sCCA null in parts', null_parts)
        def selection():
            with open(os.path.join(record.model_dir, 'scca_selection.json')) as f: sel = json.load(f)
            with open(os.path.join(record.statistics_dir, 'scca_null.csv')) as f: rows = list(csv.DictReader(f))
            assert sel["n_fitted"] == len(rows) == 2 and sel["n_kept"] == sum(int(r["kept"]) for r in rows), 'selection != scca_null.csv'
            num = lambda v: float(v) if v not in ('', 'nan') else np.nan # '' / nan: outside the null, or no stability
            assert all(not num(r["p"]) < 0.05 for r in rows) and sel["n_kept"] == 0, 'kept a component with p >= alpha'
            assert all(np.isnan(num(r["stability"])) or (0 <= num(r["stability"]) <= 1 and num(r["stability"]) == min(num(r["stability_x"]), num(r["stability_y"]))) for r in rows)
            return f'kept {sel["n_kept"]} of {sel["n_fitted"]} (p >= 0.05 with 3 permutations); stability ' + ', '.join(r["stability"] for r in rows)
        check(f'{model}: sCCA component selection', selection)
        step('5_3 sCCA analysis', ['5_3_analyze_cca_models.py', rdir, '--n_perm', '50', '--max_graphs', '2', '--device', 'cpu', '--all_components'])
        if ok.get('5_3 sCCA analysis'):
            step('5_3 plots only', ['5_3_analyze_cca_models.py', rdir, '--plots_only', '--max_graphs', '2', '--all_components'])
            step('5_6 sCCA fit grid', ['5_6_scca_fit_report.py', '--datasets', 'cosmx', '--reasoning_dir', f'cosmx={rdir}', '--out_dir',
                                       os.path.join(root, f'report_{model}')])
        ann = os.path.join(root, 'marker_categories.csv') # category plots, then the tests on the synthetic gene sets
        with open(ann, 'w') as f: f.write('marker,lineage,function\n' + ''.join(f'm{k},{"a" if k < 3 else "b"},{"x" if k % 2 else "y"}\n' for k in range(6)))
        step('5_4 sCCA enrichment', ['5_4_scca_gene_set_enrichment.py', rdir, '--annotation', ann, '--gene_sets', gsets, '--all_components',
                                     '--min_size', '2', '--n_gene_perm', '200'])
        def enrichment_plots():
            d = os.path.join(record.plots_dir, 'scca_enrichment')
            for f in ('summary_dotplot.png', 'leading_edge_X_C1.png'): assert os.path.exists(os.path.join(d, f)), f'no {f}'
            with open(os.path.join(record.statistics_dir, 'scca_enrichment.csv')) as f: rows = list(csv.DictReader(f))
            cols = {r["collection"] for r in rows}
            assert {"hallmark", "curated_primary", "curated_secondary"} <= cols, f'collections {cols}'
            return f'{len(rows)} tests; summary dot plot and leading-edge panel written'
        if ok.get('5_4 sCCA enrichment'): check(f'{model}: sCCA enrichment plots', enrichment_plots)
        def scca():
            stats, meta = reasoning.load_statistics(os.path.join(record.model_dir, 'scca_stats.npz'))
            assert len(stats) == 4 and list(meta["ycols"]) == list(C["columns"]) and list(meta["markers"]) == [f'm{k}' for k in range(5)]
            assert list(meta["x_index"]) == list(range(5)) and stats[0].Mxy.shape[0] == 5, 'X without the dropped marker'
            n = sum(len(data_handling.load_omicsgraph(os.path.join(gdir, f)).vertices) for f in os.listdir(gdir))
            assert abs(sum(s.n for s in stats) - n) < 1e-6, 'every cell once (pair weights 1 / draws)'
            # one graph's pairs: X = the standardized input; each cell with its patch in each draw
            _, ds, _, _ = reasoning.load_combined(rdir, torch.device('cpu'))
            gf = sorted(ds.graphs)[0]
            X, Y, M = reasoning.graph_pairs(mdl, ds, gf, range(2), torch.device('cpu'))
            assert np.allclose(X, ((ds.graphs[gf].x - mdl.input_mean) / mdl.input_sd).numpy(), atol=1e-6)
            rows = np.where((P["graphs"] == gf[:-3]) & (P["draws"] == 0))[0]
            assert np.allclose(Y[:len(rows)], P["standardized"][rows].astype(np.float64), atol=1e-4), 'Y != the saved patches'
            assert np.allclose(np.asarray(M.sum(0)).ravel(), 1)
            from SORBET.reasoning.cca_model._statistics import CCASufficientStatistics as CSS
            full, sub = CSS.from_pairs(X, Y, M).select_x([0, 2, 4]), CSS.from_pairs(X[:, [0, 2, 4]], Y, M)
            assert all(np.allclose(getattr(full, k), getattr(sub, k)) for k in ('mean_x', 'Mxx', 'Mxy', 'Myy')), 'select_x != statistics of the X subset'
            ax_ = np.loadtxt(os.path.join(record.statistics_dir, 'scca_loadings_x.csv'), delimiter=',', skiprows=1, dtype=str)
            assert list(ax_[:, 0]) == [f'm{k}' for k in range(5)], 'loadings carry the reduced X'
            assert list(np.load(os.path.join(record.statistics_dir, 'scca_structure.npz'))["markers"]) == [f'm{k}' for k in range(5)]
            for fn in ('scca_loadings_x.csv', 'scca_loadings_y.csv', 'scca_null.csv', 'scca_graphs.csv', 'scca_response.csv', 'scca_head_alignment.csv', 'scca_variates.npz'):
                assert os.path.exists(os.path.join(record.statistics_dir, fn)), f'no {fn}'
            Vz = np.load(os.path.join(record.statistics_dir, 'scca_variates.npz'))
            assert Vz["u"].shape[0] == n and Vz["u"].shape == Vz["v"].shape
            return f'{len(stats)} folds, {n} cells, Y {len(meta["ycols"])} columns'
        if ok.get('5_3 sCCA analysis'): check(f'{model}: sCCA', scca)

        step('3_4 attributions', ['3_4_patch_attributions.py', rdir, '--max_graphs', '2'])
        def attributions():
            out = open(os.path.join(root, f'{model}_3_4 attributions.log')).read()
            errs = [float(e) for e in re.findall(r'to ([0-9.e+-]+)', out)]
            assert len(errs) == 2 and max(errs) < 1e-4, f'decomposition errors {errs}'
            for f in ('attribution_columns.csv', 'attribution_markers.csv', 'attribution_graphs.npz', 'attribution_graph_blocks.csv', 'attribution_patch_blocks.npz'):
                assert os.path.exists(os.path.join(record.statistics_dir, f)), f'no {f}'
            A = np.load(os.path.join(record.statistics_dir, 'attribution_graphs.npz'))
            assert np.allclose(A["contributions"].sum(1) + float(A["bias"]), A["readout"], atol=1e-6)
            return f'max decomposition error {max(errs):.1e}'
        if ok.get('3_4 attributions'): check(f'{model}: attribution sums', attributions)

        step('2_3 embedding plots', ['2_3_plot_cell_subgraph_embeddings.py', rdir])
        if ok.get('2_3 embedding plots'): # check-only parallel analysis: reproduces the saved map's count (both 100 permutations)
            def pa_check():
                out = run(['2_3_plot_cell_subgraph_embeddings.py', rdir, '--pa_check'], os.path.join(root, f'{model}_2_3_pa_check.log'))
                import re
                m = re.search(r'(\d+) permutations (\d+) .*?, 100 permutations (\d+) .*the saved map has (\d+)', out)
                assert m, out.strip().splitlines()[-1][:200]
                n_pcs = int(np.load(os.path.join(rdir, 'embeddings', 'subgraph_embedding_dimred_coords.npz'))['PCA'].shape[1])
                assert int(m.group(3)) == int(m.group(4)) == n_pcs, f'100-permutation count {m.group(3)}, saved {m.group(4)} / {n_pcs}'
                return f'{m.group(1)} permutations {m.group(2)} PCs, 100 permutations {m.group(3)} = the saved map'
            check(f'{model}: 2_3 --pa_check', pa_check)
        if ok.get('2_3 embedding plots'):
            step('3_1 IDWS', ['3_1_plot_idws_embeddings.py', rdir, '10', '-p', '1', '2', '--n_permutations', '200'])
            def idws():
                S = np.load(os.path.join(record.embeddings_dir, 'idw_scores.npz'))
                for k in ('p_1', 'p_2', 'z_p_2', 'null_mean_p_2', 'p_high_p_2', 'share_p_2', 'graphs', 'vertices', 'anchor_graphs'):
                    assert k in S.files, f'no {k} in {S.files}'
                assert len(S['p_2']) == len(C["labels"]) and np.all(np.abs(S['p_2']) <= 1 + 1e-9)
                # label anchors: score = share . u_graph; the null p-values in (0, 1]
                u = 2 * S['anchor_values'] - 1
                assert np.allclose(S['share_p_2'].astype(float) @ u, S['p_2'], atol=1e-5), 'score != share . u'
                assert np.all((S['p_high_p_2'] > 0) & (S['p_high_p_2'] <= 1)) and np.all(np.isfinite(S['z_p_2']))
                assert np.all(S['q_high_p_2'] >= S['p_high_p_2'] - 1e-12) and np.all(S['q_low_p_2'] <= 1), 'BH q below p'
                # probabilities as anchor values (u = 2p - 1), without cell / graph ids: one cell at 3, anchors at 0 and 1
                prob = reasoning.cell_niche_idws(np.array([[3.]]), np.array([[0.], [1.]]), ['a', 'b'], np.array([0.25, 1.0]), p=2, n_pcs=None, n_permutations=0)[0][2.0]['score'][0]
                # exclude_own_graph: a cell of graph a ignores a's patches (here: the score is graph b's value, share of a = 0)
                ex = reasoning.cell_niche_idws(np.array([[0.1], [0.9]]), np.array([[0.], [1.], [5.]]), ['a', 'b', 'a'], np.array([0., 1., 0.]), p=2,
                        n_permutations=0, cell_graphs=['a', 'b'], exclude_own_graph=True)[0][2.0]
                assert np.allclose(ex['score'], [1.0, -1.0]) and np.allclose(ex['share'][0], [0, 1]) and np.allclose(ex['share'][1], [1, 0]), f'exclude_own_graph: {ex}' 
                # its null holds the own label fixed: with every patch equally far, z = 0 for every cell (no leave-one-out shift)
                ang = np.linspace(0, 2 * np.pi, 24, endpoint=False); lab = np.repeat([1, 1, 0, 0, 0, 0], 4).astype(float)
                cn = reasoning.cell_niche_idws(np.zeros((6, 2)), np.c_[np.cos(ang), np.sin(ang)], np.repeat([f'g{i}' for i in range(6)], 4), lab, p=2,
                        n_permutations=500, cell_graphs=[f'g{i}' for i in range(6)], exclude_own_graph=True)[0][2.0]
                assert np.allclose(cn['z'], 0, atol=1e-6) and not np.isclose(cn['score'][0], cn['score'][2]), f'conditional null: z {cn["z"]}'
                from SORBET.reasoning.cell_niche_significance import sample_level_test
                t = sample_level_test(np.eye(6)[[1, 0, 3, 2, 5, 4]] * 0 + np.full((6, 6), 1 / 5) - np.eye(6) / 5, np.ones(6, bool), 2 * lab[::4] - 1, True, 200)
                assert abs(t['auroc'] - 0.5) < 1e-9 and t['p'] > 0.3, f'sample test without signal: {t}'
                # equal weight per graph: W_g = mean of its patches' d^-p (own graph excluded), against a brute-force loop
                rg = np.random.default_rng(1); npg = [1, 2, 3, 5, 8]; pg = np.repeat([f'g{i}' for i in range(5)], npg)
                Pp, Cc = rg.normal(size=(len(pg), 3)), rg.normal(size=(12, 3)); cgs = [f'g{i % 5}' for i in range(12)]
                gl = np.array([1., 0., 1., 0., 0.]); bf = []
                for c, g in zip(Cc, cgs):
                    W = np.array([0. if f'g{k}' == g else np.mean(np.linalg.norm(Pp[pg == f'g{k}'] - c, axis=1) ** -2.) for k in range(5)])
                    others = [k for k in range(5) if f'g{k}' != g]; uo = 2 * gl[others] - 1
                    bf.append((W @ (2 * gl - 1) / W.sum(), W / W.sum(), W[others] @ np.full(4, uo.mean()) / W.sum()))
                eq = reasoning.cell_niche_idws(Cc, Pp, pg, gl[[int(g[1:]) for g in pg]], p=2, n_permutations=4000, cell_graphs=cgs,
                        exclude_own_graph=True)[0][2.0]
                assert np.allclose(eq['score'], [b[0] for b in bf]) and np.allclose(eq['share'], [b[1] for b in bf], atol=1e-6), 'IDWS != per-graph mean weights'
                assert np.allclose(eq['null_mean'], [b[2] for b in bf], atol=0.03), f'null mean {eq["null_mean"]} != {[b[2] for b in bf]}'
                ref = (-0.5 / 9 + 1.0 / 4) / (1 / 9 + 1 / 4)
                assert np.isclose(prob, ref), f'IDWS with probabilities {prob} != {ref}'
                return f'IDWS range [{S["p_2"].min():.2f}, {S["p_2"].max():.2f}]'
            if ok.get('3_1 IDWS'):
                check(f'{model}: IDWS scores', idws)
                step('3_2 IDWS cell plots', ['3_2_plot_idws_cell_plots.py', rdir, '--locations_file', locs, '-p', '2'])
                step('3_2 IDWS z maps (positions)', ['3_2_plot_idws_cell_plots.py', rdir, '-p', '2', '--value', 'z'])

        # niche analysis: gated states (m0 high: A; m1 high and m0 low: B; within B, m3 high: B3), model states, niches,
        # patient-level tests with the readout decomposition, pseudobulk markers
        gates = os.path.join(root, 'gates.csv')
        with open(gates, 'w') as f: f.write('type,parent,rule\nA,,m0\nB,,m1;-m0\nB3,B,m3\n')
        step('4_0 states (gates)', ['4_0_cell_states.py', rdir, gdir, '--gates', gates, '--key', 'norm'])
        step('4_0 states (model)', ['4_0_cell_states.py', rdir, gdir, '--model_states', '3'])
        if ok.get('4_0 states (gates)'):
            step('4_1 niches', ['4_1_niches.py', rdir, gdir, '--k', '4', '--stability_ks', '3', '4', '--stability_seeds', '2', '--n_perm', '3'])
            def niches_need_k(): # no default number of niche types (an unchosen K was fitted silently before)
                env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
                r = subprocess.run(PY + [os.path.join(HERE, '4_1_niches.py'), rdir, gdir], cwd=ROOT, capture_output=True, text=True, env=env)
                assert r.returncode != 0 and '--k' in r.stderr and 'required' in r.stderr, f'exit {r.returncode}: {r.stderr.strip()[-200:]}'
                return 'refused without --k'
            check(f'{model}: 4_1 requires --k', niches_need_k)
        if ok.get('4_1 niches'):
            step('4_2 niche response', ['4_2_niche_response.py', rdir, '--n_boot', '100', '--n_perm', '20', '--n_omnibus', '199', '--draws', '2',
                                        '--device', 'cpu', '--min_cells', '5'])
            step('4_3 niche markers', ['4_3_niche_markers.py', rdir, gdir, '--values', 'key', '--key', 'norm', '--min_cells', '5', '--min_units', '2',
                                       '--n_omnibus', '199', '--n_perm', '10', '--enrich', '--enrich_groups', 'all', '--gene_sets', gsets, '--min_size', '2'])
            def niche_enrichment():
                assert os.path.exists(os.path.join(record.plots_dir, 'niche_enrichment_types.png')), 'no niche_enrichment_types.png'
                with open(os.path.join(record.statistics_dir, 'niche_enrichment_types.csv')) as f: return f'{len(list(csv.DictReader(f)))} sets x groups; dot plot written'
            if ok.get('4_3 niche markers'): check(f'{model}: niche enrichment plot', niche_enrichment)
            if ok.get('4_2 niche response') and ok.get('4_3 niche markers'): # S8: refits at other k-means seeds, tagged; 4_7 matches them
                n2 = ['--n_boot', '100', '--n_perm', '20', '--n_omnibus', '199', '--draws', '2', '--device', 'cpu', '--min_cells', '5']
                n3 = ['--values', 'key', '--key', 'norm', '--min_cells', '5', '--min_units', '2', '--n_omnibus', '199', '--n_perm', '10']
                for sd in ('0', '1'): # seed 0 under a tag: the reference refitted, which 4_7 must match exactly
                    step(f'4_1 niches seed {sd}', ['4_1_niches.py', rdir, gdir, '--k', '4', '--stability_ks', '--n_perm', '3', '--seed', sd, '--tag', f'_seed{sd}'])
                    step(f'4_2 niche response seed {sd}', ['4_2_niche_response.py', rdir, '--tag', f'_seed{sd}'] + n2)
                    step(f'4_3 niche markers seed {sd}', ['4_3_niche_markers.py', rdir, gdir, '--tag', f'_seed{sd}'] + n3)
                def niche_seeds():
                    import pandas as pd
                    out = run(['4_7_niche_seeds.py', rdir, '--seeds', '0', '1', '--markers'], os.path.join(root, f'{model}_4_7.log'))
                    M = pd.read_csv(os.path.join(record.statistics_dir, 'niche_seeds_matching_types.csv'))
                    T = pd.read_csv(os.path.join(record.statistics_dir, 'niche_seeds_tests_types.csv'))
                    m0 = M[M.seed == 0]
                    assert np.allclose(m0.ari, 1) and np.allclose(m0.jaccard, 1) and (m0.niche_ref == m0.niche_seed).all(), m0.to_string()
                    # the reference refitted at seed 0: every test identical (the main files are untouched by the tagged runs)
                    ref = T[T.fit == "reference"].set_index(["family", "feature"]).sort_index()
                    tag0 = T[(T.fit == "seed") & (T.seed == 0)].set_index(["family", "feature"]).sort_index()
                    assert ref.index.equals(tag0.index), 'tagged seed 0 has other tests than the main fit'
                    assert np.allclose(ref.delta.values, tag0.delta.values, equal_nan=True) and np.allclose(ref.q.values, tag0.q.values, equal_nan=True), \
                        'tagged seed 0 differs from the main fit'
                    assert {'markers_omnibus', 'composition_omnibus', 'abundance'} <= set(T.family), set(T.family)
                    m1 = M[M.seed == 1]
                    assert sorted(m1.niche_seed) == sorted(m1.niche_ref), 'the matching is not one to one'
                    # match quality in the tests and the summary: a seed's test carries its niche pair's Jaccard; the reference and the
                    # seed-0 refit are matched everywhere; matched counts never exceed the fits the test exists in; omnibus rows carry no sign
                    Sm = pd.read_csv(os.path.join(record.statistics_dir, 'niche_seeds_summary_types.csv'))
                    assert (T[T.fit == "reference"].jaccard == 1).all() and (tag0.jaccard == 1).all() and tag0.matched.all()
                    t1 = T[(T.fit == "seed") & (T.seed == 1)]
                    j1 = dict(zip(m1.niche_ref, m1.jaccard))
                    assert np.allclose(t1.jaccard, [j1[f.split(':')[0]] for f in t1.feature], atol=1e-3), 'a seed-1 test without its niche pair\'s Jaccard'
                    assert ((t1.jaccard >= 0.3) == t1.matched).all()
                    assert (Sm.matched_with_q <= Sm.seeds_with_q).all() and (Sm.matched_with_q <= Sm.matched_fits).all() and (Sm.matched_fits <= Sm.seeds).all() \
                        and (Sm.seeds <= Sm.of_seeds).all() and (Sm.of_seeds == 3).all(), 'niche_seeds_summary: inconsistent fit counts'
                    assert Sm[Sm.family.isin(['composition_omnibus', 'markers_omnibus'])].sign_differs.isna().all(), 'sign_differs on an omnibus statistic'
                    return f'seed 0 refit = the main fit (ARI 1); seed 1 ARI {m1.ari.iloc[0]:.2f}, {len(T)} test rows'
                if ok.get('4_3 niche markers seed 1'): check(f'{model}: 4_7 niche seeds', niche_seeds)
            if ok.get('3_1 IDWS'):
                step('3_1 IDWS sample tests per niche', ['3_1_plot_idws_embeddings.py', rdir, '10', '--from_scores', '--n_sample_permutations', '200',
                                                         '--min_cells', '3'])
        def niche_check():
            from SORBET.reasoning import niches as N
            Z = np.load(os.path.join(record.embeddings_dir, 'niches_types.npz'))
            S = N.load_states(os.path.join(record.statistics_dir, 'cell_states_types.csv'))
            names = [str(s) for s in Z["state_names"]]
            n = sum(len(data_handling.load_omicsgraph(os.path.join(gdir, f)).vertices) for f in os.listdir(gdir))
            assert len(Z["niche"]) == n and Z["composition"].shape == (n, 3 * len(names))
            # composition of a few cells against OmicsGraph's own k-hop neighbourhoods (rings = ball(k) - ball(k-1))
            g = str(Z["graph_ids"][0]); og = data_handling.load_omicsgraph(os.path.join(gdir, f'{g}.hdf5'))
            rows = np.where(Z["graphs"].astype(str) == g)[0]
            for i in (0, 17, 60):
                v = og.vertices[i]; assert str(Z["vertices"][rows[i]]) == str(v)
                ball = lambda k: set().union(*[set(og.get_khop_neighborhood(v, j)) for j in range(1, k + 1)], {v}) if k else {v}
                for h in range(1, 4):
                    ring = ball(h) - ball(h - 1)
                    st = [S[g].get(str(u), 'unassigned') for u in ring]; st = [x for x in st if x != 'unassigned']
                    ref = np.array([st.count(s) / max(len(st), 1) for s in names])
                    got = Z["composition"][rows[i], (h - 1) * len(names):h * len(names)]
                    assert np.allclose(got, ref, atol=1e-6), f'cell {i} hop {h}: {got} != {ref}'
            import csv as _csv
            fam = {r["family"]: r for r in _csv.DictReader(open(os.path.join(record.statistics_dir, 'niche_response_types_families.csv')))}
            assert {"abundance", "oe", "composition", "cell_logit", "readout"} <= set(fam), sorted(fam)
            comp = list(_csv.DictReader(open(os.path.join(record.statistics_dir, 'niche_composition_types.csv'))))
            assert len(comp) == 4 and all(0 < float(r["p"]) <= 1 for r in comp if r["p"] != 'nan'), comp
            grp = list(_csv.DictReader(open(os.path.join(record.statistics_dir, 'niche_markers_types_groups.csv'))))
            mk = list(_csv.DictReader(open(os.path.join(record.statistics_dir, 'niche_markers_types.csv'))))
            assert grp and {"t", "q_all", "q_bb"} <= set(mk[0]), list(mk[0])
            # q_bb only in selected groups, and never below the within-group q
            sel = {r["group"] for r in grp if r["selected"] == "1"}
            assert all((r["q_bb"] == 'nan') == (r["group"] not in sel) for r in mk if r["p"] != 'nan'), 'q_bb outside the selected groups'
            assert all(float(r["q_bb"]) >= float(r["q"]) - 1e-9 for r in mk if r["group"] in sel and r["p"] != 'nan')
            R = {r["unit"]: r for r in _csv.DictReader(open(os.path.join(record.statistics_dir, 'niche_readout_types.csv')))}
            # independent recomputation (a loop over patches and their cells, the niche of each cell by its vertex id) over
            # the 2 draws 4_2 used; and the readout against the model's own
            mdl_c, ds_c, _, _ = reasoning.load_combined(rdir, torch.device('cpu'))
            mdl_c.eval()
            niche_of = {(str(g), str(v)): int(n) for g, v, n in zip(Z["graphs"], Z["vertices"], Z["niche"])}
            for gf in sorted(ds_c.graphs)[:4]:
                gid = gf[:-3]; contrib, ro = np.zeros(4), 0.0
                for d in range(2):
                    data = ds_c.batch([gf], [d], 'cpu'); hk = data.hierarchy_kwargs()
                    with torch.no_grad(): o = mdl_c.forward_full(data.x, data.edge_index, data.batch, **hk)
                    a1 = hk['assign_1'].numpy(); al = (o["attention"] * o["instance"]).numpy(); ro += float(o["readout"][0]) / 2
                    for p in range(int(a1.max()) + 1):
                        cells = np.where(a1 == p)[0]
                        for c in cells: contrib[niche_of[(gid, str(ds_c.vertex_ids[gf][c]))]] += al[p] / len(cells) / 2
                r = R[gid]
                got = np.array([float(r[f'N{j}']) for j in range(4)])
                assert np.allclose(got, contrib, atol=1e-4), f'{gid}: readout shares {got} != recomputed {contrib}'
                assert abs(float(r["readout"]) - ro) < 1e-4, f'{gid}: readout {r["readout"]} != the model\'s {ro}'
            assert os.path.exists(os.path.join(record.statistics_dir, 'niche_markers_types.csv'))
            return f'{n} cells, {len(names)} states, {len(fam)} families; compositions match OmicsGraph rings; readout shares = an independent recomputation'
        if ok.get('4_3 niche markers') and ok.get('4_2 niche response'): check(f'{model}: niches', niche_check)
        def idws_niches():
            import csv as _csv
            rows = list(_csv.DictReader(open(os.path.join(record.statistics_dir, 'idws_niche_types.csv'))))
            assert rows and {"niche", "auroc", "rel_auroc", "rel_q"} <= set(rows[0]), rows[:1]
            return f'{len(rows)} niche x p rows'
        if ok.get('3_1 IDWS sample tests per niche'): check(f'{model}: IDWS per niche type', idws_niches)

        # attribution stability (3_5): per-split models of a cross-validation run with two seeds
        cv = os.path.join(root, f'learning_cv_{model}')
        step('1_0 splits (stability)', ['1_0_setup_model.py', gdir, cv, '--n_folds', '3', '--n_repeats', '1', '--seed', '0'])
        step('1_1 per-split models', ['1_1_fit_sgc_model.py', cv, gdir, 'norm', f'cv_{model}'] + fit[5:fit.index('--all_graphs')] +
             ['--epochs', '20', '--test_draws', '2', '--device', 'cpu', '--seed', '0', '1', '--save_models'] +
             (['--hidden', '8'] if model not in ('sgc', 'kern') else []))
        if ok.get('1_1 per-split models'):
            step('3_5 attribution stability', ['3_5_attribution_stability.py', rdir, cv, '--run', f'cv_{model}', '--C', '0.1'])
        def stability():
            from SORBET.reasoning import marker_agreement as MA
            fps = sorted(__import__('glob').glob(os.path.join(cv, 'repeat_0', 'models', f'cv_{model}_s*_C0.1', 'split_*.pt')))
            assert len(fps) == 6, f'{len(fps)} saved models (3 splits x 2 seeds)'
            m, info = learning.load_patch_model(fps[0], torch.device('cpu'))
            mk = [str(x) for x in info["markers"]]; cols = reasoning.column_names(m, mk); w = m.head.weight[0].detach().numpy()
            s, a = MA.head_marker_scores(w, cols, mk)
            for i, x in enumerate(mk):
                j = [c for c, name in enumerate(cols) if name.split('|')[0] == x]
                assert np.isclose(s[i], w[j].sum()) and np.isclose(a[i], np.abs(w[j]).sum()), f'{x}: per-marker scores'
            rows = list(csv.DictReader(open(os.path.join(record.statistics_dir, 'attribution_stability.csv'))))
            got = {(r["comparison"], r["metric"]): int(r["n"]) for r in rows}
            assert got[("same_training_set", "rho")] == 3 and got[("different_training_sets", "rho")] == 12 and got[("split_vs_combined", "rho")] == 6, got
            mrows = list(csv.DictReader(open(os.path.join(record.statistics_dir, 'attribution_stability_markers.csv'))))
            assert len(mrows) == len(mk) and all(0 <= float(r["top_k_fraction"]) <= 1 for r in mrows)
            return f'{len(fps)} models; pairs 3 same / 12 different / 6 against the combined model; per-marker scores = column sums'
        if ok.get('3_5 attribution stability'): check(f'{model}: attribution stability', stability)

        # concordance of the readouts (5_5)
        step('5_5 marker concordance', ['5_5_marker_concordance.py', rdir, '--niche_groups', 'all', '--all_components'])
        def concordance():
            from SORBET.reasoning import marker_agreement as MA
            from SORBET.reasoning import testing as T
            rows = list(csv.DictReader(open(os.path.join(record.statistics_dir, 'marker_concordance_scores.csv'))))
            names = [c for c in rows[0] if c != 'marker']
            assert {'tissue mean', 'model_weight'} <= set(names), names
            _, ds_c, _, _ = reasoning.load_combined(rdir, torch.device('cpu'))
            mdl_c, _ = learning.load_patch_model(os.path.join(record.model_dir, 'combined_model.pt'), torch.device('cpu'))
            ids = sorted(ds_c.graphs)
            P = np.stack([((ds_c.graphs[g].x.numpy() - mdl_c.input_mean.numpy()) / mdl_c.input_sd.numpy()).mean(0) for g in ids])
            y = np.array([ds_c.label(g) for g in ids], dtype=float)
            t = T.moderated_t(P.astype(np.float64), y[:, None])["t"][0]
            got = np.array([float(r['tissue mean']) for r in rows])
            assert np.allclose(got, t, rtol=1e-3, atol=1e-4), 'tissue mean t differs from a recomputation'
            assert got[0] > 2 and np.argmax(got) == 0, f'the planted marker m0 (higher in label 1) should lead: {np.round(got, 2)}'
            same = MA.pair_agreement(got, got, 3)
            assert same["rho"] == 1 and same["jaccard"] == 1 and same["sign_agreement"] == 1, same
            pairs = list(csv.DictReader(open(os.path.join(record.statistics_dir, 'marker_concordance.csv'))))
            assert len(pairs) == len(names) * (len(names) - 1) // 2
            return f'{len(names)} readouts ({", ".join(names[:4])}...), {len(pairs)} pairs; tissue mean t recomputed; m0 leads'
        if ok.get('5_5 marker concordance'): check(f'{model}: marker concordance', concordance)

    def test_statistics(): # SORBET.reasoning.testing and the relative IDWS contrast, on planted data
        from SORBET.reasoning import testing as T
        from SORBET.reasoning.cell_niche_significance import sample_level_test
        rng = np.random.default_rng(3)
        n, G = 20, 200
        P = rng.normal(0, 1, (n, G)) * rng.gamma(3, 0.3, G); y = (np.arange(n) < 9).astype(int); P[y == 1, :10] += 1.5
        Y = T.permutation_matrix(y, 30, rng)
        r = T.moderated_t(P, Y, trend=True)
        one = T.moderated_t(P, Y[:, [7]], trend=True)
        assert np.allclose(r["t"][7], one["t"][0]) and np.allclose(r["p"][7], one["p"][0], equal_nan=True), 'moderated t: columns depend on each other'
        assert np.mean(r["p"][0, :10] < 0.01) > 0.5 and np.mean(r["p"][0, 10:] < 0.01) < 0.05, 'moderated t: planted markers'
        bad = T.moderated_t(P[:6], np.array([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1]]).T)
        assert np.isfinite(bad["t"][0]).all() and np.isnan(bad["t"][1]).all(), 'a single-label column must give NaN'
        st = np.array([5., 1., 7., 5., 2.])
        assert np.allclose(T.omnibus_p(st), [3 / 5, 1, 1 / 5, 3 / 5, 4 / 5]), T.omnibus_p(st)
        X = rng.random((12, 4)); yy = np.r_[np.ones(5), np.zeros(7)]
        D = ((X[:, None] - X[None]) ** 2).sum(2); g1, g0 = yy == 1, yy == 0 # PERMANOVA from distances (Anderson 2001)
        sst = D.sum() / 2 / 12; ssw = D[np.ix_(g1, g1)].sum() / 2 / 5 + D[np.ix_(g0, g0)].sum() / 2 / 7
        assert np.isclose(T.permanova_two_group(X, yy[:, None])[0], (sst - ssw) / (ssw / 10)), 'PERMANOVA pseudo-F'
        sel, qb = T.benjamini_bogomolov(np.array([1e-4, 0.5, 0.9, 1e-3]), [np.array([0.01, 0.2])] * 4, 0.05)
        assert list(sel) == [True, False, False, True] and np.allclose(qb[0], [0.02, 0.4]) and np.isnan(qb[1]).all(), (sel, qb)
        member = np.zeros((2, G), bool); member[0, :10] = True; member[1, rng.choice(np.arange(10, G), 10, replace=False)] = True
        g = T.gsea_permutation(r["t"], member)
        assert g["p"][0] < 0.1 and g["nes"][0] > 0 and g["p"][1] > 0.05, f'GSEA: planted set p {g["p"][0]:.3f}, random set p {g["p"][1]:.3f}'
        # the relative IDWS contrast: group cells resemble same-label samples more than the sample's other cells
        lab = np.r_[np.ones(5), -np.ones(5)]; M_rest = np.full((10, 10), 0.1)
        M_grp = np.array([np.where(lab == lab[i], 0.15, 0.05) for i in range(10)])
        rt = sample_level_test(M_grp, np.ones(10, bool), lab, True, 500, reference=M_rest)
        assert rt["auroc"] == 1.0 and rt["p"] < 0.02, rt
        return f'moderated t (columns independent, planted markers found), omnibus p, PERMANOVA, BB, GSEA, relative IDWS'
    check('testing statistics', test_statistics)

    n_fail = sum(not ok for _, ok in RESULTS)
    print(f'\n{len(RESULTS) - n_fail} / {len(RESULTS)} checks passed' + (f'; FAILED: {", ".join(n for n, ok in RESULTS if not ok)}' if n_fail else '') +
          f'; logs in {root}')
    sys.exit(1 if n_fail else 0)
