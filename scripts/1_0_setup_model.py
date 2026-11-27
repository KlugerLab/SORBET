"""Cross-validation splits of a dataset: --n_repeats repeats of stratified --n_folds-fold splits over the graphs' labels,
each written as a split record <output_dirpath>/repeat_<r>/ (data_split.json: per fold [train, val, test] graph ids, and
the output directories of the fits: perf/, models/, ...). Every fit and baseline trains on train + val and tests on
test, so each graph is tested once per repeat. One graph per patient: CosMx one FOV per patient (checked by
0_preprocess_cosmx_melanoma.py), CODEX one graph per patient (its cores together), IMC 29 ROIs of 29 patients (one ROI per
patient, confirmed with the data's source; the code cannot check it: the ROI file names carry no patient id), so the
splits are patient-level. --patients (a CSV with columns graph, patient) checks it: the script stops if a graph has no
patient or a patient has several graphs (the splits themselves are unchanged).

It stops if the learning directory already has results (perf/ runs of earlier splits) or extra repeat_* folders, unless
--force: the old runs would no longer match their splits.

--seed makes the splits reproducible (graph ids sorted, one generator per repeat: [seed, repeat]); without it they use
the global numpy generator (as the published splits; publish the data_split.json files with the results).

Usage: python3 scripts/1_0_setup_model.py <graphs_dirpath> <output_dirpath> [--n_folds 5] [--n_repeats 10] [--seed 0]
           [--patients patients.csv]
"""
import os

import numpy as np

import SORBET.data_handling as data_handling
import SORBET.learning as learning
from SORBET.learning import atomic_json
from _fold_io import digest

def check_patients(graph_ids: list, patients_fpath: str):
    """Stops unless every graph has a patient in the CSV (columns graph, patient; one row per graph, no blank patient)
    and no patient has several graphs
    """
    import csv
    from collections import defaultdict
    with open(patients_fpath) as f:
        rows = list(csv.DictReader(f))
    assert rows and {'graph', 'patient'} <= set(rows[0]), f'--patients {patients_fpath}: needs the columns graph, patient'
    names = [r['graph'].strip() for r in rows]
    twice = sorted({g for g in names if names.count(g) > 1})
    assert not twice, f'--patients {patients_fpath}: {len(twice)} graphs on several rows (e.g. {twice[:3]})'
    patient = {r['graph'].strip(): r['patient'].strip() for r in rows}
    blank = [g for g in graph_ids if g in patient and not patient[g]]
    assert not blank, f'--patients {patients_fpath}: blank patient for {len(blank)} graphs (e.g. {blank[:3]})'
    missing = [g for g in graph_ids if g not in patient]
    assert not missing, f'--patients {patients_fpath}: no patient for {len(missing)} graphs (e.g. {missing[:3]})'
    by_patient = defaultdict(list)
    for g in graph_ids: by_patient[patient[g]].append(g)
    repeated = {p: gs for p, gs in by_patient.items() if len(gs) > 1}
    assert not repeated, (f'--patients {patients_fpath}: {len(repeated)} patients with several graphs (the splits are by graph, so they '
                          f'would not be patient-level): {dict(list(repeated.items())[:5])}')
    print(f'--patients: {len(graph_ids)} graphs of {len(by_patient)} patients, one graph per patient')

def setup_folds(graphs_dirpath: str, output_dirpath: str, n_folds: int = 5, n_repeats: int = 10, seed: int = None, force: bool = False,
        patients_fpath: str = None):
    """Writes the split records (see module docstring). Stops when output_dirpath already has repeat_* records with
    results (perf/ runs: they belong to the old splits and would be paired with the new ones) or more repeat_* folders
    than n_repeats, unless force
    """
    import glob
    existing = sorted(glob.glob(os.path.join(output_dirpath, 'repeat_*')), key=lambda d: int(d.rsplit('_', 1)[-1]))
    with_runs = [d for d in existing if os.path.isdir(os.path.join(d, 'perf')) and os.listdir(os.path.join(d, 'perf'))]
    extra = [d for d in existing if int(d.rsplit('_', 1)[-1]) >= n_repeats]
    if (with_runs or extra) and not force:
        raise SystemExit(f'{output_dirpath}: {len(with_runs)} repeat_* records already have results (perf/) and {len(extra)} are beyond '
                         f'--n_repeats {n_repeats}; new splits would be mixed with them. Use a new learning directory, remove these, '
                         f'or pass --force (the old results then no longer match their splits).')
    graph_label_map = dict()
    for ifile in data_handling.graph_files(graphs_dirpath):
        igraph = data_handling.load_omicsgraph(os.path.join(graphs_dirpath, ifile))
        graph_label_map[os.path.splitext(ifile)[0]] = int(np.ravel(igraph.graph_label)[0])
    if patients_fpath is not None: check_patients(sorted(graph_label_map), patients_fpath)
    os.makedirs(output_dirpath, exist_ok=True)
    splits = []
    for repeat in range(n_repeats):
        rng = None if seed is None else np.random.default_rng([seed, repeat])
        splits.append([list(fold) for fold in learning.stratified_kfold_split(graph_label_map, n_folds, include_validation=True, rng=rng)])
    atomic_json(os.path.join(output_dirpath, 'cv_plan.json'), {
        "repeats": list(range(n_repeats)), "n_folds": n_folds, "labels": graph_label_map,
        "split_digests": [digest(split) for split in splits]})
    for repeat, split in enumerate(splits):
        output_repeat_dirpath = os.path.join(output_dirpath, f'repeat_{repeat}')
        os.makedirs(output_repeat_dirpath, exist_ok=True)
        learning.create_data_split_record(split, output_repeat_dirpath)
    print(f'{len(graph_label_map)} graphs ({sum(graph_label_map.values())} positive): {n_repeats} repeats x {n_folds} folds -> {output_dirpath}')

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("graphs_dirpath", type=str, help="Directory of the OmicsGraph files")
    parser.add_argument("output_dirpath", type=str, help="Learning directory (repeat_* records are written here)")
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--n_repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=None, help="Seed of reproducible splits (default: unseeded)")
    parser.add_argument("--patients", type=str, default=None, help="CSV (graph, patient): stop unless every patient has one graph")
    parser.add_argument("--force", action="store_true", help="Write over split records that already have results")
    opts = parser.parse_args()
    setup_folds(opts.graphs_dirpath, opts.output_dirpath, opts.n_folds, opts.n_repeats, opts.seed, opts.force, opts.patients)
