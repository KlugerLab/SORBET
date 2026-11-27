"""Fits the patch models (SORBET.learning SGCSorbet, KernelSorbet, their fast versions, and the learned models
ConvSorbet and SGCProjSorbet; see SORBET/learning/train_sgc.py) on the repeated cross-validation splits of a learning directory. The
reference model (sgc_nf) is --model sgc with the defaults.

Data:
    - torch graphs from the OmicsGraphs (normalization_key); --graph rebuilds the edges from the cell coordinates (knn:K
      symmetrized, radius:R, delaunay[:max_length]; in the units of --locations), --keep_edges adds the original ones;
      --correct total | pcK regresses a label-free per-cell intensity factor out of every marker (fit on all cells)
    - cell coordinates: --locations (points, or polygons: their centroid) x --px_size (um)
    - partitions: --partition spacings (um; levels), --partition_bank draws per graph and seed, anchored by --marker
      (its normalized values, or raw with --anchor_raw; none: uniform); cached in --partition_cache
      (default <learning_dirpath>/partition_cache)
    - standardization: --standardize train (default: mean / sd over the cells of each split's training graphs; no test
      graph enters them) or all (over all cells of all graphs: label-free but transductive; the ladder's std_all
      row). --all_graphs has no held-out graphs and uses all cells
Model: --model
    sgc     fixed propagation: --hops, --propagation; + --ppr (personalized PageRank, --alpha, --ppr_steps), + fixed
            neighbour --aggregators (max, min, std)
    kern    Gaussian distance kernels: --bandwidths, --kernel_radius
    sgcproj sgc with a learned projection per hop, [X | S X T_1 | ... | S^K X T_K] (SGCProjSorbet; the own markers pass
            through, as the learned layers' input columns): --hops, --hidden (columns per hop), --propagation, --proj_init,
            --freeze_proj, --project_input (X T_0 in place of X); fitted as the learned layers below (epochs chosen
            out-of-fold, --conv_C on the projections and the graph-derived columns, --bn_momentum 1)
    sage, gcn, gin, gat, gatv2   learned layers (ConvSorbet): --layers, --hidden, --conv_aggr (sage), --heads (gat),
            --dropout, --edge_dropout, --conv_C (L2 of the conv weights and columns; default C); epochs chosen
            out-of-fold by default (--no_select: --epochs), exact standardization statistics (--bn_momentum 1)
and --stats, --readout, --instance_weight, --head_clip, --bn_momentum (default 0.1; 1 for the learned models and with
--select); --slow:
the pure sgc / kern models (statistics recomputed every step) instead of the cached fast ones (same results up to
floating point; the learned models are never cached).
Training (per seed, C, repeat and split): --calibration crossfit (inner folds, calibration on out-of-fold readouts,
refit; fit_sgc_crossfit) or none (one fit); --epochs, --lr, --C (l2 = 1 / (2 C --c_draws n_patches)), --folds,
--oof_draws, --test_draws, --calibration_steps, --calibration_lr; epoch selection (--select / --no_select; default on
for the learned models) checkpoints every --eval_step epochs, --smooth, --patience (0: no early stopping). Generators: numpy [seed, repeat, split], torch
seed * 1000 + repeat * 10 + split.

Controls and sensitivity options (the ablation study):
    --null shuffle_cells | rewire | permute_labels (--null_seed): features permuted across each graph's cells (positions,
        edges, anchors and partitions kept); the model's cell graph rewired at random with the same degrees
        (--rewire_swaps double-edge swaps per edge, default 10: ~0.2% of the edges survive; partitions keep the spatial graph); per repeat, the graph labels permuted within each test fold of its splits (each fold
        keeps its class counts, so no test fold has one class and every training set has the reference's balance;
        numpy generator [null_seed, repeat, 7]; the runs record the permuted labels and are scored against them)
    --fixed_mixture: equal weights over --stats instead of the learned per-column mixture
    --pool_stats mean q75 q90 max: the graph readout as a mixture of statistics of the patch logits, fitted with the
        calibration (default mean: the weighted mean)
    --reweight softmax | gated: the readout weights reweighted per patch, fitted with the calibration on the patches of
        the inner held-out graphs (fit_readout_weights). softmax: weight x exp(tau x patch logit / sd), one parameter
        (tau 0: the fixed weights). gated: weight x exp(gated attention on the patch columns; Ilse et al. 2018), hidden
        width --reweight_hidden, penalty --reweight_l2; sgc and kern only. The inner fits and the refit are unchanged.
        No oof_<i>.json is written: the weights are fitted on the inner held-out graphs, so their probabilities are
        fitted values, and the Youden threshold of these runs comes from the other splits (1_3_summarize_ablation.py)
    --train_fraction f: a stratified fraction of each split's training graphs (the test graphs unchanged)
    --label_file F: the labels of a CSV graph,label (0 / 1) instead of the graphs' own, e.g. the slide: the batch signal
        the model could use (1_8_clinical_confounding.py writes the CosMx slide labels); the splits are kept
    --label_noise f: per split, the labels of round(f x n) training graphs of each class flipped (numpy generator
        [seed, repeat, split, 2]; the test labels true): robustness to label noise
    --drop_markers / --drop_markers_file: input markers removed after the intensity correction
    --project_file CSV: the cells' inputs replaced by their projections onto directions (marker x direction weights, on the
        markers z-scored over all cells; 5_9_scca_directions.py); default off
    --features types (--cell_types CSV) | geometry: the cells' inputs replaced by their one-hot cell type (cell identity
        without the profile: the model sees the types' neighbourhood compositions) or by geometry alone (log degree,
        log cells within 25 um, log mean distance to the 6 nearest cells; no omics; the anchor marker still sets the
        patch weights unless --marker none) (SORBET.learning.data_loading.cell_features)
    --graph knn:K | radius:R | delaunay with --partition_graph <the reference's graph>: the model's cell graph changed, the
        patches kept (without it the partitions are cut on the new graph too)
    --correct total, --standardize all, --graph knn:K | radius:R | delaunay, --partition, --marker none, --readout,
        --instance_weight, --C, --epochs, --head_clip, --bn_momentum, --calibration none (see above)

Combined model (--all_graphs --reasoning_dir DIR): one model
fitted on all graphs (the first --seed and --C; calibration cross-fitted on inner folds of all graphs; epochs selected
as above), saved with its data options to DIR/models/combined_model.pt (SORBET.learning.load_patch_model) for the
interpretability analyses (cell / patch embeddings, attributions); no split outputs.

Output (per seed s and C c): perf runs <output_dirname>_{f,p,a}_s<s>_C<c>/split_<i>.json (graph ids,
labels, probabilities, AUROC; p also the test patches'), train_<i>.json (train AUROC, the loss per epoch, trainable parameters, flipped labels), selection_<i>.json (f:
the calibration, chosen epochs, the inner folds' best / last checkpoints and curves), oof_<i>.json (f, with --calibration crossfit and
no --reweight: the training graphs' ids, labels and inner out-of-fold probabilities, for the split's Youden threshold; a file left by an
earlier fit of the name is removed otherwise); f the model, p the uncalibrated mean patch probability, a the model with the graph-derived columns
ablated (f - a: what the graph adds). --save_models: models_dir/<output_dirname>_s<s>_C<c>/split_<i>.pt (model class,
arguments, state dict).

Example (IMC):
    python3 scripts/1_1_fit_sgc_model.py outputs/IMC/learning/ data/IMC/graphs/ asinh_c5_rq995 sgc_imc \\
        --locations data/IMC/cell_locations.p --graph knn:6 --marker Cell_148Nd_PANCK --anchor_raw \\
        --model sgc --seed 0 1 2 --C 0.1
"""
import os, glob, json, time
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from _fold_io import fit_repeat # the fit's record on disk
import SORBET.learning as learning
import SORBET.baselines.evaluation as baseline_eval # the perf format

# the dataset functions live in SORBET.learning.data_loading (shared with the interpretability scripts); imported here
# under their names (the smoke tests call them as attributes of this script)
from SORBET.learning.data_loading import intensity_correction, anchor_distribution, load_dataset, rewire_edges, subsample_train, fold_permuted_labels

def write_perf(perf_dir: str, idx: int, ids, labels, probs, patches=((), (), ())):
    """One fold's predictions in the SORBET perf format (SORBET.baselines.evaluation.write_perf)
    """
    baseline_eval.write_perf(perf_dir, idx, ids, labels, probs, *patches)

def build_parser():
    """The command-line options (also used to reconstruct the settings of runs fitted before they were recorded)
    """
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("learning_dirpath", type=str, help="Directory with the repeat_* split records")
    parser.add_argument("graphs_dirpath", type=str)
    parser.add_argument("normalization_key", type=str)
    parser.add_argument("output_dirname", type=str)
    parser.add_argument("--repeats", type=int, nargs='+', default=None, help="Repeats to fit (default: all)")
    parser.add_argument("--split_idx", type=int, nargs='+', default=None, help="Splits to fit (default: all)")
    parser.add_argument("--seed", type=int, nargs='+', default=[0])
    parser.add_argument("--C", type=float, nargs='+', default=[0.1])
    # data
    parser.add_argument("--locations", type=str, required=True, help="Cell coordinates pickle (points or polygons)")
    parser.add_argument("--px_size", type=float, default=1.0, help="um per coordinate unit")
    parser.add_argument("--graph", type=str, default="knn:6", help="Rebuild edges: knn:K, radius:R, delaunay[:max_length] (R and max_length in the units of --locations, not um; none: the graphs' edges)")
    parser.add_argument("--partition_graph", type=str, default=None, help="Cut the patches on this cell graph (knn:K, radius:R, "
                        "delaunay) instead of the model's --graph (default): a --graph change then changes the operator only")
    parser.add_argument("--keep_edges", action="store_true")
    parser.add_argument("--correct", type=str, default=None, help="Intensity correction: total or pcK (default: none)")
    parser.add_argument("--correct_markers", type=str, nargs='+', default=None, help="--correct total: the brightness from these markers")
    parser.add_argument("--marker", type=str, default="none", help="Anchor marker of the partitions and weights (none: uniform)")
    parser.add_argument("--anchor_raw", action="store_true", help="The raw marker values as anchors (default: normalized)")
    parser.add_argument("--anchor_floor", type=float, default=0.2)
    parser.add_argument("--partition", type=float, nargs='+', default=[80.0, 320.0], help="Partition spacings (um)")
    parser.add_argument("--min_fragment", type=float, default=5)
    parser.add_argument("--min_region_cells", type=float, default=20)
    parser.add_argument("--partition_bank", type=int, default=20)
    parser.add_argument("--partition_cache", type=str, default=None, help="Bank cache directory (default <learning_dirpath>/partition_cache; 'none': not cached)")
    parser.add_argument("--standardize", type=str, default="train", choices=["all", "train"],
            help="Input mean / sd over each split's training graphs (train, default) or over all graphs (all: transductive)")
    parser.add_argument("--drop_markers", type=str, nargs='+', default=None, help="Input markers removed (exact name, or the suffix after '_')")
    parser.add_argument("--features", type=str, default="expression", choices=["expression", "types", "geometry"],
                        help="Cell inputs: the expression (default), one-hot cell types (--cell_types) or geometry only (no omics)")
    parser.add_argument("--cell_types", type=str, default=None, help="--features types: CSV graph,vertex,state (4_0_cell_states.py)")
    parser.add_argument("--drop_markers_file", type=str, default=None, help="Markers to remove, one per line (as --drop_markers)")
    parser.add_argument("--project_file", type=str, default=None, help="Inputs projected onto directions (CSV marker, direction columns; "
                        "the markers z-scored over all cells first; SORBET.learning.data_loading.project_inputs). Default: off")
    parser.add_argument("--null", type=str, default="none", choices=["none", "shuffle_cells", "rewire", "permute_labels"],
            help="Null controls: features permuted across each graph's cells; the model graph rewired (degree-preserving; "
                 "partitions keep the spatial graph); per repeat, labels permuted within each test fold")
    parser.add_argument("--null_seed", type=int, default=0, help="Seed of the null's randomization")
    parser.add_argument("--rewire_swaps", type=float, default=10, help="--null rewire: double-edge swaps per edge (1: ~13%% of the "
                        "edges survive; 10: ~0.2%%)")
    parser.add_argument("--train_fraction", type=float, default=1.0, help="Stratified fraction of each split's training graphs (learning curves)")
    parser.add_argument("--label_file", type=str, default=None, help="CSV graph,label: fit these 0 / 1 graph labels instead of the "
                        "graphs' (e.g. the slide, 1_8_clinical_confounding.py: can the model tell the batches apart?); the splits are kept")
    parser.add_argument("--label_noise", type=float, default=0.0, help="Fraction of each class's training graphs with flipped labels "
                        "(per split; the test labels unchanged)")
    # model
    parser.add_argument("--model", type=str, default="sgc", choices=["sgc", "kern", "sgcproj", "sage", "gcn", "gin", "gat", "gatv2"])
    parser.add_argument("--slow", action="store_true", help="The pure sgc / kern models (no statistics cache)")
    parser.add_argument("--hops", type=int, default=2)
    parser.add_argument("--propagation", type=str, default="mean", choices=["mean", "sgconv"])
    parser.add_argument("--ppr", action="store_true", help="sgc: + the personalized-PageRank block")
    parser.add_argument("--alpha", type=float, default=0.1, help="--ppr teleport probability")
    parser.add_argument("--ppr_steps", type=int, default=10)
    parser.add_argument("--aggregators", type=str, nargs='+', default=[], choices=["max", "min", "std"], help="sgc: + fixed neighbour aggregations")
    parser.add_argument("--layers", type=int, default=2, help="learned models: message-passing layers")
    parser.add_argument("--hidden", type=int, default=32, help="learned models: channels per layer; sgcproj: columns per hop")
    parser.add_argument("--proj_init", type=str, default="random", choices=["random", "identity"], help="sgcproj: the projections' "
                        "start (identity: hidden = the number of markers, the sgc columns)")
    parser.add_argument("--freeze_proj", action="store_true", help="sgcproj: projections not trained (with identity: the sgc model)")
    parser.add_argument("--project_input", action="store_true", help="sgcproj: the own markers projected too (X T_0; default: passed through)")
    parser.add_argument("--conv_aggr", type=str, default="mean", choices=["mean", "max", "meanmax"], help="sage aggregation")
    parser.add_argument("--heads", type=int, default=4, help="gat / gatv2 heads (hidden must be a multiple)")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--edge_dropout", type=float, default=0.0)
    parser.add_argument("--conv_C", type=float, default=None, help="learned models: C of the conv weights and columns (default C)")
    parser.add_argument("--bandwidths", type=float, nargs='+', default=[10.0, 25.0, 60.0])
    parser.add_argument("--kernel_radius", type=float, default=None, help="default: 2 x the largest bandwidth")
    parser.add_argument("--stats", type=str, nargs='+', default=["max", "mean", "q90", "q75"])
    parser.add_argument("--readout", type=str, default="marker", choices=["mean", "marker"])
    parser.add_argument("--instance_weight", type=str, default="marker", choices=["graph", "marker"])
    parser.add_argument("--head_clip", type=float, default=5.0)
    parser.add_argument("--fixed_mixture", action="store_true", help="Equal (not learned) mixture of the patch statistics")
    parser.add_argument("--pool_stats", type=str, nargs='+', default=["mean"], help="Readout statistics of the patch logits (several: a mixture fitted with the calibration)")
    parser.add_argument("--bn_momentum", type=float, default=None, help="default 0.1 (sgc, kern), 1 (learned models, or with --select)")
    # training
    parser.add_argument("--reweight", type=str, default="none", choices=["none", "softmax", "gated"],
            help="Reweight the readout weights per patch, fitted with the calibration (see module docstring)")
    parser.add_argument("--reweight_hidden", type=int, default=8, help="--reweight gated: hidden width")
    parser.add_argument("--reweight_l2", type=float, default=1e-2, help="--reweight gated: penalty of its weights")
    parser.add_argument("--calibration", type=str, default="crossfit", choices=["crossfit", "none"])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--c_draws", type=int, default=5)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--oof_draws", type=int, default=3)
    parser.add_argument("--test_draws", type=int, default=20)
    parser.add_argument("--calibration_steps", type=int, default=300)
    parser.add_argument("--calibration_lr", type=float, default=0.05)
    parser.add_argument("--select", dest="select", action="store_true", default=None, help="Epochs chosen out-of-fold (default: learned models)")
    parser.add_argument("--no_select", dest="select", action="store_false")
    parser.add_argument("--eval_step", type=int, default=5)
    parser.add_argument("--smooth", type=int, default=3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--cache_store", type=str, default="device", choices=["device", "cpu"])
    parser.add_argument("--graph_store", type=str, default="device", choices=["device", "cpu"],
                        help="cpu: the graphs' features and partition draws stay on the host and are moved per batch (large tissues)")
    parser.add_argument("--save_models", action="store_true")
    parser.add_argument("--all_graphs", action="store_true", help="Fit one combined model on all graphs (see module docstring)")
    parser.add_argument("--reasoning_dir", type=str, default=None, help="--all_graphs: output reasoning directory")
    parser.add_argument("--device", type=str, default=None)
    return parser

def model_spec(opts):
    """The model class and its architecture options (the model's parameters but the input size and standardization),
    whether it is a learned model, and whether epochs are selected (also read by R_reproducibility_tables.py)
    """
    learned = opts.model not in ('sgc', 'kern')
    if opts.model == 'sgc':
        model_type = learning.SGCSorbet if opts.slow else learning.SGCSorbetFast
        arch = dict(hops=opts.hops, propagation=opts.propagation, ppr=opts.ppr, alpha=opts.alpha, ppr_steps=opts.ppr_steps, aggregators=opts.aggregators)
    elif opts.model == 'kern':
        model_type = learning.KernelSorbet if opts.slow else learning.KernelSorbetFast
        arch = dict(bandwidths=opts.bandwidths, radius=opts.kernel_radius)
    elif opts.model == 'sgcproj':
        assert opts.dropout == 0 and opts.edge_dropout == 0, 'sgcproj: no --dropout / --edge_dropout'
        model_type = learning.SGCProjSorbet
        arch = dict(hops=opts.hops, hidden=opts.hidden, propagation=opts.propagation, proj_init=opts.proj_init, freeze_proj=opts.freeze_proj,
                    project_input=opts.project_input)
    else:
        model_type = learning.ConvSorbet
        arch = dict(conv=opts.model, layers=opts.layers, hidden=opts.hidden, aggr=opts.conv_aggr, heads=opts.heads, dropout=opts.dropout,
                edge_dropout=opts.edge_dropout)
    assert learned or opts.conv_C is None, '--conv_C: learned models only'
    select = learned if opts.select is None else opts.select
    assert not select or opts.calibration == 'crossfit', '--select: needs --calibration crossfit (the inner folds)'
    # exact standardization statistics (momentum 1) for the learned models and whenever epochs are selected (early
    # checkpoints are scored in eval mode: the running statistics of momentum 0.1 have not converged there)
    bn = opts.bn_momentum if opts.bn_momentum is not None else (1.0 if learned or select else 0.1)
    arch.update(stats=opts.stats, readout=opts.readout, instance_weight=opts.instance_weight, head_clip=opts.head_clip, bn_momentum=bn,
            learn_mixture=not opts.fixed_mixture, pool_stats=opts.pool_stats)
    # only when set: the saved arguments of every other model stay as they were
    if getattr(opts, "reweight", "none") != "none":
        assert opts.calibration == 'crossfit', '--reweight: needs --calibration crossfit (fitted on the inner folds)'
        assert not (learned and opts.reweight == 'gated'), '--reweight gated: sgc and kern only (the learned patch columns differ between fits)'
        arch.update(reweight=opts.reweight, reweight_hidden=opts.reweight_hidden)
    return model_type, arch, learned, select

def noisy_labels(labels: dict, train_ids: list, fraction: float, seed) -> dict:
    """Label noise of the training graphs: per label, round(fraction x its training graphs) of them flipped (the
    same fraction of each class; the test graphs keep their labels)
    """
    rng, out = np.random.default_rng(seed), dict()
    for y in (0, 1):
        idx = [gf for gf in train_ids if labels[gf] == y]
        out.update({gf: 1 - y for gf in rng.choice(idx, size=int(round(fraction * len(idx))), replace=False).tolist()} if idx else {})
    return out

if __name__ == '__main__':
    parser = build_parser()
    opts = parser.parse_args()
    if opts.graph is not None and opts.graph.lower() == 'none': opts.graph = None
    if opts.correct is not None and opts.correct.lower() == 'none': opts.correct = None
    if opts.keep_edges and opts.graph is None: print('warning: --keep_edges has no effect without --graph')
    if opts.correct_markers and opts.correct is None: print('warning: --correct_markers has no effect without --correct')
    if opts.anchor_raw and opts.marker.lower() == 'none': print('warning: --anchor_raw has no effect with --marker none')
    device = torch.device(opts.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    dataset = load_dataset(opts)
    if opts.project_file: # a loader without project_inputs ignores the option silently (and fits the reference)
        assert all(m.startswith('proj:') for m in dataset.markers), f'--project_file: the inputs were not projected ({len(dataset.markers)} columns); is SORBET/learning/data_loading.py current?'
    all_ids = sorted(dataset.graphs)
    in_channel = dataset.graphs[all_ids[0]].x.shape[1]
    model_type, arch, learned, select = model_spec(opts)
    bn = arch['bn_momentum']
    if learned and (opts.dropout > 0 or opts.edge_dropout > 0) and bn == 1.0:
        print('warning: --dropout / --edge_dropout with --bn_momentum 1: the BatchNorm statistics are those of the last training step, with '
              'dropout active, while evaluation runs without it')
    if opts.all_graphs:
        ignored = [o for o, v in (('--train_fraction', opts.train_fraction < 1),
                   ('--repeats', opts.repeats is not None), ('--split_idx', opts.split_idx is not None), ('--save_models', opts.save_models)) if v]
        if ignored: print(f'warning: --all_graphs ignores {", ".join(ignored)} (one model on all graphs, standardized over all cells)')
    print(f'{model_type.__name__} {arch}; standardization over {"all cells (label-free)" if opts.standardize == "all" or opts.all_graphs else "the training graphs"}; '
          f'calibration {opts.calibration}; ' + (f'epochs chosen out-of-fold up to {opts.epochs} (every {opts.eval_step}, smooth {opts.smooth}, '
          f'patience {opts.patience or "off"})' if select else f'{opts.epochs} epochs') + f' at lr {opts.lr:g}; C {opts.C}'
          + (f', conv C {opts.conv_C if opts.conv_C is not None else "= C"}' if learned else '') + f'; seeds {opts.seed}; device {device}')

    store = device if opts.cache_store == 'device' else torch.device('cpu')
    label = lambda gf: int(dataset.graphs[gf].y.reshape(-1)[0])
    true_labels = {gf: label(gf) for gf in all_ids}
    assert not (opts.all_graphs and opts.null == 'permute_labels'), '--null permute_labels: permuted per repeat, not with --all_graphs'
    assert opts.label_noise == 0 or (not opts.all_graphs and opts.null != 'permute_labels'), '--label_noise: CV fits without --null permute_labels'
    if opts.all_graphs: # one combined model on all graphs (for the interpretability scripts)
        import SORBET.reasoning as reasoning
        assert opts.reasoning_dir is not None, '--all_graphs: needs --reasoning_dir'
        seed, C = opts.seed[0], opts.C[0]
        dataset.seed = seed
        mu, sd = learning.input_standardization(dataset) # over all cells (all graphs are training graphs here)
        params = dict(in_channel=in_channel, input_mean=mu, input_sd=sd, **arch)
        cache = None if opts.slow or learned else learning.SGCStatisticsCache(dataset, device, store)
        t0 = time.time()
        torch.manual_seed(seed * 1000)
        out = learning.fit_sgc_crossfit(model_type, params, dataset, all_ids, [], C, opts.c_draws, opts.epochs, opts.lr, opts.folds,
                opts.oof_draws, opts.test_draws, opts.calibration_steps, opts.calibration_lr, np.random.default_rng([seed, 999]), cache, device,
                calibrate=opts.calibration == 'crossfit', select_epochs=select, eval_step=opts.eval_step, smooth=opts.smooth,
                patience=opts.patience, conv_C=opts.conv_C, reweight_l2=opts.reweight_l2)
        record = reasoning.create_data_split_record(opts.reasoning_dir)
        y = [label(gf) for gf in all_ids]
        fpath = os.path.join(record.model_dir, 'combined_model.pt')
        learning.save_patch_model(fpath, out['model'], model_type, params, data_opts=vars(opts), markers=dataset.markers, seed=seed, C=C,
                epochs=out['epochs'], calibration=out['calibration'], selection=out['selection'], folds=out['folds'])
        print(f'Combined model on all {len(all_ids)} graphs: epochs {out["epochs"]}, calibration {out["calibration"]}, '
              f'train AUROC f {roc_auc_score(y, [out["train"][gf]["f"] for gf in all_ids]):.3f} (in-sample) ({time.time() - t0:.0f}s); saved {fpath}')
        raise SystemExit(0)

    repeat_dirpaths = sorted(glob.glob(os.path.join(opts.learning_dirpath, 'repeat_*')), key=lambda d: int(d.rsplit('_', 1)[-1]))
    if opts.repeats is not None:
        missing = set(opts.repeats) - {int(d.rsplit('_', 1)[-1]) for d in repeat_dirpaths}
        if missing: raise ValueError(f'{opts.learning_dirpath}: missing requested repeats {sorted(missing)}')
        repeat_dirpaths = [d for d in repeat_dirpaths if int(d.rsplit('_', 1)[-1]) in opts.repeats]
    assert repeat_dirpaths, f'no repeat_* split records in {opts.learning_dirpath}'
    cache = None # --standardize train: one per split
    for seed in opts.seed:
        dataset.seed = seed
        t0 = time.time()
        if opts.standardize == 'all':
            mu, sd = learning.input_standardization(dataset)
            cache = None if opts.slow or learned else learning.SGCStatisticsCache(dataset, device, store)
        for C in opts.C:
            chosen = list()
            aucs = defaultdict(list)
            for rd in repeat_dirpaths:
                r = int(rd.rsplit('_', 1)[-1])
                split, record = learning.load_data_split_record(rd)
                if opts.null == 'permute_labels': # this repeat's null labels (every split of the repeat, whatever --split_idx fits)
                    perm = fold_permuted_labels(true_labels, [[f'{gi}.pt' for gi in test] for _, _, test in split], [opts.null_seed, r, 7])
                    dataset.set_labels(perm)
                    if cache is not None: cache.set_labels(perm)
                    print(f'null labels, repeat_{r}: {sum(perm[gf] != true_labels[gf] for gf in perm)} of {len(perm)} graphs relabelled')
                indices = list(range(len(split))) if opts.split_idx is None else opts.split_idx
                args = {**vars(opts), "run_seed": seed, "run_C": C, "model_class": model_type.__name__}
                if opts.null == "permute_labels":
                    args["null_permutation"] = "test_folds"
                with fit_repeat(record.perf_dir, record.models_dir, opts.output_dirname, seed, C, args, split, perm if opts.null == "permute_labels" else true_labels, indices) as finished:
                    for idx in indices:
                        train, val, test = split[idx]
                        train_ids, test_ids = [f'{gi}.pt' for gi in [*train, *val]], [f'{gi}.pt' for gi in test]
                        if opts.train_fraction < 1: # learning curves: the same test graphs, fewer training graphs
                            train_ids = subsample_train(train_ids, [label(gf) for gf in train_ids], opts.train_fraction, [seed, r, idx, 1])
                        assert not set(train_ids) & set(test_ids), 'test graphs in the training split'
                        if opts.standardize == 'train': # its own statistics: a new cache per split
                            mu, sd = learning.input_standardization(dataset, train_ids)
                            cache = None if opts.slow or learned else learning.SGCStatisticsCache(dataset, device, store)
                        params = dict(in_channel=in_channel, input_mean=mu, input_sd=sd, **arch)
                        if opts.label_noise > 0: # the training labels flipped for this fit only
                            flipped = noisy_labels({gf: label(gf) for gf in train_ids}, train_ids, opts.label_noise, [seed, r, idx, 2])
                            dataset.set_labels(flipped)
                            if cache is not None: cache.set_labels(flipped)
                        torch.manual_seed(seed * 1000 + r * 10 + idx)
                        out = learning.fit_sgc_crossfit(model_type, params, dataset, train_ids, test_ids, C, opts.c_draws, opts.epochs, opts.lr,
                                opts.folds, opts.oof_draws, opts.test_draws, opts.calibration_steps, opts.calibration_lr,
                                np.random.default_rng([seed, r, idx]), cache, device, calibrate=opts.calibration == 'crossfit',
                                select_epochs=select, eval_step=opts.eval_step, smooth=opts.smooth, patience=opts.patience, conv_C=opts.conv_C, reweight_l2=opts.reweight_l2)
                        y_tr = np.array([label(gf) for gf in train_ids]) # the labels trained on
                        if opts.label_noise > 0:
                            restore = {gf: true_labels[gf] for gf in flipped}
                            dataset.set_labels(restore)
                            if cache is not None: cache.set_labels(restore)
                        chosen.append(out['epochs'])
                        labs = [label(gf) for gf in test_ids]
                        for k in 'fpa':
                            name = f'{opts.output_dirname}_{k}_s{seed}_C{C:g}'
                            perf = os.path.join(record.perf_dir, name)
                            write_perf(perf, idx, test_ids, labs, [out['test'][gf][k] for gf in test_ids], out['patches'] if k == 'p' else ((), (), ()))
                            tp = np.clip([out['train'][gf][k] for gf in train_ids], 1e-6, 1 - 1e-6)
                            with open(os.path.join(perf, f'train_{idx}.json'), 'w') as ofile:
                                json.dump({"training_labels": dict(zip(train_ids, y_tr.tolist())), "train_auroc": float(roc_auc_score(y_tr, tp)) if len(set(y_tr.tolist())) > 1 else None,
                                        "final_loss": out['losses'][-1], "epochs": out['epochs'], "losses": [round(float(x), 6) for x in out['losses']],
                                        "n_parameters": sum(p_.numel() for p_ in out['model'].parameters() if p_.requires_grad),
                                        "flipped_labels": len(flipped) if opts.label_noise > 0 else 0,
                                        "train_data_loss": float(-np.mean(y_tr * np.log(tp) + (1 - y_tr) * np.log(1 - tp))),
                                        "solver": f"{model_type.__name__} {opts.calibration}"}, ofile)
                            if k == 'f': # the training graphs' inner out-of-fold predictions: [ids, labels, probabilities]
                                fp_oof = os.path.join(perf, f'oof_{idx}.json') # (1_3_summarize_ablation.py: the Youden threshold of this split)
                                if out.get('inner_oof'):
                                    with open(fp_oof, 'w') as ofile:
                                        json.dump([[gf for gf in train_ids if gf in out['inner_oof']], [out['inner_oof'][gf]['y'] for gf in train_ids if gf in out['inner_oof']],
                                                [out['inner_oof'][gf]['p'] for gf in train_ids if gf in out['inner_oof']]], ofile)
                                elif os.path.exists(fp_oof): # none for this fit (--calibration other than crossfit, or --reweight, whose inner
                                    os.remove(fp_oof)        # values are fitted on those graphs): a file left by an earlier fit of the name must not stay
                            if k == 'f':
                                cal = out['calibration']
                                with open(os.path.join(perf, f'selection_{idx}.json'), 'w') as ofile:
                                    sel = out['selection'] or dict()
                                    json.dump({"chosen": [{"epoch": out['epochs'], "calibration": opts.calibration,
                                            "fold_best": sel.get("fold_best"), "fold_last": sel.get("fold_last"), "fold_oof_loss": sel.get("curves"),
                                            "alpha": None if cal is None else cal[0], "beta": None if cal is None else cal[1],
                                            "scale": None if cal is None else cal[2], "pool_weights": None if cal is None else cal[3],
                                            "reweight": None if not out.get('readout_weights') else {"kind": opts.reweight,
                                                    **{k_: v_ for k_, v_ in out['readout_weights'].items() if k_ in ("tau", "scale")}},
                                            "folds": out['folds']}]}, ofile)
                            a = baseline_eval.auroc(labs, [out['test'][gf][k] for gf in test_ids])
                            aucs[k].append(np.nan if a is None else a)
                        if opts.save_models:
                            learning.save_patch_model(os.path.join(record.models_dir, f'{opts.output_dirname}_s{seed}_C{C:g}', f'split_{idx}.pt'),
                                    out['model'], model_type, params, data_opts=vars(opts), markers=dataset.markers, seed=seed, C=C, epochs=out['epochs'],
                                    train_ids=train_ids, test_ids=test_ids)
                        finished(idx)
                n = len(split) if opts.split_idx is None else len(opts.split_idx)
                print(f'Seed {seed}, C {C:g}, finished repeat_{r}: ' + ' '.join(f'{k} {np.nanmean(v[-n:]):.3f}' for k, v in aucs.items()) +
                      f'; epochs {chosen[-n:]}')
            print(f'Seed {seed}, C {C:g}, mean split AUROC: ' + ', '.join(f'{k} {np.nanmean(v):.3f}' for k, v in aucs.items()) +
                  f'; chosen epochs median {np.median(chosen):g} (range {min(chosen)}-{max(chosen)})' + f' ({time.time() - t0:.0f}s)' + (f'; statistics cache {len(cache)} entries, {cache.nbytes() / 2 ** 20:.0f} MB' if cache is not None else ''))
