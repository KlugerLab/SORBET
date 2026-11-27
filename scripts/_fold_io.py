"""The record of a SORBET fit on disk: what it was fitted with and which folds are outstanding (helper of the stage 1
scripts; no command line).

1_1_fit_sgc_model.py writes, per run name, seed, C and repeat, a hidden file beside the three run directories
(<repeat>/perf/.<name>_s<seed>_C<C>.folds.json) with
    signature    a digest of the fit's settings, split and labels (fit_signature; job controls such as the device, the
                 repeats or the fold indices are left out, so parallel jobs of one run agree)
    split        a digest of the repeat's data_split.json
    test_labels  the labels the fit used (the permuted ones under the label null)
    pending      the folds not yet written
and holds a lock on <that name>.lock while it fits (fit_repeat). A partial refit (--split_idx) of a run with another
signature, or without a record, is refused; a full refit clears the run's files first; a fit with the same signature
resumes. The readers (1_3_summarize_ablation.py, 1_5_check_runs.py, 1_7, 1_9, 1_13 through 1_3) stop on a run that
is being written (reading_run) or that is unfinished, was fitted on another split, or whose args.json no longer matches
the fit (check_run_state). Runs fitted before the record existed have none and are checked against the split only.
The locks are flock locks: the filesystem of the learning directory must support them.
"""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re

from SORBET.learning.experiment_management import atomic_json


def run_state_path(run):
    run = Path(run)
    family = re.fullmatch(r"(.*)_[fpa]_(s\d+_C[\d.eE+\-]+)", run.name)
    if family:
        return run.parent / f".{family[1]}_{family[2]}.folds.json"


@contextmanager
def reading_run(run):
    """Keep the three variants of a newly fitted run stable while consuming its files."""
    path = run_state_path(run)
    if path is None or not path.with_suffix(".lock").exists():
        yield
        return
    import fcntl
    with path.with_suffix(".lock").open() as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"{run}: fit is in progress") from exc
        yield


def check_run_state(run, split=None, folds=None):
    """Legacy completed runs can be audited directly against the split record."""
    path = run_state_path(run)
    if path is None:
        return
    settings = Path(run) / "args.json"
    args = json.loads(settings.read_text()) if settings.is_file() else {}
    if not path.exists():
        if args.get("fold_record_version"):
            raise ValueError(f"{run}: missing fit completion record {path.name}")
        return
    state = json.loads(path.read_text())
    pending = set(state["pending"])
    if folds is not None: pending.intersection_update(folds)
    if pending:
        raise ValueError(f"{run}: unfinished fit, resume folds {sorted(pending)}")
    if split is not None and state["split"] != digest(split):
        raise ValueError(f"{run}: data_split.json changed after fitting")
    if split is not None and state["signature"] != fit_signature(args, split, state["test_labels"]):
        raise ValueError(f"{run}: args.json differs from the completed fit")
    return state


def digest(data):
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def fit_signature(args, split, labels):
    # Locations of outputs and job controls do not change the fitted estimator.
    job_keys = {"repeats", "split_idx", "seed", "C", "learning_dirpath", "output_dirname",
                "save_models", "partition_cache", "cache_store", "graph_store", "device", "threads", "fold_record_version"}
    return digest({"settings": {k: v for k, v in args.items() if k not in job_keys},
                        "labels": labels, "split": split})


@contextmanager
def fit_repeat(perf_dir, models_dir, base, seed, C, args, split, labels, indices):
    """Serialize writers to one repeat/seed/C and record outstanding folds across interruptions."""
    import fcntl  # the training drivers run on Linux and macOS
    runs = [Path(perf_dir) / f"{base}_{kind}_s{seed}_C{C:g}" for kind in "fpa"]
    for run in runs:
        run.mkdir(parents=True, exist_ok=True)
    path = run_state_path(runs[0])
    signature = fit_signature(args, split, labels)
    all_folds = set(range(len(split)))
    requested = set(indices)
    if not requested or len(requested) != len(indices) or not requested <= all_folds:
        raise ValueError(f"invalid fold indices {indices} for {len(split)} folds")
    models = Path(models_dir) / f"{base}_s{seed}_C{C:g}"
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = json.loads(path.read_text()) if path.exists() else {}
        existing = any(any(run.glob("split_*.json")) for run in runs) or any(models.glob("split_*.pt"))
        compatible = previous.get("signature") == signature
        if requested != all_folds and existing and not compatible:
            raise ValueError(f"{runs[0]}: incompatible or unrecorded earlier fit; use a new run name or refit all folds")
        pending = set(previous["pending"]) if compatible else all_folds.copy()
        pending.update(requested)
        state = {"signature": signature, "split": digest(split), "test_labels": labels, "pending": sorted(pending)}
        atomic_json(path, state)
        if not compatible:
            for run in runs:
                for pattern in ("split_*.json", "train_*.json", "oof_*.json", "selection_*.json"):
                    for file in run.glob(pattern):
                        file.unlink()
            for file in models.glob("split_*.pt"):
                file.unlink()
        for run in runs:
            atomic_json(run / "args.json", {**args, "fold_record_version": 1})

        def finished(fold):
            if not args["save_models"]:
                (models / f"split_{fold}.pt").unlink(missing_ok=True)
            pending.remove(fold)
            state["pending"] = sorted(pending)
            atomic_json(path, state)
        yield finished
