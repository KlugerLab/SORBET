"""Checks that the jobs of the fit drivers finished, and writes the failed ones as a job file to rerun
(scripts/rerun_jobs.sh).

Jobs: every jobs.txt under --logs (or the --log_dirs given), as the drivers write them (gpu_pool.sh format "name|command"):
1_1_fit_sgc_model.sh, 1_3_ablation_study.sh, 2_1_fit_combined_models.sh and 1_2_fit_published_baselines.sh (its gpu/ and
cpu/ job files). Per job, the outputs it must write:
    1_1 jobs        (options parsed by 1_1's own parser) per seed, C and repeat: the runs <name>_{f,p,a}_s<seed>_C<C> with a
                    split_<i>.json for every fold of the repeat's data_split.json (and train_<i>.json); --all_graphs
                    jobs: <reasoning_dir>/models/combined_model.pt
    published jobs  the runs of --output_dirname (Augur: its _mean, _cells and _augur runs) with every fold of the repeat
A job is complete when every output exists and was written after its job file (an older file is left from an earlier
fit: the job did not rewrite it). Otherwise:
    failed       its log exists and shows an error (CUDA out of memory, Traceback, Killed, ...) or the job ended without
                 its outputs
    running?     its log was written in the last --running_minutes and has no error
    not started  no log
The error line of each failed job is shown. The incomplete jobs (failed and not started; --include_running adds the
running ones) are written to <log dir>/jobs_failed.txt, ready for rerun_jobs.sh.

Also (--learning_dirs): perf runs with fewer split files than folds, whatever wrote them (baselines, runs without a job
file).

Usage (from the repository root, after the drivers are done):
    python3 scripts/1_5_check_runs.py                        # every log directory under logs/
    python3 scripts/1_5_check_runs.py --log_dirs logs/abl_codex_20261105_215641
    python3 scripts/1_5_check_runs.py --since 2026-11-05_1800             # job files written since then
    GPUS="2 3 4 5 6 7" bash scripts/rerun_jobs.sh logs/abl_codex_20261105_215641/jobs_failed.txt
"""
import os, re, glob, json, time, shlex
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ERRORS = re.compile(r'CUDA out of memory|OutOfMemoryError|Traceback \(most recent call last\)|Killed|Segmentation fault|'
                    r'RuntimeError|MemoryError|Error:|FAILED', re.IGNORECASE)

def load_parser():
    """1_1_fit_sgc_model.build_parser, without importing the script's modules (it only needs argparse)
    """
    src = open(os.path.join(HERE, "1_1_fit_sgc_model.py")).read()
    ns = {"__doc__": ""}
    exec(src[src.index("def build_parser():"):src.index("if __name__ == '__main__':")], ns)
    return ns["build_parser"]()

def folds_of(L: str, r: int):
    fp = os.path.join(L, f'repeat_{r}', 'data_split.json')
    return len(json.load(open(fp))) if os.path.exists(fp) else None

def run_files(L: str, r: int, run: str, n_folds: int, train: bool, splits=None):
    perf = os.path.join(L, f'repeat_{r}', 'perf', run)
    idx = list(range(n_folds)) if splits is None else [i for i in splits if i < n_folds]
    names = [f'split_{i}.json' for i in idx] + ([f'train_{i}.json' for i in idx] if train else [])
    return [os.path.join(perf, n) for n in names]

def expected_outputs(cmd: list, parser):
    """The files a job must write (see the module docstring); None if the command is not one of the drivers'
    """
    i = next((k for k, t in enumerate(cmd) if t.endswith('1_1_fit_sgc_model.py')), None)
    if i is not None:
        opts = parser.parse_args(cmd[i + 1:])
        if opts.all_graphs: return [os.path.join(opts.reasoning_dir, 'models', 'combined_model.pt')]
        L = opts.learning_dirpath
        reps = opts.repeats if opts.repeats is not None else [int(d.rsplit('_', 1)[-1]) for d in glob.glob(os.path.join(L, 'repeat_*'))]
        out = []
        for r in reps:
            n = folds_of(L, r)
            if n is None: out.append(os.path.join(L, f'repeat_{r}', 'data_split.json')); continue
            for s in opts.seed:
                for C in opts.C:
                    for k in 'fpa': out += run_files(L, r, f'{opts.output_dirname}_{k}_s{s}_C{C:g}', n, train=True, splits=opts.split_idx)
        return out
    i = next((k for k, t in enumerate(cmd) if re.search(r'external/run_\w+\.py$', t)), None)
    if i is not None and '--output_dirname' in cmd and '--repeats' in cmd:
        L, name = cmd[i + 2], cmd[cmd.index('--output_dirname') + 1]
        reps = [int(x) for x in cmd[cmd.index('--repeats') + 1:] if re.fullmatch(r'\d+', x)]
        runs = [f'{name}_{c}' for c in ('mean', 'cells', 'augur')] if cmd[i].endswith('run_augur.py') else [name]
        out = []
        for r in reps:
            n = folds_of(L, r)
            if n is None: out.append(os.path.join(L, f'repeat_{r}', 'data_split.json')); continue
            for run in runs: out += run_files(L, r, run, n, train=False)
        return out
    return None

def log_error(fp: str):
    """The last error-like line of a job log, or None
    """
    hit = None
    with open(fp, errors='replace') as f:
        for line in f:
            if ERRORS.search(line): hit = line.strip()
    return hit

def check_job_file(jf: str, parser, running_minutes: float, include_running: bool):
    t_jobs = os.path.getmtime(jf); d = os.path.dirname(jf)
    status, lines = Counter(), []
    for line in open(jf):
        line = line.rstrip('\n')
        if '|' not in line: continue
        name, cmd = line.split('|', 1)
        try: expected = expected_outputs(shlex.split(cmd), parser)
        except SystemExit: expected = None
        if expected is None: status['not checked'] += 1; continue
        missing = [p for p in expected if not os.path.exists(p)]
        stale = [p for p in expected if os.path.exists(p) and os.path.getmtime(p) < t_jobs]
        if not missing and not stale: status['complete'] += 1; continue
        log = os.path.join(d, f'{name}.log')
        err = log_error(log) if os.path.exists(log) else None
        if not os.path.exists(log): state = 'not started'
        elif err is None and time.time() - os.path.getmtime(log) < running_minutes * 60: state = 'running?'
        else: state = 'failed'
        status[state] += 1
        why = f'{len(missing)} of {len(expected)} outputs missing' + (f', {len(stale)} older than the job file' if stale else '')
        print(f'  {state:11s} {name}: {why}' + (f'\n              {err[:160]}' if err else ''))
        if state != 'running?' or include_running: lines.append(line)
    return status, lines

def scan_learning_dir(L: str):
    """perf runs with fewer split files than their repeat's folds
    """
    bad = defaultdict(list)
    for rd in sorted(glob.glob(os.path.join(L, 'repeat_*')), key=lambda x: int(x.rsplit('_', 1)[-1])):
        n = folds_of(L, int(rd.rsplit('_', 1)[-1]))
        if n is None: continue
        for run in glob.glob(os.path.join(rd, 'perf', '*')):
            k = len(glob.glob(os.path.join(run, 'split_*.json')))
            if k < n: bad[re.sub(r'_s\d+(_C[0-9.e-]+)?$', '_s*', os.path.basename(run))].append(f'{os.path.basename(rd)}: {k}/{n}')
    return bad

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logs", default="logs")
    p.add_argument("--log_dirs", nargs='*', default=None, help="Only these log directories (default: all under --logs)")
    p.add_argument("--learning_dirs", nargs='*', default=["outputs/IMC/learning/", "outputs/CosMx/learning/", "outputs/CODEX/learning/",
                   "outputs/CosMx/learning_slides/"])
    p.add_argument("--running_minutes", type=float, default=10, help="A log written within this many minutes, without an error: running?")
    p.add_argument("--include_running", action="store_true", help="Also write the running? jobs to jobs_failed.txt")
    p.add_argument("--since", default=None, help="Only job files written on or after this date (YYYY-MM-DD or YYYY-MM-DD_HHMM), e.g. to skip "
                   "earlier drivers whose runs were replaced on purpose")
    a = p.parse_args()
    parser = load_parser()
    roots = a.log_dirs if a.log_dirs is not None else [a.logs]
    jfs = sorted({jf for r in roots for jf in glob.glob(os.path.join(r, '**', 'jobs.txt'), recursive=True)}, key=os.path.getmtime)
    if a.since:
        t0 = time.mktime(time.strptime(a.since, '%Y-%m-%d_%H%M' if '_' in a.since else '%Y-%m-%d'))
        jfs = [jf for jf in jfs if os.path.getmtime(jf) >= t0]
    total = Counter()
    for jf in jfs:
        print(f'\n== {os.path.dirname(jf)}')
        status, lines = check_job_file(jf, parser, a.running_minutes, a.include_running)
        total.update(status)
        print('  ' + ', '.join(f'{k} {v}' for k, v in sorted(status.items())))
        out = os.path.join(os.path.dirname(jf), 'jobs_failed.txt')
        if lines:
            with open(out, 'w') as f: f.write('\n'.join(lines) + '\n')
            print(f'  -> {out} ({len(lines)} jobs): GPUS="..." bash scripts/rerun_jobs.sh {out}')
        elif os.path.exists(out): os.remove(out) # nothing left to rerun
    print('\n== all job files: ' + ', '.join(f'{k} {v}' for k, v in sorted(total.items())))
    for L in a.learning_dirs:
        if not os.path.isdir(L): continue
        bad = scan_learning_dir(L)
        print(f'\n== {L}: ' + (f'{sum(len(v) for v in bad.values())} incomplete runs' if bad else 'every perf run has all its folds'))
        for run, where in sorted(bad.items())[:40]:
            print(f'  {run}: {", ".join(where[:6])}{" ..." if len(where) > 6 else ""}')
