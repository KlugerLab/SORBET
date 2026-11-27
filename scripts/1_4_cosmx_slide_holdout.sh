#!/bin/bash
# CosMx slide hold-out: the reference (sgc_nf) and the baselines trained on one slide and tested on the other (run 5612 =
# TMA1, run 5619 = TMA2; the graph ids run_<run>_fov_<fov>), both ways: one split record (LS/repeat_0) with two folds
# [train: one slide, val: none, test: the other slide]. Compare with the standard CV reference (printed last).
#
# Steps (STEPS, default all):
#   split      writes the split record LS/repeat_0/data_split.json (LS default outputs/CosMx/learning_slides/)
#   ref        the reference: 1_1_fit_sgc_model.sh with the presets, runs NAME_{f,p,a}_s<seed>_C0.1 (NAME default
#              slide_cosmx_ref; SEEDS default 0-4; GPUS as there); partition banks from the standard learning dir's cache
#   baselines  1_2_fit_generic_baselines.py (all, C 0.01 0.1 1; C 0.1 reported)
#   published  the published methods (1_2_fit_published_baselines.sh on LS: SPACE-GM, S3-CIMA, CytoCommunity, HEIST, NePSTA,
#              CellCnn, CITRUS, Augur; their cached inputs are built anew under LS (HEIST's label-free embeddings can be
#              shared: ARGS_HEIST="--cache_dirpath outputs/CosMx/learning/heist/counts"); GPUS / CPU_WORKERS / METHODS as there)
#   clinical   1_4_clinical_biomarker.py
#   summary    1_3_summarize_ablation.py on LS (reference vs the generic, clinical and published baselines; split AUROC =
#              mean of the two test slides) -> REPORT/holdout_cosmx_summary.csv, the AUROC per test slide ->
#              REPORT/holdout_cosmx_per_slide.csv (REPORT default outputs/report/; both read by
#              scripts/R_source_data.py), and the standard CV reference (REF_CV, default abl_cosmx_ref) for comparison
# Fitted on the training slide only, as in the standard CV: the z-score of the model inputs (--standardize train; sgc is
# invariant to it) and the clinical score thresholds (1_4). The per-graph Pearson residuals use each
# graph alone.
#
# Usage (from the repository root): GPUS="1 2 3 4 5" bash scripts/1_4_cosmx_slide_holdout.sh 2>&1 | tee logs/slide_cosmx.log
set -u -o pipefail
export DATASET=cosmx; source "$(dirname "${BASH_SOURCE[0]}")/presets.sh" # L G KEY LOC EXTRA MARKER GRAPH PY REPEATS
LMAIN=$L
LS=${LS:-outputs/CosMx/learning_slides/}
SEEDS=${SEEDS:-"0 1 2 3 4"}
NAME=${NAME:-slide_cosmx_ref}
REF_CV=${REF_CV:-abl_cosmx_ref}
STEPS=${STEPS:-"split ref baselines published clinical summary"}
REPORT=${REPORT:-outputs/report}
step() { [[ " $STEPS " == *" $1 "* ]]; }

if step split; then
    echo "== split: $LS"
    $PY - "$G" "$LS" <<'EOF'
import os, sys, glob, h5py, numpy as np
from SORBET.learning import create_data_split_record
G, LS = sys.argv[1:3]
labels = dict()
for f in sorted(glob.glob(os.path.join(G, '*'))):
    with h5py.File(f, 'r') as h: labels[os.path.splitext(os.path.basename(f))[0]] = int(np.ravel(h['graph_label'][:])[0])
slide = lambda gi: gi.split('_')[1]
slides = sorted({slide(gi) for gi in labels})
assert len(slides) == 2, f'expected two slides, got {slides}'
split = []
for test_slide in slides:
    train = [gi for gi in sorted(labels) if slide(gi) != test_slide]
    test = [gi for gi in sorted(labels) if slide(gi) == test_slide]
    split.append([train, [], test])
    print(f'fold {len(split) - 1}: train slide {slide(train[0])} ({len(train)} FOVs, {sum(labels[g] for g in train)} label 1), '
          f'test slide {test_slide} ({len(test)} FOVs, {sum(labels[g] for g in test)} label 1)')
create_data_split_record(split, os.path.join(LS, 'repeat_0'))
EOF
    [ $? -eq 0 ] || { echo "== the split step failed: stopping (the later steps would fit on an earlier data_split.json)"; exit 1; }
fi

if step ref; then
    env L=$LS REPEATS=0 SEEDS="$SEEDS" NAME=$NAME ARGS="--partition_cache $LMAIN/partition_cache" \
        bash $SCRIPTS/1_1_fit_sgc_model.sh || exit 1
fi
step baselines && { $PY $SCRIPTS/1_2_fit_generic_baselines.py $G $LS $BKEY --counts || exit 1; }
if step published; then
    env L=$LS REPEATS=0 REFERENCE="sorbet|core|${NAME}_f_s{seed}_C0.1" bash $SCRIPTS/1_2_fit_published_baselines.sh || exit 1
fi
step clinical && { $PY $SCRIPTS/1_4_clinical_biomarker.py cosmx --graphs $G --learning_dir $LS || exit 1; }

if step summary; then
    ROWS=(); while read -r b; do ROWS+=("$b"); done < <(baseline_rows $LS 0.1)
    mkdir -p $REPORT
    $PY $SCRIPTS/1_3_summarize_ablation.py $LS --reference "ref|core|${NAME}_f_s{seed}_C0.1" ${ROWS[@]+--rows "${ROWS[@]}"} \
        --seeds $SEEDS --title "CosMx slide hold-out ($LS)" --csv $REPORT/holdout_cosmx_summary.csv || exit 1
    echo; echo "== AUROC per test slide (reference: mean over seeds)"
    $PY - "$LS/repeat_0" "$REPORT/holdout_cosmx_per_slide.csv" "${NAME}_f_s*_C0.1" ${ROWS[@]+"${ROWS[@]}"} <<'EOF'
import os, sys, csv, glob, json, numpy as np
from sklearn.metrics import roc_auc_score
rd, out, ref, rows = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
split = json.load(open(os.path.join(rd, 'data_split.json')))
tests = [t[2][0].split('_')[1] for t in split]
print(f'{"row":36s} ' + ' '.join(f'{"test " + s:>10s}' for s in tests))
table = [] # per row: the AUROC on each test slide (the mean over the row's runs, e.g. the reference's seeds)
for label, pattern in [('ref', ref)] + [(r.split('|')[0], r.split('|')[2]) for r in rows]:
    runs = sorted(glob.glob(os.path.join(rd, 'perf', pattern)))
    vals, rec = [], {"row": label, "pattern": pattern, "runs": len(runs)}
    for fold in range(len(split)):
        a = [roc_auc_score(*json.load(open(f))[0][1:3]) for f in (os.path.join(r, f'split_{fold}.json') for r in runs)
             if os.path.exists(f) and len(set(json.load(open(f))[0][1])) > 1]
        vals.append(f'{np.mean(a):10.3f}' if a else f'{"-":>10s}')
        rec[f'auroc_test_{tests[fold]}'] = float(np.mean(a)) if a else float('nan')
    print(f'{label:36s} ' + ' '.join(vals))
    table.append(rec)
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
print(f'-> {out}')
EOF
    [ $? -eq 0 ] || { echo "== the per-slide table failed"; exit 1; }
    echo
    $PY $SCRIPTS/1_3_summarize_ablation.py $LMAIN --reference "ref|core|${REF_CV}_f_s{seed}_C0.1" --seeds $SEEDS \
        --title "CosMx standard CV reference ($LMAIN), for comparison"
fi
