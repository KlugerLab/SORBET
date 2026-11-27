#!/bin/bash
# Ablation / sensitivity study of the patch model around the reference sgc_nf (1_1_fit_sgc_model.py --model sgc: 2
# neighbour-mean hops on the kNN-6 graph, learned max/mean/q90/q75 mixture, marker readout, C 0.1, 300 epochs,
# cross-fitted calibration). Every row changes one thing; 1_3_summarize_ablation.py compares each with the reference
# (paired per seed and repeat: AUROC, AUPR, F1, sensitivity, specificity, PPV, NPV, Brier, log loss, f - a).
#
#   row            tier   change from the reference                                question
#   ref            core   - (models saved: --save_models, for 3_5_attribution_stability.py)   (headline: SEEDS_HEADLINE)
#   base           core   --hops 0 (no graph columns)                             does the graph add anything? (headline)
#   kern           core   Gaussian distance kernels 10 / 25 / 60 um               graph control (headline)
#   sage gcn gin gat gatv2  core  learned convolutions (ConvSorbet, 2 layers x 32, epochs chosen out-of-fold)   do learned layers help?
#   sgcproj        core   the reference's hops with a learned projection per hop  learned mixing of the markers
#                         [X | S X T_1 | S^2 X T_2] (SGCProjSorbet, 2 hops x 32;  before the patch statistics?
#                         the own markers pass through, as the convolutions' [x | h_1 | h_2])
#   null_shuffle   core   features permuted across each graph's cells             is the spatial arrangement used?
#                         (composition kept; positions, partitions, anchor weights kept; SPATIAL_NULL_PERMUTATIONS seeds)
#   null_rewire    core   the model's graph rewired at random (same degrees; 10   do the cell neighbourhoods matter
#                         swaps per edge: the overlap with the original edges     beyond the patch-scale layout?
#                         is at the random level; SPATIAL_NULL_PERMUTATIONS seeds)
#   null_labels    core   per repeat, graph labels permuted within each test fold  the label-permutation null: the AUROC
#                         (class counts of every fold kept; NULL_PERMUTATIONS     without signal (~0.5), and the
#                         permutations per repeat, seeds 0..N-1)                  permutation p of SORBET (1_6)
#   std_all        core   standardization over the cells of all graphs            does a transductive z-score change anything?
#                         (the reference: each split's training cells)
#                         (sgc / kern are exactly invariant to it: means, max and quantiles commute with a per-column
#                         affine map, which the standardization then removes; it matters for the learned convolutions)
#   stat_mean stat_max stat_q90 stat_q75 stat_meanmax  core  single / paired patch statistics   pooling operator
#   mix_fixed      core   equal (not learned) statistics mixture                  is the learned mixture needed?
#   pool_mix       core   graph readout: mixture of mean / q75 / q90 / max        stage-2 pooling (sgc_nfp)
#   pool_softmax pool_attn  core  readout weights reweighted per patch (softmax temperature on the patch logits; gated
#                         attention on the patch columns), fitted with the calibration   is the fixed readout weighting enough?
#   calib_none     core   no cross-fitted calibration                             calibration (log loss, Brier)
#   hops1 hops3 hops4, sgconv, ppr, ppr_only, agg_max, agg_maxstd, kern_sm   graph   receptive field / operator / fixed blocks
#   knn4 knn10 knn15 delaunay                                     graph   graph construction (the model's cell graph)
#   radius15 radius25     graph   all cell pairs within 15 / 25 um (distance thresholds; CosMx in px: / 0.18 um)
#                         (the graph rows keep the reference's patches: --partition_graph $GRAPH; only the operator's
#                         neighbourhoods change)
#   bank1 bank5           patch   1 / 5 partitions per graph instead of 20 (bank1: one fixed partition, no redrawn
#                         patches in training or test: is the patch resampling a useful augmentation?)
#   patch40 patch160 patch_whole, marker_none, readout_uniform    patch   patch scale (um), anchoring, readout weights
#   level80               patch   one partition level (80 um) instead of 80 / 320: the model reads only the first level
#                         (sorbet_sgc forward_full: assign_1), so this should match the reference up to the patch draws
#                         (the second level consumes the bank's random stream, so draws 2-20 differ)
#   patch320              patch   320 um patches (--partition 320 1280): the second level's scale as the patch scale
#   patch120              patch   120 um patches (--partition 120 480): between the reference and patch160 (the scale curve)
#   C0.001 C0.003 C0.01 C0.03 C0.3 C1, ep100 ep1000, clip0 clip3 clip10, bn1   train   regularization / training
#                         (the L2 of the standardized head columns barely binds near C 0.1: the curve needs small C)
#   frac25 frac50 frac75                                          data    learning curve (training graphs kept)
#   noise10 noise20 noise30   data   10 / 20 / 30% of each class's training labels flipped per split (test labels
#                         true): robustness to label noise
#   feat_types     data   the cells' one-hot types instead of their profiles (TYPES, default the 4_0 output
#                         <reasoning dir>/statistics/cell_states_types.csv): does the model need the full profiles, or
#                         are the cell types' neighbourhoods enough?
#   feat_geometry  data   no omics: geometry alone (degree, local density, nearest-cell distance) with uniform anchoring
#                         (--marker none): the spatial structure of the tissue by itself
#   ref_seeds      data   the reference on seeds 5 6 7                            the noise floor
#   correct        data   with the intensity correction (IMC only; --correct      preprocessing
#                         total, fitted on the cells of all graphs)
#   drop_<group>   data   markers of a group removed (MARKER_GROUPS)              marker dependence
#   proj_<name>    data   inputs projected onto directions (PROJECTIONS)          5_9: sCCA vs PCA vs random directions
#   drop_slide drop_sex   data   (cosmx) the slide-separating genes (resources/marker_groups/cosmx_slide_genes.txt) /
#                         the sex-chromosome genes (cosmx_sex_genes.txt: RPS4Y1) removed: does the model rely on the
#                         slides' technical differences, or on patient sex?
#   anchor_<name>  patch  another partition anchor marker (per dataset, below; ANCHORS adds more)   does the anchor choice matter?
#                         imc: cd8 cd3 (T cells), dna hist3 (nuclear: ~cell density); cosmx: cd3 cd45 (T / immune
#                         cells), dapi (nuclear); codex (reference: CD20, B cells: the CLR / DII follicles): ck
#                         (Cytokeratin: tumour epithelium), nak (Na-K-ATPase: membrane,
#                         all cells), chga (Chromogranin: sparse, neuroendocrine, off-target), cd3 (T cells: the other
#                         lymphocyte lineage), cd68 (macrophages: a myeloid contrast); cosmx RNA anchors (the Pearson
#                         residuals of the gene): axl (AXL: dedifferentiated, S100B-low, ICI-resistant
#                         melanoma) and cxcl9 (CXCL9: IFN-gamma-induced, T-cell-inflamed niches), associated with the
#                         task; malat1 (MALAT1: nuclear lncRNA in every cell; raw counts, ~ the RNA density) and hbb (HBB:
#                         erythrocytes, sparse, off-target), not associated
#
# Usage (from the repository root): DATASET=imc|cosmx|codex GPUS="1 1 2 2 ..." bash scripts/1_3_ablation_study.sh
#   TIERS        tiers to run (default core; all: every row); ROWS: explicit rows instead
#   SEEDS        default "0 1 2"; SEEDS_HEADLINE (ref, base, kern): default "0 1 2 3 4"; REPEATS: default all
#   NULL_PERMUTATIONS  label permutations per repeat of null_labels (default 10: seeds 0..9, each its own permutation
#                and training seed; 1_6 compares SORBET with every run: 100 draws, p floor 1/101)
#   SPATIAL_NULL_PERMUTATIONS  randomization seeds of null_shuffle and null_rewire (default 20; the same randomization in
#                every repeat, so 1_6 compares SORBET with each seed's mean over the repeats: p floor 1 / (1 + seeds),
#                0.048 at 20; 100 for p < 0.01). Rows on FIT refit every seed; to add seeds only, NULL_FROM (the first
#                seed fitted), e.g. FIT="null_shuffle null_rewire" NULL_FROM=20 SPATIAL_NULL_PERMUTATIONS=100
#   GPUS         GPU slots (repeat an index for several jobs per GPU; learned-convolution jobs are not cached and
#                much heavier: e.g. one slot per GPU for CosMx); THREADS CPU threads per job; LOGDIR
#   FIT          rows to fit (default: ROWS); COMPARE_ONLY=1: only the summary
#   PREFIX       run names <PREFIX>_<row>_{f,p,a}_s<seed>_C<C> (default abl_<DATASET>)
#   MARKER_GROUPS="immune:path/immune.txt tumour:path/tumour.txt" -> rows drop_immune, drop_tumour (one marker per line)
#   PROJECTIONS="scca:path/scca.csv pca:path/pca.csv" -> rows proj_scca, proj_pca (inputs projected onto directions:
#                1_1 --project_file; 5_9_scca_directions.py writes them); empty by default
#   ANCHORS="name:marker ..." -> extra rows anchor_<name> (--marker <marker>; the reference's --anchor_raw is kept)
#   WITH_BASELINES=1  + summary rows of the generic baselines at C 0.1, the clinical biomarkers and the published methods
#                found in L (presets.sh baseline_rows; fit them with 1_2_fit_generic_baselines.py,
#                1_4_clinical_biomarker.py and 1_2_fit_published_baselines.sh)
#   BASELINES    extra summary rows "label|pattern" (e.g. "pseudobulk_C1|bl_pseudobulk_mean_asinh_c5_rq995_C1"; tier base)
#   presets      L (learning dir), G (graphs), KEY, LOC (locations), EXTRA, MARKER, GRAPH (default knn:6), PY
# Summary: the table on stdout and LOGDIR/<PREFIX>_summary.csv (LOGDIR default $LOGS/<PREFIX>_<time>/, LOGS: <repository root>/logs).
set -u
source "$(dirname "${BASH_SOURCE[0]}")/presets.sh" # L G KEY LOC EXTRA MARKER GRAPH PY REPEATS
SEEDS=${SEEDS:-"0 1 2"}; SEEDS_HEADLINE=${SEEDS_HEADLINE:-"0 1 2 3 4"}; HEADLINE="ref base kern"
NULL_PERMUTATIONS=${NULL_PERMUTATIONS:-10}; SPATIAL_NULL_PERMUTATIONS=${SPATIAL_NULL_PERMUTATIONS:-20}; NULL_FROM=${NULL_FROM:-0}
seq_() { local i; for ((i = $1; i < $2; i++)); do echo -n "$i "; done; } # seeds $1 .. $2 - 1
LABEL_FIT_SEEDS=$(seq_ $NULL_FROM $NULL_PERMUTATIONS); SPATIAL_FIT_SEEDS=$(seq_ $NULL_FROM $SPATIAL_NULL_PERMUTATIONS) # fitted
LABEL_FIT_SEEDS=${LABEL_FIT_SEEDS:-none}; SPATIAL_FIT_SEEDS=${SPATIAL_FIT_SEEDS:-none} # none: no seed to fit (not the default seeds)
PREFIX=${PREFIX:-abl_$DATASET}
TYPES=${TYPES:-$(dirname ${L%/})/reasoning/statistics/cell_states_types.csv} # feat_types: the cell types (4_0_cell_states.py)
COMMON="$LOC --graph $GRAPH $EXTRA $MARKER --model sgc --C 0.1"

# name|tier|arguments (after the reference's; later options win)|seeds (optional; default SEEDS, headline SEEDS_HEADLINE)
ROW_LIST=(
    "ref|core|--save_models|" "base|core|--hops 0|" "kern|core|--model kern|"
    "sage|core|--model sage|" "gcn|core|--model gcn|" "gin|core|--model gin|" "gat|core|--model gat --heads 4|" "gatv2|core|--model gatv2 --heads 4|"
    "sgcproj|core|--model sgcproj --hops 2 --hidden 32|"
    "null_shuffle|core|--null shuffle_cells|$SPATIAL_FIT_SEEDS" "null_rewire|core|--null rewire|$SPATIAL_FIT_SEEDS" "null_labels|core|--null permute_labels|$LABEL_FIT_SEEDS"
    "std_all|core|--standardize all|"
    "stat_mean|core|--stats mean|" "stat_max|core|--stats max|" "stat_q90|core|--stats q90|" "stat_q75|core|--stats q75|" "stat_meanmax|core|--stats mean max|"
    "mix_fixed|core|--fixed_mixture|" "pool_mix|core|--pool_stats mean q75 q90 max|" "pool_softmax|core|--reweight softmax|" "pool_attn|core|--reweight gated|" "calib_none|core|--calibration none|"
    "hops1|graph|--hops 1|" "hops3|graph|--hops 3|" "hops4|graph|--hops 4|" "sgconv|graph|--propagation sgconv|"
    "ppr|graph|--ppr|" "ppr_only|graph|--hops 0 --ppr|" "agg_max|graph|--aggregators max|" "agg_maxstd|graph|--aggregators max std|"
    "kern_sm|graph|--model kern --bandwidths 10 25 --kernel_radius 120|"
    "knn4|graph|--graph knn:4 --partition_graph $GRAPH|" "knn10|graph|--graph knn:10 --partition_graph $GRAPH|"
    "knn15|graph|--graph knn:15 --partition_graph $GRAPH|" "delaunay|graph|--graph delaunay --partition_graph $GRAPH|"
    "bank1|patch|--partition_bank 1 --test_draws 1 --oof_draws 1|" "bank5|patch|--partition_bank 5 --test_draws 5|"
    "patch40|patch|--partition 40 160|" "patch160|patch|--partition 160 640|" "patch_whole|patch|--partition 100000 400000|"
    "level80|patch|--partition 80|" "patch120|patch|--partition 120 480|" "patch320|patch|--partition 320 1280|"
    "marker_none|patch|--marker none|" "readout_uniform|patch|--readout mean --instance_weight graph|"
    "C0.001|train|--C 0.001|" "C0.003|train|--C 0.003|" "C0.01|train|--C 0.01|" "C0.03|train|--C 0.03|" "C0.3|train|--C 0.3|" "C1|train|--C 1|"
    "ep100|train|--epochs 100|" "ep1000|train|--epochs 1000|" "clip0|train|--head_clip 0|" "clip3|train|--head_clip 3|" "clip10|train|--head_clip 10|"
    "bn1|train|--bn_momentum 1|"
    "frac25|data|--train_fraction 0.25|" "frac50|data|--train_fraction 0.5|" "frac75|data|--train_fraction 0.75|"
    "noise10|data|--label_noise 0.1|" "noise20|data|--label_noise 0.2|" "noise30|data|--label_noise 0.3|"
    "feat_types|data|--features types --cell_types $TYPES|" "feat_geometry|data|--features geometry --marker none|"
    "ref_seeds|data||5 6 7"
)
[ $DATASET == imc ] && ROW_LIST+=("correct|data|--correct total|")
# distance-threshold graphs: the radius in coordinate units (15 / 25 um; the graphs are built on the raw coordinates:
# CosMx polygons in px of 0.18 um, CODEX in px of 0.377442 um, IMC in um)
case $DATASET in cosmx) RAD=(83.3 138.9) ;; codex) RAD=(39.7 66.2) ;; *) RAD=(15 25) ;; esac
ROW_LIST+=("radius15|graph|--graph radius:${RAD[0]} --partition_graph $GRAPH|" "radius25|graph|--graph radius:${RAD[1]} --partition_graph $GRAPH|")
[ $DATASET == cosmx ] && ROW_LIST+=("drop_slide|data|--drop_markers_file $ROOT/resources/marker_groups/cosmx_slide_genes.txt|"
    "drop_sex|data|--drop_markers_file $ROOT/resources/marker_groups/cosmx_sex_genes.txt|")
for grp in ${MARKER_GROUPS:-}; do ROW_LIST+=("drop_${grp%%:*}|data|--drop_markers_file ${grp#*:}|"); done
for prj in ${PROJECTIONS:-}; do ROW_LIST+=("proj_${prj%%:*}|data|--project_file ${prj#*:}|"); done
case $DATASET in # name:marker; the reference anchor is in presets.sh (MARKER)
    imc)   ANCHOR_ROWS="cd8:Cell_162Dy_CD8 cd3:Cell_170Er_CD3 dna:Cell_193Ir_DNA2 hist3:Cell_176Yb_HIST3" ;;
    cosmx) ANCHOR_ROWS="cd3:Mean.CD3 cd45:Mean.CD45 dapi:Mean.DAPI axl:AXL cxcl9:CXCL9 malat1:MALAT1:raw hbb:HBB" ;;
    codex) ANCHOR_ROWS="ck:Cytokeratin nak:Na-K-ATPase chga:Chromogranin cd3:CD3 cd68:CD68" ;;
    *) ANCHOR_ROWS="" ;;
esac
for anc in $ANCHOR_ROWS ${ANCHORS:-}; do # name:marker[:raw] (raw: the anchor from the raw values, --anchor_raw)
    IFS=: read -r an am araw <<< "$anc"; ROW_LIST+=("anchor_$an|patch|--marker $am${araw:+ --anchor_raw}|")
done
field() { local e n t a s; for e in "${ROW_LIST[@]}"; do IFS='|' read -r n t a s <<< "$e"; [ "$n" == "$1" ] && { case $2 in tier) echo "$t";; args) echo "$a";; seeds) echo "$s";; esac; return; }; done; echo "unknown row $1" >&2; exit 1; }
TIERS=${TIERS:-core}
ROWS=${ROWS:-$(for e in "${ROW_LIST[@]}"; do IFS='|' read -r n t a s <<< "$e"; [[ " $TIERS " == *" $t "* || "$TIERS" == all ]] && echo -n "$n "; done)}
FIT=${FIT:-$ROWS}
known_rows=" $(for e in "${ROW_LIST[@]}"; do echo -n "${e%%|*} "; done)"
for row in $ROWS $FIT; do [[ "$known_rows" == *" $row "* ]] || { echo "unknown row '$row' (rows:$known_rows)" >&2; exit 1; }; done
if [[ " $FIT " == *" feat_types "* ]] && [ -z "${COMPARE_ONLY:-}" ] && [ ! -f "$TYPES" ]; then
    echo "feat_types: no cell types $TYPES (run 4_0_cell_states.py first; or TYPES=...)" >&2; exit 1
fi
seeds_of() { local s=$(field $1 seeds); [ -n "$s" ] && { echo $s; return; }; [[ " $HEADLINE " == *" $1 "* ]] && echo $SEEDS_HEADLINE || echo $SEEDS; }
LOGDIR=${LOGDIR:-$LOGS/${PREFIX}_$(date +%Y%m%d_%H%M%S)}
source "$(dirname "${BASH_SOURCE[0]}")/gpu_pool.sh"

POOL_FAILED=0 # a failed fit: the summary still runs (it shows what exists), then the script exits non-zero
if [ -z "${COMPARE_ONLY:-}" ]; then
    : ${GPUS:?set GPUS (GPU slots, e.g. "1 1 2 2")}
    mkdir -p $LOGDIR; JOBS=$LOGDIR/jobs.txt; : > $JOBS
    learned() { [[ " sage gcn gin gat gatv2 sgcproj " == *" $1 "* ]]; }
    for pass in learned other; do # learned convolutions first (the longest jobs)
        for row in $FIT; do
            if learned $row; then [ $pass == learned ] || continue; else [ $pass == other ] || continue; fi
            for sd in $(seeds_of $row); do [ "$sd" == none ] && continue; for r in $REPEATS; do
                echo "${PREFIX}_${row}_s${sd}_r${r}|$PY $SCRIPTS/1_1_fit_sgc_model.py $L $G $KEY ${PREFIX}_${row} $COMMON $(field $row args) --seed $sd --null_seed $sd --repeats $r" >> $JOBS
            done; done
        done
    done
    echo "== $PREFIX: rows $FIT; seeds $SEEDS (headline $SEEDS_HEADLINE); repeats $REPEATS"
    gpu_pool $JOBS $LOGDIR "$GPUS" || { POOL_FAILED=1; echo "== some jobs failed (see above); the summary below is incomplete"; }
fi

SUMMARY_ROWS=()
SEED_PLAN=()
summary_methods=" $ROWS "
[[ "$summary_methods" == *" ref "* ]] || summary_methods="ref $ROWS"
for row in $summary_methods; do
    case "$row" in
        null_labels) plan=$(seq_ 0 "$NULL_PERMUTATIONS") ;;
        null_shuffle|null_rewire) plan=$(seq_ 0 "$SPATIAL_NULL_PERMUTATIONS") ;;
        *) plan=$(seeds_of "$row") ;;
    esac
    [ -z "${plan// /}" ] && continue
    plan=$(echo $plan | tr ' ' ',')
    SEED_PLAN+=(--row-seeds "$row=$plan")
    [ "$row" = ref ] || SUMMARY_ROWS+=("$row|$(field "$row" tier)|${PREFIX}_${row}_f_s{seed}_C*")
done
for b in ${BASELINES:-}; do SUMMARY_ROWS+=("${b%%|*}|base|${b#*|}"); done
[ -n "${WITH_BASELINES:-}" ] && while read -r b; do SUMMARY_ROWS+=("$b"); done < <(baseline_rows $L 0.1)
mkdir -p ${LOGDIR}
$PY $SCRIPTS/1_3_summarize_ablation.py $L --reference "ref|core|${PREFIX}_ref_f_s{seed}_C*" ${SUMMARY_ROWS[@]+--rows "${SUMMARY_ROWS[@]}"} \
    "${SEED_PLAN[@]}" --repeats $REPEATS --title "$PREFIX ($DATASET)" --csv ${LOGDIR}/${PREFIX}_summary.csv || POOL_FAILED=1
if [ $POOL_FAILED -ne 0 ]; then
    echo "== FAILED: some fits or the summary did not finish. Runs of the same name from an earlier fit may still be on disk and are in the summary above; refit before using it"
    exit 1
fi
