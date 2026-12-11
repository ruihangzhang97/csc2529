#!/usr/bin/env bash
# Purpose: evaluate one method's predictions on the ProxyPosePro benchmarks.
#   For each dataset it runs the trajectory metrics (evaluation.evaluate_slam: ATE/ARE/RPE/drift/2D,
#   written to output/metrics/) and the per-frame metrics (evaluation.evaluate, written to
#   output/metrics_extra/), then prints a summary table with evaluation.make_table.
# Usage: bash evaluation/run_eval.sh <uniform_root> <results_json> [label=ours] [datasets=ho3d,ycbineoat,proxy]
#   Run from the repository root (paths like evaluation/benchmarks/<dataset>/w1_f49.json are relative).
set -e

UNIFORM_ROOT=${1:?uniform_root required}
RESULTS_JSON=${2:?results_json required}
LABEL=${3:-ours}
DATASETS=${4:-ho3d,ycbineoat,proxy}

OUTPUT_ROOT=output/metrics
EXTRA_OUTPUT_ROOT=output/metrics_extra

IFS=',' read -ra dataset_list <<< "$DATASETS"
for dataset in "${dataset_list[@]}"; do
    filter_json="evaluation/benchmarks/${dataset}/w1_f49.json"
    echo "Evaluating $LABEL on $dataset..."

    python -m evaluation.evaluate_slam \
        --uniform_root "$UNIFORM_ROOT" \
        --filter_json "$filter_json" \
        --results_json "$RESULTS_JSON" \
        --output "${OUTPUT_ROOT}/${dataset}_${LABEL}.json" \
        --label "$LABEL"

    python -m evaluation.evaluate \
        --uniform_root "$UNIFORM_ROOT" \
        --filter_json "$filter_json" \
        --results_json "$RESULTS_JSON" \
        --output "${EXTRA_OUTPUT_ROOT}/${dataset}_${LABEL}.json" \
        --label "$LABEL"
done

python -m evaluation.make_table --metrics_dir "$OUTPUT_ROOT"
