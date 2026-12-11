#!/usr/bin/env bash
# Purpose: run the student or teacher on an HO3D / YCBInEOAT benchmark, then compute SLAM-style pose metrics and a results table.
# Usage: scripts/eval_benchmark.sh student|teacher CHECKPOINT ho3d|ycbineoat BENCHMARK_DIR OUTPUT_DIR [extra flags]
source "$(dirname "$0")/common.sh"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then echo 'Usage: eval_benchmark.sh student|teacher CHECKPOINT ho3d|ycbineoat BENCHMARK_DIR OUTPUT_DIR [extra flags]'; exit 0; fi
[ "$#" -ge 5 ] || fail 'Usage: eval_benchmark.sh student|teacher CHECKPOINT ho3d|ycbineoat BENCHMARK_DIR OUTPUT_DIR [extra flags]'
KIND=$1; CKPT="$(absolute "$2")"; BENCH=$3; BDIR="$(absolute "$4")"; OUT="$(absolute "$5")"
[[ "$KIND" == student || "$KIND" == teacher ]] || fail "Model must be student or teacher"
[[ "$BENCH" == ho3d || "$BENCH" == ycbineoat ]] || fail "Benchmark must be ho3d or ycbineoat"
need_file "$CKPT"; need_dir "$BDIR"
[ ! -e "$OUT/results.json" ] || fail "Output already has predictions; choose a fresh directory to avoid mixing runs"
mkdir -p "$OUT"
if [ "$KIND" = student ]; then
  "$PYTHON" proxyposepro/eval_student.py --student_steps 4 --config configs/student_1.3b_512_49f_eval.yaml --lora "$CKPT" --res 512 \
      --benchmark_path "$BDIR" --filter_json evaluation/benchmarks/$BENCH/w1_f49.json --out_json "$OUT/results.json" "${@:6}"
else
  "$PYTHON" proxyposepro/eval_benchmark_multitetra.py --config configs/teacher/stage3_14b_512_49f.yaml --lora "$CKPT" --res 512 \
      --benchmark_path "$BDIR" --filter_json evaluation/benchmarks/$BENCH/w1_f49.json --out_json "$OUT/results.json" "${@:6}"
fi
"$PYTHON" -m evaluation.evaluate_slam --uniform_root "$BDIR" --filter_json evaluation/benchmarks/$BENCH/w1_f49.json \
    --results_json "$OUT/results.json" --output "$OUT/metrics.json" --label "$KIND"
"$PYTHON" -m evaluation.make_table --metrics_dir "$OUT"
