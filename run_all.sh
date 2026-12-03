#!/usr/bin/env bash
# Run every analysis step that needs neither the cluster nor a language model, then compare with expected/.
# Usage: bash run_all.sh [ADNI_DIR]   (ADNI_DIR contains deconvolved/SEC, deconvolved/SEC_pvalue, deconvolved/SFC)
# The ADHD-200 connectivity and constructions (adhd200/) need a cluster node and are run separately (README).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT="$ROOT/results"; mkdir -p "$OUT"
EXP="$ROOT/expected"
ADNI="${1:-}"
cd "$OUT"

if [ -n "$ADNI" ]; then
  ADNI="$(cd "$ADNI" && pwd)"
  D="$ROOT/demonstration"
  echo "== ADNI demonstration"
  OMP_NUM_THREADS=1 python "$D/18_verify_demonstration.py" --data-root "$ADNI" --labels "$D/roi_labels.csv" --out demonstration_verification.json
  OMP_NUM_THREADS=1 python "$D/20_threshold_sweep.py" --data-root "$ADNI" --receipt demonstration_verification.json --out threshold_sweep_demonstration.json
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python "$D/19_additional_analyses.py" --data-root "$ADNI" --out additional_analyses.json
  python "$D/16_fig_evidence.py" --data-root "$ADNI" --receipt demonstration_verification.json --out figure4_evidence.png
  SWEEP=threshold_sweep_demonstration.json
else
  echo "== ADNI demonstration skipped (no ADNI_DIR given); Figure 5 drawn from the reported sweep"
  SWEEP="$EXP/threshold_sweep_demonstration.json"
fi
python "$ROOT/demonstration/15_fig_circularity.py"
python "$ROOT/demonstration/21_fig_threshold_sweep.py" --sweep "$SWEEP" --out figure5_threshold_sweep.png

echo "== Simulation"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python "$ROOT/simulation/simulate_construction_leakage.py" --reps 20 --workers 8 --out sim_results.json
python "$ROOT/simulation/23_fig_simulation.py" --results sim_results.json --out figure2_simulation.png

echo "== ADHD-200 figure (from the reported adhd_results.json; the analysis itself needs the cluster)"
python "$ROOT/adhd200/24_fig_adhd_replication.py" --results "$EXP/adhd_results.json" --out figure3_adhd200.png

echo "== Literature review"
LR="$ROOT/literature_review"
python "$LR/22_recount_review.py" --records "$LR/review_records" --expected "$EXP/review_flow.json" || true
python "$LR/build_study_tables.py" --records "$LR/review_records" --out-dir .
python "$LR/score_checking.py" --c1 "$LR/ratings/ratings_rater_1.xlsx" --c2 "$LR/ratings/ratings_rater_2.xlsx" \
       --model "$LR/ratings/model_classifications.csv" --out checking_agreement.json
python "$LR/summarise_ratings.py" --r1 "$LR/ratings/ratings_rater_1.xlsx" --r2 "$LR/ratings/ratings_rater_2.xlsx" \
       --model "$LR/ratings/model_classifications.csv" --agreement checking_agreement.json \
       --table2 table2_category_A_unchecked.csv --out-dir .

echo "== Tables (from the reported results)"
python "$ROOT/make_tables.py" --results "$EXP" --out tables

echo "== Comparison with the reported results"
python "$ROOT/check_against_expected.py" --results "$OUT" --expected "$EXP"
