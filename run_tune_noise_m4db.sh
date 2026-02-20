#!/usr/bin/env bash
set -euo pipefail

# Tune on -4 dB dataset using the best known dirband baseline.
BASE_CONFIG="configs/train_config_noise_m4_ri_2ch_v3a_dirband_ab1_no_early_dualaxis.json"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ ! -f "${BASE_CONFIG}" ]]; then
  echo "Base config not found: ${BASE_CONFIG}"
  exit 1
fi

echo "Using base config: ${BASE_CONFIG}"
echo "Start time: $(date '+%F %T')"

declare -a EXPERIMENTS=(
  # Stage A: LR / warmup / smoothing around current best
  "run_name=noise_m4_tune_a1 lr=1.6e-4 warmup_epochs=8  label_smoothing=0.12 weight_decay=0.001 eta_min=1e-6 batch_size=32"
  "run_name=noise_m4_tune_a2 lr=2.0e-4 warmup_epochs=10 label_smoothing=0.15 weight_decay=0.001 eta_min=1e-6 batch_size=32"
  "run_name=noise_m4_tune_a3 lr=2.4e-4 warmup_epochs=12 label_smoothing=0.15 weight_decay=0.001 eta_min=1e-6 batch_size=32"

  # Stage B: regularization
  "run_name=noise_m4_tune_b1 lr=2.0e-4 warmup_epochs=10 label_smoothing=0.15 weight_decay=7e-4 eta_min=1e-6 batch_size=32"
  "run_name=noise_m4_tune_b2 lr=2.0e-4 warmup_epochs=10 label_smoothing=0.15 weight_decay=1.3e-3 eta_min=1e-6 batch_size=32"

  # Stage C: eta_min and batch/lr coupling
  "run_name=noise_m4_tune_c1 lr=2.0e-4 warmup_epochs=10 label_smoothing=0.15 weight_decay=0.001 eta_min=1e-7 batch_size=32"
  "run_name=noise_m4_tune_c2 lr=1.5e-4 warmup_epochs=10 label_smoothing=0.15 weight_decay=0.001 eta_min=1e-6 batch_size=24"
  "run_name=noise_m4_tune_c3 lr=2.6e-4 warmup_epochs=10 label_smoothing=0.15 weight_decay=0.001 eta_min=1e-6 batch_size=40"
)

for exp in "${EXPERIMENTS[@]}"; do
  run_name=""
  lr=""
  warmup_epochs=""
  label_smoothing=""
  weight_decay=""
  eta_min=""
  batch_size=""

  for kv in ${exp}; do
    key="${kv%%=*}"
    val="${kv#*=}"
    case "${key}" in
      run_name) run_name="${val}" ;;
      lr) lr="${val}" ;;
      warmup_epochs) warmup_epochs="${val}" ;;
      label_smoothing) label_smoothing="${val}" ;;
      weight_decay) weight_decay="${val}" ;;
      eta_min) eta_min="${val}" ;;
      batch_size) batch_size="${val}" ;;
    esac
  done

  echo ""
  echo "============================================================"
  echo "Running: ${run_name}"
  echo "lr=${lr}, warmup=${warmup_epochs}, smooth=${label_smoothing}, wd=${weight_decay}, eta_min=${eta_min}, bs=${batch_size}"
  echo "============================================================"

  "${PYTHON_BIN}" train.py \
    --train_config "${BASE_CONFIG}" \
    --run_name "${run_name}" \
    --lr "${lr}" \
    --warmup_epochs "${warmup_epochs}" \
    --label_smoothing "${label_smoothing}" \
    --weight_decay "${weight_decay}" \
    --eta_min "${eta_min}" \
    --batch_size "${batch_size}" \
    --low_snr_preset
done

echo ""
echo "All experiments finished at: $(date '+%F %T')"
echo "Check results under: results/run/noise_m4_tune_*/summary.json"
