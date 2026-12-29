#!/usr/bin/env bash
# Plan four datasets with matched seeds. Training starts only in run mode.
set -euo pipefail

mode="${1:-plan}"
if [[ $# -gt 1 || ( "$mode" != plan && "$mode" != run ) ]]; then
  echo 'Usage: scripts/reproduce.sh [plan|run]' >&2
  exit 2
fi

: "${CUB_ROOT:?Set CUB_ROOT to the official CUB dataset root}"
: "${CARS_ROOT:?Set CARS_ROOT to the official Cars196 dataset root}"
: "${AIRCRAFT_ROOT:?Set AIRCRAFT_ROOT to the official Aircraft dataset root}"
: "${INSHOP_ROOT:?Set INSHOP_ROOT to the official In-Shop dataset root}"
: "${VISION_CHECKPOINT:?Set VISION_CHECKPOINT to local MambaVision weights}"
: "${MAMBA_MODEL:?Set MAMBA_MODEL to the local pretrained decoder directory}"

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python="${PYTHON:-python}"
config="${CONFIG:-configs/paper.json}"
output_runs="${RUN_ROOT:-runs/reproduction-main}"
device="${DEVICE:-cuda:0}"
datasets=(cub cars aircraft inshop)
roots=("$CUB_ROOT" "$CARS_ROOT" "$AIRCRAFT_ROOT" "$INSHOP_ROOT")
case "${DECODER_SCALE:-790M}" in
  130M) default_seeds="3407" ;;
  790M|1.4B|2.8B) default_seeds="3407 3408 3409 3410 3411" ;;
  *) echo 'DECODER_SCALE must be 130M, 790M, 1.4B or 2.8B' >&2; exit 2 ;;
esac
read -r -a seeds <<< "${SEEDS:-$default_seeds}"
if (( ${#seeds[@]} == 0 )); then
  echo 'Provide at least one seed' >&2
  exit 2
fi
declare -A seen=()
for seed in "${seeds[@]}"; do
  if [[ ! "$seed" =~ ^(0|[1-9][0-9]{0,9})$ ]] || (( seed > 4294967295 )); then
    echo "Invalid seed $seed" >&2
    exit 2
  fi
  if [[ -n "${seen[$seed]+x}" ]]; then
    echo "Duplicate seed $seed" >&2
    exit 2
  fi
  seen[$seed]=1
done

command_or_plan() {
  if [[ "$mode" == plan ]]; then
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

if [[ "$mode" == run && -e "$output_runs" ]]; then
  echo "RUN_ROOT already exists: $output_runs; choose a new output directory." >&2
  exit 2
fi
command_or_plan mkdir -p "$output_runs/manifests"

for index in "${!datasets[@]}"; do
  dataset="${datasets[$index]}"
  manifest="$output_runs/manifests/$dataset.json"
  command_or_plan "$python" -m mambagir prepare-data --dataset "$dataset" \
    --root "${roots[$index]}" --output "$manifest"
  metrics=()
  for seed in "${seeds[@]}"; do
    run_dir="$output_runs/$dataset/seed$seed"
    command_or_plan "$python" -m mambagir train-tokenizer --config "$config" \
      --manifest "$manifest" --vision-checkpoint "$VISION_CHECKPOINT" \
      --output "$run_dir/tokenizer" --seed "$seed" --device "$device"
    command_or_plan "$python" -m mambagir.reproduction export --manifest "$manifest" \
      --tokenizer "$run_dir/tokenizer/tokenizer.pt" --dataset-root "${roots[$index]}" \
      --output "$run_dir/reproduction"
    command_or_plan "$python" -m mambagir train --config "$config" --manifest "$manifest" \
      --tokenizer "$run_dir/tokenizer/tokenizer.pt" --mamba-model "$MAMBA_MODEL" \
      --output "$run_dir/generator" --seed "$seed" --device "$device"
    command_or_plan "$python" -m mambagir evaluate --checkpoint "$run_dir/generator/last.pt" \
      --manifest "$manifest" --output "$run_dir/evaluation" \
      --beam-size 8 --ks 1 4 8 --device "$device"
    metrics+=("$run_dir/evaluation/metrics.json")
  done
  if (( ${#metrics[@]} > 1 )); then
    command_or_plan "$python" -m mambagir summarize "${metrics[@]}" \
      --output "$output_runs/$dataset/summary.json"
  fi
done

averages=()
for seed in "${seeds[@]}"; do
  command_or_plan "$python" -m mambagir average \
    --cub "$output_runs/cub/seed$seed/evaluation/metrics.json" \
    --cars "$output_runs/cars/seed$seed/evaluation/metrics.json" \
    --aircraft "$output_runs/aircraft/seed$seed/evaluation/metrics.json" \
    --inshop "$output_runs/inshop/seed$seed/evaluation/metrics.json" \
    --output "$output_runs/average_seed$seed.json"
  averages+=("$output_runs/average_seed$seed.json")
done
if (( ${#averages[@]} > 1 )); then
  command_or_plan "$python" -m mambagir summarize "${averages[@]}" \
    --output "$output_runs/average_summary.json"
fi
