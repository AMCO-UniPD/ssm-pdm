#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir"
source "$script_dir/phm_exp_config"

"${PYTHON:-python}" "$script_dir/cost_optimized_baseline_outputs.py" \
    --exp_config_path "config/ssm_exp_config.yaml" \
    --data_name "$data_name" \
    --failure_type "$failure_type" \
    --train_phm_tools "${train_phm_tools[@]}" \
    --test_phm_tools "${test_phm_tools[@]}" \
    "$@"
