#!/usr/bin/env bash
set -euo pipefail

cd /workspace/communication_low

quant_pid=4923
batch_cycle_pid=7845
queue_dir="results/resnet20_ln_10ep_adam3e-4_muon1e-2"
mkdir -p "$queue_dir"

still_running() {
    local task_pid="$1"
    local expected="$2"
    local observed=""
    if [[ -r "/proc/${task_pid}/cmdline" ]]; then
        observed="$(tr '\0' ' ' < "/proc/${task_pid}/cmdline")"
        [[ "$observed" == *"${expected}"* ]]
    else
        return 1
    fi
}

while still_running "$quant_pid" "train_quant_cifar.py" || still_running "$batch_cycle_pid" "train_batch_cycle.py"; do
    printf 'Queued LR run waiting for active GPU jobs (quant PID %s, batch-cycle PID %s).\n' "$quant_pid" "$batch_cycle_pid"
    sleep 30
done

printf 'Starting queued ResNet-20 quantization run: AdamW LR 3e-4, Muon LR 0.01.\n'
HF_ENDPOINT=https://hf-mirror.com python train_quant_cifar.py \
    --output-dir "$queue_dir" \
    --epochs 10 \
    --batch-size 64 \
    --accum-steps 2 \
    --lr 3e-4 \
    --muon-lr 0.01 2>&1 | tee "$queue_dir/console.log"
