#!/bin/bash
# DeltaLLM Sweep for Parameter Golf
# Usage: bash sweep_delta.sh
# Runs on 1GPU (H100), compares delta configs against baseline

set -e

SEED=1337
LOG_DIR="sweep_delta_$(date +%Y%m%d_%H%M%S)"
ITERATIONS="${ITERATIONS:-20000}"
MAX_WALLCLOCK="${MAX_WALLCLOCK:-600}"

mkdir -p "$LOG_DIR"

echo "=== DeltaLLM Sweep ==="
echo "Seed: $SEED"
echo "Iterations: $ITERATIONS"
echo "Max wallclock: ${MAX_WALLCLOCK}s"
echo "Log dir: $LOG_DIR"
echo ""

echo "config,params,val_bpb,val_loss,quant_bpb" > "$LOG_DIR/results.csv"

run_experiment() {
    local name="$1"
    shift
    local log_file="$LOG_DIR/${name}.log"

    echo "$(date '+%H:%M:%S') --- Running: $name ---"

    env SEED=$SEED \
        ITERATIONS=$ITERATIONS \
        MAX_WALLCLOCK_SECONDS=$MAX_WALLCLOCK \
        SIGREG_ALPHA=0 \
        "$@" \
        torchrun --standalone --nproc_per_node=1 train_gpt_delta.py 2>&1 | tee "$log_file"

    # Extract results
    local params=$(grep "model_params:" "$log_file" | head -1 | grep -oP 'model_params:\K[0-9]+')
    local val_bpb=$(grep "final_int8_zlib_roundtrip_exact" "$log_file" | tail -1 | grep -oP 'val_bpb:\K[0-9.]+')
    local val_loss=$(grep "final_int8_zlib_roundtrip_exact" "$log_file" | tail -1 | grep -oP 'val_loss:\K[0-9.]+')
    local quant_bpb="$val_bpb"

    echo ">>> $name params=$params val_bpb=$val_bpb"
    echo "$name,$params,$val_bpb,$val_loss,$quant_bpb" >> "$LOG_DIR/results.csv"
    echo ""
}

# B0: Baseline 9L (no delta)
run_experiment "B0_baseline_9L" \
    NUM_LAYERS=9 DELTA_NUM_ANCHORS=0 DELTA_RANK=0

# D1: 3 anchors + 9 delta = 12L, rank=16 (same dim)
run_experiment "D1_3a9d_12L_r16" \
    NUM_LAYERS=12 DELTA_NUM_ANCHORS=3 DELTA_RANK=16

# D2: 3 anchors + 9 delta = 12L, rank=32 (skipped)
# run_experiment "D2_3a9d_12L_r32" \
#     NUM_LAYERS=12 DELTA_NUM_ANCHORS=3 DELTA_RANK=32

# D3: 5 anchors + 9 delta = 14L, rank=16 (skipped)
# run_experiment "D3_5a9d_14L_r16" \
#     NUM_LAYERS=14 DELTA_NUM_ANCHORS=5 DELTA_RANK=16

# D4: 3 anchors + 15 delta = 18L, rank=16 (deep)
run_experiment "D4_3a15d_18L_r16" \
    NUM_LAYERS=18 DELTA_NUM_ANCHORS=3 DELTA_RANK=16

# D5: Pure depth recurrence (no deltas) for comparison - 3 unique × 4 cycles = 12L
# This uses delta_rank=0 trick: actually just baseline with 3 layers
# We'll compare against D1 to see if LoRA deltas help vs pure sharing

echo "=== Sweep Complete ==="
echo ""
echo "Results:"
cat "$LOG_DIR/results.csv" | tr ',' '\t'
