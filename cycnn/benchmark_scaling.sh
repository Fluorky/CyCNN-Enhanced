#!/usr/bin/env bash
set -uo pipefail

# CyCNN scaling benchmark for WSL + Docker + RTX 5070 Ti
# Run from the cycnn/ directory:
#   chmod +x benchmark_scaling.sh
#   ./benchmark_scaling.sh
#
# Optional overrides:
#   IMAGE=cycnn:gpu-light EPOCHS=1 NUM_WORKERS=8 PREFETCH=2 SEED=42 ./benchmark_scaling.sh
#   MODELS="cyresnet56 cyresnet110 cyresnet1202" ./benchmark_scaling.sh
#   BACKENDS="legacy torch" ./benchmark_scaling.sh
#
# Batch lists can be overridden independently:
#   BATCHES_CYRESNET56="64 128 256" ./benchmark_scaling.sh

IMAGE="${IMAGE:-cycnn:gpu-light}"
EPOCHS="${EPOCHS:-1}"
NUM_WORKERS="${NUM_WORKERS:-8}"
PREFETCH="${PREFETCH:-2}"
SEED="${SEED:-42}"
LR="${LR:-0.05}"
DATASET="${DATASET:-cifar100}"
POLAR="${POLAR:-linearpolar}"

MODELS="${MODELS:-cyresnet56 cyresnet110}"
BACKENDS="${BACKENDS:-legacy torch}"

# Safe defaults. 4096 is intentionally NOT included.
BATCHES_CYRESNET56="${BATCHES_CYRESNET56:-64 128 256 512 1024 2048}"
BATCHES_CYRESNET110="${BATCHES_CYRESNET110:-32 64 128 256 512 1024}"
BATCHES_CYRESNET1202="${BATCHES_CYRESNET1202:-4 8 16 32 64}"

STAMP="$(date +%Y%m%d_%H%M%S)"
ROOT_DIR="$PWD"
OUT_DIR="$ROOT_DIR/benchmarks/$STAMP"
LOG_DIR="$OUT_DIR/logs"
CKPT_DIR="$OUT_DIR/checkpoints"
SUMMARY="$OUT_DIR/summary.csv"

mkdir -p "$LOG_DIR" "$CKPT_DIR"

echo "model,backend,batch,status,epoch_time_s,peak_allocated_gib,peak_reserved_gib,train_loss,val_loss,val_accuracy_pct,checkpoint" > "$SUMMARY"

echo "============================================================"
echo "CyCNN benchmark"
echo "Output:   $OUT_DIR"
echo "Image:    $IMAGE"
echo "Dataset:  $DATASET"
echo "Epochs:   $EPOCHS"
echo "Models:   $MODELS"
echo "Backends: $BACKENDS"
echo "============================================================"

if ! command -v docker >/dev/null 2>&1; then
    echo "ERROR: docker not found."
    exit 1
fi

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "ERROR: Docker image '$IMAGE' not found."
    echo "Available images:"
    docker image ls
    exit 1
fi

echo
echo "GPU before benchmark:"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu,power.draw \
    --format=csv,noheader 2>/dev/null || true
echo

get_batches() {
    case "$1" in
        cyresnet56)   echo "$BATCHES_CYRESNET56" ;;
        cyresnet110)  echo "$BATCHES_CYRESNET110" ;;
        cyresnet1202) echo "$BATCHES_CYRESNET1202" ;;
        *)
            echo "64 128 256"
            ;;
    esac
}

extract_last() {
    local pattern="$1"
    local file="$2"
    grep -E "$pattern" "$file" | tail -n 1 || true
}

for model in $MODELS; do
    batches="$(get_batches "$model")"

    for backend in $BACKENDS; do
        echo
        echo "############################################################"
        echo "# $model / $backend"
        echo "############################################################"

        stop_larger_batches=0

        for batch in $batches; do
            if [[ "$stop_larger_batches" -eq 1 ]]; then
                echo "Skipping $model/$backend batch=$batch after previous failure."
                continue
            fi

            run_id="${DATASET}_${model}_${POLAR}_${backend}_bs${batch}"
            log="$LOG_DIR/${run_id}.log"
            checkpoint="$CKPT_DIR/${run_id}.pt"

            echo
            echo "============================================================"
            echo "RUN: model=$model backend=$backend batch=$batch"
            echo "LOG: $log"
            echo "============================================================"

            # Snapshot before the run.
            {
                echo "===== NVIDIA-SMI BEFORE ====="
                nvidia-smi 2>&1 || true
                echo "============================="
            } >> "$log"

            set +e
            docker run --rm --gpus all \
                --ipc=host \
                --ulimit memlock=-1 \
                --ulimit stack=67108864 \
                -v "$ROOT_DIR:/app/cycnn" \
                -w /app/cycnn \
                "$IMAGE" \
                python3 main.py \
                    --model "$model" \
                    --train \
                    --dataset "$DATASET" \
                    --polar-transform "$POLAR" \
                    --batch-size "$batch" \
                    --num-epochs "$EPOCHS" \
                    --num-workers "$NUM_WORKERS" \
                    --prefetch-factor "$PREFETCH" \
                    --seed "$SEED" \
                    --lr "$LR" \
                    --cyconv-backend "$backend" \
                    --model-save-path "/app/cycnn/benchmarks/$STAMP/checkpoints/${run_id}.pt" \
                2>&1 | tee -a "$log"

            rc=${PIPESTATUS[0]}
            set -e

            # Snapshot after the run.
            {
                echo "===== NVIDIA-SMI AFTER ====="
                nvidia-smi 2>&1 || true
                echo "============================"
            } >> "$log"

            if [[ "$rc" -eq 0 ]] && grep -q "Training Done!" "$log"; then
                status="OK"
            else
                status="FAIL"
            fi

            epoch_time="$(
                extract_last '^Epoch time:' "$log" \
                | sed -E 's/^Epoch time:[[:space:]]*([0-9.]+)[[:space:]]*s.*/\1/'
            )"

            peak_alloc="$(
                extract_last '^Peak allocated:' "$log" \
                | sed -E 's/^Peak allocated:[[:space:]]*([0-9.]+)[[:space:]]*GiB.*/\1/'
            )"

            peak_reserved="$(
                extract_last '^Peak reserved:' "$log" \
                | sed -E 's/^Peak reserved:[[:space:]]*([0-9.]+)[[:space:]]*GiB.*/\1/'
            )"

            train_loss="$(
                extract_last 'Train Loss:' "$log" \
                | sed -E 's/.*Train Loss:[[:space:]]*([0-9.eE+-]+).*/\1/'
            )"

            validation_line="$(extract_last 'Validation loss:' "$log")"

            val_loss="$(
                printf '%s\n' "$validation_line" \
                | sed -E 's/.*Validation loss:[[:space:]]*([0-9.eE+-]+),.*/\1/'
            )"

            val_accuracy="$(
                printf '%s\n' "$validation_line" \
                | sed -E 's/.*\(([0-9.]+)%\).*/\1/'
            )"

            # Avoid writing the full line if parsing failed.
            [[ "$epoch_time" == *"Epoch time"* ]] && epoch_time=""
            [[ "$peak_alloc" == *"Peak allocated"* ]] && peak_alloc=""
            [[ "$peak_reserved" == *"Peak reserved"* ]] && peak_reserved=""
            [[ "$train_loss" == *"Train Loss"* ]] && train_loss=""
            [[ "$val_loss" == *"Validation loss"* ]] && val_loss=""
            [[ "$val_accuracy" == *"Validation loss"* ]] && val_accuracy=""

            echo "$model,$backend,$batch,$status,$epoch_time,$peak_alloc,$peak_reserved,$train_loss,$val_loss,$val_accuracy,$checkpoint" \
                >> "$SUMMARY"

            echo
            echo "RESULT: $status"
            echo "epoch_time=${epoch_time:-NA}s"
            echo "peak_allocated=${peak_alloc:-NA} GiB"
            echo "peak_reserved=${peak_reserved:-NA} GiB"
            echo "val_accuracy=${val_accuracy:-NA}%"

            if [[ "$status" != "OK" ]]; then
                if grep -Eqi 'out of memory|CUDA error|CUDNN_STATUS|illegal memory access|device-side assert|killed|segmentation fault' "$log"; then
                    echo "GPU/CUDA failure detected."
                else
                    echo "Run failed. See: $log"
                fi

                echo "Stopping larger batches for $model / $backend."
                stop_larger_batches=1
            fi

            # Small pause between heavy GPU jobs.
            sleep 2
        done
    done
done

echo
echo "============================================================"
echo "Benchmark finished"
echo "Summary: $SUMMARY"
echo "Logs:    $LOG_DIR"
echo "Models:  $CKPT_DIR"
echo "============================================================"

if command -v column >/dev/null 2>&1; then
    echo
    column -s, -t < "$SUMMARY"
else
    cat "$SUMMARY"
fi
