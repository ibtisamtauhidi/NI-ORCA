#!/bin/bash
#SBATCH --job-name=ni-orca-benchmark
#SBATCH --partition=k2-living-labs
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --array=0-55
#SBATCH --output=output/orca_parallel_%A_%a.log
#SBATCH --error=output/orca_parallel_%A_%a.err

mkdir -p output

# Executable path
EXEC=build/niorca

# Dataset directory
DATASET_DIR=data

# Parallel modes (excluding SEQ)
MODES=("FHM_VERTEX" "UOM_VERTEX" "ARR_VERTEX" "FHM_THREAD" "UOM_THREAD" "ARR_THREAD" "NIORCA")

# Thread counts (high to low)
THREAD_COUNTS=(128 64 32 16 8 4 2 1)

# OpenMP scheduling strategies
SCHEDULERS=("static" "dynamic" "guided")

# Datasets
DATASETS=("dblp.graph" "eu2005.graph" "hprd.graph" "human.graph" "patents.graph" "wordnet.graph" "yeast.graph" "youtube.graph")

# URJA profiling configuration
export URJA_PAPI_EVENTS="PAPI_TOT_CYC,PAPI_TOT_INS,ANY_DATA_CACHE_FILLS_FROM_SYSTEM:EXT_CACHE_LCL:MEM_IO_LCL:EXT_CACHE_RMT:MEM_IO_RMT"
export URJA_INTERVAL_MS=200
export URJA_ENERGY_BACKEND=sysfs
export URJA_LOGGER=stdio

# Get the dataset and mode for this specific SLURM Array task
if [ -z "$SLURM_ARRAY_TASK_ID" ]; then
    echo "This script must be run as a SLURM array job. Use 'sbatch runner.sh'"
    # For testing outside of slurm, default to 0
    SLURM_ARRAY_TASK_ID=0
fi

# 8 datasets, 7 modes -> 56 combinations
NUM_MODES=${#MODES[@]}
dataset_idx=$((SLURM_ARRAY_TASK_ID / NUM_MODES))
mode_idx=$((SLURM_ARRAY_TASK_ID % NUM_MODES))

dataset="${DATASETS[$dataset_idx]}"
mode="${MODES[$mode_idx]}"
input_path="$DATASET_DIR/$dataset"
base_name=$(basename "$dataset" .graph)

OUT_FILE="output/results_${base_name}_${mode}.csv"

# Output header to the separate output CSV
echo "Mode,Dataset,Threads,Schedule,Run,Read,StageI,StageII,StageIII,Write" > "$OUT_FILE"

# Get options for the specific mode
case $mode in
    "FHM_VERTEX") OPTS="--par OMP --c4 FHM --map FHM --alloc VERTEX" ;;
    "UOM_VERTEX") OPTS="--par OMP --c4 UOM --map UOM --alloc VERTEX" ;;
    "ARR_VERTEX") OPTS="--par OMP --c4 ARRAY --map ARRAY --alloc VERTEX" ;;
    "FHM_THREAD") OPTS="--par OMP --c4 FHM --map FHM --alloc THREAD" ;;
    "UOM_THREAD") OPTS="--par OMP --c4 UOM --map UOM --alloc THREAD" ;;
    "ARR_THREAD") OPTS="--par OMP --c4 ARRAY --map ARRAY --alloc THREAD" ;;
    "NIORCA")     OPTS="--par OMP --c4 FHM --map ARRAY --alloc THREAD" ;;
    *)            OPTS="" ;;
esac

# Run loop
for schedule in "${SCHEDULERS[@]}"; do
    export OMP_SCHEDULE="$schedule"

    skip_remaining_threads=false

    for threads in "${THREAD_COUNTS[@]}"; do
        if $skip_remaining_threads; then
            break
        fi

        export OMP_NUM_THREADS=$threads

        for run in 1 2 3; do
            echo -n "$mode,$base_name,$threads,$schedule,$run," >> "$OUT_FILE"

            export URJA_LOG_FILE="output/urja_${base_name}_${mode}_${schedule}_threads${threads}_run${run}.log"

            timeout 1200s env LD_PRELOAD=URJA/build/bin/liburja.so "$EXEC" $OPTS "$input_path" /dev/null >> "$OUT_FILE"
            exit_code=$?

            if [ $exit_code -eq 124 ]; then
                echo "Timeout" >> "$OUT_FILE"
                skip_remaining_threads=true
                break # break the 'run' loop to immediately drop down to next lower threads
            elif [ $exit_code -ne 0 ]; then
                echo "Error (exit code $exit_code)" >> "$OUT_FILE"
            fi
        done
    done
done

echo "✅ Parallel experiments completed for $base_name ($mode)."