#!/bin/bash
#SBATCH --job-name=ni-orca-seq
#SBATCH --partition=k2-living-labs
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --array=0-7
#SBATCH --output=seq_output/orca_seq_%A_%a.log
#SBATCH --error=seq_output/orca_seq_%A_%a.err

mkdir -p seq_output

# Executable path
EXEC=build/niorca

# Dataset directory
DATASET_DIR=data

# URJA profiling configuration
export URJA_PAPI_EVENTS="PAPI_TOT_CYC,PAPI_TOT_INS,ANY_DATA_CACHE_FILLS_FROM_SYSTEM:EXT_CACHE_LCL:MEM_IO_LCL:EXT_CACHE_RMT:MEM_IO_RMT"
export URJA_INTERVAL_MS=200
export URJA_ENERGY_BACKEND=sysfs
export URJA_LOGGER=stdio

# Only SEQ mode
MODE="SEQ"

# Datasets
DATASETS=("dblp.graph" "eu2005.graph" "hprd.graph" "human.graph" "patents.graph" "wordnet.graph" "yeast.graph" "youtube.graph")

# Get the dataset for this specific SLURM Array task
if [ -z "$SLURM_ARRAY_TASK_ID" ]; then
    echo "This script must be run as a SLURM array job. Use 'sbatch scripts/seq_runner.sh'"
    # For testing outside of slurm, default to 0
    SLURM_ARRAY_TASK_ID=0
fi

dataset="${DATASETS[$SLURM_ARRAY_TASK_ID]}"
input_path="$DATASET_DIR/$dataset"
base_name=$(basename "$dataset" .graph)

OUT_FILE="seq_output/seq_results_${base_name}.csv"

# Output CSV header
echo "Mode,Dataset,Threads,Schedule,Run,Read,StageI,StageII,StageIII,Write" > "$OUT_FILE"

for run in 1 2 3; do
    echo -n "$MODE,$base_name,1,N/A,$run," >> "$OUT_FILE"
    
    export URJA_LOG_FILE="seq_output/seq_urja_${base_name}_run${run}.log"
    
    timeout 1200s env LD_PRELOAD=URJA/build/bin/liburja.so "$EXEC" --par SEQ --c4 ARRAY --map ARRAY "$input_path" /dev/null >> "$OUT_FILE"
    exit_code=$?
    
    if [ $exit_code -eq 124 ]; then
        echo "Timeout" >> "$OUT_FILE"
    elif [ $exit_code -ne 0 ]; then
        echo "Error (exit code $exit_code)" >> "$OUT_FILE"
    fi
done

echo "✅ SEQ experiments completed for $base_name."
