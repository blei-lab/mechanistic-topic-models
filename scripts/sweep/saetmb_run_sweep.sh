#!/bin/bash

# Default SBATCH parameters - these will be overridden if --sweep_name is provided
# when using sbatch --job-name=... --output=... --error=... $0
#SBATCH --job-name=saetmb_sweep
#SBATCH --output=logs/saetmb_sweep_%A_%a.out
#SBATCH --error=logs/saetmb_sweep_%A_%a.err
#SBATCH --array=1-25  # Launch 15 parallel jobs
#SBATCH --time=05:00:00  # Set a time limit for the job
#SBATCH --mem=32gb
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --account=stats

# Parse command line arguments
SWEEP_ID=""
DATASET="news20"
SWEEP_NAME=""
COUNT=4

# Function to display usage information
usage() {
    echo "Usage: sbatch $0 [OPTIONS]"
    echo "  or:  $0 [OPTIONS] (for testing without sbatch)"
    echo ""
    echo "Options:"
    echo "  --sweep_id ID       Weights & Biases sweep ID (required)"
    echo "  --dataset NAME      Dataset name (default: news20)"
    echo "  --sweep_name NAME   Custom name for the sweep (optional)"
    echo "  --count N           Number of runs per agent (default: 4)"
    echo "  --help              Display this help message"
    echo ""
    echo "Environment variables (legacy support, command line args take precedence):"
    echo "  SWEEP_ID            Weights & Biases sweep ID"
    echo "  DATASET             Dataset name"
    echo ""
    echo "Example:"
    echo "  sbatch $0 --sweep_id abcd1234 --dataset wiki --sweep_name wiki_test"
    exit 1
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --sweep_id)
            SWEEP_ID="$2"
            shift 2
            ;;
        --dataset)
            DATASET="$2"
            shift 2
            ;;
        --sweep_name)
            SWEEP_NAME="$2"
            shift 2
            ;;
        --count)
            COUNT="$2"
            shift 2
            ;;
        --help)
            usage
            ;;
        *)
            echo "Unknown option: $1"
            usage
            ;;
    esac
done

# Check for environment variables if command line args not provided (legacy support)
if [ -z "$SWEEP_ID" ]; then
    # If SWEEP_ID is not set by command line args, check environment variable
    if [ ! -z "${SWEEP_ID}" ]; then
        echo "Using SWEEP_ID from environment variable: $SWEEP_ID"
    fi
fi

if [ -z "$DATASET" ]; then
    # If DATASET is not set by command line args, check environment variable
    if [ ! -z "${DATASET}" ]; then
        echo "Using DATASET from environment variable: $DATASET"
    fi
fi

# Validate required parameters
if [ -z "$SWEEP_ID" ]; then
    echo "Error: Sweep ID is required"
    usage
fi

# Set job name with sweep name if provided
JOB_NAME="saetmb_sweep"
LOG_DIR="logs"
LOG_PREFIX="saetmb_sweep"

if [ ! -z "$SWEEP_NAME" ]; then
    JOB_NAME="${JOB_NAME}_${SWEEP_NAME}"
    LOG_PREFIX="${LOG_PREFIX}_${SWEEP_NAME}"
fi

# Only set SBATCH parameters if running with sbatch
if [ -z "$SLURM_JOB_ID" ]; then
    # Running directly, not through sbatch
    echo "Running in direct mode (not through sbatch)"

    # If this script is being submitted to sbatch and sweep_name is provided,
    # suggest the correct sbatch command to use
    if [ ! -z "$SWEEP_NAME" ]; then
        echo ""
        echo "NOTE: When submitting to Slurm with a custom sweep name, you may want to use:"
        echo "sbatch --job-name=$JOB_NAME --output=$LOG_DIR/${LOG_PREFIX}_%A_%a.out --error=$LOG_DIR/${LOG_PREFIX}_%A_%a.err $0 $@"
        echo ""
    fi
else
    # Already running through sbatch, these variables are already set
    echo "Running through sbatch"
fi

# Print job information
echo "Job ID: $SLURM_JOB_ID"
echo "Array Task ID: $SLURM_ARRAY_TASK_ID"
echo "Running on: $(hostname)"
echo "Current working directory: $(pwd)"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

# Load necessary modules (adjust as needed for your environment)
# module load python/3.9
# module load cuda/11.7

# Activate mamba conda environment
conda init
conda activate nicolas-mechtopic

# Set WANDB API key if not already set
# export WANDB_API_KEY=your_wandb_api_key

echo "Using sweep ID: $SWEEP_ID"
echo "Using dataset: $DATASET"
if [ ! -z "$SWEEP_NAME" ]; then
    echo "Using sweep name: $SWEEP_NAME"
fi

# Run the agent
# Each job in the array will run a single agent
AGENT_CMD="python scripts/sweep/saetmb_sweep_agent.py --sweep_id $SWEEP_ID --dataset $DATASET --count $COUNT"
if [ ! -z "$SWEEP_NAME" ]; then
    AGENT_CMD="$AGENT_CMD --sweep_name $SWEEP_NAME"
fi

echo "Running command: $AGENT_CMD"
$AGENT_CMD

echo "Agent completed"
