# Steering Evaluation Quick Reference

A condensed reference guide for the steering evaluation system.

## Quick Commands

### Most Common Usage
```bash
# Parallel evaluation (splits topics into multiple gpus)
./dev_tools/launch_steering_sweep.sh --parallel --num-jobs 4

# Sequential evaluation
./dev_tools/launch_steering_sweep.sh --sequential --topics "1 2 3"

# You can customize with different arguments
./dev_tools/launch_steering_sweep.sh --parallel \
  --num-jobs 8 \
  --topics "1 5 10 15 20" \
  --magnitudes "20 40 60" \
  --trials 5

# Ablate with: topic vector, Steer with: topic vector:
./dev_tools/launch_steering_sweep.sh --parallel \
  --num-jobs 10

# Ablate with: individual features, Steer with: topic vector:
./dev_tools/launch_steering_sweep.sh --parallel \
  --num-jobs 10 \
  --ablate-individual-features

# Ablate with: individual features, Steer with: individual features:
./dev_tools/launch_steering_sweep.sh --parallel \
  --num-jobs 10 \
  --ablate-individual-features \
  --uniform-steering-vector
```

If you don't specify topics, it'll use all topics.

NOTE: I haven't really tested the sequential steering script as much since its so much slower so use the parallel script.

### Direct Python Scripts (you probably won't need these)
```bash
# Sequential mode
python scripts/steering_sequential.py --topics 1 5 10 --trials 3

# Parallel mode (single job)
python scripts/steering_evaluation.py --job-id 0 --num-jobs 4

# Aggregation only
python scripts/steering_evaluation.py --aggregate-only --run-id [RUN_ID]
```

## Key Directories

### Where to Find Results
```
steering_evaluation_results/[model_folder]/[run_id]/
├── results/wins_summary.txt          # 📊 Main results summary
├── results/summary.json              # 📈 Detailed per-trial data
├── log_prob_graphs/                  # 📉 Steering effectiveness graphs
│   ├── individual/                   # Per-topic analysis
│   ├── log_probs_aggregate_*.png     # Overall effectiveness
│   └── log_probs_diff_aggregate_*.png # Overall difference plots
├── generations/topic_[id]/trial_[n].json # 📝 Generated text samples
└── perplexity_analysis/              # 🧮 Perplexity results
```

### Where to Find Logs
```
logs/[run_id]/
├── steer_[job_id]_[node].log         # Individual job logs
└── steer_agg_[job_id]_[node].log     # Aggregation logs
```

### Temporary Files
```
temp_steering_results/[run_id]_job_[id]/ # Temporary job results
```

## Model Storage Structure

Models should be stored in the `saved_models/` directory with the following structure:

```
saved_models/
├── model_name_1/
│   ├── model files...
│   ├── vocabulary.json
│   ├── feature_ids.txt
│   └── ...
├── model_name_2/
│   ├── model files...
│   └── ...
└── ...
```
Each model folder should contain all the necessary files for that specific model type.

### Default Configuration

The default model is configured in `scripts/configs/steering_config.py`:

```python
STEERING_CONFIG = {
    # ... other config ...
    "default_model_folder": "mallet_mechanistic_wiki_100t_10l_disc_0.8q_4ke_15kv_mdf_s3",
    "default_model_class": "MalletLDABagOfFeaturesModel",
    # ... other config ...
}
```

### Command Line Arguments

You can override the default model when running steering evaluation scripts:

#### Sequential Evaluation
```bash
python scripts/steering_sequential.py \
    --model-name your_model_folder_name \
    --model-class YourModelClassName \
    --topics 1 2 3
```

#### Parallel Evaluation
```bash
python scripts/steering_evaluation.py \
    --model-name your_model_folder_name \
    --model-class YourModelClassName \
    --topics 1 2 3
```

### Factory Pattern Implementation

The factory pattern is implemented in the `load_topic_model()` function in `topic_utils.py`:

```python
def load_topic_model(model_path: str, model_name: str, model_class_name: str) -> TopicModelABC:
    """
    Load a topic model of the specified class type.

    Args:
        model_path: Path to the saved_models directory
        model_name: Name of the model folder
        model_class_name: Name of the model class

    Returns:
        Loaded topic model instance
    """
    if model_class_name not in MODEL_CLASS_MAPPING:
        available_classes = list(MODEL_CLASS_MAPPING.keys())
        raise ValueError(f"Unknown model class '{model_class_name}'. Available classes: {available_classes}")

    model_class = MODEL_CLASS_MAPPING[model_class_name]
    return model_class.load_checkpointed_model(Path(model_path), model_name)
```

This function:
1. Validates the model class name
2. Retrieves the appropriate class from the mapping
3. Calls the class's `load_checkpointed_model` method
4. Returns the loaded model instance


## Monitoring Commands

### Log Monitoring
```bash
# Follow job logs
tail -f logs/[run_id]/steer_[job_id]_[node].log

# Check for errors
grep -i error logs/[run_id]/*.log

# Check completion status
grep -i "completed successfully" logs/[run_id]/*.log
```

## Understanding Results

### Key Files to Check
1. **`results/wins_summary.txt`** - Start here for overall performance (ChatGPT evaluation)
2. **`log_prob_graphs/log_probs_diff_aggregate_*.png`** - Steering effectiveness on top docs
3. **`perplexity_analysis/perplexity_summary.txt`** - Summary of perplexity at each steering magnitude
3. **`generations/topic_[id]/trial_[n].json`** - Individual examples
4. **`results/summary.json`** - Detailed statistics

## Common Issues & Quick Fixes

### Missing Results
```bash
# Check if jobs completed
squeue -u $USER | grep steer

# Re-run aggregation if needed
python scripts/steering_evaluation.py --aggregate-only --run-id [RUN_ID]
```

## Configuration Quick Edits

### Common Parameter Changes
Edit `scripts/configs/steering_config.py`:
```python
STEERING_CONFIG = {
    # More trials for better statistics
    "default_trials": 5,

    # Different magnitudes
    "default_magnitudes": [5, 15, 25, 35, 45],

    # Longer text generation
    "default_max_new_tokens": 100,

    # Fewer workers for limited resources
    "default_max_workers": 20,

    ..etc...
}
```

### Runtime Overrides
```bash
# Override any parameter at runtime
./dev_tools/launch_steering_sweep.sh \
  --trials 10 \
  --magnitudes "5 15 25" \
  --no-perplexity-analysis
```

## Parallel Mode Mechanics

### Topic Distribution
With 4 jobs and topics [1,2,3,4,5,6,7,8,9,10]:
- Job 0: Topics [4, 8] (id % 4 == 0)
- Job 1: Topics [1, 5, 9] (id % 4 == 1)
- Job 2: Topics [2, 6, 10] (id % 4 == 2)
- Job 3: Topics [3, 7] (id % 4 == 3)

### Job Flow
1. Launch script submits N evaluation jobs
2. Each job processes its assigned topics
3. Jobs save results to temporary directories
4. Aggregation job waits for all jobs to complete
5. Aggregation combines results and generates final outputs
6. Temporary directories are cleaned up

## File Organization

### Key Files to Understand
- `workflow.py` - Main evaluation logic (both modes)
- `evaluation.py` - Steering quality assessment
- `io_utils.py` - File handling and aggregation
- `launch_steering_sweep.sh` - SLURM job management

### Adding New Features
1. **New evaluation metric**: Add to `evaluation.py`
2. **New visualization**: Add to `visualization.py`
3. **New configuration**: Add to `steering_config.py`
