# Weights & Biases Sweep for SAETM Bernoulli Model

This directory contains scripts for running hyperparameter optimization sweeps for the SAETM Bernoulli topic model using Weights & Biases (W&B) and Slurm.

## Files

- `scripts/sweep/saetmb_sweep.py`: Defines the sweep configuration and training function for SAETM Bernoulli
- `scripts/sweep/saetmb_sweep_agent.py`: Runs a W&B agent for a SAETM Bernoulli sweep
- `scripts/sweep/saetmb_run_sweep.sh`: Slurm job submission script to launch multiple agents in parallel

## Hyperparameters Being Optimized

The sweep optimizes the following hyperparameters:

- `num_topics` (integer): Number of topics to model
- `use_mean_normalization` (boolean): Whether to normalize the mean to the unit sphere
- `scale_annealing_epochs` (integer): Number of epochs to perform annealing
- `num_epochs` (integer): Number of training epochs
- `learning_rate` (float): Learning rate for optimization
- `kl_weight` (float): Weight for the KL divergence term in the loss
- `sparsity_penalty_weight` (float): Weight for the sparsity penalty term
- `decoder_dropout` (float): Dropout rate for regularization in the decoder network
- `seed` (integer): Random seed for reproducibility

## Metrics Being Optimized

The sweep optimizes a combined topic quality score that is the product of:

1. **Topic Coherence**: Measures how semantically related the top words in a topic are to each other using normalized pointwise mutual information (NPMI). Higher values indicate more coherent topics.

2. **Topic Diversity**: Measures the uniqueness of words across different topics. It's defined as the percentage of unique words in the top words of all topics. Values closer to 1 indicate more diverse topics.

The combined score is calculated as: `topic_quality = topic_coherence * topic_diversity`

## Topic Coherence Calculation

Topic coherence is calculated using the following formula:

```
TC = (1/K) * sum_{k=1}^K (1/45) * sum_{i=1}^10 sum_{j=i+1}^10 f(w_i^(k), w_j^(k))
```

Where:
- K is the number of topics
- w_i^(k) are the top-10 most likely words in topic k
- f(·,·) is the normalized pointwise mutual information:

```
f(w_i, w_j) = log(P(w_i,w_j)/(P(w_i)P(w_j))) / -log(P(w_i, w_j))
```

Here:
- P(w_i, w_j) is the probability of words w_i and w_j co-occurring in a document
- P(w_i) is the marginal probability of word w_i

The implementation uses a fully vectorized approach for efficiency:
1. Computes document-word binary occurrence matrix
2. Uses matrix multiplication to efficiently calculate co-occurrence counts
3. Processes word pairs in parallel using PyTorch tensor operations

## Topic Diversity Calculation

Topic diversity is calculated as the percentage of unique words in the top words (typically top 25) of all topics:

```
Diversity = |unique words in top-N words across all topics| / (N * K)
```

Where:
- K is the number of topics
- N is the number of top words considered per topic (typically 25)

The implementation uses PyTorch's tensor operations for efficiency, avoiding Python loops and set operations.

## Multiple Dataset Support

The sweep script supports running sweeps on different datasets:

- `news20`: 20 Newsgroups dataset
- `wiki`: WikiText dataset
- `bills`: Bills dataset
- `goemotions`: GoEmotions dataset

Each dataset will have its own separate sweep with a dedicated W&B project name (e.g., `mtm_saetmb_sweep_news20`, `mtm_saetmb_sweep_wiki`).

## Usage

### 1. Initialize a Sweep

To initialize a new sweep for a specific dataset:

```bash
python scripts/sweep/saetmb_sweep.py --initialize --dataset <dataset_name> [--sweep_name <custom_name>]
```

For example:
```bash
python scripts/sweep/saetmb_sweep.py --initialize --dataset news20 --sweep_name experiment1
```

This will output a sweep ID that you'll use in the next step. The optional `--sweep_name` parameter allows you to give your sweep a custom name, which is useful when running multiple sweeps simultaneously.

### 2. Run Agents Using Slurm

To launch multiple agents using Slurm:

```bash
sbatch scripts/sweep/saetmb_run_sweep.sh --sweep_id <your_sweep_id> --dataset <dataset_name> [--sweep_name <custom_name>] [--count <num_runs>]
```

For example:
```bash
sbatch scripts/sweep/saetmb_run_sweep.sh --sweep_id abcd1234 --dataset news20 --sweep_name experiment1 --count 4
```

This will submit a Slurm job array that launches 15 parallel agents, each running 4 sweep runs (default). The script is configured to use the 'stats' account for Slurm. If you need to use a different account, modify the `--account` parameter in the saetmb_run_sweep.sh file.

#### Legacy Support (Backward Compatibility)

For backward compatibility, you can still use environment variables:

```bash
export SWEEP_ID=your_sweep_id
export DATASET=dataset_name
sbatch scripts/sweep/saetmb_run_sweep.sh
```

However, command-line arguments take precedence over environment variables.

### 3. Run a Single Agent (for testing)

To run a single agent without Slurm:

```bash
python scripts/sweep/saetmb_sweep_agent.py --sweep_id <your_sweep_id> --dataset <dataset_name> [--sweep_name <custom_name>] [--count <num_runs>]
```

For example:
```bash
python scripts/sweep/saetmb_sweep_agent.py --sweep_id abcd1234 --dataset news20 --sweep_name experiment1 --count 1
```

### 4. Running Multiple Sweeps Simultaneously

With the new command-line arguments, you can now run multiple sweeps simultaneously with different datasets and sweep names:

```bash
# Initialize two different sweeps
python scripts/sweep/saetmb_sweep.py --initialize --dataset news20 --sweep_name news_exp1
python scripts/sweep/saetmb_sweep.py --initialize --dataset wiki --sweep_name wiki_exp1

# Run both sweeps simultaneously
sbatch scripts/sweep/saetmb_run_sweep.sh --sweep_id <news_sweep_id> --dataset news20 --sweep_name news_exp1
sbatch scripts/sweep/saetmb_run_sweep.sh --sweep_id <wiki_sweep_id> --dataset wiki --sweep_name wiki_exp1
```

Each sweep will have:
- Its own W&B project name (e.g., `mtm_saetmb_sweep_news20_news_exp1` and `mtm_saetmb_sweep_wiki_wiki_exp1`)
- Separate Slurm job names for easier identification in the queue
- Distinct log files

### Important Notes

1. **Consistency is Critical**: When using a custom sweep name, you **must** use the same sweep name for both initializing the sweep and running the agent. The sweep name is part of the W&B project name, so using different sweep names will cause the agent to look for the sweep in the wrong project.

   ```bash
   # CORRECT - Same sweep name used consistently
   python scripts/sweep/saetmb_sweep.py --initialize --dataset news20 --sweep_name experiment1
   python scripts/sweep/saetmb_sweep_agent.py --sweep_id <sweep_id> --dataset news20 --sweep_name experiment1

   # INCORRECT - Different sweep names
   python scripts/sweep/saetmb_sweep.py --initialize --dataset news20 --sweep_name experiment1
   python scripts/sweep/saetmb_sweep_agent.py --sweep_id <sweep_id> --dataset news20 --sweep_name experiment2
   ```

2. **Direct Agent Execution**: If you're running the agent directly (not through the Slurm script), make sure to include the sweep name:

   ```bash
   python scripts/sweep/saetmb_sweep_agent.py --sweep_id <sweep_id> --dataset news20 --sweep_name experiment1 --count 1
   ```

3. **Environment Variables**: When using environment variables with a custom sweep name, you still need to specify the sweep name as a command-line argument:

   ```bash
   export SWEEP_ID=your_sweep_id
   export DATASET=news20
   sbatch scripts/sweep/saetmb_run_sweep.sh --sweep_name experiment1
   ```

## Monitoring Results

You can monitor the sweep progress in the W&B dashboard. The sweep will log:

- Training metrics (loss, log likelihood, KL divergence)
- Topic quality metrics (coherence, diversity, combined score)
- Entropy diversity metric
- Model hyperparameters

## Customizing the Sweep

To modify the sweep configuration:

1. Edit the `define_saetmb_sweep_config()` function in `scripts/sweep/saetmb_sweep.py` to change parameter ranges
2. Edit the `compute_topic_coherence()` and `compute_topic_diversity()` functions to adjust the coherence and diversity calculations
3. Edit the `scripts/sweep/saetmb_run_sweep.sh` script to adjust Slurm resource requests
