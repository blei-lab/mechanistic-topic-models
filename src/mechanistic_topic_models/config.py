"""
This file contains the configuration information for the project.

The configuration information includes the API tokens, the model paths, the
layer ID, the repository ID, the filename, and the SAE ID. The API tokens
are read from a file called `.api_tokens` in the root directory of the project.
 The tokens are stored in a variable called `HF_API_TOKEN`.
"""

import json
import os
from pathlib import Path

# Define the path to the `.api_tokens` file
TOKENS_FILE_PATH = Path(__file__).resolve().parent.parent.parent / ".api_tokens"

# The maximum number of tokens allowed in a single request
MAX_TOKENS = 4096

# Read the API tokens from the file
with TOKENS_FILE_PATH.open("r") as file:
    raw_json = json.loads(file.read().strip())
    HF_API_TOKEN = raw_json["HF_API_TOKEN"]  # Store the tokens in a variable
    OPENAI_API_TOKEN = raw_json["OPENAI_API_TOKEN"]  # Store the tokens in a variable
    DEEPSEEK_API_TOKEN = raw_json["DEEPSEEK_API_TOKEN"]
    if "HF_WRITE_TOKEN" in raw_json:
        HF_WRITE_TOKEN = raw_json["HF_WRITE_TOKEN"]  # Store the tokens in a variable
    else:
        HF_WRITE_TOKEN = None

# Use MALLET_BIN_PATH when Mallet is not available on PATH.
MALLET_BIN_PATH = os.environ.get("MALLET_BIN_PATH", "mallet")

# Where the features are stored
FEATURES_BASE_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "features"
# The below files are placed in the dir, FEATURES_BASE_PATH / gemma_model_id / sae_id
SAE_VOCABULARY_FILE_NAME = "sae_vocab.json"
SAE_VOCABULARY_AUG_FILE_NAME = "sae_vocab_augmented.json"

# Set the base path for everything
BASE_PATH = Path(__file__).resolve().parent.parent.parent
# BASE_PATH = Path("/proj/sml_waldorf/projects/mechanistic_topic_models/")

# Default storage for models
MODELS_PATH = BASE_PATH / "saved_models"
