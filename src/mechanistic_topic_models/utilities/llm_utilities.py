"""
Handles getting activation values from the Gemma model and tokenizing text.
"""

from pathlib import Path
from typing import List, Tuple

import torch
from jaxtyping import Float, Int
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from mechanistic_topic_models.config import MAX_TOKENS
from mechanistic_topic_models.dataset.h5_handler import VariableLength2DTensorH5Writer
from mechanistic_topic_models.utilities.utils import get_best_device, offload_from_gpu


def _load_model_and_tokenizer(
    gemma_model_path: str,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load the LLM and tokenizer from the Hugging Face Hub.

    Args:
        gemma_model_path (str): The path to the LLM model.

    Returns:
        Tuple[AutoModelForCausalLM, AutoTokenizer]: The model and tokenizer.
    """
    model = AutoModelForCausalLM.from_pretrained(
        gemma_model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(gemma_model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return model, tokenizer


def _get_tokenized_text(
    prompt: List[str], tokenizer: AutoTokenizer, max_tokens: int = MAX_TOKENS
) -> Int[torch.Tensor, "num_docs num_tokens"]:
    """
    Tokenize the input text using the provided tokenizer.

    Args:
        prompt (str): The input text.
        tokenizer (AutoTokenizer): The tokenizer to use.

    Returns:
        Int[torch.Tensor, "num_docs num_tokens"]: The tokenized input text.
    """
    device = get_best_device()
    inputs = (
        torch.Tensor(
            tokenizer(
                prompt,
                padding=True,
                add_special_tokens=True,
                truncation=True,
                max_length=max_tokens,
            ).input_ids
        )
        .to(torch.long)
        .to(device)
    )

    return inputs


def _gather_residual_activations(
    model: AutoModelForCausalLM,
    target_layer: int,
    output_type: str,  # "res" or "mlp"
    inputs: Int[torch.Tensor, "num_docs num_tokens"],
) -> Float[torch.Tensor, "num_docs num_tokens len_activations"]:
    """
    Gather the activations from the target layer of the model.

    Args:
        model (AutoModelForCausalLM): The model.
        target_layer (int): The target layer.
        output_type (str): The output type of the model ("res" or "mlp").
        inputs (Int[torch.Tensor, "num_docs num_tokens"]): The input text.

    Returns:
        Float[torch.Tensor, "num_docs len_activations"]: The activations from the target layer given the input text.
    """
    if output_type == "res":
        target_layer_module = model.model.layers[target_layer]

        def _get(outputs):
            return outputs[0]
    elif output_type == "mlp":
        target_layer_module = model.model.layers[target_layer].post_feedforward_layernorm

        def _get(outputs):
            return outputs
    else:
        raise ValueError(f"Invalid output type: {output_type}")

    target_act = None

    def _gather_target_act_hook(mod, inputs, outputs):
        nonlocal target_act  # make sure we can modify the target_act from the outer scope
        target_act = _get(outputs)
        raise StopIteration

    handle = target_layer_module.register_forward_hook(_gather_target_act_hook)

    try:
        _ = model.forward(inputs)
    except StopIteration:
        pass

    handle.remove()
    return target_act


# a lot of these function should probably wrapped in an LLM class that is instantiated with the model/tokenizer/layer/SAE model and this particular function should be in the preprocessor class
def compute_and_save_llm_activations_in_batches(
    hf_gemma_model_path: str,
    layer_id: int,
    output_type: str,
    data_loader: DataLoader[str],
    save_path: Path,
) -> None:
    """
    Given the input text, get the activations from the LLM.
    """

    llm_model, tokenizer = _load_model_and_tokenizer(hf_gemma_model_path)
    # create save_path if it doesn't exist:
    save_path.parent.mkdir(parents=True, exist_ok=True)

    pbar = tqdm(data_loader)
    pbar.set_description("Computing LLM activations")
    with VariableLength2DTensorH5Writer(save_path) as writer:
        for batch in pbar:
            tokenized_prompts = _get_tokenized_text(batch, tokenizer)
            padding_mask = tokenized_prompts != tokenizer.pad_token_id
            with torch.no_grad():
                # Get activations for the entire batch
                batch_activations = _gather_residual_activations(
                    llm_model, layer_id, output_type, tokenized_prompts
                ).cpu()  # Offload to CPU if activations are on GPU
                padding_mask = padding_mask.cpu()  # Offload to CPU if activations are on GPU
            writer.write_data(batch_activations, padding_mask)
            del batch_activations
            del padding_mask

    offload_from_gpu(llm_model)
    offload_from_gpu(tokenizer)
