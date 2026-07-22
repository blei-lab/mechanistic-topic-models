"""Main module for steering LLM outputs using SAE features.

This file provides a set of classes and functions that allow us to steer an
LLM's output at a particular layer by adding a steering vector to the model's
hidden states. It uses the SAE's decoder weights to get the steering vectors.

Typical usage example:
    feature_id_1 = 13567 # References to drive-throughs and drive-up services in relation to fast food establishments
    feature_id_2 = 9406 # References to job roles and employment situations
    feature_ids = torch.tensor([feature_id_1, feature_id_2])
    rel_magnitudes = torch.tensor([.2, .4])
    magnitude = 300
    prompt_starts = [
        "My favorite food in the whole world is",
        "Hello there I would like to talk about",
    ]
    with LLMSAEFeatureSteerer() as steerer:
        for prompt_start in prompt_starts:
            print("Prompt start:", prompt_start)
            print(steerer.generate_text(feature_ids, rel_magnitudes, magnitude, prompt_start))
        ...
"""

import contextlib
import functools
from typing import Callable, List, Tuple

import torch
from jaxtyping import Float, Int
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from mechanistic_topic_models.utilities.sae_utilities import load_sparse_autoencoder
from mechanistic_topic_models.utilities.utils import offload_from_gpu


@contextlib.contextmanager
def add_hooks(
    module_forward_pre_hooks: List[Tuple[torch.nn.Module, Callable]],
    module_forward_hooks: List[Tuple[torch.nn.Module, Callable]],
    **kwargs,
):
    """
    Context manager for temporarily adding forward hooks to a model.

    Parameters
    ----------
    module_forward_pre_hooks
        A list of pairs: (module, fnc) The function will be registered as a
            forward pre hook on the module
    module_forward_hooks
        A list of pairs: (module, fnc) The function will be registered as a
            forward hook on the module
    """
    try:
        handles = []

        for module, hook in module_forward_pre_hooks:
            partial_hook = functools.partial(hook, **kwargs)
            handles.append(module.register_forward_pre_hook(partial_hook))

        for module, hook in module_forward_hooks:
            partial_hook = functools.partial(hook, **kwargs)
            handles.append(module.register_forward_hook(partial_hook))
        yield
    finally:
        for h in handles:
            h.remove()


def _get_direction_ablation_and_adding_input_pre_hook(
    direction: torch.Tensor, coeff: Float[torch.Tensor, ""]
):
    def hook_fn(module, input):
        nonlocal direction

        if isinstance(input, tuple):
            activation: Float[torch.Tensor, "batch_size seq_len d_model"] = input[0]
        else:
            activation: Float[torch.Tensor, "batch_size seq_len d_model"] = input

        direction = direction / (direction.norm(dim=-1, keepdim=True) + 1e-8)
        direction = direction.to(activation)

        activation -= (activation @ direction).unsqueeze(-1) * direction

        activation += coeff.view(-1, 1, 1) * direction.view(1, 1, -1)

        if isinstance(input, tuple):
            return (activation, *input[1:])
        else:
            return activation

    return hook_fn


def _get_multi_direction_ablation_and_adding_input_pre_hook(
    ablate_directions: list[torch.Tensor],
    steer_direction: torch.Tensor,
    coeff: Float[torch.Tensor, ""],
):
    def hook_fn(module, inputs):
        # unpack activation
        x_orig = inputs[0] if isinstance(inputs, tuple) else inputs  # (B, L, D)
        orig_dtype = x_orig.dtype

        dir_check = steer_direction / (steer_direction.norm(dim=-1, keepdim=True) + 1e-8)
        dir_check = dir_check.to(x_orig)

        # cast activations & cf_act into float32
        x32 = x_orig.to(torch.float32)

        # build & cast direction matrix into float32
        dirs = ablate_directions
        D32 = torch.stack(dirs, dim=1).to(
            device=x32.device, dtype=torch.float32
        )  # (D_model, n_dirs)

        # QR → orthonormal basis Q of shape (D_model, n_dirs)
        Q, R = torch.linalg.qr(D32)

        rank = (R.diag().abs() > 1e-6).sum().item()  # here rank == 1
        Q1 = Q[:, :rank]  # shape (5, 1), the true orthonormal basis

        # Align signs so that each Q1[:, i] points roughly along dirs[i]:
        orig = D32[:, :rank]  # the corresponding originals
        dots = (Q1 * orig).sum(dim=0)  # dot_i = <Q1[:,i], orig[:,i]>
        signs = torch.sign(dots)
        signs[signs == 0] = 1
        Q1 = Q1 * signs.unsqueeze(0)  # now oriented matchingly

        # project original onto that span
        c_for_span = x32 @ Q1  # (B, L, n_dirs)
        proj = c_for_span @ Q1.T  # (B, L, D_model)

        x32_new = x32 - proj

        x32_new = x32_new + (
            coeff.view(-1, 1, 1) * steer_direction.view(1, 1, -1)
        )  # (B, L, D_model)

        # cast back to whatever dtype the module expects
        x_new = x32_new.to(device=x_orig.device, dtype=orig_dtype)

        return (x_new, *inputs[1:]) if isinstance(inputs, tuple) else x_new

    return hook_fn


def _get_direction_ablation_output_hook(direction: torch.Tensor):
    def hook_fn(module, input, output):
        nonlocal direction

        if isinstance(output, tuple):
            activation: Float[Tensor, "batch_size seq_len d_model"] = output[0]
        else:
            activation: Float[Tensor, "batch_size seq_len d_model"] = output

        direction = direction / (direction.norm(dim=-1, keepdim=True) + 1e-8)
        direction = direction.to(activation)
        activation -= (activation @ direction).unsqueeze(-1) * direction

        if isinstance(output, tuple):
            return (activation, *output[1:])
        else:
            return activation

    return hook_fn


def _get_multi_direction_ablation_output_hook(directions: list[torch.Tensor]):
    def hook_fn(module, input, outputs):
        # unpack activation
        x_orig = outputs[0] if isinstance(outputs, tuple) else outputs  # (B, L, D)
        orig_dtype = x_orig.dtype

        # cast activations & cf_act into float32
        x32 = x_orig.to(torch.float32)

        # build & cast direction matrix into float32
        D32 = torch.stack(directions, dim=1).to(
            device=x32.device, dtype=torch.float32
        )  # (D_model, n_dirs)

        # QR → orthonormal basis Q of shape (D_model, n_dirs)
        Q, R = torch.linalg.qr(D32)

        rank = (R.diag().abs() > 1e-6).sum().item()  # here rank == 1
        Q1 = Q[:, :rank]  # shape (5, 1), the true orthonormal basis

        # Align signs so that each Q1[:, i] points roughly along dirs[i]:
        orig = D32[:, :rank]  # the corresponding originals
        dots = (Q1 * orig).sum(dim=0)  # dot_i = <Q1[:,i], orig[:,i]>
        signs = torch.sign(dots)
        signs[signs == 0] = 1
        Q1 = Q1 * signs.unsqueeze(0)  # now oriented to match signs

        # project original onto that span
        c_for_span = x32 @ Q1  # (B, L, n_dirs)
        proj = c_for_span @ Q1.T  # (B, L, D_model)

        x32_new = x32 - proj

        # cast back to whatever dtype the module expects
        x_new = x32_new.to(device=x_orig.device, dtype=orig_dtype)

        return (x_new, *outputs[1:]) if isinstance(outputs, tuple) else x_new

    return hook_fn


class LLMSAEFeatureSteerer:
    """Class for steering LLM outputs using features derived from a sparse autoencoder.

    This class loads a pre-trained LLM and a sparse autoencoder's decoder weight
    matrix. Users can specify which features to steer on, along with magnitudes,
    to inject a steering vector into the LLM's hidden states during generation.
    """

    def __init__(
        self,
        llm_model_path: str,
        sae_repo_id: str,
        sae_filename: str,
        layer_id: int,
        device: str = "auto",
    ):
        """Initializes the LLMSAEFeatureSteerer.

        Sets the device for inference. More heavy-duty operations like loading the
        LLM and decoder matrix are done in the `__enter__` method so that they can
        be safely offloaded from the GPU automatically upon exiting.

        Args:
            device: The target device for the LLM. If "auto", we pick the best
                available device (GPU if available, else CPU).
        """
        if device == "auto":
            device = "cuda"  # get_best_device()
            print(f"Using device: {device}.")
        self.device = device
        self.llm_model_path = llm_model_path
        self.layer_id = layer_id
        self.sae_repo_id = sae_repo_id
        self.sae_filename = sae_filename

    def __enter__(self):
        """Loads the LLM, tokenizer, and decoder matrix onto the GPU upon entering."""
        model = AutoModelForCausalLM.from_pretrained(
            self.llm_model_path,
            # torch_dtype=torch.bfloat16,
            device_map=self.device,
            low_cpu_mem_usage=True,
            cache_dir=f"../../models/{self.llm_model_path}",
        ).to(torch.bfloat16)
        tokenizer = AutoTokenizer.from_pretrained(self.llm_model_path)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        self.llm, self.tokenizer = model, tokenizer
        self.llm.eval()
        self.decoder_weight_matrix = self._get_decoder_weight_matrix().to(torch.bfloat16)
        self.model_block_modules = self.llm.model.layers
        self.model_attn_modules = torch.nn.ModuleList(
            [block_module.self_attn for block_module in self.model_block_modules]
        )
        self.model_mlp_modules = torch.nn.ModuleList(
            [block_module.mlp for block_module in self.model_block_modules]
        )
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Offloads the LLM and decoder matrix from the GPU to free up memory upon exiting."""
        offload_from_gpu(self.llm)
        offload_from_gpu(self.decoder_weight_matrix)

    def _get_steering_vector_from_sae_decoder_matrix(
        self,
        feature_id: int,
        decoder_matrix: Float[torch.Tensor, "len_sae_activations len_llm_activations"],
        normalize: bool = True,
    ) -> Float[torch.Tensor, "len_llm_activations"]:
        """Extracts a single steering vector from the decoder weight matrix.

        Args:
            feature_id: The index of the feature in the decoder matrix.
            decoder_matrix: The matrix containing decoder weights (e.g., shape
                [num_features, len_llm_activations]).
            normalize: Whether to L2-normalize the returned vector.

        Returns:
            The steering vector for the specified feature.
        """
        decoder_steering_vector = decoder_matrix[feature_id, :].squeeze()
        if normalize:
            return decoder_steering_vector / decoder_steering_vector.norm(p=2)
        else:
            return decoder_steering_vector

    def _combine_steering_vectors(
        self,
        feature_ids: Int[torch.Tensor, "num_features"],
        relative_magnitudes: Float[torch.Tensor, "num_features"],
    ) -> Float[torch.Tensor, "len_llm_activations"]:
        """Combines multiple steering vectors into a single vector.

        Each feature vector is scaled by a corresponding magnitude and then summed.

        Args:
            feature_ids: A list of feature indices to combine.
            relative_magnitudes: A list of the same length, representing how strongly
                to scale each feature vector.

        Returns:
            A single steering vector, shape [len_llm_activations].
        """
        steering_vectors = [
            self._get_steering_vector_from_sae_decoder_matrix(fid, self.decoder_weight_matrix)
            for fid in feature_ids
        ]

        combined_steering_vector = torch.zeros_like(steering_vectors[0])
        relative_magnitudes = relative_magnitudes / relative_magnitudes.sum()

        for i, sv in enumerate(steering_vectors):
            combined_steering_vector += relative_magnitudes[i] * sv

        combined_steering_vector = combined_steering_vector / combined_steering_vector.norm(
            p=2
        )
        return combined_steering_vector, steering_vectors

    def _get_decoder_weight_matrix(
        self,
    ) -> Float[torch.Tensor, "len_sae_activations len_llm_activations"]:
        """
        Get the decoder weight matrix from the sparse autoencoder.

        Args:
            None

        Returns:
            Float[torch.Tensor, "len_sae_activations len_llm_activations"]: The decoder weight matrix.
        """
        sae = load_sparse_autoencoder(self.sae_repo_id, self.sae_filename).to("cpu")
        decoder_weight_matrix = sae.W_dec.detach().to(self.device)
        offload_from_gpu(sae)
        return decoder_weight_matrix

    def _calculate_log_probs_batch(self, interv_log_probs, no_interv_log_probs) -> list[float]:
        """
        Processes a batch of log_probs to compute the log_prob differences.

        Args:
            interv_log_probs (torch.Tensor): The log_probs from the intervention.
            no_interv_log_probs (torch.Tensor): The log_probs without intervention.

        Returns:
            List[float]: The average log probabilities (one per text).
        """
        # 1) get the probabilities
        interv_probs = torch.nn.functional.softmax(interv_log_probs, dim=-1)
        no_interv_probs = torch.nn.functional.softmax(no_interv_log_probs, dim=-1)

        # 2) get the log probs
        interv_log_probs = torch.log(interv_probs + 1e-8)
        no_interv_log_probs = torch.log(no_interv_probs + 1e-8)

        # 3) get the differences
        log_prob_diffs = (interv_log_probs - no_interv_log_probs).sum(dim=-1)

        return torch.mean(log_prob_diffs, dim=-1)

    def _forward_logits_with_ablated_and_added_weights(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        direction: Float[torch.Tensor, "d_model"],
        coeff: torch.Tensor,
        ablate_individual_features: bool = True,
        individual_features: list[Float[torch.Tensor, "d_model"]] = None,
    ):
        """
        Batched forward + generate in mini‑batches with activation ablation and addition,
        truncating each generate() to its prompt tokens.
        """
        # 1) prepare directions
        direction = direction.squeeze()  # (1, model_dim) -> (model_dim)
        # 2) prepare pre_hooks and hooks
        if ablate_individual_features and individual_features is None:
            raise ValueError(
                "If ablate_individual_features is True, then individual_features must be provided."
            )
        if ablate_individual_features:
            for i in range(len(individual_features)):
                individual_features[i] = individual_features[i].squeeze()
            fwd_pre_hooks = [
                (
                    self.model_block_modules[layer],
                    _get_multi_direction_ablation_and_adding_input_pre_hook(
                        steer_direction=direction,
                        coeff=coeff,
                        ablate_directions=individual_features,
                    ),
                )
                for layer in range(len(self.model_block_modules))
            ]
            fwd_hooks = [
                (m, _get_multi_direction_ablation_output_hook(directions=individual_features))
                for m in (*self.model_attn_modules, *self.model_mlp_modules)
            ]
        else:
            fwd_pre_hooks = [
                (
                    self.model_block_modules[layer],
                    _get_direction_ablation_and_adding_input_pre_hook(
                        direction=direction, coeff=coeff
                    ),
                )
                for layer in range(len(self.model_block_modules))
            ]
            fwd_hooks = [
                (m, _get_direction_ablation_output_hook(direction=direction))
                for m in (*self.model_attn_modules, *self.model_mlp_modules)
            ]

        # 3) hooked forward for log_probs
        with torch.no_grad():
            no_intervention_outputs = self.llm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
        with add_hooks(module_forward_pre_hooks=fwd_pre_hooks, module_forward_hooks=fwd_hooks):
            with torch.no_grad():
                outputs = self.llm(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
        return {
            "output_logits": outputs.logits,
            "no_interv_logits": no_intervention_outputs.logits,
            "input_ids": input_ids,
            "coeff": coeff,
        }

    def _forward_with_ablated_and_added_weights(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        direction: Float[torch.Tensor, "d_model"],
        coeff: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 0.2,
        ablate_individual_features: bool = True,
        individual_features: list[Float[torch.Tensor, "d_model"]] = None,
    ):
        """
        Batched forward + generate in mini‑batches with activation ablation and addition,
        truncating each generate() to its prompt tokens.
        """
        # prepare coeffs & direction
        direction = direction.squeeze()  # (1, model_dim) -> (model_dim)

        # 2) prepare pre_hooks and hooks
        if ablate_individual_features and individual_features is None:
            raise ValueError(
                "If ablate_individual_features is True, then individual_features must be provided."
            )
        if ablate_individual_features:
            for i in range(len(individual_features)):
                individual_features[i] = individual_features[i].squeeze()
            fwd_pre_hooks = [
                (
                    self.model_block_modules[layer],
                    _get_multi_direction_ablation_and_adding_input_pre_hook(
                        steer_direction=direction,
                        coeff=coeff,
                        ablate_directions=individual_features,
                    ),
                )
                for layer in range(len(self.model_block_modules))
            ]
            fwd_hooks = [
                (m, _get_multi_direction_ablation_output_hook(directions=individual_features))
                for m in (*self.model_attn_modules, *self.model_mlp_modules)
            ]
        else:
            fwd_pre_hooks = [
                (
                    self.model_block_modules[layer],
                    _get_direction_ablation_and_adding_input_pre_hook(
                        direction=direction, coeff=coeff
                    ),
                )
                for layer in range(len(self.model_block_modules))
            ]
            fwd_hooks = [
                (m, _get_direction_ablation_output_hook(direction=direction))
                for m in (*self.model_attn_modules, *self.model_mlp_modules)
            ]

        # 3) Intervened generation
        with add_hooks(module_forward_pre_hooks=fwd_pre_hooks, module_forward_hooks=fwd_hooks):
            with torch.no_grad():
                interv_toks = self.llm.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    repetition_penalty=1.1,
                    no_repeat_ngram_size=3,
                    do_sample=True,
                )
        return {
            "interv_toks": interv_toks,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "coeff": coeff,
        }

    def get_steering_vector(
        self,
        feature_ids: Int[torch.Tensor, "num_features"],
        relative_magnitudes: Float[
            torch.Tensor, "num_features"
        ] = None,  # If None, then uses uniform magnitudes
        uniform_steering_vector: bool = False,  # If True, forces uniform magnitudes regardless of relative_magnitudes
    ):
        if uniform_steering_vector or relative_magnitudes is None:
            relative_magnitudes = torch.ones_like(feature_ids, dtype=torch.float)

        # Throw an error if the number of features and the length of relative_magnitudes is the same
        if len(feature_ids) != len(relative_magnitudes):
            raise ValueError(
                "The number of features and the number of relative magnitudes given must be the same."
            )

        # Build your one steering vector
        steering_vector, individual_features = self._combine_steering_vectors(
            feature_ids, relative_magnitudes
        )

        return steering_vector, individual_features

    def generate_text_without_steering(
        self,
        prompt_starts: List[str],
        max_new_tokens: int = 50,
        num_return_sequences: int = 1,
        temperature: float = 0.6,
        batch_size: int = 8,
    ) -> dict:
        """
        Generates text without applying any steering vector.

        Args:
            prompt_starts: List of prompts to start generation from.
            max_new_tokens: Max number of tokens to generate in continuation.
            num_return_sequences: How many sequences to generate for each prompt start.
            temperature: Sampling temperature for text generation.
            batch_size: Batch size for generation.

        Returns:
            A dictionary mapping prompt strings to generated outputs.
        """
        device = next(self.llm.parameters()).device
        total = len(prompt_starts) * num_return_sequences
        all_results = []

        # Process in chunks: tokenize, generate, decode
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)

            # Expand prompts for num_return_sequences
            batch_prompts = []
            for prompt in prompt_starts:
                for _ in range(num_return_sequences):
                    batch_prompts.append(prompt)
            batch_prompts = batch_prompts[start:end]

            # Tokenize this slice only
            enc = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            input_ids = enc.input_ids.to(device)
            attention_mask = enc.attention_mask.to(device)

            # Generate without steering
            with torch.no_grad():
                output_ids = self.llm.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    repetition_penalty=1.1,
                    no_repeat_ngram_size=3,
                    num_return_sequences=1,
                    do_sample=True,
                )

            # Decode the generated text
            generated_texts = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)

            # Accumulate results
            for i, prompt in enumerate(batch_prompts):
                all_results.append(
                    {
                        "prompt": prompt,
                        "text": generated_texts[i],
                    }
                )

        # Create a dictionary mapping prompts to outputs
        result_dict = {}
        for r in all_results:
            key = r["prompt"]
            if key not in result_dict:
                result_dict[key] = []
            result_dict[key].append(r["text"])

        return result_dict

    def generate_text(
        self,
        prompt_starts: List[str],
        steering_vector: torch.Tensor,  # Float[torch.Tensor, "len_llm_activations"]
        steering_magnitudes: List[float],
        max_new_tokens: int = 50,
        num_return_sequences: int = 1,
        temperature: float = 0.6,
        batch_size: int = 8,
        individual_features: list[Float[torch.Tensor, "d_model"]] = None,
        ablate_individual_features: bool = True,
    ) -> dict or list[str]:
        """Generates text given a list of features and magnitudes.

        Args:
            prompt_starts: List of prompts to start generation from.
            steering_vector: The steering vector to use for generation.
            steering_magnitudes: List of magnitudes to apply to the steering vector.
            max_new_tokens: Max number of tokens to generate in continuation.
            num_return_sequences: How many sequences to generate for each prompt start.
            temperature: Sampling temperature for text generation.
            batch_size: Batch size for generation.
            return_dict: If True, returns a dictionary mapping (prompt, magnitude) pairs to outputs.
                        If False, returns a list of generated texts (original behavior).

        Returns:
            If return_dict is True, a dictionary mapping (prompt, magnitude) tuples to
            generated outputs.
            If return_dict is False, a list of generated texts.

        Raises:
            ValueError: If the number of features and number of relative magnitudes do not match.
        """
        # 1. Expand prompts × magnitudes × num_return_sequences
        expanded_prompts = []
        expanded_mags = []
        for prompt in prompt_starts:
            for mag in steering_magnitudes:
                for _ in range(num_return_sequences):
                    expanded_prompts.append(prompt)
                    expanded_mags.append(mag)

        device = steering_vector.device
        total = len(expanded_prompts)
        all_results = []

        # 2. Process in chunks: tokenize, generate, decode
        for start in tqdm(range(0, total, batch_size), desc="Generating texts", unit="batch"):
            end = start + batch_size
            batch_prompts = expanded_prompts[start:end]
            batch_mags = expanded_mags[start:end]

            # 2a. Tokenize this slice only
            enc = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            input_ids = enc.input_ids.to(device)  # (B, L)
            attention_mask = enc.attention_mask.to(device)  # (B, L)

            # 2b. Prepare magnitudes tensor
            magnitudes_tensor = torch.tensor(
                batch_mags, dtype=torch.float, device=device
            )  # (B,)

            # 2c. Generate with your model (single steering_vector)
            out = self._forward_with_ablated_and_added_weights(
                input_ids=input_ids,
                attention_mask=attention_mask,
                direction=steering_vector,  # (d_model,)
                coeff=magnitudes_tensor,  # (B,)
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                individual_features=individual_features,
                ablate_individual_features=ablate_individual_features,
            )

            # 2d. decode both sets of tokens
            # no_texts = self.tokenizer.batch_decode(out["no_interv_toks"], skip_special_tokens=True)
            int_texts = self.tokenizer.batch_decode(
                out["interv_toks"], skip_special_tokens=True
            )

            # 2e. accumulate
            for i, prompt in enumerate(batch_prompts):
                all_results.append(
                    {
                        "prompt": prompt,
                        "coeff": float(batch_mags[i]),
                        # "no": no_texts[i],
                        "int": int_texts[i],
                    }
                )

        # 3) Create a dictionary mapping (prompt, magnitude) pairs to outputs
        result_dict = {}
        for r in all_results:
            key = (r["prompt"], r["coeff"])
            result_dict[key] = r["int"]  # Store the intervention text
        return result_dict

    def get_interventional_log_probs(
        self,
        texts: List[str],
        steering_vector: Float[torch.Tensor, "len_llm_activations"],
        steering_magnitudes: List[float],
        batch_size: int = 8,
        individual_features: list[Float[torch.Tensor, "d_model"]] = None,
        ablate_individual_features: bool = True,
    ):
        """
        Gets the interventional log_prob differences for a batch of texts given the steering vector.
        Calls _forward_log_probs_with_ablated_and_added_weights() and calculates log_prob differences.
        Pushes the texts through the model with and without the steering vector intervention
        and finds the difference in log probabilities.
        """
        device = steering_vector.device

        # Process all texts in parallel across magnitudes
        results = {}
        for magnitude in steering_magnitudes:
            results[magnitude] = {"interv_log_probs_lst": [], "no_interv_log_probs_lst": []}

        # Process texts in batches
        for i in tqdm(
            range(0, len(texts), batch_size), desc="Processing batches", unit="batch"
        ):
            batch_texts = texts[i : i + batch_size]

            # Tokenize once per batch
            enc = self.tokenizer(
                batch_texts,
                padding="max_length",
                truncation=True,
                max_length=10,
                return_tensors="pt",
            )
            input_ids = enc.input_ids.to(device)
            attention_mask = enc.attention_mask.to(device)

            # Process each magnitude for the current batch
            for magnitude in steering_magnitudes:
                # Create magnitude tensor of appropriate batch size
                magnitudes_tensor = torch.full(
                    (len(batch_texts),), magnitude, dtype=torch.float, device=device
                )

                # Forward pass with intervention
                out = self._forward_logits_with_ablated_and_added_weights(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    direction=steering_vector,
                    coeff=magnitudes_tensor,
                    individual_features=individual_features,
                    ablate_individual_features=ablate_individual_features,
                )

                # Calculate log probabilities
                intervention_log_probs = self._get_avg_log_prob_over_response(
                    logits=out["output_logits"], item=out
                )
                no_intervention_log_probs = self._get_avg_log_prob_over_response(
                    logits=out["no_interv_logits"], item=out
                )

                # Store results
                results[magnitude]["interv_log_probs_lst"].append(intervention_log_probs)
                results[magnitude]["no_interv_log_probs_lst"].append(no_intervention_log_probs)

        # Calculate final statistics
        interv_log_probs = {}
        no_interv_log_probs = {}

        for magnitude in steering_magnitudes:
            # Concatenate all results for this magnitude
            interv_tensor = torch.cat(results[magnitude]["interv_log_probs_lst"], dim=0)
            no_interv_tensor = torch.cat(results[magnitude]["no_interv_log_probs_lst"], dim=0)

            # Calculate statistics
            interv_log_probs[magnitude] = interv_tensor
            no_interv_log_probs[magnitude] = no_interv_tensor

        return interv_log_probs, no_interv_log_probs

    def _get_avg_log_prob_over_response(self, logits, item):
        # import pdb; pdb.set_trace()
        logits = logits[:, :-1, :]  # (B, L-1, V)
        labels = item["input_ids"][:, 1:]  # (B, L-1)
        # 2) log‐softmax to get log‐probs
        interv_log_probs = torch.log_softmax(logits, dim=-1)
        # 3) pick out the log‐prob of the *true* token at each position
        interv_selected = interv_log_probs.gather(2, labels.unsqueeze(-1)).squeeze(-1)
        # 4) Get average over the prompt tokens
        return torch.mean(interv_selected, dim=1)  # (B,)

    def calculate_perplexity_batch(self, texts: List[str], batch_size: int = 8) -> List[float]:
        """
        Calculate perplexity for a batch of texts using unintervened model.

        Args:
            texts: List of text strings to calculate perplexity for
            batch_size: Number of texts to process in each batch

        Returns:
            List of perplexity values (one per text)
        """
        perplexities = []
        device = next(self.llm.parameters()).device

        for i in tqdm(
            range(0, len(texts), batch_size), desc="Calculating perplexities", unit="batch"
        ):
            batch_texts = texts[i : i + batch_size]

            # Tokenize batch
            enc = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,  # reasonable limit for generated texts
            )
            input_ids = enc.input_ids.to(device)
            attention_mask = enc.attention_mask.to(device)

            # Forward pass WITHOUT any hooks or interventions
            with torch.no_grad():
                outputs = self.llm(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits

            # Calculate perplexity for each text in batch
            batch_perplexities = self._calculate_perplexity_from_logits(
                logits, input_ids, attention_mask
            )
            perplexities.extend(batch_perplexities)

        return perplexities

    def _calculate_perplexity_from_logits(
        self, logits: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> List[float]:
        """
        Helper method to calculate perplexity from logits.

        Args:
            logits: Model output logits [batch_size, seq_len, vocab_size]
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]

        Returns:
            List of perplexity values for the batch
        """
        # Shift logits and labels for next-token prediction
        shift_logits = logits[:, :-1, :].contiguous()  # [batch_size, seq_len-1, vocab_size]
        shift_labels = input_ids[:, 1:].contiguous()  # [batch_size, seq_len-1]
        shift_attention_mask = attention_mask[:, 1:].contiguous()  # [batch_size, seq_len-1]

        # Calculate log probabilities
        log_probs = torch.log_softmax(shift_logits, dim=-1)

        # Get log prob of actual tokens
        token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)

        # Mask out padding tokens
        token_log_probs = token_log_probs * shift_attention_mask

        # Calculate average log prob per sequence (excluding padding)
        seq_lengths = shift_attention_mask.sum(dim=1)
        # Avoid division by zero
        seq_lengths = torch.clamp(seq_lengths, min=1)
        avg_log_probs = token_log_probs.sum(dim=1) / seq_lengths

        # Convert to perplexity
        perplexities = torch.exp(-avg_log_probs)

        return perplexities.cpu().tolist()
