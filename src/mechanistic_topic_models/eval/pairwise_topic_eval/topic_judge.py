import json
import multiprocessing
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from tqdm import tqdm

from mechanistic_topic_models.blackbox_llm import OpenAILLM
from mechanistic_topic_models.dataset import CorpusDataset
from mechanistic_topic_models.eval.pairwise_topic_eval.bradley_terry import BradleyTerry
from mechanistic_topic_models.prompts.topic_judge import (
    CRITERIA_PROMPT_MAP,
    TOPIC_JUDGE_SYSTEM_PROMPT,
    TOPIC_JUDGE_TIE_INSTRUCTIONS,
    TOPIC_JUDGE_USER_BASE_PROMPT,
    TOPIC_SUM_DESCRIPTION,
    TOPIC_TF_DESCRIPTION,
    TopicJudgeResponse,
)
from mechanistic_topic_models.utilities import (
    generate_seed_from_rng,
    is_mechanistic_topic_model,
)
from mechanistic_topic_models.utilities.types import Criteria


def _format_topic(topic: List[str], use_newlines: bool = False) -> str:
    """
    Format a topic (list of features) into a string for LLM input.
    """
    if use_newlines:
        features_str = "Topic:\n" + "\n".join([f'- "{feature}"' for feature in topic])
    else:
        features_str = "Topic: " + ", ".join([f'"{feature}"' for feature in topic])

    return features_str


def compare_topics(
    document: str,
    model_name_a: str,
    model_name_b: str,
    topics_a: List[str],
    topics_b: List[str],
    comparison_criteria: str,
    summarize_topics: bool,
    allow_ties: bool,
    llm_model_name: str,
    temperature: float = 1.0,
    save_path: Optional[Path] = None,
) -> int:
    """
    Compare two sets of topics for the given document via an LLM.
    Returns:
        1 if LLM picks A, -1 if LLM picks B, 0 if tie/invalid.
    """
    llm = OpenAILLM(llm_model_name)
    newline_str = "\n" if summarize_topics else "\n\n"

    system_prompt = TOPIC_JUDGE_SYSTEM_PROMPT.format(
        topic_description=TOPIC_SUM_DESCRIPTION if summarize_topics else TOPIC_TF_DESCRIPTION,
        tie_instructions=TOPIC_JUDGE_TIE_INSTRUCTIONS if allow_ties else "",
    )
    user_prompt = TOPIC_JUDGE_USER_BASE_PROMPT.format(
        document=document,
        topics_a=newline_str.join(topics_a),
        topics_b=newline_str.join(topics_b),
        criteria=comparison_criteria,
    )

    try:
        response = llm.structured_prompt(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_schema=TopicJudgeResponse,
            temperature=temperature,
        )
    except Exception as e:
        print("Error in LLM response for example:")
        print(document + "\n" + "\n\n".join(topics_a) + "\n" + "\n\n".join(topics_b))
        print("Error message:", str(e))
        return 0

    choice = response.choice.strip().upper()

    if save_path is not None:
        proc = multiprocessing.current_process()
        worker_idx = proc._identity[0] if proc._identity else None

        if worker_idx is None:
            worker_idx = 1

        worker_save_path = save_path / f"responses_{worker_idx}.jsonl"
        with open(worker_save_path, "a") as f:
            json.dump(
                {
                    "document": document,
                    "model_name_a": model_name_a,
                    "model_name_b": model_name_b,
                    "topics_a": topics_a,
                    "topics_b": topics_b,
                    "choice": choice,
                    "reasoning": response.reasoning,
                },
                f,
            )
            f.write("\n")

    if choice == "A":
        return 1
    elif choice == "B":
        return -1
    else:
        # "Tie" or anything else
        # print("tie ", response)
        return 0


#############################################################
# Helper to list possible (doc, modelA, modelB) comparisons
#############################################################


def _get_all_possible_comparisons(
    documents: List[str],
    topics: List[Dict[str, List[str]]],
) -> List[Tuple[int, str, List[str], str, List[str]]]:
    """
    For each index i, topics[i] is {model_name: topics_list},
    produce (document, modelA_name, modelA_topics, modelB_name, modelB_topics).
    """
    comparisons = []

    for i in range(len(documents)):
        document = documents[i]
        model_names = list(topics[i].keys())
        for j in range(len(model_names)):
            for k in range(j + 1, len(model_names)):
                mA = model_names[j]
                mB = model_names[k]
                comparisons.append((document, mA, topics[i][mA], mB, topics[i][mB]))

    return comparisons


#############################################################
# Worker function for parallel calls
#############################################################


def _compare_single(
    args: Tuple[str, str, List[str], str, List[str], str, str],
) -> Optional[Dict[str, str]]:
    """
    Unpack arguments, run LLM, return a dict {"winner": ..., "loser": ...}
    or None if tie.
    """
    (
        document,
        mA,
        topA,
        mB,
        topB,
        comparison_criteria,
        summarize_topics,
        allow_ties,
        llm_model_name,
        temperature,
        save_path,
    ) = args

    # 1) LLM choice
    result = compare_topics(
        document=document,
        model_name_a=mA,
        model_name_b=mB,
        topics_a=topA,
        topics_b=topB,
        comparison_criteria=comparison_criteria,
        summarize_topics=summarize_topics,
        allow_ties=allow_ties,
        llm_model_name=llm_model_name,
        temperature=temperature,
        save_path=save_path,
    )
    # 2) Skip ties
    if result == 1:
        return {"winner": mA, "loser": mB}
    elif result == -1:
        return {"winner": mB, "loser": mA}
    else:
        return None


#############################################################
# Public function that does the parallel calls + BradleyTerry
#############################################################


def _judge_topics(
    documents: List[str],
    topics: List[Dict[str, List[str]]],
    criteria_str: str,
    summarize_topics: bool,
    allow_ties: bool,
    llm_model_name: str,
    temperature: float = 1.0,
    use_elo: bool = True,
    alpha: float = 0.05,
    do_individual_ci: bool = True,
    do_pairwise_ci: bool = True,
    B: int = 200,
    num_jobs: int = 1,
    rng: Optional[np.random.Generator] = None,
    save_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Compare topics for each document using an LLM in parallel (num_jobs processes),
    then fit a Bradley–Terry model (converted to Elo if requested), optionally
    returning bootstrap intervals.

    Parameters
    ----------
    documents : List[str]
        Text for each document i.
    topics : List[Dict[str, List[str]]]
        For each document i, {model_name: topics_list}.
    criteria_str : str
        Instructions for LLM to decide the better set of topics.
    summarize_topics : bool
        If True, we are using the topic summaries instead of the features.
    allow_ties : bool
        If True, allow ties in the LLM response.
    llm_model_name : str
        LLM name (e.g. 'gpt-3.5-turbo').
    temperature : float
        Temperature for LLM.
    use_elo : bool
        If True, convert final BT scores to Elo. Otherwise raw BT scores.
    alpha : float
        Significance level for intervals.
    do_individual_ci : bool
        If True, do bootstrap intervals for the individual scores.
    do_pairwise_ci : bool
        If True, do bootstrap intervals for the pairwise differences in scores for the top item vs. rest.
    B : int
        Number of bootstrap resamples.
    num_jobs : int
        Number of processes for parallel LLM calls.
    rng : np.random.Generator
        Random number generator for reproducibility. If None, use default RNG.
    save_path : Optional[Path]
        If not None, save the examples and responses to this path.

    Returns
    -------
    pd.DataFrame with columns: [model_name, score, lower_bound, upper_bound].
    """
    if rng is None:
        rng = np.random.default_rng()

    # 1) Get all possible comparisons
    all_comparisons = _get_all_possible_comparisons(documents, topics)

    # 2) Build arguments for each parallel job
    #    We'll pass criteria_str, llm_model_name to each worker
    worker_args = []
    for document, mA, topA, mB, topB in all_comparisons:
        if rng.binomial(n=1, p=0.5):
            # Randomly swap A and B
            mA, topA, mB, topB = mB, topB, mA, topA
        worker_args.append(
            (
                document,
                mA,
                topA,
                mB,
                topB,
                criteria_str,
                summarize_topics,
                allow_ties,
                llm_model_name,
                temperature,
                save_path,
            )
        )
    rng.shuffle(worker_args)

    # 3) Parallel execution using multiprocessing
    #    Each worker returns {"winner": mX, "loser": mY} or None if tie.
    if num_jobs == 1:
        # Use a simple loop so that _compare_single runs in the main thread.
        results = [_compare_single(arg) for arg in tqdm(worker_args, desc="Prompting LLM")]
    else:
        with multiprocessing.Pool(processes=num_jobs) as pool:
            results = list(
                tqdm(
                    pool.imap_unordered(_compare_single, worker_args),
                    total=len(worker_args),
                    desc="Prompting LLM",
                )
            )

    # 4) Filter out ties (None)
    results_no_ties = [r for r in results if r is not None]
    print(f"Number of ties: {len(results) - len(results_no_ties)}/{len(results)}")

    # 5) Make a DataFrame for Bradley–Terry: columns= winner, loser
    df_records = pd.DataFrame(results_no_ties)

    # 6) Fit BradleyTerry
    bt = BradleyTerry()
    bt.fit(df_records, winner_col="winner", loser_col="loser")

    # 7) Convert to Elo or keep raw BT
    if use_elo:
        rating_dict = bt.get_elo_ratings()
    else:
        rating_dict = bt.get_scores()

    # 8) Optionally get individual bootstrap intervals
    if do_individual_ci:
        intervals = bt.bootstrap_confidence_intervals(
            B=B, alpha=alpha, return_elo=use_elo, seed=generate_seed_from_rng(rng)
        )
    else:
        intervals = {}

    # 9) Optionally get pairwise bootstrap intervals
    if do_pairwise_ci:
        top_item = max(rating_dict, key=rating_dict.get)
        pairwise_intervals = bt.compare_to_reference(
            reference_item=top_item,
            B=B,
            alpha=alpha,
            return_elo=use_elo,
            seed=generate_seed_from_rng(rng),
        )
    else:
        pairwise_intervals = {}

    # 10) Build final output
    rows = []

    for model, score in rating_dict.items():
        if model in intervals:
            lb, ub = intervals[model]
        else:
            lb, ub = score, score
        row = {
            "model_name": model,
            "score": score,
            "lower_bound": lb,
            "upper_bound": ub,
        }
        rows.append(row)

        if do_pairwise_ci:
            if model in pairwise_intervals:
                diff_lb, diff_ub, significant = pairwise_intervals[model]
            else:
                diff_lb, diff_ub, significant = 0, 0, False
            row.update(
                {
                    "diff_lower": diff_lb,
                    "diff_upper": diff_ub,
                    "significant": significant,
                }
            )

    df_out = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
    return df_out


def _get_top_topic_indices(probabilities, cumulative_topic_probability, remove_outliers=False):
    sorted_idx = np.argsort(probabilities)[::-1]
    cumulative_probs = np.cumsum(probabilities[sorted_idx])
    cutoff = np.searchsorted(cumulative_probs, cumulative_topic_probability, side="left") + 1
    top_topic_indices = sorted_idx[:cutoff]

    # Handle outlier topic
    outlier_topic_idx = len(probabilities) - 1

    if remove_outliers and outlier_topic_idx in top_topic_indices:
        # If the only topic is the outlier topic, we return the second one.
        if len(top_topic_indices) == 1:
            top_topic_indices = [sorted_idx[1]]
        # If we have >1 topics and the outlier topic is in the top topics, we remove it from the list.
        else:
            top_topic_indices = [i for i in top_topic_indices if i != outlier_topic_idx]

    return top_topic_indices


def get_topic_judge_results(
    dataset: CorpusDataset,
    models: Dict[str, "TopicModelABC"],
    comparison_criteria: Criteria,
    control_model_name: Optional[str] = None,
    summarize_topics: bool = False,
    summarize_temperature: float = 0,
    allow_ties: bool = False,
    remove_outliers: bool = True,
    llm_model_name: str = "gpt-4o-mini-2024-07-18",
    temperature: float = 1.0,
    max_document_characters: int = 15_000,
    num_comparisons_each: int = 30,
    cumulative_topic_probability: float = 0.75,
    max_num_topics: int = 2,
    max_num_features: int = 10,
    top_k_features: int = 10,
    use_elo: bool = True,
    alpha: float = 0.05,
    do_individual_ci: bool = True,
    do_pairwise_ci: bool = True,
    B: int = 200,
    num_jobs: int = 1,
    seed: int = 42,
    save_path: Optional[Union[Path, str]] = None,
):
    """
    Prepares the topic judge task by randomly selecting documents and features, then runs the judge.
    """
    print(f"Seeding topic judge task with {seed}...")
    rng = np.random.default_rng(seed)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        print(f"Saving responses to {save_path}...")

    if control_model_name is not None:
        models[f"{control_model_name}_ctrl"] = models[control_model_name]

    if remove_outliers:
        outlier_model_names = [
            model_name for model_name in models if "bertopic" in model_name.lower()
        ]
    else:
        outlier_model_names = []

    print(f"Comparing models: {list(models.keys())}")
    print(f"Summarize? {summarize_topics} | Allow ties? {allow_ties}")
    print(f"Using LLM: {llm_model_name} | Temperature: {temperature}")
    print("Removing outliers for:", " ".join(outlier_model_names))

    # Randomly select the context (document) for each comparison
    possible_pairs = [
        (modelA, modelB) for i, modelA in enumerate(models) for modelB in list(models)[i + 1 :]
    ]
    num_contexts = num_comparisons_each * len(possible_pairs)
    chosen_doc_indices = rng.choice(range(len(dataset)), num_contexts, replace=True)

    # Get documents for the chosen indices
    documents = []
    for doc_idx in chosen_doc_indices:
        document = dataset.get_document_text(doc_idx)
        if len(document) > max_document_characters:
            document = document[:max_document_characters]
        documents.append(document)

    # Get topics for each model
    topics = [{} for _ in range(len(documents))]

    topic_descriptions = {}
    topic_summaries = {}
    doc_topic_distributions = {}

    for model_name, model in models.items():
        if summarize_topics:
            summarize_num_features = top_k_features

            # For non-mechanistic models, we summarize twice as many features.
            if not is_mechanistic_topic_model(model):
                summarize_num_features *= 2

            model.summarize_topics(
                summarize_num_features, 1, "sentence", llm_model_name, summarize_temperature
            )
            # Get the private attribute directly because public method is commented out for grid search.
            topic_summaries[model_name] = model._topic_summaries
        else:
            topic_descriptions[model_name] = model.get_topic_descriptions(
                top_k=max_num_features
            )

        if model_name.endswith("_ctrl"):
            # Generate the control document-topic distributions
            doc_topic_distributions[model_name] = np.zeros(
                (model.num_documents, model.num_topics)
            )

            for doc_idx in range(model.num_documents):
                topic1, topic2 = rng.choice(range(model.num_topics), 2, replace=False)
                doc_topic_distributions[model_name][doc_idx, topic1] = 0.5
                doc_topic_distributions[model_name][doc_idx, topic2] = 0.5
        else:
            doc_topic_distributions[model_name] = model.predict_topics().numpy()

    for example_idx, doc_idx in enumerate(chosen_doc_indices):
        pair_idx = example_idx // num_comparisons_each
        modelA, modelB = possible_pairs[pair_idx]

        for model_name in [modelA, modelB]:
            topics[example_idx][model_name] = []
            doc_topic_distribution = doc_topic_distributions[model_name][doc_idx]
            remove_outliers = model_name in outlier_model_names

            top_topic_indices = _get_top_topic_indices(
                doc_topic_distribution,
                cumulative_topic_probability,
                remove_outliers=remove_outliers,
            )
            top_topic_indices = top_topic_indices[:max_num_topics]
            num_top_topics = len(top_topic_indices)

            num_features_per_topic = [max_num_features // num_top_topics] * num_top_topics
            remainder = max_num_features % num_top_topics
            for i in range(remainder):
                num_features_per_topic[i] += 1

            for i, topic_idx in enumerate(top_topic_indices):
                if summarize_topics:
                    model_topics = topic_summaries[model_name]
                    topics[example_idx][model_name].append("- " + model_topics[topic_idx])
                else:
                    model_topics = topic_descriptions[model_name]
                    # Handle the edge case where max_num_features is less than the number of features considered by top_k_features.
                    # if max_num_features <= num_top_topics * top_k_features:
                    #     top_features = model_topics[topic_idx][:top_k_features]
                    # else:
                    #     top_features = model_topics[topic_idx]

                    # chosen_features = rng.choice(
                    #     top_features,
                    #     num_features_per_topic[i],
                    #     replace=False,
                    # )
                    if is_mechanistic_topic_model(models[model_name]) and num_top_topics == 2:
                        chosen_features = model_topics[topic_idx][: top_k_features // 2]
                    else:
                        chosen_features = model_topics[topic_idx][:top_k_features]

                    chosen_features_str = _format_topic(
                        chosen_features, is_mechanistic_topic_model(models[model_name])
                    )
                    topics[example_idx][model_name].append(chosen_features_str)

    # Call the judge function
    df_out = _judge_topics(
        documents,
        topics,
        CRITERIA_PROMPT_MAP[comparison_criteria],
        summarize_topics,
        allow_ties,
        llm_model_name,
        temperature,
        use_elo,
        alpha,
        do_individual_ci,
        do_pairwise_ci,
        B,
        num_jobs,
        rng,
        save_path,
    )

    return df_out
