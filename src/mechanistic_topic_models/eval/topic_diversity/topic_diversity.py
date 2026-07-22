def compute_topic_diversity(
    model: "TopicModelABC",
    top_k: int = 25,
) -> float:
    """Computes the topic diversity metrics for a given topic model.

    Topic diversity is defined to be the percentage of unique words in the top k words of all topics.

    Args:
        model (TopicModelABC): The trained topic model to evaluate.
    Returns:
        float: The topic diversity metric.
    """
    # We must use the descriptions because BERTopic doesn't have proper topic_vocab_distributions.
    descriptions = model.get_topic_descriptions(top_k=top_k)
    unique_words = set()

    for topic in descriptions:
        unique_words.update(topic)

    topic_diversity = len(unique_words) / (top_k * model.num_topics)

    return topic_diversity
