from enum import Enum

Corpus = Enum(
    "data_source", ["NEWS20", "BILLS", "WIKI", "POEMSUM", "GOEMOTIONS", "YELP", "AGNEWS", "WRITING_PROMPTS"]
)
MetricType = Enum(
    "metric",
    [
        "ALIGNMENT",
        "DIVERSITY",
        "COHERENCE_NPMI",
        "COHERENCE_RATING",
        "INTRUSION",
        "INTRUSION_ALTERNATE",
        "TOPIC_JUDGE",
        "REPEAT_TOPICS",
    ],
)
Criteria = Enum("criteria", ["SUBJECT_MATTER", "ALL_MEANINGS", "RELEVANCE"])
