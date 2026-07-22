from typing import Literal

from pydantic import BaseModel

from mechanistic_topic_models.utilities.types import Criteria

TOPIC_JUDGE_SYSTEM_PROMPT = """In this task, you will be presented with a document, a criteria, and two sets of "topics". {topic_description} Each set of topics includes 1-2 topics total. The task is to choose which of the two sets of topics is better suited to the document based on the provided criteria. Reply with "A" if the first set of topics is better or "B" if the second set of topics is better.{tie_instructions} Before making your choice, provide a brief reasoning for your decision.
"""

TOPIC_TF_DESCRIPTION = """A given topic is a list of either single words (or occasionally, instead of a single word, several words concatenated with "_") or descriptions of text about 5-15 words long."""

TOPIC_SUM_DESCRIPTION = (
    """A given topic will be shown as a summary description no more than 1 sentence long."""
)

TOPIC_JUDGE_TIE_INSTRUCTIONS = """ If you think that the two sets of topics are equally good, please reply with "tie". Only use "tie" if the two sets of topics are very similar and you cannot choose one over the other."""

TOPIC_JUDGE_USER_BASE_PROMPT = """Document:
{document}

Criteria:
{criteria}

Set of Topics A:
{topics_a}

Set of Topics B:
{topics_b}
"""


CRITERIA_PROMPT_MAP = {
    Criteria.SUBJECT_MATTER: """Consider how well each topic captures the general meaning of the document as regards subject matter. Do not consider affective, emotional, or stylistic aspects of the text.

If Set of Topics A presents a better overall summary of the document compared to Set of Topics B, then "A" should be chosen, and vice versa.""",
    Criteria.ALL_MEANINGS: """Consider how well each topic captures the general meaning of the document. Consider all types of meaning, including the text's subject matter and the text's affect, emotive content, and style.

If Set of Topics A presents a better overall summary of the document compared to Set of Topics B, then "A" should be chosen, and vice versa.""",
    Criteria.RELEVANCE: """Select the set of topics that has fewer non-relevant features. For example, if Set of Topics A has 6 features that have nothing to do with the document, while Set of Topics B has 4 features that have nothing to do with the document, then "B" should be chosen. Only consider whether each feature is relevant, and ignore how relevant the feature is (i.e., whether it is very relevant or only somewhat relevant).""",
}


class TopicJudgeResponse(BaseModel):
    reasoning: str
    choice: Literal["A", "B", "tie"]
