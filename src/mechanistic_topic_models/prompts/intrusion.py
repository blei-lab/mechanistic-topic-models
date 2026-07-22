from pydantic import BaseModel

INTRUSION_BASE_PROMPT = """The goal of this task is to evaluate a list of {feature_type}s produced by an automatic method. We call this list a "topic". Given a topic, you'll be answering the question: "Which {feature_type} doesn't belong in this list?" For each topic, choose the {feature_type} with the meaning or usage that is most different from the others. If you feel that multiple {feature_type}s do not belong, choose the one that you feel is most out of place.

Here are some examples:
{easy_example}

Here is another, harder example:
{harder_example}

You might be given multiple topics. For each topic, reply with a brief reasoning for your choice and the number of the {feature_type} that doesn't belong."""


MECHANISTIC_EXAMPLES = {
    "easy_example": """
    1. "historical references related to train stations and railways"
    2. "references to sustainable transportation initiatives"
    3. "references to transportation-related concepts and infrastructure"
    4. "information related to individuals and their backgrounds or occupations"
    5. "references to trails, paths, or routes in urban or rural settings"
    6. "references to bridges and their conditions or change"

In this example, feature 4 ("information related to individuals and their backgrounds or occupations") is the least related. All of the other features are closely related to transportation, while this one is not.""",
    "harder_example": """
    1. "expressions of emotional states and interpersonal interactions"
    2. "phrases related to personal beliefs and motivations"
    3. "expressions of personal struggles and self-identity reflections"
    4. "expressions of excitement or strong emotion"
    5. "first-person pronouns and expressions of personal thoughts or feelings"
    6. "conversations that involve confusion or uncertainty about communication"

While all of these features are related to personal expression, all but one of them are related to personal emotional states or beliefs. The best choice is therefore feature 6, "conversations that involve confusion or uncertainty about communication".""",
}


WORD_EXAMPLES = {
    "easy_example": """
    1. "baby"
    2. "crib"
    3. "diaper"
    4. "beer"
    5. "pacifier"
    6. "cry"

In this example, word 4 (beer) is the least related. All of the other words are closely related to each other, and related to infants.""",
    "harder_example": """
    1. "Hard Drive"
    2. "motherboard"
    3. "video card"
    4. "processor"
    5. "RAM"
    6. "USB key"

While all of these terms are related to a computer, all but one of them are components inside of a computer. The best choice is therefore word 6 ("USB key").""",
}


class IntrusionResponse(BaseModel):
    topic_id: int
    reasoning: str
    intrusion_id: int


class IntrusionResponses(BaseModel):
    responses: list[IntrusionResponse]
