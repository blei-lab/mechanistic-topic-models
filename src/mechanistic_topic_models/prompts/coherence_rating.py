from pydantic import BaseModel

COHERENCE_RATING_BASE_PROMPT = """The goal of this task is to evaluate a list of {feature_type}s produced by an automatic method. We call this list a "topic". Given a topic, you will determine how related its {feature_type}s are on a 3-point scale. The rating options are: (1) Not Very Related, (2) Somewhat Related, (3) Very Related. A helpful question to ask yourself is: "What is this group of {feature_type}s about?" If you can answer easily, then the {feature_type}s are probably related. Use your world knowledge and the context provided by the other {feature_type}s to help determine your rating.

Here is some guidance and examples on how to apply these ratings.

Very Related - Most of the {feature_type}s are clearly related to each other, and it would be easy to describe how they are related.

{very_related}

Somewhat Related - The {feature_type}s are loosely related to each other, but there may be a few that are ambiguous, generic, or unrelated.

{somewhat_related}

Not Very Related - The {feature_type}s do not share any obvious relationship to each other. It would be difficult to describe how the {feature_type}s are related to each other.

{not_very_related}

Reply with a brief reasoning for your choice and a single number, indicating the overall relatedness of the {feature_type}s in that topic.
"""


MECHANISTIC_EXAMPLES = {
    "very_related": """Example:
    - "references to the United States"
    - "legal terms and references related to legislation and statutes."
    - "references to government size, scope, and regulation."
    - "phrases related to legal processes and execution."
    - "references to the Supreme Court."
    - "references to historical documents and their critical analysis."
    - "terms and phrases related to separation and distinction."

These features are very related because they all concern law and the U.S. Constitution. Notice how context matters: feature 5 (Supreme Court) and feature 7 (separation and distinction) might seem unrelated in isolation, but in the context of the topic as a whole, feature 7 clearly refers to the separation of powers.""",
    "somewhat_related": """Example:
    - "structures related to grammar and sentence formation"
    - "Chinese terms related to programming and data processing"
    - "terms related to neurobiology and psychological effects"
    - "terms related to neural network architecture and components"
    - "terms related to directed graphs and their properties"
    - "concepts related to statistical relationships and changes over time"
    - "relationships and connections between entities or concepts"

Several of these features (features 3-6) have to do with neural networks and other types of machine learning. However, because the rest of the features are less immediately related to this grouping, the best choice is "somewhat related".""",
    "not_very_related": """Example:
    - "terms related to ionic compounds and their properties"
    - "URL-related parameters or attributes in code snippets"
    - "phrases that introduce contrasting ideas or exceptions"
    - "elements and themes related to cultural narratives and societal issues"
    - "quantitative relationships and statistical comparisons in data" """,
}


WORD_EXAMPLES = {
    "very_related": """Example 1:
    - "dog"
    - "cat"
    - "hamster"
    - "rabbit"
    - "snake"

An obvious way to describe the relationship here would be "pets".

Example 2:
    - "brushwork"
    - "canvases"
    - "expressionism"
    - "cubism"
    - "modernism"
    - "curators"
    - "abstract_expressionism"
    - "national_gallery_of_art"
    - "museum"
    - "fossils"

An obvious way to describe this would be "art", even though one or two of the words are not as clearly related to that.""",
    "somewhat_related": """Example 1:
    - "computer"
    - "video"
    - "new"
    - "plug"
    - "screen"
    - "model"

In this example, some of the words are generic, and seem more closely related than others.

Example 2:
    - "dog"
    - "ball"
    - "pet"
    - "receipt"
    - "pen"

In this example, some of the words seem closely related, but not all of them.""",
    "not_very_related": """Example:
    - "dog"
    - "apple"
    - "pencil"
    - "earth"
    - "computer" """,
}


class CoherenceRatingResponse(BaseModel):
    topic_id: int
    reasoning: str
    coherence_rating: int


class CoherenceRatingResponses(BaseModel):
    responses: list[CoherenceRatingResponse]
