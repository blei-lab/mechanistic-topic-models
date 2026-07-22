from pydantic import BaseModel

INTRUSION_ALTERNATE_BASE_PROMPT = """The goal of this task is to evaluate a list of {feature_type}s produced by an automatic method. We call this list a "topic". Given a topic, you'll be answering the question: "Which {feature_type}(s) don't belong in this list?" For each topic, choose the {feature_type}(s) whose meaning does not match with what the list seems to be about.

Here is an example:
{easy_example}

Here is another example:
{easy_example_2}

Reply with a brief reasoning for your choice, and up to two numbers corresponding to the {feature_type}s that don't belong (or -1 if there are less than two).

Important: Prioritize identifying {feature_type}(s) that are oddly specific and/or clearly out of place. Use your world knowledge in considering whether a {feature_type} belongs. If you are not sure, do not choose the {feature_type}.
"""


MECHANISTIC_EXAMPLES = {
    "easy_example": """
    1. "references to legal acts or regulations, particularly those related to housing and civil rights"
    2. "terms related to special education programs and policies"
    3. "terms related to educational training and policies affecting teachers"
    4. "concepts related to education and personalized learning solutions"
    5. "references to student meal programs and related eligibility criteria"
    6. "relationships and measures related to socioeconomic deprivation and its effects on various populations"
    7. "references to private education and school transitions for children"
    8. "terms related to healthcare systems and cost management"
    9. "terms associated with slavery and human trafficking"
    10. "specific references to school districts and their management"

The features in this example are all related to education policies, except for feature 9, which is about slavery and human trafficking. This feature is oddly mixed in with the others. Therefore, the best responses are 9, -1.""",
    "easy_example_2": """
    1. "claims related to political discourse and their credibility"
    2. "references to social and racial dynamics in discussions about historical and contemporary issues"
    3. "phrases related to political commentary and criticism"
    4. "arguments related to the impact of harmful statements on others' well-being"
    5. "references to opinions and subjective statements"
    6. "expressions of self-reflection or self-criticism"
    7. "mentions of key individuals and their relationships along with associated actions"
    8. "phrases related to media manipulation and criticism"
    9. "phrases related to formal announcements and statements"
    10. "phrases that express commentary or opinion on social and political issues"

All the features in this example could be related to political discourse. Since no feature is clearly out of place, the best responses are -1, -1.""",
}


WORD_EXAMPLES = {
    "easy_example": """
    1. "tobacco"
    2. "april"
    3. "smokeless"
    4. "chain"
    5. "outbreak"
    6. "persons"
    7. "men"
    8. "case"
    9. "users"
    10. "identified"

The words in this example are all related to health and smoking, except for word 2, which references a specific month. This word is oddly mixed in with the others. Therefore, the best responses are 2, -1.""",
    "easy_example_2": """
    1. "president"
    2. "government"
    3. "iran"
    4. "sanctions"
    5. "assistance"
    6. "foreign"
    7. "nuclear"
    8. "congress"
    9. "countries"
    10. "support"

The words in this example are all related to politics and international relations. Since no word is clearly out of place, the best responses are -1, -1.""",
}


class IntrusionAlternateResponse(BaseModel):
    topic_id: int
    reasoning: str
    intrusion_id_1: int
    intrusion_id_2: int


class IntrusionAlternateResponses(BaseModel):
    responses: list[IntrusionAlternateResponse]
