from enum import Enum

from pydantic import BaseModel

PREFILTER_BASE_PROMPT = """
I want to tag descriptions of neural network activation as being of the following categories so as to filter out features that no relevant to the meaning or style of the text. The categories are:

- Programming syntax: Activated on programming syntax in the context of a codebase. For example: "Java import statements and related package declarations" and "references to the numpy library and its functions"
- Programming concept: Activated on reference to programming concepts in textual context, such as "rules concerning variable naming conventions" and "technical terms and definitions related to memory management in programming"
- Grammatical syntax: Activated on grammatical syntax such as pronouns or verbs or stop words like "the". Some examples are "occurrences of personal pronouns and modal verbs" and "conjunctions in the text"
- Grammatical concepts: Activated on reference to any grammatical concepts and not its application. An example is "relationships between linguistic elements such as nouns, verbs, and their modifiers"
- Stop words: Activated on stop words that has little to no conceptual relevance such as "is", etc. Examples include 'phrases and variations of the verb "go."', 'empty or non-informative elements in text', 'the word "all" in various contexts' and 'instances of the word "direct" and its variations'. However, we would not categorize "phrases emphasizing totality or inclusiveness" or "expressions indicating necessity or requirement" as stop word/phrase as it has semantic meaning
- Format: Activated on specific or broad formatting in the text. Might signify broad sections or organization of document. Examples include "empty or blank sections in the document"
- Mathematical syntax: Activated on mathematical syntax or formula (NOT any mention of mathematical concept). For example: "mathematical expressions and equations"
- Mathematical concept: Activated on reference to mathematical concepts in textual contexts. For example: "mathematical expressions and equations"
- Missing description: The description is "[UNK]"
- Other

Activation description to categorize (organized by feature ID: description):

"""


class PrefilterCategory(str, Enum):
    programming_syntax = "Programming syntax"
    programming_concept = "Programming concept"
    grammatical_syntax = "Grammatical syntax"
    grammatical_concept = "Grammatical concept"
    stop_word = "Stop word"
    format = "Format"
    mathematical_syntax = "Mathematical syntax"
    mathematical_concept = "Mathematical concept"
    missing_description = "Missing description"
    other = "Other"


class PrefilterCategoryResponse(BaseModel):
    feature_id: int
    reasoning: str
    category: PrefilterCategory


class BatchedPrefilterCategoryResponses(BaseModel):
    responses: list[PrefilterCategoryResponse]
