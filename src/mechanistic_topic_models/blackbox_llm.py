"""
This module contains LLM classes that are used to interact with different LLMs as blackbox.

Classes:
    BlackboxLLM: The abstract base class for all blackbox language models.
    StructuredBlackboxLLM: The abstract base class for all blackbox language models that supports structured response.
    OpenAILLM: A class that represents OpenAI models.

Typical Usage:
    m = OpenAILLM("gpt-3.5-turbo")
    response = m.prompt("Hello!")
"""

import json
from abc import ABC, abstractmethod

import pydantic
from openai import OpenAI
from typing_extensions import override

from mechanistic_topic_models.config import DEEPSEEK_API_TOKEN, OPENAI_API_TOKEN


class BlackboxLLM(ABC):
    """
    The abstract base class for all language models.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """
        The name of the language model.

        Returns:
            str: The name of the language model.
        """
        pass

    @abstractmethod
    def prompt(self, prompt: str) -> str:
        """
        The method that prompts the language model.

        Args:
            prompt (str): The prompt to the language model.

        Returns:
            str: The response from the language model.
        """
        pass


class StructuredBlackboxLLM(BlackboxLLM):
    """
    The abstract base class for language models supporting structured responses.
    """

    @abstractmethod
    def structured_prompt(
        self, system_prompt: str, user_prompt: str, response_schema: pydantic.BaseModel
    ) -> dict[str, pydantic.BaseModel]:
        """
        The method that prompts the language model with a structured response requirement.

        Args:
            system_prompt (str): The system prompt.
            user_prompt (str): The user prompt.
            response_schema (dict[str, Any]): The response schema.
        Returns:
            dict[str, pydantic.BaseModel]: The structured response from the language model.
        """
        pass


class OpenAILLM(StructuredBlackboxLLM):
    """
    A class that represents the OpenAI chat model. DeepSeek models are also supported.
    """

    def __init__(self, model_name: str = "gpt-4o-mini-2024-07-18"):
        """
        The constructor for the OpenAIChatModel class.

        Args:
            model_name (str): The name of the model.
        """
        self.model_name = model_name
        self.structured_prompt_fn = None

        if model_name.startswith("gpt"):
            self.client = OpenAI(api_key=OPENAI_API_TOKEN)
            self.structured_prompt_fn = self._structured_prompt_openai
        elif model_name.startswith("deepseek"):
            self.client = OpenAI(
                api_key=DEEPSEEK_API_TOKEN, base_url="https://api.deepseek.com"
            )
            self.structured_prompt_fn = self._structured_prompt_deepseek
        else:
            raise ValueError(
                f"Model name {model_name} is not supported. Please use a valid OpenAI model name."
            )

    @property
    def name(self) -> str:
        """
        The name of the language model.

        Returns:
            str: The name of the language model.
        """
        return self.model_name

    @override
    def prompt(self, prompt: str) -> str:
        """
        The method that prompts the language model.

        Args:
            prompt (str): The prompt to the language model.

        Returns:
            str: The response from the language model.
        """
        completion = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "user", "content": prompt},
            ],
        )

        return completion.choices[0].message.content

    @override
    def structured_prompt(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: pydantic.BaseModel,
        temperature: float = 1.0,
    ) -> pydantic.BaseModel:
        """
        The method that prompts the language model.

        Args:
            system_prompt (str): The system prompt.
            user_prompt (str): The user prompt.
            response_schema (pydantic.BaseModel): The response schema.
            temperature (float): The temperature parameter for the model response generation. Defaults to 1.0.

        Returns:
            pydantic.BaseModel: The structured response from the language model that matches the response schema.
        """
        return self.structured_prompt_fn(
            system_prompt,
            user_prompt,
            response_schema,
            temperature,
        )

    def _structured_prompt_openai(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: pydantic.BaseModel,
        temperature: float = 1.0,
    ) -> pydantic.BaseModel:
        completion = self.client.beta.chat.completions.parse(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format=response_schema,
            max_tokens=5000,
            temperature=temperature,
        )
        response = completion.choices[0].message.parsed

        return response

    def _structured_prompt_deepseek(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: pydantic.BaseModel,
        temperature: float = 1.0,
    ) -> pydantic.BaseModel:
        schema_dict = response_schema.model_json_schema()
        schema_str = json.dumps(schema_dict, indent=2)

        full_system_prompt = (
            system_prompt
            + "Return *only* a raw JSON object matching this schema (no markdown):\n"
            + schema_str
        )
        completion = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": full_system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            max_tokens=5000,
            temperature=temperature,
        )
        raw = completion.choices[0].message.content
        data = json.loads(raw)

        return response_schema.model_validate(data)


class InvalidLLMResponseError(Exception):
    def __init__(self, message: str = ""):
        prefix = "LLM response does not match expected format"
        if message == "":
            self.message = prefix
        else:
            self.message = prefix + ": " + message
        super().__init__(self.message)
