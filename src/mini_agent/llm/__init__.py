"""LLM client contracts and implementations."""

from .base import LLMClient, LLMError, LLMResponse
from .mock import ScriptedMockLLM
from .openai_compat import OpenAICompatLLM

__all__ = ["LLMClient", "LLMError", "LLMResponse", "OpenAICompatLLM", "ScriptedMockLLM"]
