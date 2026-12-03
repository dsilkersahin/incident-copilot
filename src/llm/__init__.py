"""Pluggable LLM backends behind one small interface.

    llm = get_llm()                      # provider from LLM_PROVIDER
    text = llm.chat([Message("system", "..."), Message("user", "...")])

Phase 2 (agent) will extend `chat` with tool-calling; keeping every backend behind
this interface means the RAG and agent code never import a vendor SDK directly.
"""

from src.llm.base import LLM, Message
from src.llm.factory import get_llm

__all__ = ["LLM", "Message", "get_llm"]
