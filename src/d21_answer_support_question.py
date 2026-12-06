"""Shared Day 21 helper: answer support question."""

from .d18_open_index import open_index
from .d19_format_passages import format_passages
from .d20_answer_with_passages import answer_with_passages
from .d20_make_retriever import make_retriever


def answer_support_question(project_root, question):
    """Use Day 20 hybrid retrieval to answer a question and list the sources."""
    collection, embedder = open_index(project_root)
    passages = make_retriever(collection, embedder)(question)
    answer = answer_with_passages(question, passages)
    sources = format_passages(passages, separator="\n")
    return f"{answer}\nSources:\n{sources}"
