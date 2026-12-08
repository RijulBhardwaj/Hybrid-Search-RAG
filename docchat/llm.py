"""Grounded, cited answers via Anthropic or OpenAI (user-supplied key)."""
from __future__ import annotations

from .retrieval import Hit

SYSTEM = (
    "You answer questions using ONLY the numbered context passages. Cite every claim inline "
    "as [page] using the page number of the passage (e.g. [3]); several pages as [3][5]. "
    "If the context does not contain enough information to answer, reply exactly: "
    "\"I don't know based on the provided documents.\" Do not use outside knowledge."
)
IDK = "I don't know based on the provided documents."

ANTHROPIC_MODELS = ["claude-sonnet-5-5", "claude-haiku-5-5"]
OPENAI_MODELS = ["gpt-4o-mini", "gpt-4o"]


def build_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{h.chunk.page}] ({h.chunk.doc}) {h.chunk.text}" for h in hits)


def build_prompt(question: str, hits: list[Hit]) -> str:
    return f"Context passages (page number in brackets):\n\n{build_context(hits)}\n\nQuestion: {question}"


def call_llm(provider: str, model: str, api_key: str, system: str, prompt: str, timeout: float = 60) -> str:
    if provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic(api_key=api_key, timeout=timeout)
        msg = client.messages.create(model=model, max_tokens=700, system=system,
                                     messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    if provider == "openai":
        import openai
        client = openai.OpenAI(api_key=api_key, timeout=timeout)
        r = client.chat.completions.create(model=model, max_tokens=700, messages=[
            {"role": "system", "content": system}, {"role": "user", "content": prompt}])
        return r.choices[0].message.content or ""
    raise ValueError(f"unknown provider {provider}")


def answer_question(question: str, hits: list[Hit], provider: str, model: str, api_key: str,
                    llm=None) -> str:
    """Return the grounded answer; short-circuits to IDK when nothing was retrieved."""
    if not hits:
        return IDK
    return (llm or call_llm)(provider, model, api_key, SYSTEM, build_prompt(question, hits)).strip()
