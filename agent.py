"""LLM steps for questions that have no exact match: understand the wording, then answer only from tracker records."""
import json
import os
import re
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from crewai import LLM


def _call(prompt: str, model: str, api_key: str, base_url: str) -> dict:
    llm = LLM(model=model, api_key=api_key or None, base_url=base_url or None, temperature=0, max_tokens=2500)
    text = str(llm.call([{"role": "user", "content": prompt}]))
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError("The model did not return the expected format.")
    return json.loads(m.group(0))


def search_terms(question: str, columns: list, model: str, api_key: str, base_url: str = "") -> str:
    """Other words the tracker might use for the same idea."""
    out = _call("A user searches an RPA / AI automation use case tracker with these columns: "
                f"{', '.join(columns)}.\nQuestion: {question}\n"
                "List up to 12 words or short phrases (synonyms, business and SAP terms) likely to appear in matching "
                'rows. Reply with JSON only: {"terms": ["..."]}', model, api_key, base_url)
    return " ".join(str(t) for t in out.get("terms", [])[:12])


def semantic_answer(question: str, records: str, model: str, api_key: str, base_url: str = "") -> dict:
    """Returns {"ids": [...], "answer": "..."} based only on the supplied records."""
    out = _call("You answer questions about an automation use case tracker.\n"
                f"Question: {question}\n\nCandidate records (the ONLY allowed source):\n{records}\n\n"
                "Rules: match by meaning, not only by wording. Include only records that really answer the question. "
                "Never add outside knowledge. These are candidates, not the whole tracker, so never give totals or "
                "counts. If none answers it, return an empty list. Reply with JSON only: "
                '{"ids": ["IA.000"], "answer": "max 100 words, cite IDs"}', model, api_key, base_url)
    return {"ids": [str(i) for i in out.get("ids", [])], "answer": str(out.get("answer", "")).strip()}
