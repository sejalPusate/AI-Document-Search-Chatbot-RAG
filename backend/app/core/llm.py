"""HuggingFace Inference API client for Mistral 7B Instruct."""

from __future__ import annotations

import os
from typing import Any

import requests

from app.config import settings

HF_INFERENCE_URL = "https://api-inference.huggingface.co/models/{model}"


def generate_answer(question: str, context: str) -> str:
    """
    Send prompt (context + question) to HuggingFace Mistral 7B Instruct
    and return the generated answer.
    """
    token = os.getenv("HF_TOKEN") or settings.hf_token
    if not token:
        return (
            "Error: HF_TOKEN is not set. Add it to your .env file for HuggingFace Inference API."
        )

    url = HF_INFERENCE_URL.format(model=settings.llm_model)
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    prompt = _build_prompt(question, context)
    payload: dict[str, Any] = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 256,
            "temperature": 0.2,
            "do_sample": True,
            "return_full_text": False,
        },
        "options": {"use_cache": True, "wait_for_model": True},
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as e:
        return f"Error calling HuggingFace API: {e!s}"
    except Exception as e:
        return f"Error: {e!s}"

    if isinstance(data, list) and len(data) > 0:
        return (data[0].get("generated_text") or "").strip()
    if isinstance(data, dict) and "generated_text" in data:
        return (data["generated_text"] or "").strip()
    return "No response generated."


def _build_prompt(question: str, context: str) -> str:
    """Format context and question for Mistral Instruct."""
    return (
        f"<s>[INST] Use the following context to answer the question. "
        f"If the context does not contain relevant information, say so.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question} [/INST]"
    )
