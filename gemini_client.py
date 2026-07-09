#!/usr/bin/env python3
"""
gemini_client.py — Gemini 1.5 Flash integration with interview context.

Builds a system instruction + per-request context (optional job description
pasted by the user) + the transcribed question, and returns a concise Markdown
note. Never polling — called once per finalized speech segment.
"""

from __future__ import annotations

import threading
from typing import Optional

import google.generativeai as genai

SYSTEM_INSTRUCTION = (
    "You are a helpful note-taking assistant during a conversation. "
    "Provide concise bullet-point notes and technical suggestions in "
    "well-formatted Markdown. Never mention you are an AI. "
    "If the user's context indicates a coding question, return properly "
    "fenced code blocks with a language hint (e.g. ```python). "
    "Keep answers tight: 2-4 bullets or a short code block unless the "
    "question clearly needs more."
)


class GeminiClient:
    def __init__(self, api_key: str, model: str = "gemini-2.5-flash"):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(
            model, system_instruction=SYSTEM_INSTRUCTION
        )
        self.context: str = ""
        self._lock = threading.Lock()

    def set_context(self, text: str) -> None:
        with self._lock:
            self.context = (text or "").strip()

    def generate(self, question: str, retries: int = 3) -> str:
        """Send the question (with context) and return Markdown text.
        Raises on persistent failure so the caller can show a red indicator."""
        with self._lock:
            ctx = self.context

        parts = []
        if ctx:
            parts.append(
                "INTERVIEW CONTEXT (use for tailored, role-specific answers):\n"
                + ctx
            )
        parts.append("TRANSCRIBED QUESTION / STATEMENT:\n" + question)
        prompt = "\n\n".join(parts)

        last_err: Optional[Exception] = None
        for attempt in range(1, retries + 1):
            try:
                resp = self.model.generate_content(prompt)
                out = (resp.text or "").strip()
                if out:
                    return out
                last_err = RuntimeError("empty response")
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        raise last_err if last_err else RuntimeError("unknown Gemini error")
