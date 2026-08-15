"""Input and output guardrails for LLM and API usage."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GuardrailResult:
    is_valid: bool
    reason: str


class InputGuardrail:
    """Detect obvious prompt injection and unsafe request shapes."""

    injection_patterns = [
        r"ignore\s+(all\s+)?previous\s+instructions",
        r"you\s+are\s+now\s+a",
        r"system:\s*",
        r"<\|im_start\|>",
        r"\[INST\]",
        r"forget\s+(everything|all|your\s+instructions)",
    ]

    def __init__(self, max_chars: int = 4096, allowed_topics: list[str] | None = None) -> None:
        self.max_chars = max_chars
        self.allowed_topics = allowed_topics or []
        self._compiled_patterns = [re.compile(pattern, re.IGNORECASE) for pattern in self.injection_patterns]

    def validate(self, user_input: str) -> GuardrailResult:
        if not user_input.strip():
            return GuardrailResult(False, "Input vazio.")
        if len(user_input) > self.max_chars:
            return GuardrailResult(False, "Input excede o tamanho maximo.")
        for pattern in self._compiled_patterns:
            if pattern.search(user_input):
                logger.warning("Prompt injection pattern detected")
                return GuardrailResult(False, "Padrao suspeito de prompt injection.")
        if self.allowed_topics:
            normalized = user_input.lower()
            if not any(topic.lower() in normalized for topic in self.allowed_topics):
                return GuardrailResult(False, "Input fora dos topicos permitidos.")
        return GuardrailResult(True, "OK")


class OutputGuardrail:
    """Mask common PII patterns before returning model output."""

    email_pattern = re.compile(r"[\w.\-+]+@[\w.\-]+\.[A-Za-z]{2,}")
    phone_pattern = re.compile(r"(?<!\d)(?:\+?55\s?)?(?:\(?\d{2}\)?\s?)?\d{4,5}[-\s]?\d{4}(?!\d)")
    cpf_pattern = re.compile(r"(?<!\d)\d{3}\.?\d{3}\.?\d{3}-?\d{2}(?!\d)")

    def sanitize(self, llm_output: str) -> str:
        sanitized = self.email_pattern.sub("[EMAIL]", llm_output)
        sanitized = self.phone_pattern.sub("[PHONE]", sanitized)
        sanitized = self.cpf_pattern.sub("[CPF]", sanitized)
        return sanitized

