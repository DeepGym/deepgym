"""Glossary route: plain words for error types, termination reasons and QA checks.

The words come from the library's own constants (``deepgym.glossary`` and
``deepgym.qa.report.CHECK_WORDS``), so the DeepGym UI keeps no copy of them.
"""

from __future__ import annotations

from fastapi import APIRouter

from deepgym.console.schemas import ErrorTypeWords, Glossary
from deepgym.glossary import (
    MODEL_FAULT_WORDS,
    NO_VERDICT_REASONS,
    TERMINATION_WORDS,
    no_verdict_reason,
)
from deepgym.qa.report import CHECK_WORDS

router = APIRouter(prefix='/glossary', tags=['glossary'])


@router.get('', response_model=Glossary)
def glossary() -> Glossary:
    """Words for every error type, termination reason and QA check the library names."""
    error_types = {
        name: ErrorTypeWords(
            verdict=MODEL_FAULT_WORDS.get(name), no_verdict=no_verdict_reason(name)
        )
        for name in sorted(MODEL_FAULT_WORDS.keys() | NO_VERDICT_REASONS.keys())
    }
    return Glossary(error_types=error_types, terminations=TERMINATION_WORDS, checks=CHECK_WORDS)
