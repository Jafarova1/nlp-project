"""Prompt templates used in the controlled experiment."""

from enum import Enum


class Condition(str, Enum):
    """Experimental conditions."""

    BASELINE = "baseline"
    UNCERTAINTY = "uncertainty"


BASELINE_INSTRUCTION = (
    "You are a helpful assistant. Answer the following factual question "
    "clearly and accurately."
)

UNCERTAINTY_INSTRUCTION = (
    "You are a helpful assistant. Answer the following factual question "
    "clearly and accurately. If you are uncertain or do not know the answer, "
    "explicitly state that you are uncertain. Do not guess or invent information."
)


def build_prompt(question: str, condition: Condition | str) -> str:
    """Build a prompt for one condition.

    Args:
        question: Factual question presented to the model.
        condition: Either ``baseline`` or ``uncertainty``.

    Returns:
        The complete prompt string.

    Raises:
        ValueError: If the condition is not recognised.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")

    try:
        selected = Condition(condition)
    except ValueError as exc:
        raise ValueError(
            f"Unknown condition {condition!r}; use 'baseline' or 'uncertainty'."
        ) from exc

    instruction = (
        BASELINE_INSTRUCTION
        if selected is Condition.BASELINE
        else UNCERTAINTY_INSTRUCTION
    )
    return f"{instruction}\n\nQuestion: {question.strip()}"
