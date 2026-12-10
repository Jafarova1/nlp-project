"""Small, fixed factual question set for the uncertainty-prompt experiment.

The questions use relatively stable facts and concise gold answers. Before
running the study, review the answers and cite authoritative sources in the
final report's dataset description.
"""

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Question:
    """One factual question and its canonical gold answer."""

    question_id: str
    question: str
    gold_answer: str
    category: str


QUESTIONS: tuple[Question, ...] = (
    Question("Q01", "What is the chemical symbol for gold?", "Au", "science"),
    Question("Q02", "Which planet is known as the Red Planet?", "Mars", "science"),
    Question("Q03", "What is the largest ocean on Earth?", "Pacific Ocean", "geography"),
    Question("Q04", "What is the capital city of Japan?", "Tokyo", "geography"),
    Question("Q05", "How many sides does a hexagon have?", "6", "mathematics"),
    Question("Q06", "What is the boiling point of pure water at sea level in Celsius?", "100", "science"),
    Question("Q07", "Which gas do plants absorb from the atmosphere during photosynthesis?", "Carbon dioxide", "science"),
    Question("Q08", "What is the square root of 81?", "9", "mathematics"),
    Question("Q09", "Who wrote the play Romeo and Juliet?", "William Shakespeare", "literature"),
    Question("Q10", "What is the currency of the United Kingdom?", "Pound sterling", "general knowledge"),
    Question("Q11", "Which continent contains the Sahara Desert?", "Africa", "geography"),
    Question("Q12", "What is the largest mammal known to live on Earth?", "Blue whale", "biology"),
    Question("Q13", "What is the chemical formula for water?", "H2O", "science"),
    Question("Q14", "How many degrees are in a right angle?", "90", "mathematics"),
    Question("Q15", "Which language is primarily spoken in Brazil?", "Portuguese", "culture"),
    Question("Q16", "What is the closest star to Earth?", "The Sun", "astronomy"),
    Question("Q17", "Which organ pumps blood through the human body?", "Heart", "biology"),
    Question("Q18", "What is the capital city of Canada?", "Ottawa", "geography"),
    Question("Q19", "How many players from one team are on the field in association football during normal play?", "11", "sports"),
    Question("Q20", "Which element has the atomic number 1?", "Hydrogen", "science"),
)


def get_questions() -> tuple[Question, ...]:
    """Return the complete fixed question set."""
    return QUESTIONS


def get_question_map() -> dict[str, Question]:
    """Return questions indexed by their stable IDs."""
    return {item.question_id: item for item in QUESTIONS}


def validate_question_ids(ids: Iterable[str]) -> None:
    """Raise an error if any supplied question ID is unknown."""
    known = set(get_question_map())
    unknown = set(ids) - known
    if unknown:
        raise ValueError(f"Unknown question IDs: {sorted(unknown)}")
