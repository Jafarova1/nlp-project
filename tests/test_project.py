from llm_project.prompts import Condition, build_prompt
from llm_project.dataset import get_questions
from llm_project.analysis import bootstrap_mean_ci


def test_dataset_has_twenty_unique_questions():
    questions = get_questions()
    assert len(questions) == 20
    assert len({q.question_id for q in questions}) == 20


def test_prompt_conditions_are_distinct():
    question = "What is the capital of Japan?"
    baseline = build_prompt(question, Condition.BASELINE)
    uncertainty = build_prompt(question, Condition.UNCERTAINTY)
    assert baseline != uncertainty
    assert question in baseline
    assert question in uncertainty
    assert "Do not guess" in uncertainty


def test_bootstrap_returns_ordered_interval():
    mean, lower, upper = bootstrap_mean_ci([0.0, 0.5, 1.0], n_bootstrap=1000)
    assert lower <= mean <= upper
