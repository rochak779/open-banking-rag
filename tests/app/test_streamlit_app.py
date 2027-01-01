from pathlib import Path

from streamlit.testing.v1 import AppTest

from obrag.app import streamlit_app
from obrag.app.streamlit_app import drop_routing, forget_failure, summary_rows, used_router
from obrag.models import Answer
from obrag.query import pipeline
from obrag.query.generator import API_FAILURE_TEXT


def test_summary_rows_flatten_bands_for_a_table():
    summary = {
        "overall": {"groundedness": 0.9, "correctness": 0.7, "retrieval_relevance": 0.8,
                    "refusal_accuracy": 0.95, "routing_accuracy": 0.9, "n": 40},
        "unanswerable": {"groundedness": 1.0, "correctness": None, "retrieval_relevance": 0.1,
                         "refusal_accuracy": 1.0, "routing_accuracy": None, "n": 10},
    }
    rows = summary_rows(summary)
    assert {r["band"] for r in rows} == {"overall", "unanswerable"}
    assert rows[0]["band"] == "overall"


def test_runs_saved_before_the_router_flag_count_as_routed():
    # Runs 1-4 predate use_router and all called the router.
    assert used_router({"config": {"top_k": 6}}) is True
    assert used_router({"config": {"use_router": False}}) is False


def test_routing_columns_are_dropped_for_a_run_without_the_router():
    # With every question sent to both collections, routing accuracy is just the
    # share of questions that expect both: 33% on the golden set, which reads as a fault.
    rows = [{"band": "overall", "routing_accuracy": 0.333, "correctness": 0.8},
            {"question_id": "reg-01", "routing_correct": 0, "refused": False}]
    assert drop_routing(rows) == [{"band": "overall", "correctness": 0.8},
                                  {"question_id": "reg-01", "refused": False}]

def test_forgetting_a_failure_leaves_real_answers_alone():
    failed = Answer(text=API_FAILURE_TEXT, citations=[], refused=True, retrieved=[])
    answered = Answer(text="answer", citations=["c"], refused=False, retrieved=[])
    session = {"failed?": failed, "answered?": answered}
    for question in (" Failed? ", "Answered?", "Never asked?"):
        forget_failure(question, session)
    assert session == {"answered?": answered}


def test_asking_again_after_a_failure_tries_again(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setenv("VOYAGE_API_KEY", "test")
    replies = [
        Answer(text=API_FAILURE_TEXT, citations=[], refused=True, retrieved=[]),
        Answer(text="A real answer [1].", citations=["PSRs 2017, reg 1"], refused=False, retrieved=[]),
    ]
    calls = []

    def fake_ask(question, settings):
        calls.append(question)
        return replies[len(calls) - 1]

    monkeypatch.setattr(pipeline, "ask", fake_ask)
    app = AppTest.from_file(str(Path(streamlit_app.__file__)), default_timeout=30).run()

    def shown():
        return [m.value for m in app.markdown]

    def press_ask():
        next(b for b in app.button if b.label == "Ask").click().run()

    app.text_input[0].input("Does asking again work?")
    press_ask()
    assert API_FAILURE_TEXT in shown()

    # Streamlit reruns the script on every click, and a rerun must not spend a question.
    app.run()
    assert len(calls) == 1

    press_ask()
    assert len(calls) == 2
    assert "A real answer [1]." in shown()
    assert not app.exception
