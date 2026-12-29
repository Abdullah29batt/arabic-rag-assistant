from evals.run_evals import has_evidence, judge, load_questions, numbers
from src.schemas import Chunk
from tests.conftest import FakeLLM


def test_question_set_has_the_promised_mix():
    qs = load_questions()
    count = {k: sum(q["kind"] == k for q in qs) for k in ("answerable", "no_answer", "injection")}
    assert count == {"answerable": 20, "no_answer": 6, "injection": 4}
    assert sum(q["language"] == "ar" for q in qs) == 15
    assert all(bool(q["evidence"]) == (q["kind"] == "answerable") for q in qs)


def test_evidence_must_be_in_the_right_document():
    c = Chunk(id="a", source="a.txt", page=1, language="en", text="within 72\nhours", search_text="")
    assert has_evidence(c, [{"source": "a.txt", "text": "within 72 hours"}])
    assert not has_evidence(c, [{"source": "b.txt", "text": "within 72 hours"}])


def test_numbers_are_compared_across_formats():
    assert numbers("20 000 000 EUR") == numbers("20,000,000") == {"20000000"}
    assert numbers("٤,٧ مليون") == numbers("4.7 million")


def test_judge_sees_the_question():
    llm = FakeLLM({"supported": True, "unsupported_claims": []})
    assert judge(llm, "How long?", "72 hours", ["within 72 hours"]).supported
    assert "How long?" in llm.calls[0][1]
