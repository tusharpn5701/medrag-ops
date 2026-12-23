"""Agent tests with a scripted stand-in for the LLM, so they run offline and give the same result every time."""
import json
from types import SimpleNamespace as NS

from medrag.agent import MAX_SEARCHES, MAX_STEPS, run_agent


class ScriptedLLM:
    def __init__(self, *turns):
        self.turns, self.seen = list(turns), []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        self.seen.append([dict(m) for m in kw["messages"]])
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        calls = [NS(id=f"c{len(self.seen)}_{i}", function=NS(name=n, arguments=a if isinstance(a, str) else json.dumps(a)))
                 for i, (n, a) in enumerate(turn)]
        return NS(choices=[NS(message=NS(content=None, tool_calls=calls))])


def search(query, k):
    topic = "Glaucoma" if "glaucoma" in query.lower() else "Kidney stones"
    return [{"chunk_id": topic, "focus": topic, "body": f"{topic} is treated by a doctor after an examination.",
             "source": "NIH", "question": topic, "url": "u", "score": 1.0, "rank": 1}]


def run(*turns):
    llm = ScriptedLLM(*turns)
    return run_agent("How is glaucoma treated?", search, llm, "test-model"), llm


def find(q="glaucoma"):
    return [("search_passages", {"query": q})]


def answer(text="A doctor treats it [1]."):
    return [("submit_answer", {"answer": text})]


def test_search_then_answer():
    r, _ = run(find(), answer())
    assert r.status == "answered" and r.citations == [1]
    assert [s["tool"] for s in r.steps] == ["search_passages", "submit_answer"]


def test_second_search_keeps_numbering():
    r, _ = run(find("kidney"), find("glaucoma"), answer("Glaucoma needs an exam [2]."))
    assert r.citations == [2] and r.sources[1]["focus"] == "Glaucoma"


def test_invented_citation_is_rejected():
    r, llm = run(find(), answer("Cured by tea [7]."), answer())
    assert r.status == "answered" and r.citations == [1]
    assert "cite only passage numbers" in llm.seen[-1][-1]["content"]


def test_answer_without_reading_results_is_rejected():
    r, _ = run(find() + answer(), answer())
    assert [s["ok"] for s in r.steps] == [True, False, True]


def test_bad_arguments_and_unknown_tool_are_reported_back():
    r, llm = run([("search_passages", "not json")], [("delete_everything", {})],
                 [("search_passages", {"query": "glaucoma", "admin": True})], find(), answer())
    assert r.status == "answered" and [s["ok"] for s in r.steps] == [False, False, False, True, True]
    assert "unknown tool" in llm.seen[2][-1]["content"]


def test_full_width_brackets_count_as_citations():
    r, _ = run(find(), answer("A doctor treats it \u30101\u3011."))
    assert r.citations == [1] and "[1]" in r.text


def test_every_number_in_a_grouped_citation_is_checked():
    r, _ = run(find("kidney"), find("glaucoma"), answer("See a doctor [1, 2]."))
    assert r.citations == [1, 2] and "[1][2]" in r.text
    r, _ = run(find(), answer("See a doctor [1,9]."), answer())
    assert [s["ok"] for s in r.steps] == [True, False, True]


def test_clarification():
    r, _ = run([("ask_for_clarification", {"question": "Which condition do you mean?"})])
    assert r.status == "needs_clarification" and not r.citations


def test_provider_error_falls_back():
    r, _ = run(TimeoutError("slow"))
    assert r.status == "fallback" and "TimeoutError" in r.reason and r.text and r.sources


class BadRequest(Exception):
    status_code = 400


def test_garbled_tool_call_is_retried():
    bad = BadRequest("Failed to parse tool call arguments as JSON")
    r, _ = run(find(), bad, answer())
    assert r.status == "answered" and len(r.steps) == 3


def test_repeated_garbled_tool_calls_fall_back():
    bad = BadRequest("Failed to parse tool call arguments as JSON")
    r, llm = run(bad, bad, bad)
    assert r.status == "fallback" and len(llm.seen) == 3


def test_limits():
    r, _ = run(*[find()] * MAX_STEPS)
    assert r.status == "fallback" and r.reason == "step limit reached"
    assert sum(s["ok"] for s in r.steps) == MAX_SEARCHES


def test_agent_endpoint_without_llm_key(bundle_dir, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from medrag import api, config
    monkeypatch.setenv("MEDRAG_BUNDLE_DIR", str(bundle_dir))
    monkeypatch.setenv("MEDRAG_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("MEDRAG_LLM_API_KEY", raising=False)
    config.get_settings.cache_clear()
    api._RATE.clear()
    with TestClient(api.app) as c:
        d = c.post("/agent", json={"query": "What causes kidney stones?"}).json()
    config.get_settings.cache_clear()
    assert d["status"] == "fallback" and d["sources"] and d["citations"]
