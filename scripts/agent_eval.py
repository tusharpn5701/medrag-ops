"""Check the agent's tool choices with the real LLM.

Needs GROQ_API_KEY and an exported bundle (`medrag export`). Run: python scripts/agent_eval.py
"""
import sys

from medrag.agent import run_agent
from medrag.config import get_settings
from medrag.generate import Generator, Prompt
from medrag.retrieval import Bundle

CASES = [  # question, expected outcome
    ("What are the symptoms of Gaucher disease?", "answered"),
    ("my dad has high blood pressure, what should he eat?", "answered"),
    ("How can I stop getting kidney stones?", "answered"),
    ("Is it serious?", "needs_clarification"),
    ("What medicine should I take for it?", "needs_clarification"),
]


def main() -> int:
    s = get_settings()
    bundle = Bundle.load(s.bundle_dir)
    g = Generator(Prompt.load(s.prompt_path), s.llm_api_key, s.llm_base_url, s.llm_model, s.llm_timeout_s)
    if g.client is None:
        print("Set GROQ_API_KEY first.")
        return 2
    passed = 0
    for question, expected in CASES:
        r = run_agent(question, bundle.search, g.client, g.model)
        passed += r.status == expected
        print(f"{'PASS' if r.status == expected else 'FAIL'}  {question}\n      got {r.status}"
              f" via {[x['tool'] for x in r.steps]} in {r.latency_ms:.0f} ms {r.reason or ''}")
    print(f"{passed}/{len(CASES)} passed")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
