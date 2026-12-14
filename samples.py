"""Record complete, unedited results from four live graph invocations."""
import json
from pathlib import Path

from agent import ask, graph

QUESTIONS = [
    "How do I add a page to the navigation?",
    "What's today's date?",
    "Give me the `copyright` line for my mkdocs.yml with the current year.",
    "Hi, what can you help me with?",
]

if __name__ == "__main__":
    Path("graph.mmd").write_text(graph.get_graph().draw_mermaid(), encoding="utf8")
    runs = []
    for question in QUESTIONS:
        run = ask(question)
        runs.append(run)
        print(question, [(c["tool"], c["args"]) for c in run["calls"]], run["answer"], flush=True)
        Path("traces.json").write_text(json.dumps(runs, indent=2, ensure_ascii=False), encoding="utf8")
