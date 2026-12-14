import json
import unittest
from datetime import datetime
from pathlib import Path

from agent import direct_calls, get_time
from retrieval import clean, encoder, load, search, sections, TEXT
from samples import QUESTIONS


class Checks(unittest.TestCase):
    def test_screenshot(self):
        from agent import search_mkdocs_docs
        call, = direct_calls("Show a screenshot of the dark image")
        hit = search_mkdocs_docs.invoke(call["args"])["images"][0]
        self.assertEqual(hit["file"], "mkdocs_theme_dark_mode.png")
        self.assertTrue((Path("screenshots") / hit["file"]).is_file())

    def test_clean(self):
        self.assertEqual(clean('!!! note'), '')
        self.assertEqual(clean('<b>[nav](#nav)</b>  `docs_dir`'), 'nav docs_dir')
        section, = sections('# Config\n```yaml\n# comment\n  - Home: index.md\n```')
        self.assertEqual(section, ('Config', ['# comment', '  - Home: index.md']))

    def test_time(self):
        stamp = get_time.invoke({"timezone": "UTC"})["local"]
        self.assertEqual(datetime.fromisoformat(stamp).utcoffset().total_seconds(), 0)
        self.assertIn("error", get_time.invoke({"timezone": "Unknown/Place"}))
        self.assertEqual(direct_calls("What time is it in Asia/Tokyo?")[0]["args"]["timezone"], "Asia/Tokyo")

    def test_index(self):
        index, rows = load("docs")
        self.assertEqual(index.ntotal, len(rows))
        tokenizer = encoder(TEXT).model.tokenizer
        for row in rows:
            self.assertLessEqual(len(tokenizer.encode(row["heading"] + "\n" + row["text"]).ids), 240)
        self.assertTrue(search("copyright")[0]["heading"].endswith("copyright"))
        self.assertIn("mkdocs_theme_dark_mode.png", [h["file"] for h in search("dark theme screenshot", True)])

    def test_recorded_runs(self):
        runs = json.loads(Path("traces.json").read_text(encoding="utf8"))
        self.assertEqual([r["question"] for r in runs], QUESTIONS)
        docs, clock = "search_mkdocs_docs", "get_time"
        for run, expected in zip(runs, [[docs], [clock], [docs, clock], []]):
            self.assertEqual([c["tool"] for c in run["calls"]], expected)
            self.assertTrue(run["answer"])
            for call in run["calls"]:
                self.assertNotIn("error", call["result"])
                if call["tool"] == docs:
                    self.assertEqual(search(**call["args"]), call["result"]["guides"])
        self.assertIn("nav:", runs[0]["answer"])
        year = runs[2]["calls"][1]["result"]["local"][:4]
        self.assertIn(year, runs[2]["answer"])
