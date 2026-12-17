"""Regression tests: Hermes training split must use the committed A4 prompts_json.jsonl."""
from __future__ import annotations

import hashlib
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "data"))

import build_train_corpus as btc  # noqa: E402
from prepare_prompts import qwen_chat  # noqa: E402


def row(i, user=None, system="sys"):
    return {"system": system, "user": user or f"user turn {i}", "answer": f"answer {i}"}


def prompt_line(pid, system, user):
    return {"id": pid, "domain": "json", "prompt": qwen_chat(system, user)}


class HermesSplitTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def write(self, lines, name="p.jsonl", raw=None):
        p = self.dir / name
        p.write_text(raw if raw is not None else "".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
        return p

    def rows(self, n=8):
        return [row(i) for i in range(n)]

    def test_excludes_eval_users_and_formats(self):
        rows = self.rows()
        p = self.write([prompt_line("json-000", "sys", rows[2]["user"]), prompt_line("json-001", "sys", rows[5]["user"])])
        out = btc.hermes_training_texts(rows, p)
        shuffled = list(rows)
        random.Random(0).shuffle(shuffled)
        expect = [qwen_chat(r["system"], r["user"]) + r["answer"] + "<|im_end|>"
                  for r in shuffled if r["user"] not in (rows[2]["user"], rows[5]["user"])]
        self.assertEqual(out, expect)
        self.assertEqual(len(out), 6)

    def test_excludes_same_user_with_different_answer_or_schema(self):
        rows = self.rows(4)
        rows.append({"system": "other schema", "user": rows[1]["user"], "answer": "different"})
        p = self.write([prompt_line("json-000", "sys", rows[1]["user"])])
        out = btc.hermes_training_texts(rows, p)
        self.assertEqual(len(out), 3)
        self.assertFalse(any(f"user\n{rows[1]['user']}<|im_end|>" in t for t in out))

    def test_extra_user_turn_and_partial_prompt_rejected(self):
        line = prompt_line("one", "sys", "user turn 1")
        for text in (line["prompt"] * 2, line["prompt"].split("<|im_start|>assistant")[0]):
            with self.assertRaises(ValueError):
                btc.hermes_training_texts(self.rows(), self.write([dict(line, prompt=text)]))

    def test_whitespace_normalized(self):
        path = self.write([prompt_line("one", "sys", "user   turn 1")])
        self.assertEqual(len(btc.hermes_training_texts(self.rows(), path)), 7)

    def test_deterministic_order(self):
        rows = self.rows(10)
        p = self.write([prompt_line("json-000", "sys", rows[0]["user"])])
        self.assertEqual(btc.hermes_training_texts(rows, p), btc.hermes_training_texts(list(rows), p))

    def test_does_not_mutate_input_rows(self):
        rows = self.rows(10)
        snap = [dict(r) for r in rows]
        btc.hermes_training_texts(rows, self.write([prompt_line("json-000", "sys", rows[0]["user"])]))
        self.assertEqual(rows, snap)

    def test_missing_file_fails(self):
        with self.assertRaises((ValueError, OSError, KeyError)):
            btc.hermes_training_texts(self.rows(), self.dir / "nope.jsonl")

    def test_empty_file_fails(self):
        with self.assertRaises((ValueError, OSError, KeyError)):
            btc.hermes_training_texts(self.rows(), self.write([], raw=""))

    def test_malformed_json_fails(self):
        with self.assertRaises((ValueError, OSError, KeyError)):
            btc.hermes_training_texts(self.rows(), self.write([], raw="{not json\n"))

    def test_missing_prompt_field_fails(self):
        with self.assertRaises((ValueError, OSError, KeyError)):
            btc.hermes_training_texts(self.rows(), self.write([{"id": "json-000"}]))

    def test_prompt_without_user_turn_fails(self):
        with self.assertRaises((ValueError, OSError, KeyError)):
            btc.hermes_training_texts(self.rows(), self.write([{"id": "json-000", "prompt": "<|im_start|>system\nx<|im_end|>\n"}]))

    def test_empty_user_turn_fails(self):
        with self.assertRaises((ValueError, OSError, KeyError)):
            btc.hermes_training_texts(self.rows(), self.write([prompt_line("json-000", "sys", "")]))

    def test_duplicate_ids_fail(self):
        rows = self.rows()
        p = self.write([prompt_line("json-000", "sys", rows[0]["user"]), prompt_line("json-000", "sys", rows[1]["user"])])
        with self.assertRaises((ValueError, OSError, KeyError)):
            btc.hermes_training_texts(rows, p)

    def test_eval_user_missing_from_source_fails(self):
        p = self.write([prompt_line("json-000", "sys", "not in the source rows")])
        with self.assertRaises((ValueError, OSError, KeyError)):
            btc.hermes_training_texts(self.rows(), p)

    def test_committed_set_excluded_after_independent_shuffle(self):
        records = [json.loads(line) for line in btc.DEFAULT_JSON_PROMPTS.read_text().splitlines()]
        self.assertEqual(len(records), 100)
        rows = [row(i, user=btc.prompt_user(r["prompt"])) for i, r in enumerate(records)]
        rows.append(row(101, user="not a committed A4 user"))
        random.Random(101).shuffle(rows)
        self.assertEqual(btc.hermes_training_texts(rows, btc.DEFAULT_JSON_PROMPTS),
                         [qwen_chat("sys", "not a committed A4 user") + "answer 101<|im_end|>"])

    def test_main_records_prompt_sha_and_excludes(self):
        rows = self.rows(6)
        p = self.write([prompt_line("json-000", "sys", rows[3]["user"])])
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        out = self.dir / "out"
        argv = ["x", "--corpora", str(self.dir), "--out", str(out), "--json-prompts", str(p)]
        with mock.patch.object(btc, "wikitext_articles", return_value=["a"]), \
             mock.patch.object(btc, "ptwiki_texts", return_value=["b"]), \
             mock.patch.object(btc, "copom_texts", return_value=["c"]), \
             mock.patch.object(btc, "hermes_rows", return_value=rows), \
             mock.patch.object(sys, "argv", argv):
            self.assertEqual(btc.main(), 0)
        manifest = (out / "manifest.json").read_text(encoding="utf-8")
        self.assertIn(sha, manifest)
        docs = [json.loads(l)["text"] for l in (out / "json.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(docs), 5)
        self.assertFalse(any(rows[3]["user"] + "<|im_end|>" in d for d in docs))


if __name__ == "__main__":
    unittest.main()
