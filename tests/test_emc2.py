import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/data"))
from emc2_prompts import check_overlap, qwen_chat


class PromptTest(unittest.TestCase):
    def test_training_user_inside_different_chat(self):
        prompt = qwen_chat("schema", "some question")
        with self.assertRaisesRegex(ValueError, "collision"):
            check_overlap([{"id": "test", "prompt": prompt}], [qwen_chat("other", "some   question")])

    def test_continuation_substring(self):
        with self.assertRaisesRegex(ValueError, "collision"):
            check_overlap([{"id": "test", "prompt": "some excerpt"}], ["includes some\nexcerpt here"])

    def test_no_matching_text(self):
        check_overlap([{"id": "test", "prompt": "unseen"}], ["seen"])

    def test_duplicate_user(self):
        with self.assertRaises(ValueError):
            check_overlap([{"id": str(i), "prompt": qwen_chat(str(i), "same")} for i in range(2)], [])

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from measure.emc2_run import schedule, observation


class DriverTest(unittest.TestCase):
    def test_same_set_each_repeat(self):
        prompts = [[f"{d}-{i}" for i in range(10)] for d in range(3)]
        for i in range(5):
            cold, warm = schedule(prompts, i)
            self.assertEqual(sorted(warm), sorted(sum(prompts, [])))
            self.assertEqual(len(set(cold)), 3)
            self.assertEqual((cold, warm), schedule(prompts, i))

    def test_bad_responses(self):
        result = dict(content="Hi", tokens=[4, 8], timings=dict(
            prompt_ms=1, prompt_n=8, predicted_n=2, predicted_ms=2, predicted_per_second=500))
        self.assertEqual(observation(result, "none:0")["tokens"], [4, 8])
        self.assertEqual(observation(result, "ngram:4")["draft_n"], 0)
        for bad in (dict(tokens=[]), dict(truncated=True), dict(tokens=None), dict(content=None)):
            with self.assertRaises(ValueError):
                observation(dict(result, **bad), "none:0")

from measure.emc2_analysis import summarize, verify_coverage


class AnalysisTest(unittest.TestCase):
    def pairs(self):
        for i in range(2):
            for rep in range(2):
                yield dict(domain="code", arm="cpu:2", prompt_id=str(i), repeat=rep, state="warm",
                           server_ms=1+i, base_server_ms=3, client_ms=2+i, base_client_ms=4,
                           decode_tps=2+i, base_decode_tps=1, text_match=(i==0), token_match=False,
                           equal_length=True)

    def test_ratio_of_means_and_repeated_prompts(self):
        result = summarize(list(self.pairs()))
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["prompts"], 2)
        self.assertEqual(result["decode_tps"][0], 2.5)
        self.assertEqual(result["server_ms"][0], 2)
        self.assertEqual(result["client_ms"][0], 1.6)
        self.assertEqual(result["text_match"], 2)
        self.assertEqual(result["token_match"], 0)

    def test_missing_whole_case(self):
        rows = list(self.pairs())
        with self.assertRaises(ValueError):
            verify_coverage(rows[:-1], {"code": {"0", "1"}}, ["cpu:2"], 2)
