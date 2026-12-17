"""Black-box tests for measure.greedy_pairs.pair_results (Stage C1 paired analysis)."""
import math
import unittest

from measure.greedy_pairs import pair_results


def row(arm="none:0", domain="code", pid="p1", repeat=0, state="cold",
        content="hello world", tokens=(1, 2, 3, 4), prompt_ms=10.0,
        predicted_n=5, predicted_ms=100.0, client_ms=120.0):
    return dict(domain=domain, prompt_id=pid, repeat=repeat, state=state,
                arm=arm, content=content, tokens=list(tokens),
                prompt_ms=prompt_ms, predicted_n=predicted_n,
                predicted_ms=predicted_ms, client_ms=client_ms)


def by_arm(out, arm):
    return [r for r in out if r["arm"] == arm]


class PairResultsTest(unittest.TestCase):
    def test_identical_output(self):
        out = pair_results([row(), row("cpu:2", predicted_ms=50.0, client_ms=70.0)])
        self.assertEqual(len(out), 1)
        r = out[0]
        for k, v in dict(domain="code", prompt_id="p1", repeat=0, state="cold",
                         arm="cpu:2").items():
            self.assertEqual(r[k], v)
        self.assertTrue(r["text_match"])
        self.assertTrue(r["token_match"])
        self.assertIsNone(r["first_token_diff"])
        self.assertIsNone(r["first_char_diff"])

    def test_baseline_not_in_output(self):
        out = pair_results([row(), row("cpu:2"), row("ngram:4")])
        self.assertEqual(sorted(r["arm"] for r in out), ["cpu:2", "ngram:4"])

    def test_timing_fields(self):
        out = pair_results([row(prompt_ms=10, predicted_n=5, predicted_ms=100,
                                client_ms=120),
                            row("cpu:2", prompt_ms=8, predicted_n=9,
                                predicted_ms=40, client_ms=60)])
        r = out[0]
        self.assertEqual(r["client_ms"], 60)
        self.assertEqual(r["base_client_ms"], 120)
        self.assertAlmostEqual(r["decode_tps"], 8 * 1000 / 40)
        self.assertAlmostEqual(r["base_decode_tps"], 4 * 1000 / 100)
        # server time assumed prompt_ms + predicted_ms
        self.assertAlmostEqual(r["server_ms"], 48)
        self.assertAlmostEqual(r["base_server_ms"], 110)

    def test_mismatch_in_middle(self):
        out = pair_results([row(content="abcdef", tokens=[1, 2, 3, 4]),
                            row("cpu:2", content="abXdef", tokens=[1, 2, 9, 4])])
        r = out[0]
        self.assertFalse(r["text_match"])
        self.assertFalse(r["token_match"])
        self.assertEqual(r["first_token_diff"], 2)
        self.assertEqual(r["first_char_diff"], 2)

    def test_mismatch_at_zero(self):
        out = pair_results([row(content="a", tokens=[1]),
                            row("cpu:2", content="b", tokens=[2])])
        self.assertEqual(out[0]["first_token_diff"], 0)
        self.assertEqual(out[0]["first_char_diff"], 0)

    def test_draft_strict_prefix_gives_shorter_length(self):
        out = pair_results([row(content="abcd", tokens=[1, 2, 3, 4]),
                            row("cpu:2", content="ab", tokens=[1, 2])])
        r = out[0]
        self.assertFalse(r["text_match"])
        self.assertFalse(r["token_match"])
        self.assertEqual(r["first_token_diff"], 2)
        self.assertEqual(r["first_char_diff"], 2)

    def test_baseline_strict_prefix_gives_shorter_length(self):
        out = pair_results([row(content="ab", tokens=[1, 2]),
                            row("cpu:2", content="abcde", tokens=[1, 2, 3])])
        self.assertEqual(out[0]["first_token_diff"], 2)
        self.assertEqual(out[0]["first_char_diff"], 2)

    def test_text_and_tokens_independent(self):
        out = pair_results([row(content="same", tokens=[1, 2]),
                            row("cpu:2", content="same", tokens=[1, 3])])
        self.assertTrue(out[0]["text_match"])
        self.assertFalse(out[0]["token_match"])
        self.assertIsNone(out[0]["first_char_diff"])
        self.assertEqual(out[0]["first_token_diff"], 1)

    def test_reordered_rows_pair_correctly(self):
        rows = [
            row("cpu:2", pid="a", content="A2", tokens=[7], client_ms=11),
            row("none:0", pid="b", content="B", tokens=[8], client_ms=200),
            row("cpu:2", pid="b", content="B", tokens=[8], client_ms=22),
            row("none:0", pid="a", content="A", tokens=[7], client_ms=100),
        ]
        out = {r["prompt_id"]: r for r in pair_results(rows)}
        self.assertEqual(out["a"]["base_client_ms"], 100)
        self.assertEqual(out["b"]["base_client_ms"], 200)
        self.assertFalse(out["a"]["text_match"])
        self.assertTrue(out["b"]["text_match"])

    def test_pairs_by_domain_repeat_state(self):
        rows = []
        for dom in ("code", "chat"):
            for rep in (0, 1):
                for st in ("cold", "warm"):
                    base = 1000 * rep + (100 if st == "warm" else 0) + (
                        7 if dom == "chat" else 0)
                    rows.append(row("none:0", domain=dom, repeat=rep, state=st,
                                    client_ms=base))
                    rows.append(row("cpu:6", domain=dom, repeat=rep, state=st,
                                    client_ms=1))
        out = pair_results(rows)
        self.assertEqual(len(out), 8)
        for r in out:
            exp = (1000 * r["repeat"] + (100 if r["state"] == "warm" else 0)
                   + (7 if r["domain"] == "chat" else 0))
            self.assertEqual(r["base_client_ms"], exp)

    def test_multiple_arms_one_output_each(self):
        out = pair_results([row(), row("cpu:2"), row("cpu:6"), row("ngram:4")])
        self.assertEqual(len(out), 3)
        self.assertEqual(len(by_arm(out, "cpu:6")), 1)

    def test_tokens_length_need_not_equal_predicted_n(self):
        out = pair_results([row(tokens=[1, 2, 3], predicted_n=5),
                            row("cpu:2", tokens=[1, 2, 3], predicted_n=9)])
        self.assertTrue(out[0]["token_match"])

    # ---- rejections ----
    def assertRejected(self, rows):
        with self.assertRaises(ValueError):
            pair_results(rows)

    def test_empty_input(self):
        self.assertRejected([])

    def test_duplicate_key(self):
        self.assertRejected([row(), row(), row("cpu:2")])
        self.assertRejected([row(), row("cpu:2"), row("cpu:2")])

    def test_missing_baseline(self):
        self.assertRejected([row("cpu:2")])

    def test_baseline_only(self):
        self.assertRejected([row()])

    def test_missing_arm_in_one_case(self):
        self.assertRejected([row(), row("cpu:2"), row("ngram:4"),
                             row(pid="p2"), row("cpu:2", pid="p2")])

    def test_unpaired_extra_case_with_baseline_only_arm_mismatch(self):
        self.assertRejected([row(), row("cpu:2"),
                             row(pid="p2"), row("cpu:6", pid="p2")])

    def test_missing_tokens(self):
        bad = row("cpu:2")
        del bad["tokens"]
        self.assertRejected([row(), bad])
        b = row()
        del b["tokens"]
        self.assertRejected([b, row("cpu:2")])

    def test_empty_tokens(self):
        self.assertRejected([row(), row("cpu:2", tokens=[])])
        self.assertRejected([row(tokens=[]), row("cpu:2")])

    def test_invalid_timings_and_counts(self):
        nan, inf = float("nan"), math.inf
        bads = [dict(prompt_ms=nan), dict(predicted_ms=nan), dict(client_ms=nan),
                dict(predicted_ms=inf), dict(client_ms=inf),
                dict(predicted_ms=0), dict(predicted_ms=-1),
                dict(prompt_ms=-1), dict(client_ms=-1),
                dict(predicted_ms=None), dict(client_ms="12"),
                dict(predicted_n=float("nan")), dict(predicted_n=-3),
                dict(predicted_n=None)]
        for bad in bads:
            with self.subTest(bad=bad):
                self.assertRejected([row(), row("cpu:2", **bad)])
                self.assertRejected([row(**bad), row("cpu:2")])

    def test_predicted_n_below_two(self):
        for n in (0, 1):
            with self.subTest(n=n):
                self.assertRejected([row(), row("cpu:2", predicted_n=n)])
                self.assertRejected([row(predicted_n=n), row("cpu:2")])

    def test_invalid_state_or_repeat(self):
        self.assertRejected([row(state="hot"), row("cpu:2", state="hot")])
        self.assertRejected([row(repeat="0"), row("cpu:2", repeat="0")])


if __name__ == "__main__":
    unittest.main()
