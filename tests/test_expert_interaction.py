"""Black-box tests for src/measure/expert_interaction.py."""

from __future__ import annotations

import unittest

from measure.expert_interaction import agreement_contrast
from measure.stats import bootstrap_ci

IDS = ["p10", "p2", "p1"]  # lexicographic: p1, p10, p2
Q4S = {"p10": 0.50, "p2": 0.60, "p1": 0.40}
Q4R = {"p10": 0.60, "p2": 0.70, "p1": 0.80}
Q8S = {"p10": 0.70, "p2": 0.50, "p1": 0.90}
Q8R = {"p10": 0.75, "p2": 0.90, "p1": 0.95}


def expected():
    order = sorted(IDS)
    g4 = [100 * (Q4R[i] - Q4S[i]) for i in order]
    g8 = [100 * (Q8R[i] - Q8S[i]) for i in order]
    inter = [a - b for a, b in zip(g4, g8)]
    return bootstrap_ci(g4), bootstrap_ci(g8), bootstrap_ci(inter)


def call(**over):
    args = dict(q4_shared=Q4S, q4_routed=Q4R, q8_shared=Q8S, q8_routed=Q8R)
    args.update(over)
    return agreement_contrast(**args)


class AgreementContrastTest(unittest.TestCase):
    def assert_ci(self, got, want):
        self.assertEqual(len(got), 3)
        for g, w in zip(got, want):
            self.assertAlmostEqual(g, w, places=9)

    def test_values_and_keys(self):
        r = call()
        self.assertEqual(
            set(r), {"q4_gain_pp", "q8_gain_pp", "interaction_pp"})
        e4, e8, ei = expected()
        self.assert_ci(r["q4_gain_pp"], e4)
        self.assert_ci(r["q8_gain_pp"], e8)
        self.assert_ci(r["interaction_pp"], ei)

    def test_means_are_percentage_points(self):
        r = call()
        self.assertAlmostEqual(r["q4_gain_pp"][0], 100 * (0.1 + 0.1 + 0.4) / 3)
        self.assertAlmostEqual(r["q8_gain_pp"][0], 100 * (0.05 + 0.4 + 0.05) / 3)

    def test_interaction_is_per_prompt_difference(self):
        r = call()
        e4, e8, _ = expected()
        self.assertAlmostEqual(
            r["interaction_pp"][0], e4[0] - e8[0], places=9)
        # CI must come from per-ID differences, not combined endpoints.
        self.assert_ci(r["interaction_pp"], expected()[2])

    def test_insertion_order_does_not_matter(self):
        rev = lambda d: dict(reversed(list(d.items())))
        r = call(q4_shared=rev(Q4S), q4_routed=Q4R, q8_shared=rev(Q8S),
                 q8_routed=rev(Q8R))
        self.assert_ci(r["interaction_pp"], expected()[2])
        self.assert_ci(r["q4_gain_pp"], expected()[0])

    def test_misordered_pairs_use_ids_not_positions(self):
        shuffled = {"p2": Q4R["p2"], "p1": Q4R["p1"], "p10": Q4R["p10"]}
        r = call(q4_routed=shuffled)
        self.assert_ci(r["q4_gain_pp"], expected()[0])

    def test_negative_gain(self):
        r = call(q4_routed={k: v - 0.1 for k, v in Q4S.items()})
        self.assertAlmostEqual(r["q4_gain_pp"][0], -10.0)

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            agreement_contrast({}, {}, {}, {})

    def test_unpaired_ids_rejected(self):
        extra = dict(Q4R, p3=0.5)
        with self.assertRaises(ValueError):
            call(q4_routed=extra)
        missing = {k: v for k, v in Q8S.items() if k != "p1"}
        with self.assertRaises(ValueError):
            call(q8_shared=missing)
        renamed = {("x" if k == "p1" else k): v for k, v in Q8R.items()}
        with self.assertRaises(ValueError):
            call(q8_routed=renamed)

    def test_invalid_values_rejected(self):
        bad = [10**400, True, False, "0.5", None, float("nan"), float("inf"),
               -float("inf"), -0.01, 1.01]
        for b in bad:
            for name in ("q4_shared", "q4_routed", "q8_shared", "q8_routed"):
                m = dict(globals()[{"q4_shared": "Q4S", "q4_routed": "Q4R",
                                    "q8_shared": "Q8S",
                                    "q8_routed": "Q8R"}[name]])
                m["p1"] = b
                with self.subTest(value=b, arg=name):
                    with self.assertRaises(ValueError):
                        call(**{name: m})

    def test_real_values(self):
        from decimal import Decimal
        from fractions import Fraction
        x = {"a": Fraction(1, 2)}
        y = {"a": Decimal("0.75")}
        self.assertEqual(agreement_contrast(x, y, x, x)["interaction_pp"][0], 25)

    def test_bounds_inclusive(self):
        s = {"a": 0.0, "b": 1.0}
        r = agreement_contrast(s, {"a": 1.0, "b": 1.0}, s, s)
        self.assertAlmostEqual(r["q4_gain_pp"][0], 50.0)
        self.assertAlmostEqual(r["q8_gain_pp"][0], 0.0)

    def test_single_id(self):
        r = agreement_contrast({"a": 0.5}, {"a": 0.6}, {"a": 0.5}, {"a": 0.5})
        self.assertAlmostEqual(r["interaction_pp"][0], 10.0)

    def test_inputs_not_mutated(self):
        before = dict(Q4S)
        call()
        self.assertEqual(Q4S, before)


if __name__ == "__main__":
    unittest.main()
