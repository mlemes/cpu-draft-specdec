import math
import random
import unittest

from train.sweep import candidates, random_control, shortlist

PROFILES = [("Q8_0", 1536), ("Q6_K", 2048), ("Q4_K_M", 3072)]


class CandidatesTest(unittest.TestCase):
    def test_count_unique_sorted(self):
        c = candidates()
        self.assertIsInstance(c, list)
        self.assertEqual(len(c), 270)
        self.assertEqual(len(set(c)), 270)
        self.assertEqual(c, sorted(c))

    def test_deterministic(self):
        self.assertEqual(candidates(), candidates())

    def test_tuple_shape_and_values(self):
        for t in candidates():
            self.assertIsInstance(t, tuple)
            self.assertEqual(len(t), 6)
            quant, width, budget, k, layers, router = t
            self.assertIn((quant, width), PROFILES)
            self.assertIn(budget, (10000, 100000, 1000000))
            self.assertIn(k, (1, 6, 12, 24))
            self.assertIn(layers, (1, 6, 12))

    def test_routers_by_specialists(self):
        for t in candidates():
            if t[3] == 1:
                self.assertEqual(t[5], "shared")
            else:
                self.assertIn(t[5], ("cluster", "neural", "domain"))

    def test_router_coverage(self):
        c = candidates()
        self.assertEqual(sum(1 for t in c if t[3] == 1), 27)
        for k in (6, 12, 24):
            for r in ("cluster", "neural", "domain"):
                self.assertEqual(sum(1 for t in c if t[3] == k and t[5] == r), 27)


class RandomControlTest(unittest.TestCase):
    A = {"p3": 0, "p1": 2, "p2": 1, "p10": 2, "p0": 5, "p5": 0}

    def test_histogram_keys_no_mutation(self):
        a = dict(self.A)
        out = random_control(a, seed=3)
        self.assertEqual(a, self.A)
        self.assertEqual(set(out), set(a))
        self.assertEqual(sorted(out.values()), sorted(a.values()))
        self.assertIsNot(out, a)

    def test_matches_reference_shuffle(self):
        ids = sorted(self.A)
        routes = [self.A[i] for i in ids]
        random.Random(7).shuffle(routes)
        self.assertEqual(random_control(self.A, seed=7), dict(zip(ids, routes)))

    def test_stable_regardless_of_input_order(self):
        rev = dict(reversed(list(self.A.items())))
        self.assertEqual(random_control(self.A, seed=5), random_control(rev, seed=5))

    def test_seed_repeatable_and_varies(self):
        a = {f"p{i:03d}": i for i in range(30)}
        self.assertEqual(random_control(a, seed=1), random_control(a, seed=1))
        outs = {tuple(sorted(random_control(a, seed=s).items())) for s in range(10)}
        self.assertGreater(len(outs), 1)

    def test_single_item(self):
        self.assertEqual(random_control({"a": 4}, seed=0), {"a": 4})

    def test_invalid(self):
        bad = [
            {},
            {"": 1},
            {"  ": 1},
            {"a": 1.0},
            {"a": "1"},
            {"a": True},
            {"a": -1},
            {"a": None},
        ]
        for b in bad:
            with self.subTest(b=b):
                with self.assertRaises(ValueError):
                    random_control(b, seed=0)


class ShortlistTest(unittest.TestCase):
    def setUp(self):
        self.c = candidates()

    def test_ordering(self):
        k = self.c[:5]
        scores = {
            k[0]: (0.5, 1.0),
            k[1]: (0.9, 2.0),
            k[2]: (0.9, 1.0),
            k[3]: (0.5, 1.0),
            k[4]: (0.1, 0.5),
        }
        self.assertEqual(shortlist(scores, 5), [k[2], k[1], k[0], k[3], k[4]])

    def test_lexicographic_tiebreak(self):
        k = self.c[10:14]
        scores = {x: (0.7, 3.0) for x in reversed(k)}
        self.assertEqual(shortlist(scores, 4), sorted(k))

    def test_up_to_n(self):
        k = self.c[:3]
        scores = {x: (0.2 * (i + 1), 1.0) for i, x in enumerate(k)}
        self.assertEqual(shortlist(scores, 2), [k[2], k[1]])
        self.assertEqual(len(shortlist(scores, 10)), 3)

    def test_bounds_accepted(self):
        k = self.c[:2]
        self.assertEqual(shortlist({k[0]: (0, 1), k[1]: (1, 1e-9)}, 2), [k[1], k[0]])

    def test_invalid(self):
        k = self.c[0]
        ok = {k: (0.5, 1.0)}
        unknown = ("Q8_0", 1536, 10000, 2, 1, "shared")
        bad = [
            ({}, 1),
            (ok, 0),
            (ok, -1),
            (ok, True),
            (ok, 1.0),
            (ok, "1"),
            ({unknown: (0.5, 1.0)}, 1),
            ({"x": (0.5, 1.0)}, 1),
            ({k: (-0.1, 1.0)}, 1),
            ({k: (1.1, 1.0)}, 1),
            ({k: (math.nan, 1.0)}, 1),
            ({k: (math.inf, 1.0)}, 1),
            ({k: (0.5, 0.0)}, 1),
            ({k: (0.5, -1.0)}, 1),
            ({k: (0.5, math.inf)}, 1),
            ({k: (0.5, math.nan)}, 1),
        ]
        for s, n in bad:
            with self.subTest(s=s, n=n):
                with self.assertRaises(ValueError):
                    shortlist(s, n)


if __name__ == "__main__":
    unittest.main()
