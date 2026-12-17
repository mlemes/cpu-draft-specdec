import math
import unittest

from train.joint_router import JointRouter
from train.prompt_router import PromptRouter

W = [[0, 1, 0], [2, 0, 0], [0, 0, 3]]
B = [0, 0, 0.5]
ZERO = [[0] * 3 for _ in range(3)]


def base():
    return PromptRouter({"a": 1.0, "b": 1.0, "c": 1.0},
                        [{"a": 1.0}, {"b": 1.0}, {"c": 1.0}])


class JointRouterTest(unittest.TestCase):
    def test_scores_follow_center_order(self):
        r = JointRouter(base(), W, B)
        self.assertEqual(r.scores("a"), [1.0, 0.0, 0.0])
        s = r.scores("B c")
        h = math.sqrt(0.5)
        for got, want in zip(s, [0.0, h, h]):
            self.assertAlmostEqual(got, want)
        self.assertEqual(r.scores("zzz"), [0.0, 0.0, 0.0])

    def test_predict_uses_weight_orientation_and_bias(self):
        r = JointRouter(base(), W, B)
        # a -> [0,2,.5]; b -> [1,0,.5]; c -> [0,0,3.5]
        self.assertEqual(r.predict(["a", "b", "c"]), [1, 0, 2])

    def test_bias_can_override_scores(self):
        r = JointRouter(base(), ZERO, [0, 5, 0])
        self.assertEqual(r.predict(["a", "c"]), [1, 1])

    def test_ties_take_lowest_index(self):
        r = JointRouter(base(), ZERO, [1, 1, 0])
        self.assertEqual(r.predict(["a", "zzz"]), [0, 0])
        r = JointRouter(base(), ZERO, [0, 1, 1])
        self.assertEqual(r.predict(["a"]), [1])

    def test_returns_plain_ints_and_empty_batch(self):
        r = JointRouter(base(), W, B)
        self.assertEqual(r.predict([]), [])
        self.assertIs(type(r.predict(["a"])[0]), int)

    def test_overflow_does_not_silently_choose_a_route(self):
        with self.assertRaises(ValueError):
            JointRouter(base(), W, [10**400, 0, 0])
        router = JointRouter(base(), [[1e308, 0, 0], *W[1:]], [1e308, 0, 0])
        with self.assertRaises(ValueError):
            router.predict(["a"])

    def test_bad_parameters_raise(self):
        bad_w = [
            W[:2],
            [row[:2] for row in W],
            [[0, 1], [2, 0], [0, 0]],
            [[0, 1, 0], [2, 0, 0], [0, 0, math.nan]],
            [[0, 1, 0], [2, math.inf, 0], [0, 0, 3]],
            [[0, 1, 0], [2, 0, 0], [0, 0, "3"]],
            [[0, 1, 0], [2, 0, 0], [0, 0, True]],
            [[0, 1, 0], [2, 0, 0], [0, 0, None]],
            [[0, 1, 0], [2, 0, 0], [0, 0, 1j]],
            "abc",
        ]
        for w in bad_w:
            with self.subTest(weight=w), self.assertRaises(ValueError):
                JointRouter(base(), w, B)
        bad_b = [[0, 0], [0, 0, 0, 0], [0, 0, -math.inf], [0, 0, math.nan],
                 [0, 0, "1"], [0, False, 0], [0, 0, 1j], None]
        for b in bad_b:
            with self.subTest(bias=b), self.assertRaises(ValueError):
                JointRouter(base(), W, b)


if __name__ == "__main__":
    unittest.main()
