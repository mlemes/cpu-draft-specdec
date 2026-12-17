import random
import unittest

from train.prompt_router import PromptRouter

COOK = ["bake bread flour oven", "oven roast chicken recipe", "flour sugar butter cake bake",
        "recipe for roast potatoes oven", "butter sugar cookies bake"]
SPACE = ["rocket orbit planet launch", "planet moon orbit telescope", "telescope galaxy star planet",
         "launch rocket satellite orbit", "star galaxy telescope nebula"]
CODE = ["python function return class", "class method python import", "import module function python code",
        "compile code function error", "debug error code compile python"]
TRAIN = COOK + SPACE + CODE


def groups(routes, n=5):
    return [set(routes[i:i + n]) for i in range(0, len(routes), n)]


class PromptRouterTest(unittest.TestCase):
    def fit(self, prompts=TRAIN, k=3, seed=1234):
        return PromptRouter.fit(prompts, k, seed=seed)

    def test_separable_topics(self):
        r = self.fit()
        out = r.predict(TRAIN)
        self.assertEqual(len(out), len(TRAIN))
        g = groups(out)
        for s in g:
            self.assertEqual(len(s), 1)
        self.assertEqual(len(set().union(*g)), 3)
        self.assertEqual(r.predict(["bake a cake with flour", "orbit the planet", "python code error"]),
                         [out[0], out[5], out[10]])

    def test_output_contract(self):
        out = self.fit().predict(["bake", "x y", "planet orbit"])
        self.assertIsInstance(out, list)
        self.assertEqual(len(out), 3)
        for v in out:
            self.assertIsInstance(v, int)
            self.assertTrue(0 <= v < 3)
        self.assertEqual(self.fit().predict([]), [])

    def test_overlapping_vocabulary(self):
        a = ["the cat sat on the mat", "the cat sat on the rug", "a cat sat on the mat today"]
        b = ["the stock market fell on the news", "the stock market rose on the news",
             "a stock market fell on the day"]
        out = self.fit(a + b, 2).predict(a + b)
        self.assertEqual(len(set(out[:3])), 1)
        self.assertEqual(len(set(out[3:])), 1)
        self.assertNotEqual(out[0], out[3])

    def test_case_and_unicode_words(self):
        r = self.fit(["Café ÉCOLE Straße", "cafe", "CAFÉ école STRASSE", "Rocket ORBIT", "rocket orbit!"], 2)
        out = r.predict(["café", "ÉCOLE", "ROCKET", "Orbit."])
        self.assertEqual(out[0], out[1])
        self.assertEqual(out[2], out[3])
        self.assertNotEqual(out[0], out[2])
        self.assertEqual(r.predict(["Straße"]), r.predict(["STRASSE"]))

    def test_oov_defaults_to_zero(self):
        r = self.fit()
        self.assertEqual(r.predict(["zzzz qqqq", "", "   ", "!!! ???"]), [0, 0, 0, 0])

    def test_oov_words_ignored_in_mixed_prompt(self):
        r = self.fit()
        self.assertEqual(r.predict(["zzzz rocket orbit qqqq"]), r.predict(["rocket orbit"]))

    def test_k1(self):
        r = self.fit(TRAIN, 1)
        self.assertEqual(r.predict(TRAIN + ["unseen"]), [0] * (len(TRAIN) + 1))

    def test_k_equals_distinct_vectors(self):
        docs = ["alpha", "beta", "gamma", "delta"]
        out = self.fit(docs + ["alpha", "BETA!"], 4).predict(docs)
        self.assertEqual(sorted(out), [0, 1, 2, 3])

    def test_k_too_large(self):
        with self.assertRaises(ValueError):
            self.fit(["alpha", "beta", "alpha"], 3)
        with self.assertRaises(ValueError):
            self.fit(["alpha beta", "beta alpha"], 2)
        with self.assertRaises(ValueError):
            self.fit(TRAIN, len(TRAIN) + 1)

    def test_invalid_k(self):
        for k in (0, -1):
            with self.assertRaises(ValueError):
                self.fit(TRAIN, k)

    def test_invalid_training(self):
        for bad in ([], ["alpha", ""], ["alpha", "   "], ["alpha", "!!! ..."], ["", " "]):
            with self.assertRaises(ValueError):
                self.fit(bad, 1)

    def test_all_routes_used_every_seed(self):
        for seed in range(10):
            out = self.fit(TRAIN, 5, seed).predict(TRAIN)
            self.assertEqual(set(out), set(range(5)))

    def test_deterministic_for_seed(self):
        for seed in (0, 1, 7, 1234):
            self.assertEqual(self.fit(TRAIN, 4, seed).predict(TRAIN), self.fit(TRAIN, 4, seed).predict(TRAIN))
        self.assertEqual(PromptRouter.fit(TRAIN, 3).predict(TRAIN), self.fit().predict(TRAIN))

    def test_order_and_batch_invariance(self):
        r = self.fit()
        q = TRAIN + ["unseen", "bake planet python", "oven oven oven"]
        base = dict(zip(range(len(q)), r.predict(q)))
        idx = list(range(len(q)))
        random.Random(5).shuffle(idx)
        shuffled = r.predict([q[i] for i in idx])
        self.assertEqual({i: v for i, v in zip(idx, shuffled)}, base)
        single = [r.predict([p])[0] for p in q]
        self.assertEqual(single, [base[i] for i in range(len(q))])
        self.assertEqual(r.predict(q[:4]) + r.predict(q[4:]), [base[i] for i in range(len(q))])

    def test_training_order_invariance_of_partition(self):
        perm = TRAIN[::-1]
        a = self.fit(TRAIN).predict(TRAIN)
        b = self.fit(perm).predict(TRAIN)
        same = lambda x, y: all((x[i] == x[j]) == (y[i] == y[j])
                                for i in range(len(x)) for j in range(len(x)))
        self.assertTrue(same(a, b))

    def test_idf_uses_training_df_only(self):
        r = self.fit()
        before = r.predict(["bake planet"])
        r.predict(["bake planet bake planet zzz"] * 20)
        self.assertEqual(r.predict(["bake planet"]), before)

    def test_fit_does_not_mutate_input(self):
        data = list(TRAIN)
        self.fit(data)
        self.assertEqual(data, TRAIN)


if __name__ == "__main__":
    unittest.main()
