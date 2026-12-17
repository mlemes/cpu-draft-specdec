"""Black-box acceptance tests for measure.followup (pure Python, no execution)."""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from measure import followup


def routes(k, n_train=30, n_val=5):
    train = [r for r in range(k) for _ in range(n_train)]
    val = [r for r in range(k) for _ in range(n_val)]
    return train, val


class CoverageTests(unittest.TestCase):
    def test_success_returns_none(self):
        train, val = routes(3)
        self.assertIsNone(followup.coverage(train, val, 3))

    def test_exact_minima_pass_and_tuples_accepted(self):
        train, val = routes(2)
        self.assertIsNone(followup.coverage(tuple(train), tuple(val), 2))

    def test_train_one_below_minimum(self):
        train, val = routes(3)
        train.remove(1)
        with self.assertRaises(ValueError):
            followup.coverage(train, val, 3)

    def test_validation_one_below_minimum(self):
        train, val = routes(3)
        val.remove(2)
        with self.assertRaises(ValueError):
            followup.coverage(train, val, 3)

    def test_route_absent_everywhere(self):
        train, val = routes(2)
        with self.assertRaises(ValueError):
            followup.coverage(train, val, 3)

    def test_custom_minima(self):
        train, val = routes(2, 3, 2)
        self.assertIsNone(followup.coverage(train, val, 2, min_train=3, min_validation=2))
        with self.assertRaises(ValueError):
            followup.coverage(train, val, 2, min_train=4, min_validation=2)
        with self.assertRaises(ValueError):
            followup.coverage(train, val, 2, min_train=3, min_validation=3)

    def test_out_of_range_high(self):
        train, val = routes(2)
        with self.assertRaises(ValueError):
            followup.coverage(train + [2], val, 2)
        with self.assertRaises(ValueError):
            followup.coverage(train, val + [2], 2)

    def test_negative_route(self):
        train, val = routes(2)
        with self.assertRaises(ValueError):
            followup.coverage(train + [-1], val, 2)
        with self.assertRaises(ValueError):
            followup.coverage(train, val + [-1], 2)

    def test_bool_route_rejected(self):
        train, val = routes(2)
        with self.assertRaises(ValueError):
            followup.coverage(train + [True], val, 2)
        with self.assertRaises(ValueError):
            followup.coverage(train, val + [False], 2)

    def test_non_integer_routes_rejected(self):
        train, val = routes(2)
        for bad in (1.0, "1", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    followup.coverage(train + [bad], val, 2)

    def test_empty_inputs(self):
        with self.assertRaises(ValueError):
            followup.coverage([], [], 2)


class CompletionTests(unittest.TestCase):
    def test_capped_regardless_of_domain_or_content(self):
        self.assertEqual(followup.completion("json", '{"a": 1}', False), "capped")
        self.assertEqual(followup.completion("python", "def parse_record(): pass", False), "capped")
        self.assertEqual(followup.completion("prose", "x", False), "capped")
        self.assertEqual(followup.completion("json", "", False), "capped")

    def test_unscored_other_domains(self):
        for d in ("prose", "chat", "", "JSON", "Python"):
            with self.subTest(domain=d):
                self.assertEqual(followup.completion(d, "anything {", True), "unscored")

    def test_json_pass(self):
        for t in ('{"a": 1}', '{}', ' \n{"a": [1, 2.5, null, true], "b": {"c": "d"}}\n'):
            with self.subTest(t=t):
                self.assertEqual(followup.completion("json", t, True), "pass")

    def test_json_fail(self):
        bad = ['', '   ', '{', '{"a": 1,}', "{'a': 1}", '[1, 2]', '"s"', '1', 'null',
               '{"a": 1} {"b": 2}', '{"a": 1} trailing', 'prose {"a": 1}',
               '{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}']
        for t in bad:
            with self.subTest(t=t):
                self.assertEqual(followup.completion("json", t, True), "fail")

    def test_json_single_fence(self):
        self.assertEqual(followup.completion("json", '```json\n{"a": 1}\n```', True), "pass")
        self.assertEqual(followup.completion("json", '```\n{"a": 1}\n```\n', True), "pass")

    def test_json_fence_with_bad_content_or_unclosed(self):
        self.assertEqual(followup.completion("json", '```json\n{"a": \n```', True), "fail")
        self.assertEqual(followup.completion("json", '```json\n{"a": 1}', True), "fail")
        self.assertEqual(followup.completion("json", '```json\n[1]\n```', True), "fail")

    def test_json_two_fences_fail(self):
        t = '```json\n{"a": 1}\n```\n```json\n{"b": 2}\n```'
        self.assertEqual(followup.completion("json", t, True), "fail")

    def test_python_pass(self):
        self.assertEqual(followup.completion("python", "def parse_record(x):\n    return x\n", True), "pass")
        self.assertEqual(followup.completion("python", "import os\n\ndef helper(): pass\n\ndef parse_record(): pass\n", True), "pass")
        self.assertEqual(followup.completion("python", "async def parse_record(): pass\n", True), "pass")

    def test_python_fail(self):
        bad = ['', 'def parse_record(:\n', 'def other(): pass\n', 'x = 1\n',
               'class A:\n    def parse_record(self): pass\n',
               'def f():\n    def parse_record(): pass\n',
               'parse_record = lambda: 1\n',
               'if True:\n    def parse_record(): pass\n']
        for t in bad:
            with self.subTest(t=t):
                self.assertEqual(followup.completion("python", t, True), "fail")

    def test_python_single_fence(self):
        body = "def parse_record():\n    pass\n"
        self.assertEqual(followup.completion("python", "```python\n" + body + "```", True), "pass")
        self.assertEqual(followup.completion("python", "```\n" + body + "```\n", True), "pass")
        self.assertEqual(followup.completion("python", "```python\ndef other(): pass\n```", True), "fail")
        self.assertEqual(followup.completion("python", "```python\n" + body, True), "fail")

    def test_python_two_fences_fail(self):
        t = "```python\ndef parse_record(): pass\n```\n```python\nx = 1\n```"
        self.assertEqual(followup.completion("python", t, True), "fail")

    def test_python_never_executes(self):
        marker = pathlib.Path(__file__).with_name("_followup_executed_marker")
        self.addCleanup(lambda: marker.exists() and marker.unlink())
        code = ("open(%r, 'w').write('x')\n"
                "def parse_record(): pass\n" % str(marker))
        self.assertEqual(followup.completion("python", code, True), "pass")
        self.assertFalse(marker.exists())

    def test_embedded_backticks(self):
        self.assertEqual(followup.completion("json", '{"s":"```"}', True), "pass")

    def test_json_nesting_does_not_crash(self):
        t = "[" * 100000 + "]" * 100000
        self.assertIn(followup.completion("json", t, True), ("fail",))


class OutcomeTests(unittest.TestCase):
    def test_prefix_end_is_a_difference(self):
        self.assertEqual(followup.first_difference([2], [2, 3]), 1)
        self.assertEqual(followup.first_difference([3], [2]), 0)
        self.assertIsNone(followup.first_difference([2], [2]))

    def test_json_checks_values_types_and_keys(self):
        source = "ev | noon | region | magnitude 1 | depth 10 km"
        answer = '{"id":"ev","time_utc":"noon","location":"region","magnitude":1,"depth_km":10}'
        self.assertEqual(followup.score("json", source, answer, True), "fields_match")
        for bad in (answer.replace("noon","pm"), answer.replace(":1,",":true,"),
                    answer.replace("{",'{"id":"ev",'), "{}"):
            self.assertEqual(followup.score("json", source, bad, True), "fail")
        self.assertEqual(followup.score("json", source, answer, False), "capped")

    def test_fixture_and_wrong_signature_are_rejected(self):
        fn = "def parse_record(line): return {}"
        self.assertEqual(followup.score("python", "sample", fn, True), "signature_only")
        for bad in ("sample = 1\n"+fn, fn+" # sample", fn.replace("line","x")):
            self.assertEqual(followup.score("python", "sample", bad, True), "fail")


if __name__ == "__main__":
    unittest.main()
