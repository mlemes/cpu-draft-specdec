import copy
import unittest

from data.fresh_guard import validate_splits

CUTOFF, AS_OF = "2026-01-01", "2026-06-01"


def words(tag, n=40):
    return " ".join(f"{tag}w{i}" for i in range(n))


def row(tag, domain="d1", published="2026-03-01", **kw):
    r = {
        "id": f"id-{tag}", "domain": domain, "group": f"group-{tag}",
        "published": published, "source": f"https://example.org/{tag}",
        "evidence": f"evidence {tag}", "prompt": f"prompt {tag} question",
        "material": words(tag),
    }
    r.update(kw)
    return r


def splits():
    train = [row("t1", "d1"), row("t2", "d2")]
    evals = [row("e1", "d1"), row("e2", "d2")]
    return train, evals


def check(train, evals, cutoff=CUTOFF, as_of=AS_OF):
    validate_splits(train, evals, cutoff=cutoff, as_of=as_of)


class FreshGuardTest(unittest.TestCase):
    def bad(self, train, evals, **kw):
        with self.assertRaises(ValueError):
            check(train, evals, **kw)

    def test_valid_passes_and_returns_none(self):
        train, evals = splits()
        before = copy.deepcopy((train, evals))
        self.assertIsNone(check(train, evals))
        self.assertEqual((train, evals), before)

    def test_empty_splits(self):
        train, evals = splits()
        self.bad([], evals)
        self.bad(train, [])

    def test_domain_sets_must_match(self):
        train, evals = splits()
        self.bad(train, evals[:1])
        self.bad(train[:1], evals)
        evals[1]["domain"] = "d3"
        self.bad(train, evals)

    def test_missing_or_blank_fields(self):
        for f in ["id", "domain", "group", "published", "source",
                  "evidence", "prompt", "material"]:
            for mode in ("missing", "empty", "blank", "nonstring"):
                with self.subTest(field=f, mode=mode):
                    train, evals = splits()
                    if mode == "missing":
                        del evals[0][f]
                    else:
                        evals[0][f] = {"empty": "", "blank": "  ", "nonstring": 5}[mode]
                    self.bad(train, evals)

    def test_source_must_be_absolute_https(self):
        for src in ["http://example.org/a", "example.org/a", "https://", "https:///x",
                    "/local/path", "ftp://example.org/a"]:
            with self.subTest(src=src):
                train, evals = splits()
                evals[0]["source"] = src
                self.bad(train, evals)

    def test_date_format(self):
        for d in ["2026-02-30", "2026-2-1", "20260301", " 2026-03-01", "2026-03-01 ",
                  "2026/03/01", "２０２６-０３-０１", "2026-13-01", "2026-03-01T00:00"]:
            with self.subTest(published=d):
                train, evals = splits()
                evals[0]["published"] = d
                self.bad(train, evals)
        for kw in ({"cutoff": "2026-1-1"}, {"as_of": "2026-02-30"}, {"as_of": "June 1"}):
            with self.subTest(**kw):
                self.bad(*splits(), **kw)

    def test_date_window(self):
        train, evals = splits()
        evals[0]["published"] = AS_OF  # upper bound inclusive
        check(train, evals)
        for d in [CUTOFF, "2025-12-31", "2026-06-02"]:
            for which in (0, 1):
                with self.subTest(published=d, split=which):
                    train, evals = splits()
                    (train, evals)[which][0]["published"] = d
                    self.bad(train, evals)

    def test_generated_response_in_train(self):
        train, evals = splits()
        train[0]["text"] = "input. Here IS the answer!"
        evals[1]["content"] = "Here is the answer"
        self.bad(train, evals)

    def test_distinct_case_sensitive_ids_and_paths(self):
        train, evals = splits()
        for name in ("id", "group", "source"):
            evals[0][name] = train[0][name].upper().replace("HTTPS:", "https:")
        check(train, evals)

    def test_duplicate_ids(self):
        train, evals = splits()
        train[1]["id"] = train[0]["id"]
        self.bad(train, evals)
        train, evals = splits()
        evals[1]["id"] = train[0]["id"]  # across splits and domains
        self.bad(train, evals)

    def test_shared_group_or_source_across_splits(self):
        for f, v in [("group", "shared"), ("source", "https://example.org/shared")]:
            with self.subTest(field=f):
                train, evals = splits()
                train[0][f] = v
                evals[1][f] = v  # different domains
                self.bad(train, evals)

    def test_normalized_equal_material_or_prompt(self):
        train, evals = splits()
        evals[1]["prompt"] = "  PROMPT—t1,  Question!! "
        self.bad(train, evals)
        train, evals = splits()
        evals[1]["material"] = train[0]["material"].upper().replace(" ", " \n")
        self.bad(train, evals)

    def test_nfkc_casefold_normalization(self):
        train, evals = splits()
        train[0]["prompt"] = "Straße ｆｕｌｌ width"
        evals[0]["prompt"] = "STRASSE full WIDTH"
        self.bad(train, evals)

    def test_empty_after_normalization(self):
        for f in ["prompt", "material", "group", "evidence"]:
            with self.subTest(field=f):
                train, evals = splits()
                evals[0][f] = "?! --"
                self.bad(train, evals)

    def test_eval_contained_in_train(self):
        for src_field in ["prompt", "material", "text"]:
            for tgt_field in ["prompt", "material"]:
                with self.subTest(train=src_field, eval=tgt_field):
                    train, evals = splits()
                    if tgt_field == "prompt":
                        needle = "unique needle phrase"
                        evals[0]["prompt"] = needle
                    else:
                        needle = words("n", 12)
                        evals[0]["material"] = needle
                    train[1][src_field] = f"intro words {needle.upper()} trailing words"
                    self.bad(train, evals)

    def test_containment_uses_token_boundaries(self):
        train, evals = splits()
        evals[0]["prompt"] = "cat"
        train[0]["prompt"] = "the concatenate category"
        train[1]["text"] = "scatter bobcat"
        check(train, evals)
        train[1]["text"] = "a cat sat"
        self.bad(train, evals)

    def test_train_text_validation(self):
        train, evals = splits()
        train[0]["text"] = "Q prompt t1 question A: fine answer"
        check(train, evals)
        for v in ["", "  ", "...", 7, None]:
            with self.subTest(text=v):
                train, evals = splits()
                train[0]["text"] = v
                self.bad(train, evals)

    def test_material_near_duplicates(self):
        train, evals = splits()
        base = words("t1").split()
        near = base[:]
        near[20] = "changed"
        evals[0]["material"] = " ".join(near)
        self.bad(train, evals)
        # cross-domain too
        train, evals = splits()
        evals[1]["material"] = " ".join(near)
        self.bad(train, evals)

    def test_material_dissimilar_allowed(self):
        train, evals = splits()
        base = words("t1").split()
        half = base[:]
        for i in range(0, 40, 3):  # heavy edits: well under 0.7
            half[i] = f"edit{i}"
        evals[0]["material"] = " ".join(half)
        check(train, evals)

    def test_short_materials_skip_near_duplicate_check(self):
        train, evals = splits()
        train[0]["material"] = "one two three four"
        evals[0]["material"] = "one two three four five"  # near but under 5 words / not equal
        check(train, evals)

    def test_prompts_not_subject_to_near_duplicate_check(self):
        train, evals = splits()
        base = [f"p{i}" for i in range(40)]
        train[0]["prompt"] = " ".join(base)
        near = base[:]
        near[20] = "changed"
        evals[0]["prompt"] = " ".join(near)
        check(train, evals)

    def test_duplicates_within_a_split_by_group_allowed(self):
        train, evals = splits()
        train[1]["group"] = train[0]["group"]
        check(train, evals)


if __name__ == "__main__":
    unittest.main()
