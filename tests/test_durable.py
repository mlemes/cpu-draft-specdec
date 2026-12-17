"""Black-box tests for measure.durable (synthetic temporary fixtures only)."""
import os
import pathlib
import tempfile
import unittest
from unittest import mock

from measure import durable


class TmpCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.dir = pathlib.Path(self._td.name)

    def names(self):
        return sorted(p.name for p in self.dir.iterdir())


class AtomicBinaryTests(TmpCase):
    def test_creates_new_target(self):
        t = self.dir / "a.bin"
        with durable.atomic_binary(t) as f:
            f.write(b"hello")
        self.assertEqual(t.read_bytes(), b"hello")
        self.assertEqual(self.names(), ["a.bin"])

    def test_replaces_existing(self):
        t = self.dir / "a.bin"
        t.write_bytes(b"old")
        with durable.atomic_binary(t) as f:
            f.write(b"new")
        self.assertEqual(t.read_bytes(), b"new")
        self.assertEqual(self.names(), ["a.bin"])

    def test_temp_is_unique_sibling_during_write(self):
        t = self.dir / "a.bin"
        t.write_bytes(b"old")
        with durable.atomic_binary(t) as f:
            f.write(b"partial")
            others = [p for p in self.dir.iterdir() if p.name != "a.bin"]
            self.assertEqual(len(others), 1)
            self.assertEqual(t.read_bytes(), b"old")
        self.assertEqual(self.names(), ["a.bin"])

    def test_concurrent_temps_distinct(self):
        t = self.dir / "a.bin"
        with durable.atomic_binary(t) as f1, durable.atomic_binary(t) as f2:
            self.assertNotEqual(f1.name, f2.name)
            f1.write(b"1")
            f2.write(b"2")
        self.assertIn(t.read_bytes(), (b"1", b"2"))
        self.assertEqual(self.names(), ["a.bin"])

    def test_failure_preserves_old_and_cleans(self):
        t = self.dir / "a.bin"
        t.write_bytes(b"old")
        with self.assertRaises(RuntimeError):
            with durable.atomic_binary(t) as f:
                f.write(b"partial")
                raise RuntimeError("boom")
        self.assertEqual(t.read_bytes(), b"old")
        self.assertEqual(self.names(), ["a.bin"])

    def test_failure_no_target_created(self):
        t = self.dir / "a.bin"
        with self.assertRaises(KeyError):
            with durable.atomic_binary(t) as f:
                f.write(b"x")
                raise KeyError("k")
        self.assertEqual(self.names(), [])

    def test_missing_parent_not_created(self):
        t = self.dir / "missing" / "a.bin"
        with self.assertRaises(OSError):
            with durable.atomic_binary(t) as f:
                f.write(b"x")
        self.assertFalse((self.dir / "missing").exists())

    def test_fsync_file_before_replace_and_dir_after(self):
        t = self.dir / "a.bin"
        events = []
        real_replace = os.replace
        real_fsync = os.fsync

        def rep(a, b):
            events.append("replace")
            return real_replace(a, b)

        def fs(fd):
            events.append("fsync")
            return real_fsync(fd)

        with mock.patch("os.replace", rep), mock.patch("os.fsync", fs):
            with durable.atomic_binary(t) as f:
                f.write(b"data")
        self.assertIn("replace", events)
        i = events.index("replace")
        self.assertIn("fsync", events[:i])
        self.assertIn("fsync", events[i + 1:])
        self.assertEqual(t.read_bytes(), b"data")

    def test_no_replace_on_failure(self):
        t = self.dir / "a.bin"
        with mock.patch("os.replace") as rep:
            with self.assertRaises(ValueError):
                with durable.atomic_binary(t) as f:
                    f.write(b"x")
                    raise ValueError
        rep.assert_not_called()


class SyncTests(TmpCase):
    def test_sync_dir_fsyncs_directory(self):
        with mock.patch("os.fsync") as fs:
            durable.sync_dir(self.dir)
        self.assertEqual(fs.call_count, 1)

    def test_sync_dir_real(self):
        durable.sync_dir(self.dir)

    def test_sync_file_flushes_then_fsyncs(self):
        p = self.dir / "f"
        with open(p, "wb") as f:
            f.write(b"abc")
            durable.sync_file(f)
            self.assertEqual(p.read_bytes(), b"abc")

    def test_sync_file_order(self):
        calls = []
        stream = mock.Mock()
        stream.fileno.return_value = 99
        stream.flush.side_effect = lambda: calls.append("flush")
        with mock.patch("os.fsync", lambda fd: calls.append(("fsync", fd))):
            durable.sync_file(stream)
        self.assertEqual(calls, ["flush", ("fsync", 99)])


class RecoverJsonlTests(TmpCase):
    def path(self):
        return self.dir / "log.jsonl"

    def test_missing_returns_empty_without_creating(self):
        self.assertEqual(durable.recover_jsonl(self.path()), [])
        self.assertEqual(self.names(), [])

    def test_empty_file(self):
        p = self.path()
        p.write_bytes(b"")
        self.assertEqual(durable.recover_jsonl(p), [])
        self.assertEqual(self.names(), ["log.jsonl"])

    def test_clean_file_unchanged(self):
        p = self.path()
        data = b'{"a": 1}\n{"b": [2]}\n'
        p.write_bytes(data)
        self.assertEqual(durable.recover_jsonl(p), [{"a": 1}, {"b": [2]}])
        self.assertEqual(p.read_bytes(), data)
        self.assertEqual(self.names(), ["log.jsonl"])

    def test_torn_invalid_fragment_archived_and_trimmed(self):
        p = self.path()
        p.write_bytes(b'{"a": 1}\n{"b": ')
        self.assertEqual(durable.recover_jsonl(p), [{"a": 1}])
        self.assertEqual(p.read_bytes(), b'{"a": 1}\n')
        self.assertEqual((self.dir / "log.jsonl.torn").read_bytes(), b'{"b": ')

    def test_valid_json_without_newline_is_still_torn(self):
        p = self.path()
        p.write_bytes(b'{"a": 1}\n{"b": 2}')
        self.assertEqual(durable.recover_jsonl(p), [{"a": 1}])
        self.assertEqual(p.read_bytes(), b'{"a": 1}\n')
        self.assertEqual((self.dir / "log.jsonl.torn").read_bytes(), b'{"b": 2}')

    def test_only_fragment(self):
        p = self.path()
        p.write_bytes(b'{"a": 1}')
        self.assertEqual(durable.recover_jsonl(p), [])
        self.assertEqual(p.read_bytes(), b"")
        self.assertEqual((self.dir / "log.jsonl.torn").read_bytes(), b'{"a": 1}')

    def test_existing_torn_preserved_new_unique(self):
        p = self.path()
        old = self.dir / "log.jsonl.torn"
        old.write_bytes(b"OLD")
        p.write_bytes(b'{"a": 1}\nfrag')
        durable.recover_jsonl(p)
        self.assertEqual(old.read_bytes(), b"OLD")
        extra = [n for n in self.names() if n not in ("log.jsonl", "log.jsonl.torn")]
        self.assertEqual(len(extra), 1)
        self.assertEqual((self.dir / extra[0]).read_bytes(), b"frag")
        self.assertEqual(p.read_bytes(), b'{"a": 1}\n')

    def test_repeated_recoveries_keep_all_fragments(self):
        p = self.path()
        frags = set()
        for i in range(3):
            frag = ("f%d" % i).encode()
            frags.add(frag)
            p.write_bytes(b'{"a": 1}\n' + frag)
            durable.recover_jsonl(p)
        found = {q.read_bytes() for q in self.dir.iterdir() if q.name != "log.jsonl"}
        self.assertEqual(found, frags)

    def test_fsync_after_trim(self):
        p = self.path()
        p.write_bytes(b'{"a": 1}\nfrag')
        with mock.patch("os.fsync") as fs:
            durable.recover_jsonl(p)
        self.assertTrue(fs.called)

    def _assert_raises_untouched(self, data):
        p = self.path()
        p.write_bytes(data)
        before = sorted(self.names())
        with self.assertRaises(ValueError):
            durable.recover_jsonl(p)
        self.assertEqual(p.read_bytes(), data)
        self.assertEqual(self.names(), before)

    def test_malformed_terminated_middle(self):
        self._assert_raises_untouched(b'{"a": 1}\n{bad}\n{"b": 2}\n')

    def test_malformed_terminated_last(self):
        self._assert_raises_untouched(b'{"a": 1}\n{bad}\n')

    def test_blank_line(self):
        self._assert_raises_untouched(b'{"a": 1}\n\n{"b": 2}\n')

    def test_only_newline(self):
        self._assert_raises_untouched(b"\n")

    def test_nonfinite_number(self):
        self._assert_raises_untouched(b'{"x":NaN}\n')

    def test_non_dict(self):
        for d in (b"[1]\n", b"1\n", b'"s"\n', b"null\n", b"true\n"):
            with self.subTest(d=d):
                self._assert_raises_untouched(d)

    def test_invalid_utf8(self):
        self._assert_raises_untouched(b'{"a": "\xff"}\n')

    def test_truncated_utf8_tail_is_preserved(self):
        p = self.path()
        fragment = bytes([0xe2, 0x82])
        p.write_bytes(fragment)
        self.assertEqual(durable.recover_jsonl(p), [])
        self.assertEqual((self.dir / "log.jsonl.torn").read_bytes(), fragment)

    def test_bad_terminated_record_with_torn_tail_not_repaired(self):
        self._assert_raises_untouched(b'{bad}\n{"a": 1}\nfrag')

    def test_crlf_not_accepted_silently_modified(self):
        p = self.path()
        data = b'{"a": 1}\r\n'
        p.write_bytes(data)
        try:
            durable.recover_jsonl(p)
        except ValueError:
            pass
        self.assertEqual(p.read_bytes(), data)


if __name__ == "__main__":
    unittest.main()
