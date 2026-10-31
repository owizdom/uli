"""Offline unit tests of the M3 comparisons, on recorded fixtures.

No provider, no model, no network. Run with scripts/m3/test-m3.sh.
"""
import io
import json
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m3lib

FX = HERE / "fixtures"
X = FX / "xunit"
C = FX / "chat"


def rows(name):
    return m3lib.load_rows(C / name)


def run_cli(script, *args):
    return subprocess.run([sys.executable, "-I", str(HERE / script), *map(str, args)],
                          capture_output=True, text=True)


class A1(unittest.TestCase):
    def a1(self, patched, unpatched="unpatched"):
        return m3lib.compare_a1(m3lib.parse_xunit_dir(X / unpatched), m3lib.parse_xunit_dir(X / patched))

    def test_correct_fixtures_pass(self):
        self.assertEqual(self.a1("patched_good"), [])

    def test_missing_test_fails(self):
        self.assertTrue(any("missing from patched" in e for e in self.a1("patched_missing_test")))

    def test_changed_outcome_fails(self):
        self.assertTrue(any("outcome differs" in e for e in self.a1("patched_outcome_changed")))

    def test_stray_extra_test_fails(self):
        self.assertTrue(any("outside ULIResearchTests" in e for e in self.a1("patched_stray_extra")))

    def test_failing_research_test_fails(self):
        self.assertTrue(any("did not pass" in e for e in self.a1("patched_research_failing")))

    def test_skip_fails(self):
        self.assertTrue(any("skipped" in e for e in self.a1("patched_skipped")))
        self.assertTrue(any("unpatched run skipped" in e for e in self.a1("patched_good", "unpatched_skipped")))

    def test_patched_without_research_suite_fails(self):
        self.assertTrue(any("no test beyond" in e for e in self.a1("patched_no_research_suite")))

    def test_zero_tests_fails(self):
        errors = m3lib.compare_a1({}, {})
        self.assertTrue(any("executed 0 tests" in e for e in errors))
        self.assertTrue(any("executed 0 tests" in e for e in self.a1("empty")))

    def test_no_report_raises(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                m3lib.parse_xunit_dir(d)

    def test_worst_outcome_kept_across_reports(self):
        with tempfile.TemporaryDirectory() as d:
            for n, body in (("a.xml", '<testsuites><testcase classname="S" name="t"/></testsuites>'),
                            ("b.xml", '<testsuites><testcase classname="S" name="t"><failure/></testcase></testsuites>')):
                (Path(d) / n).write_text(body)
            self.assertEqual(m3lib.parse_xunit_dir(d), {"S::t": "failed"})

    def test_cli(self):
        ok = run_cli("check_a1.py", X / "unpatched", X / "patched_good")
        self.assertEqual((ok.returncode, ok.stdout.strip()), (0, "M3-A1: PASS (8 unpatched, 11 patched tests)"))
        bad = run_cli("check_a1.py", X / "unpatched", X / "patched_missing_test")
        self.assertEqual(bad.returncode, 1)
        self.assertIn("M3-A1: FAIL", bad.stdout)


class A2(unittest.TestCase):
    def test_identical_arms_pass(self):
        self.assertEqual(m3lib.compare_a2(rows("arm_base.json"), rows("arm_same.json"),
                                          (C / "stderr_attached.txt").read_text()), [])

    def test_token_difference_fails(self):
        errors = m3lib.compare_a2(rows("arm_base.json"), rows("arm_token_diff.json"),
                                  (C / "stderr_attached.txt").read_text())
        self.assertEqual(len(errors), 1)
        self.assertIn("row 7: logprobs tokens differ", errors[0])

    def test_content_difference_fails(self):
        errors = m3lib.compare_a2(rows("arm_base.json"), rows("arm_content_diff.json"),
                                  (C / "stderr_attached.txt").read_text())
        self.assertTrue(any("row 3: message.content differs" in e for e in errors))

    def test_missing_attached_marker_fails(self):
        errors = m3lib.compare_a2(rows("arm_base.json"), rows("arm_same.json"),
                                  (C / "stderr_not_attached.txt").read_text())
        self.assertTrue(any("uli-research: attached" in e for e in errors))

    def test_wrong_row_count_fails(self):
        errors = m3lib.compare_a2(rows("arm_base.json"), rows("arm_short.json"),
                                  (C / "stderr_attached.txt").read_text())
        self.assertTrue(any("expected 20 rows, got 19" in e for e in errors))

    def test_cli(self):
        ok = run_cli("check_a2.py", C / "arm_base.json", C / "arm_same.json", C / "stderr_attached.txt")
        self.assertEqual((ok.returncode, ok.stdout.strip()), (0, "M3-A2: PASS"))
        bad = run_cli("check_a2.py", C / "arm_base.json", C / "arm_token_diff.json", C / "stderr_attached.txt")
        self.assertEqual(bad.returncode, 1)


class L2(unittest.TestCase):
    def test_differing_answers_pass_and_are_counted(self):
        errors, n = m3lib.l2_differing(rows("adapter_differs.json"), rows("arm_base.json"))
        self.assertEqual((errors, n), ([], 4))

    def test_identical_answers_fail(self):
        errors, n = m3lib.l2_differing(rows("arm_same.json"), rows("arm_base.json"))
        self.assertEqual(n, 0)
        self.assertTrue(any("0 of 20" in e for e in errors))

    def test_short_input_fails(self):
        errors, _ = m3lib.l2_differing(rows("arm_short.json"), rows("arm_base.json"))
        self.assertTrue(errors)

    def test_cli(self):
        ok = run_cli("check_l2.py", C / "adapter_differs.json", C / "arm_base.json")
        self.assertEqual(ok.returncode, 0)
        self.assertIn("L2: 4 of 20 answers differ", ok.stdout)
        self.assertEqual(run_cli("check_l2.py", C / "arm_same.json", C / "arm_base.json").returncode, 1)


class P1(unittest.TestCase):
    def test_equal_prompt_tokens_pass(self):
        self.assertEqual(m3lib.compare_p1(rows("arm_base.json"), rows("p1_provider_same.json")), [])

    def test_one_difference_fails(self):
        errors = m3lib.compare_p1(rows("arm_base.json"), rows("p1_provider_off_by_one.json"))
        self.assertEqual(len(errors), 1)
        self.assertIn("row 11", errors[0])

    def test_cli(self):
        self.assertEqual(run_cli("check_p1.py", C / "arm_base.json", C / "p1_provider_same.json").returncode, 0)
        self.assertEqual(run_cli("check_p1.py", C / "arm_base.json", C / "p1_provider_off_by_one.json").returncode, 1)


class RequestBody(unittest.TestCase):
    def test_thinking_off(self):
        # uli trains with thinking off; a provider defaults Qwen3.5 to thinking (design 0006 10.13).
        self.assertIs(m3lib.request_body("m", "q")["enable_thinking"], False)


class Extract(unittest.TestCase):
    def test_good_response(self):
        self.assertEqual(m3lib.extract_row(m3lib.load_rows(C / "response_good.json")),
                         {"content": "card_arrival", "tokens": ["card", "_arrival"], "prompt_tokens": 57})

    def test_missing_logprobs_fails(self):
        with self.assertRaises(ValueError):
            m3lib.extract_row(m3lib.load_rows(C / "response_no_logprobs.json"))

    def test_missing_logprobs_allowed_for_p1(self):
        # uli-node answers without logprobs; P1 compares prompt_tokens only.
        row = m3lib.extract_row(m3lib.load_rows(C / "response_no_logprobs.json"), require_logprobs=False)
        self.assertEqual(row["tokens"], [])
        self.assertIsInstance(row["prompt_tokens"], int)

    def test_missing_usage_fails_without_logprobs_too(self):
        with self.assertRaises(ValueError):
            m3lib.extract_row(m3lib.load_rows(C / "response_no_usage.json"), require_logprobs=False)

    def test_missing_usage_fails(self):
        with self.assertRaises(ValueError):
            m3lib.extract_row(m3lib.load_rows(C / "response_no_usage.json"))


class Collect(unittest.TestCase):
    """The collector against a scripted opener: no socket is opened."""

    class Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def test_request_shape_and_rows(self):
        seen = []
        body = (C / "response_good.json").read_bytes()

        def opener(request, timeout):
            seen.append((request.full_url, json.loads(request.data)))
            return self.Resp(body)

        got = m3lib.collect("http://x:1/", "base", ["hello", "world"], opener=opener)
        self.assertEqual(len(got), 2)
        self.assertEqual(seen[0][0], "http://x:1/v1/chat/completions")
        self.assertEqual(seen[1][1], {"model": "base", "messages": [{"role": "user", "content": "world"}],
                                      "temperature": 0, "max_tokens": 64, "logprobs": True, "stream": False,
                                      "enable_thinking": False})

    def test_http_error_fails(self):
        def opener(request, timeout):
            raise urllib.error.HTTPError(request.full_url, 503, "busy", {}, None)
        with self.assertRaisesRegex(ValueError, "row 0: HTTP 503"):
            m3lib.collect("http://x", "base", ["a"], opener=opener)

    def test_missing_field_fails(self):
        body = (C / "response_no_logprobs.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "row 0"):
            m3lib.collect("http://x", "base", ["a"], opener=lambda r, timeout: self.Resp(body))

    def test_prompts_are_user_message_alone(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "h.jsonl"
            p.write_text("".join(json.dumps({"messages": [
                {"role": "system", "content": "S"}, {"role": "user", "content": f"u{i}"},
                {"role": "assistant", "content": "a"}]}) + "\n" for i in range(25)))
            self.assertEqual(m3lib.load_prompts(p), [f"u{i}" for i in range(20)])
            p.write_text(p.read_text().splitlines()[0] + "\n")
            with self.assertRaises(ValueError):
                m3lib.load_prompts(p)


if __name__ == "__main__":
    unittest.main()
