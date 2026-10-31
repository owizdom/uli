"""Offline unit tests of the M3-A3..A7 pass rules (design 0006 section 10.13).

No provider, no model, no network. Fixtures under fixtures/e2e/.
Hub job field names are those of hub/jobs/jobs.go: state, progress.updates,
totals.updates, losses.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_e2e
import ttft

E2E = HERE / "fixtures" / "e2e"
CHAT = HERE / "fixtures" / "chat"


def run_cli(*args):
    return subprocess.run([sys.executable, "-I", str(HERE / "check_e2e.py"), *map(str, args)],
                          capture_output=True, text=True)


def chunk(content=None, role=None):
    delta = {}
    if role is not None:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    return "data: " + json.dumps({"choices": [{"index": 0, "delta": delta}]})


def arm(ttfts, status=200):
    return [{"status": status, "ttft": t} for t in ttfts]


def series(base, n=120):
    return [base + i * 0.001 for i in range(n)]


class Ttft(unittest.TestCase):
    def test_request_body_streams_with_thinking_off(self):
        body = ttft.request_body("m", "q")
        self.assertIs(body["enable_thinking"], False)
        self.assertIs(body["stream"], True)
        self.assertEqual(body["max_tokens"], 16)

    def test_first_content_chunk(self):
        events = [(10.5, chunk(role="assistant")), (11.25, chunk("Hi")), (11.5, chunk("!"))]
        self.assertAlmostEqual(ttft.ttft_from_events(10.0, events), 1.25)

    def test_role_only_and_empty_content_ignored(self):
        events = [(1.0, chunk(role="assistant")), (2.0, chunk("")), (3.0, chunk("x"))]
        self.assertAlmostEqual(ttft.ttft_from_events(0.0, events), 3.0)

    def test_done_comment_blank_ignored(self):
        events = [(1.0, ""), (2.0, ": keep-alive"), (3.0, "data: [DONE]")]
        self.assertIsNone(ttft.ttft_from_events(0.0, events))

    def test_none_when_no_content(self):
        self.assertIsNone(ttft.ttft_from_events(0.0, []))
        self.assertIsNone(ttft.ttft_from_events(0.0, [(1.0, chunk(role="assistant")), (2.0, "data: [DONE]")]))

    def test_chunk_without_choices_ignored(self):
        events = [(1.0, 'data: {"usage": {}}'), (2.0, 'data: {"choices": []}'), (4.0, chunk("a"))]
        self.assertAlmostEqual(ttft.ttft_from_events(0.0, events), 4.0)


class P99(unittest.TestCase):
    def test_nearest_rank_120(self):
        # ceil(0.99*120) = 119th smallest
        self.assertEqual(check_e2e.p99(list(range(1, 121))), 119)

    def test_nearest_rank_100_and_unsorted(self):
        self.assertEqual(check_e2e.p99(list(range(100, 0, -1))), 99)

    def test_single_value(self):
        self.assertEqual(check_e2e.p99([4.5]), 4.5)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            check_e2e.p99([])


def good_job(**over):
    job = {"state": "succeeded", "totals": {"microSteps": 160, "updates": 40},
           "progress": {"microSteps": 160, "updates": 40}, "losses": [1.0] * 40}
    job.update(over)
    return job


class A3(unittest.TestCase):
    OK_LOG = "uli-research: attached\nslot retired\n"

    def test_good_passes(self):
        self.assertEqual(check_e2e.compare_a3(good_job(), self.OK_LOG), [])

    def test_not_succeeded_fails(self):
        for state in ("failed", "training", "cancelled", "queued"):
            errors = check_e2e.compare_a3(good_job(state=state), self.OK_LOG)
            self.assertTrue(any("succeeded" in e for e in errors), state)

    def test_updates_mismatch_fails(self):
        errors = check_e2e.compare_a3(good_job(progress={"updates": 39}), self.OK_LOG)
        self.assertTrue(any("updates" in e for e in errors))

    def test_loss_count_mismatch_fails(self):
        errors = check_e2e.compare_a3(good_job(losses=[1.0] * 39), self.OK_LOG)
        self.assertTrue(any("losses" in e for e in errors))
        errors = check_e2e.compare_a3(good_job(losses=[1.0] * 41), self.OK_LOG)
        self.assertTrue(any("losses" in e for e in errors))

    def test_unhealthy_any_case_fails(self):
        for word in ("unhealthy", "UNHEALTHY", "Unhealthy"):
            errors = check_e2e.compare_a3(good_job(), f"ok\nnode went {word} now\n")
            self.assertTrue(any("unhealthy" in e.lower() for e in errors), word)

    def test_healthy_word_alone_passes(self):
        self.assertEqual(check_e2e.compare_a3(good_job(), "node healthy\n"), [])

    def test_fixtures(self):
        load = lambda n: json.loads((E2E / n).read_text())
        log_ok = (E2E / "provider_ok.log").read_text()
        self.assertEqual(check_e2e.compare_a3(load("job_good.json"), log_ok), [])
        self.assertTrue(check_e2e.compare_a3(load("job_failed.json"), log_ok))
        self.assertTrue(check_e2e.compare_a3(load("job_short_updates.json"), log_ok))
        self.assertTrue(check_e2e.compare_a3(load("job_short_losses.json"), log_ok))
        self.assertTrue(check_e2e.compare_a3(load("job_good.json"), (E2E / "provider_unhealthy.log").read_text()))


class A4(unittest.TestCase):
    def test_under_threshold_passes(self):
        self.assertEqual(check_e2e.compare_a4(arm(series(0.10)), arm(series(0.30))), [])

    def test_exactly_025_passes(self):
        no_train = arm([0.5] * 120)
        train = arm([0.75] * 120)
        self.assertEqual(check_e2e.compare_a4(no_train, train), [])

    def test_just_over_025_fails(self):
        errors = check_e2e.compare_a4(arm([0.5] * 120), arm([0.7501] * 120))
        self.assertTrue(any("p99" in e for e in errors))

    def test_p99_ignores_single_outlier_below_rank(self):
        # 119th of 120 is the p99; one outlier at rank 120 does not count
        train = [0.5] * 119 + [9.0]
        self.assertEqual(check_e2e.compare_a4(arm([0.5] * 120), arm(train)), [])

    def test_two_outliers_move_p99(self):
        train = [0.5] * 118 + [9.0, 9.0]
        self.assertTrue(check_e2e.compare_a4(arm([0.5] * 120), arm(train)))

    def test_199_row_arm_fails(self):
        errors = check_e2e.compare_a4(arm(series(0.1, 199)), arm(series(0.1, 120)))
        self.assertTrue(any("120" in e for e in errors))
        errors = check_e2e.compare_a4(arm(series(0.1)), arm(series(0.1, 199)))
        self.assertTrue(any("120" in e for e in errors))

    def test_non_200_fails(self):
        bad = arm(series(0.1))
        bad[5]["status"] = 503
        self.assertTrue(any("200" in e or "503" in e for e in check_e2e.compare_a4(arm(series(0.1)), bad)))
        self.assertTrue(any("200" in e or "503" in e for e in check_e2e.compare_a4(bad, arm(series(0.1)))))

    def test_none_ttft_fails(self):
        bad = arm(series(0.1))
        bad[0]["ttft"] = None
        self.assertTrue(check_e2e.compare_a4(arm(series(0.1)), bad))
        self.assertTrue(check_e2e.compare_a4(bad, arm(series(0.1))))

    def test_fixtures(self):
        load = lambda n: json.loads((E2E / n).read_text())
        self.assertEqual(check_e2e.compare_a4(load("ttft_no_train.json"), load("ttft_train_ok.json")), [])
        self.assertTrue(check_e2e.compare_a4(load("ttft_no_train.json"), load("ttft_train_slow.json")))


class A5(unittest.TestCase):
    def test_bounds_inclusive(self):
        for acc in (87, 87.0, 90, 93, 93.0):
            self.assertEqual(check_e2e.compare_a5(acc, []), [], acc)

    def test_outside_bounds_fail(self):
        for acc in (86.99, 93.01, 0, 100):
            errors = check_e2e.compare_a5(acc, [])
            self.assertTrue(any("accuracy" in e.lower() for e in errors), acc)

    def test_base_errors_passed_through_prefixed(self):
        errors = check_e2e.compare_a5(90, ["row 3: message.content differs"])
        self.assertEqual(len(errors), 1)
        self.assertIn("row 3: message.content differs", errors[0])
        self.assertNotEqual(errors[0], "row 3: message.content differs")

    def test_both_failures_reported(self):
        self.assertEqual(len(check_e2e.compare_a5(50, ["x"])), 2)


class A7(unittest.TestCase):
    QUERIES = [f"training query number {i:02d} about cards" for i in range(20)]

    def test_clean_passes(self):
        self.assertEqual(check_e2e.compare_a7([], self.QUERIES, {"a.txt": "nothing"}), [])

    def test_jobs_dir_entries_fail(self):
        errors = check_e2e.compare_a7(["job-1"], self.QUERIES, {})
        self.assertTrue(any("job-1" in e for e in errors))

    def test_fewer_than_20_long_queries_fail(self):
        errors = check_e2e.compare_a7([], self.QUERIES[:19], {})
        self.assertTrue(any("20" in e for e in errors))

    def test_short_queries_do_not_count_toward_20(self):
        queries = self.QUERIES[:19] + ["x" * 29]
        self.assertTrue(check_e2e.compare_a7([], queries, {}))
        self.assertEqual(check_e2e.compare_a7([], self.QUERIES[:19] + ["y" * 30], {}), [])

    def test_short_query_hit_ignored(self):
        queries = self.QUERIES + ["short one"]
        self.assertEqual(check_e2e.compare_a7([], queries, {"a.txt": "short one appears here"}), [])

    def test_hit_names_file(self):
        files = {"node/cache/deep/leak.txt": "x " + self.QUERIES[3] + " y", "ok.txt": "none"}
        errors = check_e2e.compare_a7([], self.QUERIES, files)
        self.assertEqual(len([e for e in errors if "node/cache/deep/leak.txt" in e]), 1)
        self.assertFalse(any("ok.txt" in e for e in errors))

    def test_thirty_char_boundary_counts(self):
        q = "z" * 30
        errors = check_e2e.compare_a7([], self.QUERIES[:19] + [q], {"f.log": "..." + q + "..."})
        self.assertTrue(any("f.log" in e for e in errors))


class Cli(unittest.TestCase):
    def test_a3(self):
        ok = run_cli("a3", E2E / "job_good.json", E2E / "provider_ok.log")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn("M3-A3: PASS", ok.stdout)
        bad = run_cli("a3", E2E / "job_failed.json", E2E / "provider_ok.log")
        self.assertEqual(bad.returncode, 1)
        self.assertIn("M3-A3: FAIL", bad.stdout)
        self.assertEqual(run_cli("a3", E2E / "job_good.json", E2E / "provider_unhealthy.log").returncode, 1)

    def test_a4(self):
        ok = run_cli("a4", E2E / "ttft_no_train.json", E2E / "ttft_train_ok.json")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn("M3-A4: PASS", ok.stdout)
        bad = run_cli("a4", E2E / "ttft_no_train.json", E2E / "ttft_train_slow.json")
        self.assertEqual(bad.returncode, 1)
        self.assertIn("M3-A4: FAIL", bad.stdout)

    def test_a5(self):
        log = CHAT / "stderr_attached.txt"
        ok = run_cli("a5", "90", CHAT / "arm_base.json", CHAT / "arm_same.json", log)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn("M3-A5: PASS", ok.stdout)
        self.assertEqual(run_cli("a5", "93.01", CHAT / "arm_base.json", CHAT / "arm_same.json", log).returncode, 1)
        self.assertEqual(run_cli("a5", "90", CHAT / "arm_base.json", CHAT / "arm_token_diff.json", log).returncode, 1)
        self.assertEqual(run_cli("a5", "90", CHAT / "arm_base.json", CHAT / "arm_same.json",
                                 CHAT / "stderr_not_attached.txt").returncode, 1)

    def test_a7(self):
        with tempfile.TemporaryDirectory() as empty:
            ok = run_cli("a7", empty, E2E / "queries.txt", E2E / "files_clean", E2E / "provider_ok.log")
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertIn("M3-A7: PASS", ok.stdout)
            leak = run_cli("a7", empty, E2E / "queries.txt", E2E / "files")
            self.assertEqual(leak.returncode, 1)
            self.assertIn("leak.txt", leak.stderr)
        with tempfile.TemporaryDirectory() as full:
            (Path(full) / "job-1").mkdir()
            self.assertEqual(run_cli("a7", full, E2E / "queries.txt", E2E / "files_clean").returncode, 1)

    def test_usage(self):
        self.assertEqual(run_cli().returncode, 2)
        self.assertEqual(run_cli("a9", "x").returncode, 2)
        self.assertEqual(run_cli("a3", E2E / "job_good.json").returncode, 2)
        self.assertEqual(run_cli("a4", "x").returncode, 2)
        self.assertEqual(run_cli("a5", "90").returncode, 2)
        self.assertEqual(run_cli("a7", "x").returncode, 2)


GIB24 = 24 * 1024 ** 3


class A6Tests(unittest.TestCase):
    def test_exactly_24_gib_passes(self):
        self.assertEqual(check_e2e.compare_a6(GIB24, None, True, True, True), [])
        self.assertEqual(check_e2e.compare_a6(GIB24, "", True, True, True), [])

    def test_small_machine_fails(self):
        self.assertTrue(check_e2e.compare_a6(16 * 1024 ** 3, None, True, True, True))

    def test_headroom_set_fails(self):
        self.assertTrue(check_e2e.compare_a6(GIB24, "1", True, True, True))

    def test_any_prior_failure_fails(self):
        for flags in ((False, True, True), (True, False, True), (True, True, False)):
            self.assertTrue(check_e2e.compare_a6(GIB24, None, *flags), flags)

    def test_cli(self):
        ok = run_cli("a6", GIB24, "-", "pass", "pass", "pass")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn("M3-A6: PASS", ok.stdout)
        self.assertEqual(run_cli("a6", 16 * 1024 ** 3, "-", "pass", "pass", "pass").returncode, 1)
        self.assertEqual(run_cli("a6", GIB24, "1", "pass", "pass", "pass").returncode, 1)
        self.assertEqual(run_cli("a6", GIB24, "-", "pass", "fail", "pass").returncode, 1)
        self.assertEqual(run_cli("a6", GIB24, "-", "pass").returncode, 2)
        self.assertEqual(run_cli("a6", "x", "-", "pass", "pass", "pass").returncode, 1)


if __name__ == "__main__":
    unittest.main()
