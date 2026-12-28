"""Offline checks for numeric fit and portable example execution."""
import builtins
from contextlib import redirect_stdout
import io
from pathlib import Path
import runpy
import subprocess
import sys
import types
import unittest
from unittest.mock import patch

import check_examples

ROOT = Path(__file__).resolve().parent
LINEAR = ROOT / "Linear-Regression.py"


class LinearExampleTests(unittest.TestCase):
    def run_linear(self, *args):
        output = io.StringIO()
        with patch.object(sys, "argv", [str(LINEAR), *args]), redirect_stdout(output):
            try:
                runpy.run_path(str(LINEAR), run_name="__main__")
            except SystemExit as ending:
                self.assertIn(ending.code, (None, 0))
        return output.getvalue()

    def assert_fit(self, output):
        lines = output.splitlines()
        slope = float(lines[0].split(":", 1)[1].strip().strip("[]"))
        intercept = float(lines[1].split(":", 1)[1].strip())
        self.assertAlmostEqual(slope, 0.6)
        self.assertAlmostEqual(intercept, 2.2)

    def test_numeric_mode_works_without_plotting_package(self):
        original = builtins.__import__

        def import_without_plotting(name, *args, **kwargs):
            if name == "matplotlib" or name.startswith("matplotlib."):
                raise ImportError("plotting must not load in numeric mode")
            return original(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=import_without_plotting):
            self.assert_fit(self.run_linear("--no-plot"))

    def test_default_mode_still_requests_chart(self):
        parent = types.ModuleType("matplotlib")
        pyplot = types.ModuleType("matplotlib.pyplot")
        parent.pyplot = pyplot
        calls = []
        for name in ("scatter", "plot", "xlabel", "ylabel", "title", "show"):
            setattr(pyplot, name, lambda *args, name=name: calls.append(name))
        with patch.dict(sys.modules, {"matplotlib": parent, "matplotlib.pyplot": pyplot}):
            self.assert_fit(self.run_linear())
        self.assertEqual(calls, ["scatter", "plot", "xlabel", "ylabel", "title", "show"])


class SmokeCheckTests(unittest.TestCase):
    @staticmethod
    def succeeded():
        return subprocess.CompletedProcess([], 0, stdout="example output", stderr="")

    def test_checker_disables_plotting_for_linear_example_only(self):
        with patch("check_examples.subprocess.run", return_value=self.succeeded()) as run:
            with redirect_stdout(io.StringIO()):
                self.assertEqual(check_examples.main(), 0)
        actual = {
            Path(call.args[0][1]).name: call.args[0][2:] for call in run.call_args_list
        }
        expected = {
            filename: ["--no-plot"] if filename == LINEAR.name else []
            for filename in check_examples.EXAMPLES
        }
        self.assertEqual(actual, expected)
        self.assertEqual(run.call_count, 8)

    def test_checker_reports_failure_and_continues_after_timeout(self):
        outcomes = [
            subprocess.TimeoutExpired(["python"], 30),
            subprocess.CompletedProcess([], 0, stdout="", stderr=""),
            self.succeeded(),
            self.succeeded(),
            self.succeeded(),
            self.succeeded(),
            self.succeeded(),
            self.succeeded(),
        ]
        output = io.StringIO()
        with patch("check_examples.subprocess.run", side_effect=outcomes) as run:
            with redirect_stdout(output):
                self.assertEqual(check_examples.main(), 1)
        self.assertEqual(run.call_count, 8)
        self.assertIn("timed out", output.getvalue())
        self.assertIn("6/8 examples passed.", output.getvalue())


class KFoldExampleTests(unittest.TestCase):
    def test_each_row_is_held_out_exactly_once(self):
        with redirect_stdout(io.StringIO()):
            example = runpy.run_path(str(ROOT / "KFold.py"))
        data, splitter = example["X"], example["kf"]
        held_out = []
        all_indices = set(range(len(data)))
        for train, test in splitter.split(data):
            self.assertFalse(set(train).intersection(test))
            self.assertEqual(set(train).union(test), all_indices)
            held_out.extend(test)
        self.assertEqual(sorted(held_out), sorted(all_indices))


if __name__ == "__main__":
    unittest.main()
