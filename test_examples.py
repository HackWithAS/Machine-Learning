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

import numpy as np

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


    def test_checker_detects_sklearn_and_numeric_warning_categories(self):
        outcomes = [
            subprocess.CompletedProcess([], 0, stdout="example output",
                stderr="/synthetic/model.py:12: ConvergenceWarning: synthetic nonconvergence"),
            subprocess.CompletedProcess([], 0, stdout="example output",
                stderr="/synthetic/fit.py:3: RuntimeWarning: synthetic invalid value"),
            *[self.succeeded() for _ in range(6)],
        ]
        output = io.StringIO()
        with patch("check_examples.subprocess.run", side_effect=outcomes) as run:
            with redirect_stdout(output):
                self.assertEqual(check_examples.main(), 1)
        self.assertEqual(run.call_count, 8)
        self.assertIn("6/8 examples passed.", output.getvalue())

    def test_base_warning_diagnostic_is_not_a_success(self):
        outcomes = [subprocess.CompletedProcess([], 0, stdout="output",
                    stderr="/synthetic/model.py:12: Warning: synthetic issue"),
                    *[self.succeeded() for _ in range(7)]]
        output = io.StringIO()
        with patch("check_examples.subprocess.run", side_effect=outcomes):
            with redirect_stdout(output):
                self.assertEqual(check_examples.main(), 1)
        self.assertIn("7/8 examples passed.", output.getvalue())

    def test_process_launch_error_does_not_abort_remaining_examples(self):
        outcomes = [OSError("synthetic launch failure"),
                    *[self.succeeded() for _ in range(7)]]
        output = io.StringIO()
        with patch("check_examples.subprocess.run", side_effect=outcomes) as run:
            with redirect_stdout(output):
                self.assertEqual(check_examples.main(), 1)
        self.assertEqual(run.call_count, 8)
        self.assertIn("7/8 examples passed.", output.getvalue())

    def test_checker_uses_explicit_warning_visibility_and_small_worker_budget(self):
        with patch.dict(check_examples.os.environ, {"PYTHONWARNINGS": "ignore"}):
            with patch("check_examples.subprocess.run", return_value=self.succeeded()) as run:
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(check_examples.main(), 0)
        for call in run.call_args_list:
            self.assertEqual(call.kwargs["env"]["PYTHONWARNINGS"], "error")
            self.assertEqual(call.kwargs["env"]["LOKY_MAX_CPU_COUNT"], "1")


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


class ToyExampleSemanticsTests(unittest.TestCase):
    """Check what the examples demonstrate, not just whether they print."""

    def run_example(self, name):
        with redirect_stdout(io.StringIO()):
            return runpy.run_path(str(ROOT / name))

    def test_city_encoding_matches_each_original_row(self):
        example = self.run_example("Dummy-Variable.py")
        encoded = example["dummy"]
        self.assertEqual(set(encoded.columns), {"Chennai", "Delhi", "Mumbai"})
        self.assertEqual(encoded.astype(int).sum(axis=1).tolist(), [1, 1, 1, 1])
        self.assertEqual(encoded.idxmax(axis=1).tolist(), example["df"]["City"].tolist())

    def test_house_prediction_matches_toy_least_squares_fit(self):
        example = self.run_example("House-Price-Prediction.py")
        # Independently computed least-squares prediction for size 1800,
        # three bedrooms and the five original prices.
        self.assertAlmostEqual(float(example["prediction"][0]), 322000.0, places=5)
        self.assertEqual(example["model"].feature_names_in_.tolist(), ["Size", "Bedrooms"])

    def test_rainfall_prediction_matches_toy_least_squares_fit(self):
        example = self.run_example("Multi-Linear-Regression.py")
        self.assertAlmostEqual(float(example["prediction"][0]), 248.03607214428877, places=7)
        self.assertEqual(
            example["model"].feature_names_in_.tolist(), ["Temperature", "Humidity"]
        )

    def test_supervised_prediction_matches_linear_training_relation(self):
        example = self.run_example("Supervised-learning.py")
        # The sample pairs follow y = 10*x - 150.
        self.assertAlmostEqual(float(example["prediction"][0]), 170.0, places=8)

    def test_logistic_regression_separates_low_and_high_study_hours(self):
        example = self.run_example("Logistics-Regression.py")
        model = example["model"]
        self.assertEqual(model.classes_.tolist(), [0, 1])
        self.assertEqual(model.predict([[1], [5]]).tolist(), [0, 1])
        prediction = example["prediction"]
        self.assertEqual(prediction.tolist(), model.predict([[3.5]]).tolist())
        self.assertLess(model.predict_proba([[1]])[0, 1], model.predict_proba([[5]])[0, 1])

    def test_kmeans_groups_points_independently_of_label_number(self):
        example = self.run_example("Unsupervised-Learning.py")
        model = example["kmeans"]
        labels = model.labels_.tolist()
        self.assertEqual(len(set(labels[:3])), 1)
        self.assertEqual(len(set(labels[3:])), 1)
        self.assertNotEqual(labels[0], labels[3])
        # Cluster IDs are arbitrary. Match centers by position, not their ID.
        centers = sorted(model.cluster_centers_.tolist())
        np.testing.assert_allclose(centers, [[1, 2], [10, 2]])
        repeated = self.run_example("Unsupervised-Learning.py")["kmeans"]
        self.assertEqual(repeated.labels_.tolist(), labels)


if __name__ == "__main__":
    unittest.main()
