"""Source-selection safety tests; no downloads or model tuning needed."""
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from ml.preprocessing import schema
from ml.training import data_loader, train


def survey_fixture():
    return pd.DataFrame({
        "HighBP": [1, 0], "HighChol": [0, 1], "BMI": [31.2, 26.0],
        "Smoker": [1, 0], "PhysActivity": [0, 1], "Sex": [1, 0],
        "Age": [9, 10], "Diabetes_binary": [1, 0],
        "HeartDiseaseorAttack": [0, 1],
    })


class TrainingSourcesTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = self.root / "survey.csv"
        self.artifacts = self.root / "benchmark"
        self.plots = self.root / "benchmark-plots"
        self.smoke = self.root / "smoke"
        self.artifacts.mkdir()
        self.plots.mkdir()
        self.old_report = self.artifacts / "diabetes_metrics.json"
        self.old_plot = self.plots / "diabetes_roc.png"
        self.old_model = self.artifacts / "diabetes_model.joblib"
        for path in (self.old_report, self.old_plot, self.old_model):
            path.write_bytes(b"original")
        for module, attribute, value in (
            (data_loader, "CACHE_PATH", self.cache),
            (train, "ARTIFACT_DIR", self.artifacts),
            (train, "PLOT_DIR", self.plots),
            (train, "SMOKE_DIR", self.smoke),
        ):
            patcher = patch.object(module, attribute, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def assert_benchmark_unchanged(self):
        for path in (self.old_report, self.old_model, self.old_plot):
            self.assertEqual(path.read_bytes(), b"original")

    def test_missing_cache_cannot_write_benchmark(self):
        for args in ([], ["--no-download"]):
            with self.subTest(args=args), patch.object(
                data_loader, "_download_uci", return_value=None
            ) as download, patch.object(train, "train_disease_model") as fit, redirect_stderr(io.StringIO()) as error:
                with self.assertRaises(SystemExit) as raised:
                    train.main(args)
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("No valid BRFSS dataset", error.getvalue())
                self.assertEqual(download.call_count, int(not args))
                fit.assert_not_called()
                self.assert_benchmark_unchanged()
                self.assertFalse(self.smoke.exists())

    def test_invalid_cache_is_not_accepted(self):
        pd.DataFrame({"Age": [9]}).to_csv(self.cache, index=False)
        with self.assertRaisesRegex(RuntimeError, "No valid BRFSS"):
            data_loader.load_dataset(allow_download=False)

    def test_valid_cache_and_download_are_distinct(self):
        raw = survey_fixture()
        raw.to_csv(self.cache, index=False)
        with patch.object(data_loader, "_download_uci") as download:
            frame, source = data_loader.load_dataset()
            self.assertEqual(source, "brfss_cache")
            self.assertEqual(len(frame), 2)
            download.assert_not_called()
        self.cache.unlink()
        with patch.object(data_loader, "_download_uci", return_value=raw):
            frame, source = data_loader.load_dataset()
            self.assertEqual(source, "brfss_uci_download")
            self.assertEqual(len(frame), 2)

    def test_synthetic_is_explicit_and_uses_isolated_paths(self):
        survey_fixture().to_csv(self.cache, index=False)
        with patch.object(data_loader, "_download_uci") as download, patch.object(
            data_loader, "_load_cached"
        ) as cached, patch.object(train, "train_disease_model") as fit, patch.object(
            train, "publish_manifest"
        ) as publish:
            train.main(["--synthetic", "--sample-size", "100"])
            cached.assert_not_called()
            download.assert_not_called()
            self.assertEqual(fit.call_count, len(schema.Disease))
            for call in fit.call_args_list:
                self.assertEqual(call.kwargs["dataset_source"], "synthetic")
                self.assertEqual(call.kwargs["artifact_dir"], self.smoke / "artifacts")
                self.assertEqual(call.kwargs["plot_dir"], self.smoke / "plots")
            self.assert_benchmark_unchanged()
            publish.assert_called_once_with(self.smoke / "artifacts")

    def test_survey_cli_targets_benchmark_paths(self):
        survey_fixture().to_csv(self.cache, index=False)
        with patch.object(train, "clean_training_frame", side_effect=lambda x: x), patch.object(
            train, "train_disease_model"
        ) as fit, patch.object(train, "publish_manifest") as publish:
            train.main(["--no-download"])
            self.assertEqual(fit.call_count, len(schema.Disease))
            for call in fit.call_args_list:
                self.assertEqual(call.kwargs["dataset_source"], "brfss_cache")
                self.assertEqual(call.kwargs["artifact_dir"], self.artifacts)
                self.assertEqual(call.kwargs["plot_dir"], self.plots)
            publish.assert_called_once_with(self.artifacts)

if __name__ == "__main__":
    unittest.main()
