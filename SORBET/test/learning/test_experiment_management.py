from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from SORBET.learning.experiment_management import create_data_split_record, load_data_split_record


class TestSplitRecord(unittest.TestCase):
    def test_round_trip_and_rewrite_preserve_existing_outputs(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "repeat_0"
            split = [(["train"], ["validation"], ["test"])]
            returned, created = create_data_split_record(split, path)
            self.assertEqual(returned, split)
            self.assertEqual(created.data_split, split)
            self.assertEqual(Path(created.data_split_file), path / "data_split.json")
            for output_dir in (created.baselines_dir, created.models_dir, created.perf_dir, created.plots_dir):
                self.assertTrue(Path(output_dir).is_dir())

            predictions = Path(created.perf_dir) / "predictions.json"
            predictions.write_text("[]", encoding="utf-8")
            replacement = [[["train2"], [], ["test2"]]]
            create_data_split_record(replacement, path)
            restored, record = load_data_split_record(path)
            self.assertEqual(restored, replacement)
            self.assertEqual(record.data_split, replacement)
            self.assertEqual(predictions.read_text(encoding="utf-8"), "[]")

    def test_load_rejects_nonexistent_record_directory(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(AssertionError, "no such split record"):
                load_data_split_record(Path(directory) / "missing")
