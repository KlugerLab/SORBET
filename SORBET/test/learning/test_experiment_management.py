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


class TestAtomicJson(unittest.TestCase):
    def test_writes_json_replaces_in_one_step_and_leaves_no_temporary_file(self):
        import json
        import os
        import stat
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from SORBET.learning import atomic_json

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "record.json"
            atomic_json(path, {"folds": [0, 1]})
            self.assertEqual(json.loads(path.read_text()), {"folds": [0, 1]})
            os.chmod(path, 0o640)
            atomic_json(str(path), {"folds": []})
            self.assertEqual(json.loads(path.read_text()), {"folds": []})
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o640)
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["record.json"])
            # A value that cannot be serialized leaves the earlier file and no temporary file.
            with self.assertRaises(TypeError):
                atomic_json(path, {"x": object()})
            self.assertEqual(json.loads(path.read_text()), {"folds": []})
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["record.json"])

