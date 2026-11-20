from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from SORBET.reasoning.experiment_management import create_data_split_record, load_data_split_record


class TestReasoningDirectory(unittest.TestCase):
    def test_create_and_load_use_expected_paths_and_preserve_existing_outputs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "experiment"
            record = create_data_split_record(root)

            for field, name in [
                ("model_dir", "models"), ("statistics_dir", "statistics"),
                ("embeddings_dir", "embeddings"), ("plots_dir", "plots"),
            ]:
                path = Path(getattr(record, field))
                self.assertEqual(path, root / name)
                self.assertTrue(path.is_dir())
            cell_path = Path(record.cell_embedding_file)
            self.assertEqual(cell_path, root / "embeddings" / "cell_embeddings.npz")
            self.assertEqual(Path(record.subgraph_embedding_file), root / "embeddings" / "sg_embeddings.npz")
            cell_path.touch()
            self.assertEqual(create_data_split_record(root), record)
            self.assertEqual(load_data_split_record(root), record)
            self.assertTrue(cell_path.exists())

    def test_load_reports_missing_reasoning_directory(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(AssertionError, "no such reasoning directory"):
                load_data_split_record(Path(directory) / "absent")
