from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from SORBET.data_handling.gene_symbols import SYMBOL_MAP, harmonize, load_symbol_map


class TestGeneSymbols(unittest.TestCase):
    def test_symbol_map_ignores_headers_comments_and_incomplete_rows(self):
        with TemporaryDirectory() as directory:
            (Path(directory) / SYMBOL_MAP).write_text(
                "# Previous symbols\n"
                "symbol\thgnc_symbol\tkind\thgnc_id\n"
                "old\tcurrent\tprevious\tHGNC:1\n"
                "other\tcurrent\talias\tHGNC:1\n"
                "incomplete\t\n",
                encoding="utf-8",
            )
            symbol_map = load_symbol_map(directory)

        self.assertEqual(symbol_map, {"OLD": "CURRENT", "OTHER": "CURRENT"})
        self.assertEqual(harmonize([" old ", "Other", "unmapped"], symbol_map), ["CURRENT", "CURRENT", "UNMAPPED"])

    def test_custom_file_name_and_missing_map(self):
        with TemporaryDirectory() as directory:
            (Path(directory) / "other_map.tsv").write_text("old\tcurrent\n", encoding="utf-8")
            self.assertEqual(load_symbol_map(directory, symbol_map_fname="other_map.tsv"), {"OLD": "CURRENT"})
            with self.assertRaisesRegex(FileNotFoundError, SYMBOL_MAP):
                load_symbol_map(directory)
            with self.assertRaisesRegex(FileNotFoundError, "absent.tsv"):
                load_symbol_map(directory, "absent.tsv")

    def test_without_a_map_symbols_are_trimmed_and_upper_cased(self):
        self.assertEqual(harmonize([" mixed "]), ["MIXED"])
        self.assertEqual(harmonize([" mixed "], {}), ["MIXED"])
