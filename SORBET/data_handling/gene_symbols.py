"""Normalize gene symbols before matching feature panels to gene lists.

SYMBOL_MAP is the default file name of the lookup table derived from the HGNC
complete set. It maps previous symbols and unambiguous aliases to approved
symbols and preserves approved symbols. SORBET.reasoning.enrichment imports the lookup helpers and
applies them when it reads gene sets.
"""
from typing import Optional
import os

# Default name of the lookup table in a gene sets directory. Tab-separated
# columns: symbol, hgnc_symbol, kind, hgnc_id (a previous symbol or alias and
# its approved symbol).
SYMBOL_MAP = "hgnc_symbol_map.tsv"

def load_symbol_map(gene_sets_dir: str, symbol_map_fname: str = SYMBOL_MAP) -> dict:
    """Load the symbol lookup table from a gene sets directory.

    Lines starting with "#" and the header line are skipped. Only the first two
    columns are read.

    Args:
        gene_sets_dir: Directory containing the lookup table.
        symbol_map_fname: File name of the lookup table in that directory.

    Returns:
        Dictionary from each upper-case previous symbol or alias to its
        upper-case approved HGNC symbol.

    Raises:
        FileNotFoundError: If the lookup table does not exist. To match
            symbols as written, skip this function and call harmonize
            without a symbol_map.
    """
    fp = os.path.join(gene_sets_dir, symbol_map_fname)
    if not os.path.isfile(fp): raise FileNotFoundError(f'gene symbol map not found: {fp}')
    m = dict()
    with open(fp) as f:
        for line in f:
            if line.startswith('#') or line.startswith('symbol\t'): continue
            parts = line.rstrip('\n').split('\t')
            if len(parts) > 1 and parts[0] and parts[1]: m[parts[0].upper()] = parts[1].upper()
    return m

def harmonize(genes, symbol_map: Optional[dict] = None):
    """Return gene symbols in upper case, mapped to approved HGNC symbols.

    Pass the marker names of a panel and the symbols of a gene set through this
    function with the same symbol_map, so that both sides use the same symbol
    generation.

    Args:
        genes: Iterable of gene symbols. Surrounding whitespace is removed.
        symbol_map: Lookup returned by load_symbol_map. With None or an empty
            dictionary, symbols are only stripped and upper-cased.

    Returns:
        List of symbols in input order. A symbol is replaced by its approved
        HGNC symbol where symbol_map has an entry.
    """
    symbol_map = symbol_map or dict()
    return [symbol_map.get(g.strip().upper(), g.strip().upper()) for g in genes]
