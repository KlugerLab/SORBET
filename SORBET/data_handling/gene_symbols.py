"""Gene symbol harmonization shared by the enrichment analyses (4_3, 5_4; SORBET.reasoning.enrichment re-exports these) and
the clinical biomarkers (1_4): previous and alias symbols mapped to the current HGNC approved symbol, so a gene set or a
biomarker list and a panel match whatever symbol generation each uses. The map (SYMBOL_MAP in resources/gene_sets/) is
built by scripts/build_hgnc_symbol_map.pl from the HGNC complete set: previous and unambiguous alias symbols only, approved
symbols never remapped. In data_handling: a property of the data (its symbol generation), not of one analysis.
"""
import os

SYMBOL_MAP = "hgnc_symbol_map.tsv" # in the gene_sets directory: symbol, hgnc_symbol, kind, hgnc_id (previous / alias -> approved symbol)

def load_symbol_map(gene_sets_dir: str) -> dict:
    """SYMBOL_MAP in gene_sets_dir as {upper-case previous or alias symbol: upper-case HGNC symbol}; {} (with a message) if
    the file is missing, in which case symbols are matched as written
    """
    fp = os.path.join(gene_sets_dir, SYMBOL_MAP)
    if not os.path.exists(fp): print(f'{fp} missing: gene symbols matched as written (scripts/build_hgnc_symbol_map.pl builds it)'); return dict()
    m = dict()
    with open(fp) as f:
        for line in f:
            if line.startswith('#') or line.startswith('symbol\t'): continue
            parts = line.rstrip('\n').split('\t')
            if len(parts) > 1 and parts[0] and parts[1]: m[parts[0].upper()] = parts[1].upper()
    return m

def harmonize(genes, symbol_map: dict = None):
    """The genes upper-cased and mapped to the current HGNC symbol where symbol_map has an entry (a panel's feature names
    and a set's symbols pass through the same function, so both sides use the same symbol generation)
    """
    symbol_map = symbol_map or dict()
    return [symbol_map.get(g.strip().upper(), g.strip().upper()) for g in genes]
