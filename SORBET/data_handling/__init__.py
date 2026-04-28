from .graph_model import OmicsGraph, dump_omicsgraph, load_omicsgraph, dump_torchgraph
from .subgraph_extraction import subgraph_extraction
from .subgraph_extraction_utils import (
    SubgraphMasking,
    dump_subgraph_masking_record,
    load_subgraph_masking_record,
    get_subgraphs_from_omics_graph,
    get_subgraphs_from_dataset,
    get_multiscale_subgraph_masking,
    compute_overlap_edges,
)


def _raise_normalize_import_error(exc: Exception):
    def _missing(*args, **kwargs):
        raise RuntimeError(
            "SORBET.data_handling normalization utilities could not be imported. "
            "This usually means optional scanpy/scvi-style dependencies are unavailable or broken in the current runtime."
        ) from exc
    return _missing


try:
    from .normalize import normalize_graph, normalize_dataset, normalize_dataset_by_mnn, normalize_graph_spatial_neighbor_median
except Exception as _normalize_import_exc:  # pragma: no cover - runtime-dependent optional stack
    normalize_graph = _raise_normalize_import_error(_normalize_import_exc)
    normalize_dataset = _raise_normalize_import_error(_normalize_import_exc)
    normalize_dataset_by_mnn = _raise_normalize_import_error(_normalize_import_exc)
    normalize_graph_spatial_neighbor_median = _raise_normalize_import_error(_normalize_import_exc)
