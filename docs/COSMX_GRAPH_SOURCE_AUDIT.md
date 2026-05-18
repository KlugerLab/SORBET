# CosMx Graph Source Audit

Generated: 2026-05-18T08:33:26.103425+00:00
Result: **PASS**

## Policy

- Raw CosMx inputs may be read from shared storage.
- Generated CosMx graph artifacts for this repo must resolve to `/banach1/shay/CosMx_graphs`.
- `/banach1/joe/projects/SORBET/data/CosMx/graphs` is a historical reference graph root only; it must not be used as the submission graph input.

## Summary

- Repo root: `/home/shay/SORBET`
- Source-of-truth graph root: `/banach1/shay/CosMx_graphs`
- Historical Joe graph root: `/banach1/joe/projects/SORBET/data/CosMx/graphs`
- Inventory graph rows: `47`
- Local graph checksum matches: `47/47`
- Historical Joe graph checksum overlap: `0/47 graph SHA256s match the source-of-truth inventory`
- Audited final command graph-dir entries: `30`

## Checks

| Check | Status | Detail |
| --- | --- | --- |
| raw_preprocess_default_output | PASS | `0_preprocess_cosmx_raw_to_graphs.py` defaults `--output_data_dir` to `data/CosMx/graphs`. |
| raw_pipeline_writes_local_graph_root | PASS | `run_full_pipeline_from_raw.sh` writes regenerated graphs to `$(pwd)/data/CosMx/graphs` and passes that path into training. |
| runtime_code_has_no_joe_graph_root | PASS | No non-audit runtime code hardcodes the historical Joe CosMx graph root. |
| inventory_has_47_graphs | PASS | Source-of-truth input inventory contains 47 graph_h5py rows. |
| inventory_paths_are_local | PASS | All source-of-truth graph inventory paths resolve under the repo-local graph root. |
| local_graph_file_count | PASS | Repo-local graph root contains 47 `.h5py` files. |
| local_graph_hashes_match_inventory | PASS | 47/47 repo-local graph SHA256s match the source-of-truth inventory. |
| dataset_summary_uses_local_graphs | PASS | `dataset_summary.json` graphs_dir resolves to `/banach1/shay/CosMx_graphs`. |
| final_commands_use_local_graphs | PASS | 30 final command graph-dir entries resolve to `/banach1/shay/CosMx_graphs`. |
| historical_joe_graphs_not_source_of_truth | PASS | 0/47 historical Joe graph SHA256s match the source-of-truth inventory. |

## Final Command Graph Roots

| Model | Repeat | Raw `--graphs_dir` | Resolved Path | Local | Joe |
| --- | --- | --- | --- | --- | --- |
| dispersion_shrinkage_final | 0 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| dispersion_shrinkage_final | 1 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| dispersion_shrinkage_final | 2 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| dispersion_shrinkage_final | 3 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| dispersion_shrinkage_final | 4 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| dispersion_shrinkage_final | 5 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| dispersion_shrinkage_final | 6 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| dispersion_shrinkage_final | 7 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| dispersion_shrinkage_final | 8 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| dispersion_shrinkage_final | 9 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| subgraph_attention_final | 0 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| subgraph_attention_final | 1 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| subgraph_attention_final | 2 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| subgraph_attention_final | 3 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| subgraph_attention_final | 4 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| subgraph_attention_final | 5 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| subgraph_attention_final | 6 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| subgraph_attention_final | 7 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| subgraph_attention_final | 8 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| subgraph_attention_final | 9 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| uncertainty_heuristic_final | 0 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| uncertainty_heuristic_final | 1 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| uncertainty_heuristic_final | 2 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| uncertainty_heuristic_final | 3 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| uncertainty_heuristic_final | 4 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| uncertainty_heuristic_final | 5 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| uncertainty_heuristic_final | 6 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| uncertainty_heuristic_final | 7 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| uncertainty_heuristic_final | 8 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
| uncertainty_heuristic_final | 9 | `/workspace/data/CosMx/graphs` | `/banach1/shay/CosMx_graphs` | True | False |
