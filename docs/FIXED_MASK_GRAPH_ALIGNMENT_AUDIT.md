# Fixed Mask Graph Alignment Audit

Generated: 2026-05-05 UTC

## Summary

The successful external `uncertainty_heuristic_final` run did **not** use the current
`/banach1/joe/projects/SORBET/data/CosMx/graphs` files. Its Docker command used
`--graphs_dir /workspace/data/CosMx/graphs`, and the successful top-level launch mounted
`/home/shay/SORBET` to `/workspace`. Therefore the resolved host graph directory was:

- `/home/shay/SORBET/data/CosMx/graphs`

The current `/banach1/joe/projects/SORBET/data/CosMx/graphs` directory has the same 47 graph IDs,
but none of the 47 `.h5py` files are byte-identical to the successful run files, and none have the
same node count. The copied external fixed mask aligns with all 47 successful `/home/shay/SORBET`
graphs and aligns with zero of the current `/banach1` graphs.

## Deliverables

- `docs/fixed_mask_graph_alignment/command_path_resolution.md`
- `docs/fixed_mask_graph_alignment/graph_checksum_comparison.csv`
- `docs/fixed_mask_graph_alignment/mask_index_vs_node_count.csv`
- `docs/fixed_mask_graph_alignment/mask_file_checksums.csv`
- `docs/fixed_mask_graph_alignment/audit_summary.json`
- `scripts/audit/fixed_mask_graph_alignment_audit.py`

## Command Provenance

Parsed final logs under `outputs/model_search_10x5_docker` show repeat-level commands such as:

```bash
/usr/local/bin/python /workspace/scripts/run_baseline_export_perf.py \
  --graphs_dir /workspace/data/CosMx/graphs \
  --output_dir /workspace/outputs/model_search_10x5_docker \
  --subgraph_masks /workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p \
  --normalization_key spanorm_to_range \
  --params_file /workspace/outputs/model_search_10x5_docker/search_spaces/final/uncertainty_heuristic.json \
  --output_dirname uncertainty_heuristic_final \
  --repeat 0 \
  --splits 0,1,2,3,4 \
  --stage2_readout none \
  --fixed_config /workspace/outputs/model_search_10x5_docker/selected_configs/uncertainty_heuristic.json \
  --no_validation
```

There is no `--data_dir` argument in these final commands.

The successful top-level Docker launch was documented with:

```bash
docker run ... -v /home/shay/SORBET:/workspace -w /workspace sorbet:latest \
  python scripts/run_model_search_pipeline.py --stage all --output_root outputs/model_search_10x5_docker
```

Thus:

- container graph path: `/workspace/data/CosMx/graphs`
- resolved host graph path: `/home/shay/SORBET/data/CosMx/graphs`
- container mask path: `/workspace/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
- resolved host mask path: `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`

The run used a bind mount, not graph files copied into the image/container layer.

## Graph Comparison

The successful run graph inventory is consistent with
`outputs/model_search_10x5_docker/reproduction_bundle/provenance/input_file_inventory.csv`: the
inventory paths are `/home/shay/SORBET/data/CosMx/graphs/*.h5py`.

Results from `graph_checksum_comparison.csv`:

- graph IDs compared: 47
- byte-identical files vs current `/banach1`: 0 / 47
- same node counts vs current `/banach1`: 0 / 47
- successful graph files include `spanorm_to_range` with 960 features
- current `/banach1` graph files are smaller and have fewer nodes for every graph checked

Example:

| graph_id | successful nodes | `/banach1` nodes | successful SHA256 | `/banach1` SHA256 |
|---|---:|---:|---|---|
| `run_5612_fov_1` | 2016 | 1943 | `f75216ce3bed7de796c0c8649f32946c914e7bab93502b6ae9589b009ad2ba69` | `9b99de5796c7ba23fc12eb144c61102ffdddbbd0dd9c579b2f77d877bcabf00c` |
| `run_5612_fov_11` | 1502 | 1453 | `762c963ae87208075d505b39f8e9cf8315a5065fea4954de0fceaaa52a750670` | `e6f717656501bf8c605da46e9a764e3c706727fd60fd800322a178ee12bf1106` |

## Mask Comparison

Mask checksums:

| label | path | SHA256 |
|---|---|---|
| successful run mask | `/home/shay/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p` | `07d1c93e1daf3696b75b954fa21b3e32ebd9c2e256490b13cefcc44c2804541d` |
| copied bundle mask | `/home/shay/SORBET/outputs/model_search_10x5_docker/reproduction_bundle/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p` | `07d1c93e1daf3696b75b954fa21b3e32ebd9c2e256490b13cefcc44c2804541d` |
| current `/banach1` same-name mask | `/banach1/joe/projects/SORBET/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p` | `5ec3c5a764dc6ac8cd0a4f70f3a2041c026fac3a7f2e41fca07691f87ca2e452` |

The exact copied external mask aligns with the successful graph files:

- aligned with successful `/home/shay/SORBET/data/CosMx/graphs`: 47 / 47
- aligned with current `/banach1/joe/projects/SORBET/data/CosMx/graphs`: 0 / 47

For `run_5612_fov_1`, the copied mask has length 2016 and max index 2015. The successful graph has
2016 nodes, so it aligns exactly. The current `/banach1` graph has 1943 nodes, so mask indices at
1943 and above are out of bounds.

The reported canonical error is explained by this row:

- graph: `run_5612_fov_1`
- successful nodes: 2016
- `/banach1` nodes: 1943
- mask length: 2016
- max mask index: 2015
- out-of-bounds indices against `/banach1`: 71
- subgraph `run_5612_fov_1_sg_1` contains index 1945, matching the observed error:
  `IndexError: index 1945 is out of bounds for dimension 0 with size 1943`

## Loader Interpretation

The successful runner does not mutate graph `.h5py` files before training. It loads each graph,
applies the fixed mask, writes temporary PyG subgraph `.pt` files under
`outputs/model_search_10x5_docker/_subgraphs_tmp`, then trains on those temporary subgraphs.

In the successful code path:

1. `run_baseline_export_perf.py` resolves `--graphs_dir` with `os.path.abspath`.
2. `learning.preprocess_subgraphs_for_torch(...)` loads the fixed mask.
3. For each graph, `load_omicsgraph(graph_fpath)` reads raw `.h5py` `vertices` and `node_data`.
4. Each fixed mask is applied to the loaded `OmicsGraph` before PyG conversion.
5. `_convert_to_torchgraph(...)` then reads the selected node features using `normalization_key`.

So fixed mask positions are expected to index the raw loaded `.h5py` / `OmicsGraph.vertices` order,
which is the same row order used by the graph's node-data matrices. They are not indices into a
post-filtered canonical graph, and they are not PyG-converted indices. PyG indices are created only
after the subgraph has already been selected.

The canonical revision failure is therefore not a model issue. It is a graph/mask artifact mismatch:
the copied external mask was generated against the larger successful `/home/shay/SORBET` graph files,
but the canonical attempt applied it to smaller current `/banach1` graph files.

## Root Cause Answers

- Was the successful 0.8117 run actually using `/banach1/joe/projects/SORBET/data/CosMx/graphs`?
  No. It used `/workspace/data/CosMx/graphs` inside Docker, resolving through the bind mount to
  `/home/shay/SORBET/data/CosMx/graphs`.

- Are those files byte-identical to the current `/banach1/...` graphs?
  No. All 47 graph files differ by SHA256, and all 47 have different node counts.

- Does the fixed mask align with the successful graph files?
  Yes. The copied external mask aligns with all 47 successful graph files.

- Does the fixed mask align with current `/banach1/...` graph files?
  No. It aligns with zero of the 47 current `/banach1` graph files.

- Why does canonical revision get `index 1945 is out of bounds for dimension 0 with size 1943`?
  The current `/banach1` `run_5612_fov_1.h5py` graph has only 1943 nodes, while the external mask for
  that graph was built for a 2016-node graph and includes index 1945.

- What needs to be copied or referenced to reproduce the 0.8117 result?
  Use the successful external graph snapshot and its paired mask/splits/configs, not the current
  `/banach1` graph snapshot:
  - `/home/shay/SORBET/data/CosMx/graphs/*.h5py` or an exact copy matching
    `graph_checksum_comparison.csv`
  - `/home/shay/SORBET/outputs/model_search_10x5_docker/reproduction_bundle/data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p`
    or the same-SHA mask from `/home/shay/SORBET/data/CosMx/subgraph_masks/...`
  - `docs/external_top_models_repro/splits/repeat_*/data_split_no_val.json`
  - `docs/external_top_models_repro/selected_configs/uncertainty_heuristic.json`
  - `docs/external_top_models_repro/search_spaces/final/uncertainty_heuristic.json`

Do not use `/banach1/joe/projects/SORBET/data/CosMx/graphs` with the external fixed mask unless the
graphs are replaced by byte-identical copies of the successful external graph snapshot.
