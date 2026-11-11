"""Cell and patch representations of a combined patch model (fitted with --all_graphs) for the interpretability
analyses: writes <reasoning_dir>/embeddings/cell_embeddings.npz and sg_embeddings.npz (SORBET.reasoning
compute_patch_model_embeddings: patches in place of subgraphs, head-weighted representations as the embeddings; each
cell's row: its 2-hop niche, the cell included, pooled as the model pools a patch (--niche_hops 2, default; 0: the
cell's own columns h_i = [x | Sx | S^2 x] as a one-cell patch), in the same space), which the
embedding plots (2_3), IDWS (3_1), model states (4_0 --model_states), niche (4_2) and attribution analyses read (the
sCCA scripts 5_1-5_3 rebuild the patches from the model). With --neighbourhood_hops k > 0 the cell file
also holds each cell's k-hop neighbourhood without the cell (no analysis reads it now; costly at scale).

A single cell as a "one-cell patch" sits off the patch distribution: the patches are pooled with upper statistics
(max / q90 / q75), which for one cell equal its own value, far below the maximum of ~25 cells; the cells are shifted
along that "fewer cells" direction (CosMx: -1.2 SD, every cell's logit ~ +10 for both labels). The 2-hop niche (~19
cells, the cell included) is pooled as the model pools a patch: shift within 0.2 SD and per-row AUROCs at the patches'
on IMC, CosMx and CODEX (2026-11-06; 1 hop leaves CosMx at -0.5 SD).

The dataset is rebuilt from the data options saved with the model (the same graphs, standardization and partition
banks); --graphs_dirpath / --locations / --learning_dirpath override saved paths (e.g. on another machine).

Usage: python3 scripts/2_2_sample_patch_embeddings.py <reasoning_dir> [--draws 5] [--niche_hops 2] [--neighbourhood_hops 0] [--float16]
"""
import os
import numpy as np
import torch

import SORBET.learning as learning
import SORBET.reasoning as reasoning

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reasoning_dir", type=str)
    parser.add_argument("--draws", type=int, default=5, help="Partition draws whose patches are written")
    parser.add_argument("--niche_hops", type=int, default=2, help="Cell rows: each cell's k-hop niche pooled as a patch (default 2; "
                        "0: its own columns h_i as a one-cell patch, off the patch distribution: see the module docstring)")
    parser.add_argument("--neighbourhood_hops", type=int, default=0, help="k > 0: also each cell's k-hop neighbourhood without the cell (default 0: none)")
    parser.add_argument("--float16", action="store_true", help="Save the representations in float16 (large panels)")
    parser.add_argument("--graphs_dirpath", type=str, default=None)
    parser.add_argument("--locations", type=str, default=None)
    parser.add_argument("--learning_dirpath", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    opts = parser.parse_args()
    device = torch.device(opts.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, dataset, info, record = reasoning.load_combined(opts.reasoning_dir, device, dict(graphs_dirpath=opts.graphs_dirpath,
            locations=opts.locations, learning_dirpath=opts.learning_dirpath))
    print(f'{info["model_type"]} (seed {info["seed"]}, C {info["C"]}, {info["epochs"]} epochs); {len(dataset.graphs)} graphs, '
          f'{opts.draws} draws, cell rows: {"h_i" if opts.niche_hops == 0 else f"{opts.niche_hops}-hop niche"}, neighbourhood {opts.neighbourhood_hops} hops')
    cells, patches = reasoning.compute_patch_model_embeddings(model, dataset, dataset.vertex_ids, dataset.markers, draws=range(opts.draws),
            niche_hops=opts.niche_hops, neighbourhood_hops=opts.neighbourhood_hops, device=device, cell_ofpath=record.cell_embedding_file, sg_ofpath=record.subgraph_embedding_file,
            dtype=np.float16 if opts.float16 else np.float32)
    print(f'cells: {len(cells["labels"])} x {cells["embeddings"].shape[1]} -> {record.cell_embedding_file}'
          + (f' ({int(cells["neighbourhood_empty"].sum())} without neighbours)' if "neighbourhood_empty" in cells else ''))
    print(f'patches: {len(patches["labels"])} x {patches["embeddings"].shape[1]} -> {record.subgraph_embedding_file}')
