# Performance Improvement Options for SORBET (CosMx / Spatial Transcriptomics)

Summary of approaches to improve GNN and pipeline performance, with **difficulty**, **expected gain**, and **explanation**. Sourced from recent literature (2024–2025).

---

## Part 1: GNN architecture & training tricks

- **Residual/dense + normalization** (Low difficulty, small but robust gain): Keep residual/dense blocks, LayerNorm, dropout. Prevents oversmoothing.
- **Graph attention (GAT) or edge-augmented conv** (Medium, low–moderate gain): Replace or complement GCN with attention; 1–5% AUROC in many benchmarks.
- **Edge features** (e.g. distance) (Medium, low–moderate): Add edge attributes in message passing; 1–4% when structure matters.
- **Positional/structural encoding** (Medium–high, moderate): Laplacian eigenvectors or learned PSE; 2–8% when local topology is ambiguous.
- **Label smoothing and class imbalance** (Low, small but robust): Label smoothing in BCE, optional class weights or focal loss; 0.5–2% when imbalanced.
- **Attention or learned pooling** (Medium, low–moderate): Replace global mean/max with attention-based readout; 1–3% when a subset of cells drives the phenotype.

## Part 2: Spatial transcriptomics – preprocessing

- **Spatially-aware normalization (SpaNorm-style)** (Medium, low–moderate): Model library size and biology jointly in a spatial way; better spatial domains.
- **Spot/cell decontamination (e.g. SpotClean)** (Medium, variable): Correct spot-swapping; large gain if contamination is high.
- **Stricter CosMx QC** (Low, small but robust): Negative-probe and count/area filters; 1–3% and stability.
- **Spatially variable genes (SVG)** in addition to HVG (Medium, low–moderate): Add SVG selection; 1–5% when phenotype is spatial.
- **Graph construction: k-NN vs Delaunay, edge weighting** (Low–medium, low–moderate): Try k-NN or distance-weighted edges; 1–4%.

## Part 3: Augmentation & newest works

- **Contrastive pretraining** (GraphST / SpaGIC style) (High, moderate): Pretrain with contrastive objective then fine-tune; ~2–8% when labels are limited.
- **Denoising / imputation** (stEnTrans, spaVAE) (High, variable): Transformer/VAE denoising; 1–5% when dropout is high.
- **Multi-scale / nested subgraphs** (Medium–high, low–moderate): Multiple radii or nested levels; 2–5% when phenotype depends on scale.
- **Batch integration** (STADIA, SpaBatch) (High, high when multi-batch): Batch-aware integration for multi-sample studies.

---

## Prioritized roadmap

**Quick wins:** Residual/norm, CosMx QC, label smoothing, k-NN/distance-weighted graphs.  
**Next:** Edge features + GAT, SpaNorm, attention pooling, SVG selection.  
**Larger projects:** Positional encoding, contrastive/masked pretraining, denoising, multi-scale, batch integration.
