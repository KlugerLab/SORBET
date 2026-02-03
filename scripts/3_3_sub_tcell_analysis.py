import os
import pickle
from collections import defaultdict

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
import umap

import anndata

import SORBET.reasoning as reasoning

tcell_markers = {
    # CD4
    "Th1": ["STAT1", "STAT4"],
    "Th2": ["STAT6"],
    "Th17": ["STAT3", ("IL17A", "IL17B", "IL17D")],
    "TFh": ["STAT3", "CXCR5"],
    # CD8:
    "Th17": ["CD4", "IL7R", "CCR6", "ZBTB16"]
}


def assign_cd4(data):

    th1_mask = np.logical_or(data["STAT1"] > np.median(data["STAT1"]), data["STAT4"] > np.median(data["STAT4"]))
    print(f'{np.count_nonzero(th1_mask)} Th1 Cells Identified')

    th2_mask = data["STAT6"] > np.median(data["STAT6"])
    print(f'{np.count_nonzero(th2_mask)} Th2 Cells Identified')

    il17_expr_mask = np.zeros(data.shape[0]).astype(bool)
    for ili in ("IL17A", "IL17B", "IL17D"):
        il17_expr_mask = np.logical_or(il17_expr_mask, data[ili] > np.median(data[ili]))
    print(f'{np.count_nonzero(il17_expr_mask)} IL17 Expressing')

    stat3_expr_mask = data["STAT3"] > np.median(data["STAT3"])
    th17_mask = np.logical_and(il17_expr_mask, stat3_expr_mask)
    print(f'{np.count_nonzero(th17_mask)} Th17 Cells Identified')
    
    tfh_mask = np.logical_and(stat3_expr_mask, np.logical_not(il17_expr_mask))
    print(f'{np.count_nonzero(tfh_mask)} TFh Cells Identified')

    naive_mask = np.ones(data.shape[0]).astype(bool)
    for si in ["STAT1", "STAT3", "STAT4", "STAT6"]:
        naive_mask = np.logical_and(naive_mask, np.logical_not(data[si] > np.median(data[si])))
        # naive_mask = np.logical_and(naive_mask, np.logical_not(data[si] > 1))
    print(f'{np.count_nonzero(naive_mask)} Naive T cells Identified')

    print("== Eliminating not uniquely identified sub-types ==")
    
    tcell_subpops = [("Th1", th1_mask), ("Th2", th2_mask), ("Th17", th17_mask), ("TFh", tfh_mask), ("Naive", naive_mask)]
    tcell_subpops_dct = dict()
    for i, (sp, mask) in enumerate(tcell_subpops):
        other = union([t for j,(n,t) in enumerate(tcell_subpops) if j != i])
        final_mask = np.logical_and(mask, np.logical_not(other))
        print(f'{np.count_nonzero(final_mask)} Final {sp} Cells Identified')

        tcell_subpops_dct[sp] = final_mask
    return tcell_subpops_dct


def union(lst):
    mask = lst[0]
    for li in lst[1:]:
        mask = np.logical_or(mask, li)
    return mask

mhc_i_hla = ['HLA-A','HLA-B','HLA-C', 'HLA-E']
mhc_ii_hla = ['HLA-DPA1','HLA-DPB1','HLA-DQA1','HLA-DQB1','HLA-DRA','HLA-DRB1','HLA-DRB5']

def subtype_mhc_expression(tcell_subtype, compare_cell_types, mhc_alleles, gene_list, threshold=0.1, cd4_mask=None, log_threshold=6):
    subset = expression_matrix_df[expression_matrix_df["Cell_Type_Upd"] == tcell_subtype]
    if cd4_mask is not None:
        print("Using Mask")
        subset = subset[cd4_mask]

    per_label = {0: defaultdict(list), 1: defaultdict(list)}

    _dfs_submasks = defaultdict(list)
    for i, (gid, label) in enumerate(tqdm(sorted(set(map(tuple, expression_matrix_df[["Graph_ID", "Label"]].values)), key=lambda t: t[1]))):
        _, run, _, fov = gid.split("_")
        run, fov = int(run), int(fov)

        graph = data_handling.load_omicsgraph(f'data/CosMx/graphs_py/complete/{gid}.p')

        scored_cells = dict()
        for vid, idws in subset[subset["Graph_ID"] == gid][["Vertex_ID", "IDWS_Score"]].values:
            if vid not in graph.vertices:
                print(vid)
                continue

            khop = set(graph.get_khop_neighborhood(vid, k=3))
            khop.add(vid)

            khop_mask = np.logical_and(expression_matrix_df["Graph_ID"] == gid, expression_matrix_df["Vertex_ID"].isin(khop))
            for cell_type in compare_cell_types:
                khop_submask = np.logical_and(khop_mask, expression_matrix_df["Cell_Type_Upd"] == cell_type)
                if np.count_nonzero(khop_submask) > 0:
                    _dfs_submasks[cell_type].append((expression_matrix_df[khop_submask], idws))

    jiggle = lambda mask, idx, f: np.ones(np.count_nonzero(mask)) * idx + np.random.normal(0,f,np.count_nonzero(mask))
    jiggle_param = 0.1

    def bound_vals(arr, bound = log_threshold):
        arr[arr > bound] = bound
        return arr

    per_cell_type = defaultdict(dict)

    for idx, ct in enumerate(tqdm(compare_cell_types)):
        per_gene = {(0, True): defaultdict(list), (0, False): defaultdict(list),
                   (1, True): defaultdict(list), (1, False): defaultdict(list)}

        dat = list()
        for dfi, idws in tqdm(_dfs_submasks[ct]):
            l = list(set(dfi["Label"].values))[0]
            for e, gi in zip(np.max(dfi[gene_list].to_numpy(), axis=0), gene_list):
                per_gene[(l,e > 0)][gi].append(idws)


        excluded_genes = list()
        for li in [0,1]:
            results, ps, genes_subset = list(), list(), list()
            expressed, not_expressed = (li, True), (li, False)

            for gi in gene_list:
                if len(per_gene[expressed][gi]) < 10 or  len(per_gene[not_expressed][gi]) < 10:
                    excluded_genes.append(gi)
                    continue
                pi = stats.mannwhitneyu(per_gene[expressed][gi], per_gene[not_expressed][gi], alternative='two-sided').pvalue
                ps.append(pi); genes_subset.append(gi)

            print(f'Excluded {len(excluded_genes)} Genes for label {li} due to insufficient samples.')
            print("Genes are: ", " ".join(excluded_genes))

            hla_gene_mask = np.array([gi in mhc_alleles for gi in genes_subset])

            ps = np.array(ps)
            ps_adj = stats.false_discovery_control(ps, method='by')
            mask = ps_adj <= threshold

            mask_hla = np.logical_and(hla_gene_mask, mask)
            mask_no_hla = np.logical_and(mask, np.logical_not(hla_gene_mask))
            mask_N = np.count_nonzero(mask)

            neg_mask = np.logical_and(np.logical_not(mask), np.logical_not(hla_gene_mask))
            print(ct, li, np.array(genes_subset)[hla_gene_mask], ps_adj[hla_gene_mask])

            per_cell_type[ct][li] = list(zip(genes_subset, ps_adj))

    return per_cell_type

def plot_tcell_significance(signifs_dict, mhc_alleles, threshold: float = 0.05, bound: float = 1e-6, figsize = (2.5, 7.5)):

    def _filter_genes(lst):
        sublst = {gi:vi for gi, vi in lst if gi in mhc_alleles}
        return [sublst.get(gi, np.nan) for gi in mhc_alleles]

    logbound = -np.log10(bound)
    logthresh = -np.log10(threshold)

    def _plot_imshow(rows, ax):
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list('bwr_gi', ['w', 'w', '#A45CA4'])
        cmap.set_bad(color="#A9A9A9")
        import matplotlib.colors as colors
        norm = colors.TwoSlopeNorm(vcenter=logthresh, vmin=0, vmax=logbound)

        dat = -np.log10(np.array(rows).T)
        dat[dat > logbound] = logbound
        im = ax.imshow(-np.log10(np.array(rows).T), cmap=cmap, norm=norm)

        ax.set_xticks(np.arange(0, dat.shape[1], 1) + 0.5, minor=True)
        ax.set_yticks(np.arange(0, dat.shape[0], 1) + 0.5, minor=True)
        ax.grid(True, color='k', linewidth=1, which='minor')

        return im

    fig, axes = plt.subplots(1,2,figsize=figsize, sharey=True)
    cell_types = sorted(signifs_dict.keys())

    nonresponder = [signifs_dict[ct][0] for ct in cell_types]
    im = _plot_imshow(list(map(_filter_genes, nonresponder)), axes[0])

    responder = [signifs_dict[ct][1] for ct in cell_types]
    im = _plot_imshow(list(map(_filter_genes, responder)), axes[1])

    axes[0].set_yticks(np.arange(len(mhc_alleles)), mhc_alleles)
    axes[0].set_xticks(np.arange(len(cell_types)), cell_types, rotation=90)
    axes[1].set_xticks(np.arange(len(cell_types)), cell_types, rotation=90)

    return fig

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("graphs_dir", type=str)
    parser.add_argument("reasoning_dir", type=str)
    parser.add_argument("cell_typing_file", type=str)
    parser.add_argument("-p", "--distance_parameter", type=str, default="2") 
    parser.add_argument("--idw_scores_filename", type=str, default="idw_scores.npz")
    parser.add_argument("--output_fname", type=str, default="hla_dist.{0}.{1}")
    opts = parser.parse_args()
    
    ofpath_fmt = os.path.join(record.plots_dir, opts.output_fname) 
    
    # Load in data
    _, subgraph_labels, subgraphs_ids, vertices = reasoning.load_model_precomputed_embedding(record.cell_embedding_file)
    idw_scores = np.load(os.path.join(record.embeddings_dir,opts.idw_scores_filename))[f'p_{opts.distance_parameter}']
    graph_ids = np.array([sgi.split("_sg_")[0] for sgi in subgraph_ids])
    
    gene_list = None
    n_cosmx_genes = 960
    markers_combined = np.zeros((len(graph_ids), n_cosmx_genes))
    for gid in set(graph_ids):
        graph_vertices = vertices[graph_ids == gid]
        
        igraph = data_handling.load_omicsgraph(os.path.join(opts.graphs_dir, f'{gid}.h5py'))
        ivertices = igraph.vertices
        reordered_idxes = np.array([np.argwhere(ivertices == vi).flatten()[0] for vi in graph_vertices])

        markers_combined[graph_ids == gid] = igraph.get_node_data()[1][reordered_idxes]
        gene_list = igraph.markers
    
    cell_type_dict = defaultdict(dict)
    for graph_id, cell_id, cell_type in csv.reader(opts.cell_typing_file, 'r'):
        cell_type_dict[graph_id][cell_id] = cell_type
    cell_types = [cell_type_dict[gid].get(vid, "Untyped") for gid, vid in zip(graph_ids, vertices)]

    data = {
            "Graph_ID": graph_ids,
            "Subgraph_ID": subgraph_ids,
            "Vertex_ID": vertices,
            "Label": subgraph_labels,
            "IDWS_Score": idw_scores,
            "Cell_Type_Upd": cell_types,
            **{marker:markers_combined[:,i] for i, marker in enumerate(gene_list)}
            }

    expression_matrix_df = pd.DataFrame(data)
    
    # Compute CD4 T cell sub-assignment
    cd4_t_subset = expression_matrix_df[expression_matrix_df["Cell_Type_Upd"] == "T.CD4"]
    masks = assign_cd4(cd4_t)

    # Compute Significance for CD4 T-cell subsets
    for subtype in ["Th1", "Th2", "Naive"]:
        cd4_subset_signifs_per_ct = subtype_mhc_expression("T.CD4", ["Macrophage", "B.cell"], mhc_ii_hla, gene_list, threshold=0.01, cd4_mask=masks[subtype])
        fig = plot_tcell_significance(cd4_subset_signifs_per_ct, mhc_ii_hla)
        fig.savefig(ofpath_fmt.format(subtype, "png"), bbox_inches='tight', transparent=True, dpi=360)
        fig.savefig(ofpath_fmt.format(subtype, "svg"), bbox_inches='tight', transparent=True)

    # Compute CD8 T-cell significance
    cd8_signifs_per_ct = subtype_mhc_expression("T.CD8", ["Mal", "CAF", "Endo."], mhc_i_hla, gene_list, threshold=0.01)
    fig = plot_tcell_significance(cd8_subset_signifs_per_ct, mhc_i_hla)
    fig.savefig(ofpath_fmt.format(subtype, "png"), bbox_inches='tight', transparent=True, dpi=360)
    fig.savefig(ofpath_fmt.format(subtype, "svg"), bbox_inches='tight', transparent=True)
