import os

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import umap

import SORBET.data_handling as data_handling
import SORBET.reasoning as reasoning

def plot_leading_pca_comparison(pcs: np.ndarray, idws_scores: np.ndarray, labels: np.ndarray, explained_variance_ratios: list, knn: int = 50,
        output_dir: str = None, filename: str = "idws_nonmatched_center_cell_pca12_propensity"):
    """Creates the PCA plot for the main text. 
    """
    # Filter for cell niches with strong scores
    large_idws_mask = np.abs(idws_scores) >= 0.5
    
    pcs = pcs[large_idws_mask]
    idws_scores = idws_scores[large_idws_mask]
    labels = labels[large_idws_mask]

    fig, axes = plt.subplots(1,2,figsize=(10,5))
    
    # PCA: Color mislabeled cell niches
    ax = axes[0]
       
    c = np.array(["#EE2B5E" if idws > 0 else "#1A99D5" for idws in idws_scores])

    mislabeled = np.logical_and(labels == 0, idws_scores >= 0.5)

    ax.scatter(pcs[np.logical_not(mislabeled)][:,0], pcs[np.logical_not(mislabeled)][:,1], c=c[np.logical_not(mislabeled)], s=0.5, alpha=0.5)
    ax.scatter(pcs[mislabeled][:,0], pcs[mislabeled][:,1], c='k', s=2.5)

    ev1, ev2 = explained_variance_ratios[:2] 
    ax.set_xlabel(f'PC1 ({100 * ev1:.1f}% EV)'); ax.set_ylabel(f'PC2 ({100 * ev2:.1f}% EV)')
    ax.grid(True)
    
    handles = [
        Line2D([], [], color='w', markerfacecolor="#EE2B5E", marker='o'),
        Line2D([], [], color='w', markerfacecolor="#1A99D5", marker='o'),
        Line2D([], [], color="w", markerfacecolor='k', marker='o')
    ]

    ax.legend(handles, ["Match - Responder", "Match - Non-responder", "Mismatch - Non-responder"])

    # Density by Neighbor:
    ax = axes[1]

    nn = NearestNeighbors(n_neighbors=knn)
    nn.fit(pcs)

    negative_correct = pcs[np.logical_and(idws_scores <= -0.5, labels == 0)]
    positive_correct = pcs[np.logical_and(idws_scores >= 0.5, labels == 1)]
    positive_incorrect = pcs[np.logical_and(idws_scores >= 0.5, labels == 0)]

    dist_neg = np.array([np.count_nonzero(labels[row] == 1) for row in nn.kneighbors(negative_correct)[1]])
    dist_pos = np.array([np.count_nonzero(labels[row] == 1) for row in nn.kneighbors(positive_correct)[1]])
    dist_mismatch = np.array([np.count_nonzero(labels[row] == 1) for row in nn.kneighbors(positive_incorrect)[1]])

    for arr, ci, li in zip([dist_pos, dist_neg, dist_mismatch], ["#EE2B5E" ,"#1A99D5",  "k"], ["Match - Responder", "Match - Non-responder", "Mismatch - Non-responder"]):
        ax.hist(arr / knn, bins=np.linspace(0,1,21), color=ci, density=True, alpha=0.4, edgecolor=ci, lw=1.5, label=li)
    
    # Convert Histogram to PDF
    yticks = ax.get_yticks()
    ax.set_yticks(yticks,np.round(yticks/21,2))
    ax.set_xlabel("k-NN Labeled Responders (Fraction)")
    ax.set_ylabel("Density")
    ax.grid(True)
    ax.set_xlim(-0.05, 1.05)
    ax.legend()
    
    if output_dir is not None:
        ofile = os.path.join(output_dir, filename) 
        fig.savefig(ofile + ".svg", bbox_inches='tight', transparent=True)
        fig.savefig(ofile + ".png", dpi=360, bbox_inches='tight', transparent=True)
 

def plot_topk_pca_comparison(pcs: np.ndarray, pc_components: np.ndarray, idws_scores: np.ndarray, labels: np.ndarray, explained_variance_ratios: list, 
        markers: np.ndarray, n_components: int = 5, n_markers: int = 25,
        output_dir: str = None, filename: str = "idws_nonmatched_center_cell_top_{0}_pca_biplot"):
    """Plots the supplementary comparison among multiple PCs (+ BiPlot). 
    """
    # Filter for cell niches with strong scores
    large_idws_mask = np.abs(idws_scores) >= 0.5
    
    pcs = pcs[large_idws_mask]
    idws_scores = idws_scores[large_idws_mask]
    labels = labels[large_idws_mask]
    
    mislabeled = np.logical_and(labels == 0, idws_scores >= 0.5)
    
    c = np.array(["#EE2B5E" if idws > 0 else "#1A99D5" for idws in idws_scores])

    fig, axes = plt.subplots(n_components,n_components,figsize=(5 * n_components,5 * n_components))
    for i in range(n_components):
        for j in range(i+1,n_components):
            ax = axes[j,i]
            
            ax.scatter(pcs[np.logical_not(mislabeled)][:,0], pcs[np.logical_not(mislabeled)][:,1], c=c[np.logical_not(mislabeled)], s=0.5, alpha=0.5)
            ax.scatter(pcs[mislabeled][:,0], pcs[mislabeled][:,1], c='k', s=2.5)
            ax.grid(True)

            ax = axes[i,j]
            component_norms = np.sqrt(np.square(pc_components[i]) + np.square(pc_components[j]))

            not_labeled = np.ones_like(component_norms).astype(bool)
            not_labeled[np.argsort(component_norms)[-n_markers:]] = False
            labeled = np.logical_not(not_labeled)
            ax.scatter(pc_components[i][not_labeled], pc_components[j][not_labeled], s=3, c='#DCDCDC')
            
            ax.scatter(pc_components[i][labeled], pc_components[j][labeled], s=10, c='#A45CA4')
            for mi, xi, yi in zip(markers[labeled], pc_components[i][labeled], pc_components[j][labeled]):
                ax.plot([0,xi], [0,yi], c='#A45CA4')
                ax.annotate(mi, (xi, yi))
            ax.grid(True)

        bins = np.linspace(np.min(pcs[:,i]), np.max(pcs[:,i]), 21)
        neg_filter = np.logical_and(idws_scores <= -0.5, labels == 0)
        axes[i,i].hist(pcs[neg_filter][:,i], bins=bins, color='#1A99D5', density=True, histtype='step', stacked=True, fill=False)
        pos_filter = np.logical_and(idws_scores >= 0.5, labels == 1) 
        axes[i,i].hist(pcs[pos_filter][:,i], bins=bins, color='#EE2B5E', density=True,histtype='step', stacked=True, fill=False)
        axes[i,i].hist(pcs[mislabeled][:,i], bins=bins, color='k', density=True, histtype='step', stacked=True, fill=False)
        
        axes[i,0].set_ylabel(f'PC{i+1} (EV: {explained_variance_ratios[i]*100:.1f}%)')
        axes[n_components-1,i].set_xlabel(f'PC{i+1} (EV: {explained_variance_ratios[i]*100:.1f}%)')
    
    if output_dir is not None:
        ofile = os.path.join(output_dir, filename.format(n_components)) 
        fig.savefig(ofile + ".svg", bbox_inches='tight', transparent=True)
        fig.savefig(ofile + ".png", dpi=360, bbox_inches='tight', transparent=True)

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("graphs_directory", type=str)
    parser.add_argument("processing_key", type=str,
        help="OmicsGraph node-data key. Use non_normalized (raw counts); the\n"
             "script applies log10(x+1) downstream, so bounded keys such as\n"
             "spanorm_to_range collapse the PCA to the origin and must be avoided.")
    parser.add_argument("reasoning_dir", type=str)
    parser.add_argument("-k", "--nearest_neighbors", type=int, default=50)
    parser.add_argument("--num_components", type=int, default=5)
    parser.add_argument("--num_markers", type=int, default=25)
    parser.add_argument("-p", "--distance_parameter", type=str, default="2") 
    parser.add_argument("--idw_scores_filename", type=str, default="idw_scores.npz")
    opts = parser.parse_args()

    record = reasoning.create_data_split_record(opts.reasoning_dir)
    
    _, labels, subgraphs, vertices = reasoning.load_model_precomputed_embedding(record.cell_embedding_file)
    labels = np.asarray(labels).reshape(labels.shape[0], -1)[:, 0]
    idw_scores = np.load(os.path.join(record.embeddings_dir,opts.idw_scores_filename))[f'p_{opts.distance_parameter}']
 
    # TODO: Load markers data
    num_cosmx_markers = 960
    expression_vals = np.zeros((labels.shape[0], num_cosmx_markers))
    
    graphs_list = np.array([sgi.split("_sg_")[0] for sgi in subgraphs])
    for graph in set(graphs_list):
        graph_mask = graphs_list == graph
        igraph = data_handling.load_omicsgraph(os.path.join(opts.graphs_directory, f'{graph}.h5py'))
        node_data = igraph.get_node_data(opts.processing_key)[1]
        markers = np.array(igraph.markers)
        
        vertex_to_position = {int(vertex): idx for idx, vertex in enumerate(igraph.vertices)}
        vertex_mask = np.array([vertex_to_position[int(vertex)] for vertex in vertices[graph_mask]], dtype=int)
        expression_vals[graph_mask] = node_data[vertex_mask]

    if opts.processing_key != "non_normalized":
        print(f"[warn] processing_key={opts.processing_key!r}: log10(x+1) on a\n"
              f"       normalized/bounded key collapses the PCA. The manuscript\n"
              f"       Fig. 3 / sfig.9 use non_normalized raw counts.")
    expression_vals = np.log10(np.array(expression_vals) + 1)

    pca = PCA(n_components=opts.num_components)
    pcs = pca.fit_transform(expression_vals)

    plot_leading_pca_comparison(pcs, idw_scores, labels, pca.explained_variance_ratio_, knn=opts.nearest_neighbors, output_dir=record.plots_dir)
    plot_topk_pca_comparison(pcs, pca.components_, idw_scores, labels, pca.explained_variance_ratio_, markers=markers,
            n_components=opts.num_components, n_markers = opts.num_markers, output_dir=record.plots_dir)
