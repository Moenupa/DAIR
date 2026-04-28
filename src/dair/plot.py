"""Visualisation helpers for selection and clustering results."""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_tsne_selection(
    embeddings: np.ndarray,
    selection_mask: np.ndarray,
    labels: list[str] | None = None,
    save_to: str = "tsne_selection.png",
    save_h: int = 10,
    save_w: int = 10,
    pca_kwargs: dict | None = None,
    tsne_kwargs: dict | None = None,
    seed: int = 42,
) -> None:
    """t-SNE map highlighting selected vs unselected samples.

    Args:
        embeddings (np.ndarray): array of shape (n_samples, dim) containing the embeddings to project.
        selection_mask (np.ndarray): boolean mask of length n_samples, True for selected samples.
        labels (list[str] | None, optional): optional per-sample string labels (e.g. source dataset name)
            used to colour-code the unselected background points. Defaults to None.
        save_to (str, optional): where to save the PNG. Defaults to "tsne_selection.png".
        save_h (int, optional): height of the saved PNG in inches. Defaults to 10.
        save_w (int, optional): width of the saved PNG in inches. Defaults to 10.
        pca_kwargs (dict | None, optional): extra keyword arguments forwarded to :class:`sklearn.decomposition.PCA`. Defaults to None.
        tsne_kwargs (dict | None, optional): extra keyword arguments forwarded to :class:`sklearn.manifold.TSNE`. Defaults to None.
        seed (int, optional): random state for TSNE. Defaults to 42.
    """
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    pca_kwargs: dict = (
        pca_kwargs
        or {
            "n_components": 50,
            "svd_solver": "randomized",
        }
    ) | {"random_state": seed}
    embeddings = PCA(**pca_kwargs).fit_transform(embeddings)

    tsne_kwargs: dict = (tsne_kwargs or {}) | {"random_state": seed, "n_jobs": -1}
    coords = TSNE(n_components=2, **tsne_kwargs).fit_transform(embeddings)

    mask_sel = selection_mask
    mask_unsel = ~mask_sel

    fig, ax = plt.subplots(figsize=(save_w, save_h))

    if labels is not None:
        unique_labels = sorted(set(labels))
        palette = sns.color_palette("tab10", len(unique_labels))
        label_to_color = dict(zip(unique_labels, palette))
        colors_unsel = [label_to_color[labels[i]] for i in np.where(mask_unsel)[0]]
        ax.scatter(
            coords[mask_unsel, 0],
            coords[mask_unsel, 1],
            c=colors_unsel,
            s=6,
            alpha=0.25,
            linewidths=0,
            label=None,
        )
        # legend proxies for label groups
        for lbl, col in label_to_color.items():
            ax.scatter([], [], c=[col], s=20, label=lbl, alpha=0.6)
    else:
        ax.scatter(
            coords[mask_unsel, 0],
            coords[mask_unsel, 1],
            c="steelblue",
            s=6,
            alpha=0.25,
            linewidths=0,
            label="unselected",
        )

    ax.scatter(
        coords[mask_sel, 0],
        coords[mask_sel, 1],
        c="crimson",
        s=12,
        alpha=0.7,
        linewidths=0,
        label=f"selected ({selection_mask.sum()})",
        zorder=3,
    )

    ax.legend(markerscale=2, fontsize=8, loc="best")
    ax.set_title(
        f"t-SNE  –  {selection_mask.sum()} / {len(embeddings)} selected",
        fontsize=11,
    )
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(save_to, dpi=150)
    plt.close(fig)
    print(f"Saved {save_to}")


def plot_cluster_gt_heatmap(
    cluster_labels: np.ndarray,
    gt_labels: np.ndarray | list[str],
    output_path: str = "cluster_vs_gt.png",
) -> None:
    """Heatmap of cluster assignment vs ground-truth labels.

    Each row represents a ground-truth class; each column a cluster.
    Cell values show the fraction of that GT class found in each cluster.

    Args:
        cluster_labels: (n_samples,) integer array of predicted cluster IDs.
        gt_labels: (n_samples,) array of ground-truth class labels (int or str).
        output_path: Where to save the PNG.
    """
    gt_arr = np.asarray(gt_labels)
    unique_gt = sorted(set(gt_arr.tolist()))
    n_gt = len(unique_gt)
    gt_to_row = {g: i for i, g in enumerate(unique_gt)}

    n_clusters = int(cluster_labels.max()) + 1
    contingency = np.zeros((n_gt, n_clusters), dtype=int)
    for g, c in zip(gt_arr, cluster_labels):
        contingency[gt_to_row[g], int(c)] += 1

    row_sums = contingency.sum(axis=1, keepdims=True)
    contingency_norm = np.divide(
        contingency,
        row_sums,
        where=row_sums > 0,
        out=np.zeros_like(contingency, dtype=float),
    )

    fig, ax = plt.subplots(figsize=(max(8, n_clusters), max(4, n_gt)))
    sns.heatmap(
        contingency_norm,
        annot=True,
        fmt=".2f",
        xticklabels=[f"C{i}" for i in range(n_clusters)],
        yticklabels=[str(g) for g in unique_gt],
        ax=ax,
        vmin=0,
        vmax=1,
    )
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Ground Truth")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved {output_path}")
