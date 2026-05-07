import logging
from itertools import chain

import torch
import typer
from datasets import concatenate_datasets

from dair.cacheio import (
    EmbeddingTypes,
    ProbTypes,
    ScoreTypes,
    load_embeddings_or_scores,
)
from dair.dataio import load_dataset_by_partialID
from dair.plot import plot_cluster_gt_heatmap, plot_tsne_against_selection
from dair.selection import (
    IntraClusterSelection,
    select_samples_by_clustering,
)

logger = logging.getLogger(__name__)


def main(
    # shrink to 5% of the original size
    budget: float = 0.05,
    n_clusters: int = 10,
    paths: list[str] | None = None,
    incl: list[str] | None = [
        r".*imagenet-r.*ImageNet-R.*",
        r".*iconqa.*IconQA.*",
        r".*pathvqa.*PathVQA.*",
        r".*vizwiz.*VizWiz.*",
        r".*flickr30k.*Flickr30k.*",
        r".*sclevr.*SuperCLEVR.*",
    ],
    excl: list[str] | None = [],
    embedding_type: EmbeddingTypes = typer.Option(
        default=EmbeddingTypes.embedding,
        help="Embedding type for clustering, shape (n_samples, dim).",
    ),
    prob_type: ProbTypes | None = typer.Option(
        default=None,
        help="Type for weighted clustering. None means uniform clusters.",
    ),
    score_type: ScoreTypes | None = typer.Option(
        default=None,
        help="Score type for intra-cluster selection, shaped (n_samples,).",
    ),
    method: IntraClusterSelection = typer.Option(
        default=IntraClusterSelection.rand,
        help="Method for intra-cluster selection.",
    ),
    plot_dir: str | None = None,
    save_dir: str | None = None,
    save_alias: str = "replay",
):
    exp_name = f"{method.name}.{embedding_type.name}"
    if score_type is not None:
        exp_name += f".sc{score_type.name}"
    if prob_type is not None:
        exp_name += f".prob{prob_type.name}"
    logger.warning(f"Running experiment: {exp_name}")

    # {model_data_pair: {statistic_name: value}}
    per_modeldata_pair_stats = load_embeddings_or_scores(paths, incl, excl)
    per_sample_clusterid, selection_mask = select_samples_by_clustering(
        per_model_stats=per_modeldata_pair_stats,
        budget=budget,
        n_clusters=n_clusters,
        method=method,
        embedding_type=embedding_type,
        score_type=score_type,
        prob_type=prob_type,
    )

    # report how many samples are selected for each model/data pair
    # be aware: values in per_model_stats is not all of the same length
    for model_data_pair, stats in per_modeldata_pair_stats.items():
        n_samples = len(stats[embedding_type])
        n_selected = selection_mask[:n_samples].sum().item()
        logger.warning(
            f"Selected {n_selected / n_samples:.2%}={n_selected:5d}/{n_samples:5d} from {model_data_pair}"
        )
        # remove the used samples from the selection mask
        selection_mask = selection_mask[n_samples:]

    if save_dir is not None:
        global_dataset = concatenate_datasets(
            [
                load_dataset_by_partialID(dataset_id)
                for _, dataset_id in per_modeldata_pair_stats.keys()
            ]
        )
        logger.warning(f"Loaded original dataset {len(global_dataset)}")
        # apply selection mask to global dataset and save
        global_dataset = global_dataset.select(selection_mask.nonzero()[0])
        logger.warning(
            f"Saving selection {len(global_dataset)} to {save_dir}/{save_alias}.{exp_name}"
        )
        global_dataset.save_to_disk(f"{save_dir}/{save_alias}.{exp_name}")

    # gt labels = [key] * len(value) for each model
    embeddings = torch.cat(
        [v[embedding_type] for v in per_modeldata_pair_stats.values()]
    )
    gt_labels = list(
        chain.from_iterable(
            [k[1]] * len(v[ScoreTypes.el2n])
            for k, v in per_modeldata_pair_stats.items()
        )
    )
    if plot_dir is not None:
        plot_tsne_against_selection(
            embeddings=embeddings.cpu().float().numpy(),
            save_to=f"{plot_dir}/selection.{exp_name}.jpg",
            selection_mask=selection_mask,
            gt_labels=gt_labels,
        )
        plot_cluster_gt_heatmap(
            n_clusters=n_clusters,
            fake_labels=per_sample_clusterid.tolist(),
            gt_labels=gt_labels,
            save_to=f"{plot_dir}/cluster.{exp_name}.jpg",
        )


if __name__ == "__main__":
    typer.run(main)
