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
    # include testset in seen (previously trained or recently trained)
    incl: list[str] | None = [
        r".*imagenet-r.*ImageNet-R.*",
        r".*iconqa.*IconQA.*",
        r".*pathvqa.*PathVQA.*",
        r".*vizwiz.*VizWiz.*",
        r".*flickr30k.*Flickr30k.*",
        r".*sclevr.*SuperCLEVR.*",
    ],
    # by default, exclude newest trainset=testset,
    # because replay does not make sense for newly trained models
    excl: list[str] | None = [
        r".*imagenet-r_train/.*ImageNet-R.*",
        r".*iconqa_train/.*IconQA.*",
        r".*pathvqa_train/.*PathVQA.*",
        r".*vizwiz_train/.*VizWiz.*",
        r".*flickr30k_train/.*Flickr30k.*",
        r".*sclevr_train/.*SuperCLEVR.*",
    ],
    # embeddings of shape (n_samples, embedding_dim)
    embedding_type: EmbeddingTypes = EmbeddingTypes.grad_tokenmean_layer_n,
    # scores of shape (n_samples,)
    score_type: ScoreTypes | None = None,
    # prob type for weighted budget allocation, e.g. cluster-wise mean or std of scores
    # can be either score or embedding
    # None means uniform budget allocation
    prob_type: ProbTypes | None = None,
    method: IntraClusterSelection = IntraClusterSelection.rand,
    method2: IntraClusterSelection | None = None,
    plot_dir: str | None = None,
    save_dir: str | None = None,
    save_alias: str = "replay",
):
    exp_name = f"{method.name}.{embedding_type.name}"
    if score_type is not None:
        exp_name += f".sc{score_type.name}"
    if prob_type is not None:
        exp_name += f".prob{prob_type.name}"
    logger.info(f"Running experiment: {exp_name}")

    # {model_name_and_data_name: {statistic_name: value}}
    per_model_stats = load_embeddings_or_scores(paths, incl, excl)
    per_sample_clusterid, selection_mask = select_samples_by_clustering(
        per_model_stats=per_model_stats,
        budget=budget,
        n_clusters=n_clusters,
        method=method,
        embedding_type=embedding_type,
        score_type=score_type,
        prob_type=prob_type,
    )

    embeddings = torch.cat([v[embedding_type] for v in per_model_stats.values()])

    if save_dir is not None:
        global_dataset = concatenate_datasets(
            [
                load_dataset_by_partialID(dataset_id)
                for _, dataset_id in per_model_stats.keys()
            ]
        )
        logger.info(f"Loaded original dataset {len(global_dataset)}")
        # apply selection mask to global dataset and save
        global_dataset = global_dataset.select(selection_mask.nonzero()[0])
        logger.info(
            f"Saving selection {len(global_dataset)} to {save_dir}/{save_alias}.{exp_name}"
        )
        global_dataset.save_to_disk(f"{save_dir}/{save_alias}.{exp_name}")

    # gt labels = [key] * len(value) for each model
    gt_labels = list(
        chain.from_iterable(
            [k[1]] * len(v[ScoreTypes.el2n]) for k, v in per_model_stats.items()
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
