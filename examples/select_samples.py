import logging
from enum import StrEnum, auto
from itertools import chain

import torch
import typer
from datasets import concatenate_datasets

from dair.cacheio import load_embeddings_or_scores
from dair.dataio import load_dataset_by_partialID
from dair.ops.embeddings import (
    calc_divbased_priority_cluster_probs,
    get_cluster_ids_and_centers,
)
from dair.ops.scores import calc_scorebased_cluster_probs
from dair.plot import plot_tsne_against_selection
from dair.selection import (
    IntraClusterSelection,
    select_cluster_stratified,
)


class EmbeddingTypes(StrEnum):
    """All supported embedding‑type identifiers."""

    feat_tokenlast_layer_0 = auto()
    feat_tokenlast_layer_mid = auto()
    feat_tokenlast_layer_n = auto()
    feat_tokenmean_layer_0 = auto()
    feat_tokenmean_layer_mid = auto()
    feat_tokenmean_layer_n = auto()
    grad_tokenlast_layer_0 = auto()
    grad_tokenlast_layer_mid = auto()
    grad_tokenlast_layer_n = auto()
    grad_tokenmean_layer_0 = auto()
    grad_tokenmean_layer_mid = auto()
    grad_tokenmean_layer_n = auto()


class ScoreTypes(StrEnum):
    """All supported score‑type identifiers."""

    el2n = auto()
    entropy_on_labels = auto()
    entropy = auto()
    loss = auto()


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
    prob_type: EmbeddingTypes | None = None,
    # prob_type: EmbeddingTypes | ScoreTypes | None = None,
    method: IntraClusterSelection = IntraClusterSelection.random,
    plot: bool = True,
    plot_to: str | None = None,
    save_to: str | None = None,
):
    # {model_name_and_data_name: {statistic_name: value}}
    per_model_stats = load_embeddings_or_scores(paths, incl, excl)

    gt_size_per_model = {k: len(v["el2n"]) for k, v in per_model_stats.items()}

    # but online learning setting assumes we do not have GT labels
    # instead, we only have fake labels by clustering
    embeddings = torch.cat([v[embedding_type] for v in per_model_stats.values()])
    scores = (
        torch.cat([v[score_type] for v in per_model_stats.values()])
        if score_type is not None
        else None
    )

    # 1. cluster into fake labels, n_clusters as a hyperparam
    per_sample_clusterid, per_cluster_centeroid = get_cluster_ids_and_centers(
        embeddings, n_clusters=n_clusters
    )
    cluster_probs: torch.Tensor | None = None
    if prob_type is not None:
        # load source values for calculating probs
        cluster_probs = torch.cat([v[prob_type] for v in per_model_stats.values()])
        # then calculate according to type of source
        if prob_type in ScoreTypes:
            cluster_probs = calc_scorebased_cluster_probs(
                cluster_probs, per_sample_clusterid, per_cluster_centeroid
            )
        elif prob_type in EmbeddingTypes:
            cluster_probs = calc_divbased_priority_cluster_probs(
                cluster_probs, per_sample_clusterid, per_cluster_centeroid
            )
        else:
            raise ValueError(f"Unsupported prob_type: {prob_type}")

    # 2. selection samples by method
    # and returns a global selection mask (i.e. all datasets combined)
    selection_mask = select_cluster_stratified(
        per_sample_clusterid=per_sample_clusterid,
        budget=budget,
        method=method,
        scores=scores,
        embeddings=embeddings,
        per_cluster_probs=cluster_probs,
    )

    if save_to is not None:
        global_dataset = concatenate_datasets(
            [load_dataset_by_partialID(k) for k in per_model_stats.keys()]
        )
        # apply selection mask to global dataset and save
        global_dataset.select(selection_mask.nonzero()[0]).save_to_disk(save_to)

    if plot:
        plot_tsne_against_selection(
            embeddings=embeddings.cpu().float().numpy(),
            save_to=plot_to or "fig/selection_tmp.jpg",
            selection_mask=selection_mask,
            fake_labels=per_sample_clusterid.cpu().numpy(),
            # use gt_size_per_model for gt labels
            gt_labels=list(
                chain.from_iterable([k] * v for k, v in gt_size_per_model.items())
            ),
        )


if __name__ == "__main__":
    typer.run(main)
