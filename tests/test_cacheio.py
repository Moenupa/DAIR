import pytest

from dair.cacheio import (
    EmbeddingTypes,
    ProbTypes,
    ScoreTypes,
    load_embeddings_or_scores,
)


@pytest.fixture()
def sample_out():
    return load_embeddings_or_scores(
        [".cache/train/hf"], path_incl_regex=[".*PathVQA.*"], max_workers=0
    )


@pytest.mark.parametrize(
    "eb_or_score_type",
    [
        *EmbeddingTypes,
        *ScoreTypes,
        *ProbTypes,
    ],
)
def test_load_embeddings_or_scores_types(sample_out: dict, eb_or_score_type: str):
    for (model_name, dataset_id), eb_or_scores in sample_out.items():
        assert eb_or_score_type in eb_or_scores, (
            f"Missing {eb_or_score_type} for {model_name}/{dataset_id}"
        )
        assert len(eb_or_scores[eb_or_score_type]) == len(eb_or_scores["loss"])


if __name__ == "__main__":
    out = load_embeddings_or_scores(
        [".cache/train/hf:imagenet-r_train:iconqa_train:pathvqa_train"],
        path_incl_regex=[".*PathVQA.*", ".*IconQA.*"],
        max_workers=0,
    )
