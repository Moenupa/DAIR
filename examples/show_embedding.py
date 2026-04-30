import os.path as osp

import numpy as np

from dair.cacheio import load_single_file
from dair.constants import SEED
from dair.plot import get_1d_gt_labels_from_path, plot_tsne_against_selection

DEFAULT_MAX_DOTS_PER_DATASET = 3000


def get_all_vectors(
    path: str,
    max_dots_per_dataset: int | None = DEFAULT_MAX_DOTS_PER_DATASET,
) -> np.ndarray:
    data = load_single_file(path).float().numpy()
    if max_dots_per_dataset is not None and len(data) > max_dots_per_dataset:
        rng = np.random.default_rng(SEED)
        data = rng.choice(
            data, size=min(max_dots_per_dataset, len(data)), replace=False
        )
    return data


def plot_tsne(
    paths: list[str],
    save_to: str | None = None,
    save_w: int = 8,
    save_h: int = 8,
    dot_size: int = 16,
    dot_alpha: float = 0.125,
    save_dir: str = "fig",
    max_dots_per_dataset: int | None = DEFAULT_MAX_DOTS_PER_DATASET,
) -> None:
    per_file_embeddings = [
        get_all_vectors(path, max_dots_per_dataset=max_dots_per_dataset)
        for path in paths
    ]

    per_file_label = get_1d_gt_labels_from_path(paths)
    gt_labels = []
    for eb, label in zip(per_file_embeddings, per_file_label):
        gt_labels.extend([label] * len(eb))

    if save_to is None:
        save_to = f"{save_dir}/{osp.basename(paths[0])}.jpg"

    plot_tsne_against_selection(
        np.vstack(per_file_embeddings),
        save_to=save_to,
        gt_labels=gt_labels,
        fake_labels=None,
        save_h=save_h,
        save_w=save_w,
        dot_size=dot_size,
    )


if __name__ == "__main__":
    import typer

    typer.run(plot_tsne)
