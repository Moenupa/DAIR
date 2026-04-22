import os
import os.path as osp


def get_save_path(
    save_dir: str, model_path: str, dataset_path: str, subset: str, filename: str
):
    model_id = model_path.rstrip("/").split("/")[-2:]

    save_dir = osp.join(save_dir, *model_id, osp.basename(dataset_path), subset)
    os.makedirs(save_dir, exist_ok=True)
    return osp.join(save_dir, filename)
