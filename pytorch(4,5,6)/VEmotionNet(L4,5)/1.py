# check_shape.py —— 检查实验4 BatchProcessor4D 输出张量形状
import sys
sys.path.append("../../")

from pathlib import Path
import yaml
import torch

from pytorch.common.datasets_parsers.av_parser import AVDBParser
from pytorch.common.group_random_sampler import GroupRandomSampler
from pytorch.common.image_processor import TorchImageProcessor
from pytorch.common.images_batcher import ImagesBatcher
from pytorch.common.batcher.batch_processor import BatchProcessor4D


def main():
    cfg_path = Path("config.yml")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)

    params = {k: cfg[k] for k in cfg if k not in ["dataset", "ini_net", "logging", "test"]}
    dataset = {k: cfg["dataset"][k]["local"] for k in cfg["dataset"]}

    train_parser = AVDBParser(
        dataset_root=dataset["train"]["data_root"],
        file_list=dataset["train"]["file_list"],
        max_num_clips=8,          # 只取几个 clip，快速检查
        max_num_samples=2,
        ungroup=params["preproc"]["data_frame"]["depth"] == 1,
        normalize=False,
    )
    data = train_parser.get_data()
    print("clips:", len(data))

    sampler = GroupRandomSampler(
        data=data,
        num_sample_per_classes=params["preproc"]["data_frame"]["depth"],
        samples_is_randomize=params["sampler"]["samples_is_randomize"],
        step_size_for_samples=params["sampler"]["step_size_for_samples"],
    )

    image_proc = TorchImageProcessor(
        image_size=[params["preproc"]["data_frame"]["width"], params["preproc"]["data_frame"]["height"]],
        is_color=params["preproc"]["is_color"],
        mean=params["preproc"]["mean"],
        scale=params["preproc"]["scale"],
        crop_size=params["preproc"]["crop_size"],
        pad=params["preproc"]["aug"]["pad"],
        use_cutout=False,
        use_mirroring=False,
        use_random_crop=False,
        use_center_crop=False,
    )

    batcher = ImagesBatcher(
        queue_size=1,
        batch_size=4,
        data_sampler=sampler,
        image_processor=image_proc,
        single_epoch=True,
        cache_data=False,
        disk_reader_process_num=1,
    )

    batch_proc = BatchProcessor4D(
        depth=params["preproc"]["data_frame"]["depth"],
        use_pin_memory=False,
        cuda_id=-1,
        use_async=False,
    )

    batcher.start()
    batch = batcher.next_batch()
    if batch is None:
        print("no batch")
        return

    data_t, target_t = batch_proc.pre_processing(batch)
    print("data_t shape:", tuple(data_t.shape))
    print("data_t dtype:", data_t.dtype)
    print("target_t shape:", tuple(target_t.shape))
    print("target_t dtype:", target_t.dtype)

    if data_t.dim() == 5:
        print("5D: [B, C, D, H, W] ->", data_t.shape)
    elif data_t.dim() == 4:
        print("4D: ", data_t.shape)

    batcher.finish()


if __name__ == "__main__":
    main()