import sys
sys.path.append("../../")

import os
import pprint
import logging
import argparse
from shutil import copyfile

import yaml
import numpy as np
import torch
import torch.optim as optim

from accuracy import Accuracy, Accuracy3D
from models.pretrained_net import CNNNet

from pytorch.common.batcher.batch_processor import BatchProcessor4D
from pytorch.common.datasets_parsers.av_parser import AVDBParser
from pytorch.common.group_random_sampler import GroupRandomSampler
from pytorch.common.image_processor import TorchImageProcessor
from pytorch.common.images_batcher import ImagesBatcher
from pytorch.common.logging.logging_control import create_logger
from pytorch.common.losses import *
from pytorch.common.lr_schedulers import *
from pytorch.common.net_trainer import NetTrainer


def train():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--host", type=str, required=True)
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)

    params = {k: cfg[k] for k in cfg if k not in ["dataset", "ini_net", "logging", "test"]}
    dataset = {k: cfg["dataset"][k][args.host] for k in cfg["dataset"]}
    log = {k: cfg["logging"][k][args.host] for k in cfg["logging"]}

    experiment_name = params["train"]["experiment_name"] + str(params["train"]["cuda_device"])
    create_logger(log["log_dir"], experiment_name + ".log",
                  console_level=logging.CRITICAL, file_level=logging.NOTSET)

    exp_path = os.path.join(log["log_dir"], params["train"]["experiment_name"])
    os.makedirs(exp_path, exist_ok=True)
    copyfile(args.config, os.path.join(exp_path, "config.yml"))

    device = torch.device("cuda:" + str(params["train"]["cuda_device"]) if torch.cuda.is_available() else "cpu")
    torch.manual_seed(params["seed"])
    torch.cuda.manual_seed_all(params["seed"])

    train_parser = AVDBParser(
        dataset_root=dataset["train"]["data_root"],
        file_list=dataset["train"]["file_list"],
        max_num_clips=params["parser"]["max_num_clips"],
        max_num_samples=params["parser"]["max_num_samples"],
        ungroup=params["preproc"]["data_frame"]["depth"] == 1,
        normalize="AFEW-VA" in dataset["train"]["data_root"],
    )
    valid_parser = AVDBParser(
        dataset_root=dataset["valid"]["data_root"],
        file_list=dataset["valid"]["file_list"],
        max_num_clips=params["parser"]["max_num_clips"],
        max_num_samples=params["parser"]["max_num_samples"],
        ungroup=params["preproc"]["data_frame"]["depth"] == 1,
        normalize="AFEW-VA" in dataset["train"]["data_root"],
    )

    softmax_size = params["net"]["softmax_size"] if params["net"]["softmax_size"] > 0 else train_parser.get_class_num()
    print("softmax_size =", softmax_size)

    train_sampler = GroupRandomSampler(
        data=train_parser.get_data(),
        num_sample_per_classes=params["preproc"]["data_frame"]["depth"],
        samples_is_randomize=params["sampler"]["samples_is_randomize"],
        step_size_for_samples=params["sampler"]["step_size_for_samples"],
    )
    valid_sampler = GroupRandomSampler(
        data=valid_parser.get_data(),
        num_sample_per_classes=params["preproc"]["data_frame"]["depth"],
        samples_is_randomize=params["sampler"]["samples_is_randomize"],
        step_size_for_samples=params["sampler"]["step_size_for_samples"],
        is_shuffle=False,
    )

    train_proc = TorchImageProcessor(
        image_size=[params["preproc"]["data_frame"]["width"], params["preproc"]["data_frame"]["height"]],
        is_color=params["preproc"]["is_color"], mean=params["preproc"]["mean"],
        scale=params["preproc"]["scale"], crop_size=params["preproc"]["crop_size"],
        pad=params["preproc"]["aug"]["pad"], use_cutout=params["preproc"]["aug"]["use_cutout"],
        use_mirroring=params["preproc"]["aug"]["use_mirroring"],
        use_random_crop=params["preproc"]["aug"]["use_random_crop"],
        use_center_crop=params["preproc"]["aug"]["use_center_crop"],
    )
    valid_proc = TorchImageProcessor(
        image_size=[params["preproc"]["data_frame"]["width"], params["preproc"]["data_frame"]["height"]],
        is_color=params["preproc"]["is_color"], mean=params["preproc"]["mean"],
        scale=params["preproc"]["scale"], crop_size=params["preproc"]["crop_size"],
        pad=params["preproc"]["aug"]["pad"], use_cutout=False, use_mirroring=False,
        use_random_crop=False, use_center_crop=False,
    )

    train_batcher = ImagesBatcher(
        queue_size=params["train_batcher"]["queue_size"],
        batch_size=params["train_batcher"]["batch"],
        data_sampler=train_sampler, image_processor=train_proc,
        single_epoch=False, cache_data=False,
        disk_reader_process_num=params["train_batcher"]["disk_reader_process_num"],
    )
    valid_batcher = ImagesBatcher(
        queue_size=params["valid_batcher"]["queue_size"],
        batch_size=params["valid_batcher"]["batch"],
        data_sampler=valid_sampler, image_processor=valid_proc,
        single_epoch=True, cache_data=False,
        disk_reader_process_num=params["valid_batcher"]["disk_reader_process_num"],
    )

    batch_proc = BatchProcessor4D(
        depth=params["preproc"]["data_frame"]["depth"],
        use_pin_memory=params["batch_proc"]["use_pin_memory"],
        cuda_id=params["train"]["cuda_device"],
        use_async=params["batch_proc"]["use_async"],
    )

    net = CNNNet(
        softmax_size,
        depth=params["net"]["depth"],
        data_size=params["preproc"]["data_frame"],
    )

    loss = TotalLoss(params["losses"], 1, params["train"]["cuda_device"])
    net.to(device)
    loss.to(device)

    lr = params["opt"]["lr"]
    optimizer = optim.SGD(
        [{"params": net.parameters()}, {"params": loss.parameters()}],
        lr=lr, momentum=params["opt"]["momentum"],
        weight_decay=params["opt"]["weight_decay"], nesterov=True,
    )

    scheduler = SGDR_scheduler(
        optimizer,
        lr_start=lr,
        lr_end=float(params["lr_scheduler"]["gamma"]) * lr,
        lr_period=params["train"]["epoch_size"] // params["train"]["step_size"],
        scale_lr=params["lr_scheduler"]["scale_lr"],
        scale_lr_fc=params["lr_scheduler"]["scale_lr_fc"],
    )

    trainer = NetTrainer(
        logs_dir=log["tb_log_dir"],
        cuda_id=params["train"]["cuda_device"],
        experiment_name=experiment_name,
        snapshot_dir=log["snapshot_dir"],
        config_data=cfg,
    )

    if params["preproc"]["data_frame"]["depth"] == 1:
        acc_fn = Accuracy(valid_parser.get_data())
    else:
        acc_fn = Accuracy3D(
            valid_parser.get_data(),
            depth=params["preproc"]["data_frame"]["depth"],
        )

    torch.set_num_threads(2)
    trainer.train(
        model=net,
        optimizer=optimizer,
        scheduler=scheduler,
        train_data_batcher=train_batcher,
        val_data_batcher=valid_batcher,
        val_iter=params["train"]["validate_iter"],
        batch_processor=batch_proc,
        loss_function=loss,
        max_iter=params["train"]["max_iter"],
        step_size=params["train"]["step_size"],
        snapshot_iter=params["train"]["snapshot_iter"],
        step_print=params["train"]["step_print"],
        accuracy_function=acc_fn,
    )

    train_batcher.finish()
    valid_batcher.finish()


if __name__ == "__main__":
    train()