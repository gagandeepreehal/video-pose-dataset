import argparse
import json
import os

import cv2
import numpy as np
import torch

from ..base import DEFAULT_INFER_CONFIG
from ..utils.download import youtuber_formatize
from ..utils.easydict import EasyDict
from ..utils.train_helpers import visualize_frame
from ..utils.trajectory_utils import (
    get_trajectory,
    is_plausible_trajectory,
    rolling_average,
)
from .train import SimpleResNet


def collect_videos(config, micro=False):
    config = EasyDict(json.load(open(config, "r")))

    # root = config.root
    video_list = json.load(open(config.video_list, "r"))
    train_img_root = config.train_img_root
    val_img_root = config.val_img_root
    train_pose_root = config.train_pose_root
    val_pose_root = config.val_pose_root
    train_infer_root = config.train_infer_root
    val_infer_root = config.val_infer_root
    frame_rate = config.frame_rate

    meta_configs = []

    for video in video_list:
        video = EasyDict(video)
        youtuber = youtuber_formatize(video.youtuber)
        conf = {
            "train_img_root": os.path.join(
                train_img_root, youtuber, video.videoid
            ),
            "val_img_root": os.path.join(
                val_img_root, youtuber, video.videoid
            ),
            "train_pose_root": os.path.join(
                train_pose_root, youtuber, video.videoid
            ),
            "val_pose_root": os.path.join(
                val_pose_root, youtuber, video.videoid
            ),
            "train_infer_root": os.path.join(
                train_infer_root, youtuber, video.videoid
            ),
            "val_infer_root": os.path.join(
                val_infer_root, youtuber, video.videoid
            ),
            "frame_rate": frame_rate,
        }
        meta_configs.append(conf)

    return video_list, meta_configs


@torch.no_grad()
def infer(video_lists, meta_configs, model):

    # video_lists = EasyDict(video_lists)
    meta_configs = EasyDict(meta_configs)

    train_img_root = meta_configs.train_img_root
    train_pose_root = meta_configs.train_pose_root
    train_infer_root = meta_configs.train_infer_root
    frame_rate = meta_configs.frame_rate

    os.makedirs(train_infer_root, exist_ok=True)

    frame_ids = os.listdir(train_img_root)
    frame_ids = [i.split(".")[:-1][0] for i in frame_ids]
    frame_ids.sort()

    time_delta = 1 / frame_rate
    ms_delta = int(round(1000 * time_delta))
    horizon = int(round(frame_rate * 3))

    for index, id in enumerate(frame_ids[:-horizon]):
        img_path = os.path.join(train_img_root, f"{id}.jpg")
        img = cv2.imread(img_path)

        trajectory_3d = get_trajectory(
            train_pose_root, frame_ids[index : index + horizon]
        )
        initial_pose = trajectory_3d[0, :, :]
        trajectory_3d = np.linalg.inv(initial_pose) @ trajectory_3d
        # trajectory = trajectory_3d[:, [0, 2], 3]
        trajectory = trajectory_3d[:, :3, 3]
        trajectory = rolling_average(trajectory, 3)
        stat = is_plausible_trajectory(trajectory, time_delta)

        print("stat", stat)

        trajectory = trajectory[:: horizon // 6, :]
        trajectory = np.diff(trajectory, axis=0)

        print(
            "trajectory",
            trajectory.shape,
            (trajectory.min(), trajectory.max()),
        )

        img_torch = torch.tensor(img).cuda()
        img_norm_torch = (
            torch.tensor(
                np.transpose(cv2.resize(img, (512, 512)) / 255.0, (2, 0, 1))
            )
            .cuda()
            .float()
        )
        trajectory_torch = torch.tensor(trajectory).cuda()

        img_torch = img_torch.unsqueeze(0)
        img_norm_torch = img_norm_torch.unsqueeze(0)
        trajectory_torch = trajectory_torch.unsqueeze(0)

        trajectory_pred_torch = model(img_norm_torch)

        vis = visualize_frame(
            img_torch, trajectory_torch, trajectory_pred_torch
        )

        cv2.imshow("img", vis)

        cv2.imwrite(os.path.join(train_infer_root, f"{id}.jpg"), vis)

        key = cv2.waitKey(ms_delta)
        # key = cv2.waitKey(1)

        if ord("q") == key:
            exit()


if __name__ == "__main__":
    # TODO: make a similar script for inference of the model
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=DEFAULT_INFER_CONFIG)
    parser.add_argument("--micro", action="store_true", default=False)
    parser.add_argument(
        "--model_checkpoint",
        type=str,
        default="video-pose-estimation/51760o5h/checkpoints/epoch=1-step=2504.ckpt",  # noqa
        help="Path to the model checkpoint.",
    )

    args = parser.parse_args()
    video_lists, meta_configs = collect_videos(args.config, args.micro)
    print("video_lists", video_lists)
    print("meta_configs", meta_configs)

    model = SimpleResNet.load_from_checkpoint(args.model_checkpoint)
    model = model.cuda()

    for i in range(len(video_lists)):
        infer(video_lists[i], meta_configs[i], model)
