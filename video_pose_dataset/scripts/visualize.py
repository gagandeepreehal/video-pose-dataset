import argparse
import json
import os

import cv2
import numpy as np

from ..base import DEFAULT_VISUALIZE_CONFIG
from ..utils.camera import estimate_intrinsics
from ..utils.download import youtuber_formatize
from ..utils.easydict import EasyDict
from ..utils.plot_trajectory import plot_steering_trajectory
from ..utils.trajectory_utils import (
    get_trajectory,
    is_plausible_trajectory,
    rolling_average,
)


def collect_videos(config, micro=False):
    config = EasyDict(json.load(open(config, "r")))

    # root = config.root
    video_list = json.load(open(config.video_list, "r"))
    train_img_root = config.train_img_root
    val_img_root = config.val_img_root
    train_pose_root = config.train_pose_root
    val_pose_root = config.val_pose_root
    train_visual_root = config.train_visual_root
    val_visual_root = config.val_visual_root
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
            "train_visual_root": os.path.join(
                train_visual_root, youtuber, video.videoid
            ),
            "val_visual_root": os.path.join(
                val_visual_root, youtuber, video.videoid
            ),
            "frame_rate": frame_rate,
        }
        meta_configs.append(conf)

    return video_list, meta_configs


def visualize(video_lists, meta_configs):

    # video_lists = EasyDict(video_lists)
    meta_configs = EasyDict(meta_configs)

    train_img_root = meta_configs.train_img_root
    train_pose_root = meta_configs.train_pose_root
    train_visual_root = meta_configs.train_visual_root
    frame_rate = meta_configs.frame_rate

    os.makedirs(train_visual_root, exist_ok=True)

    if not os.path.isdir(train_img_root):
        return

    frame_ids = os.listdir(train_img_root)
    frame_ids = [i.split(".")[:-1][0] for i in frame_ids]
    frame_ids.sort()

    time_delta = 1 / frame_rate
    ms_delta = int(round(1000 * time_delta))
    horizon = int(round(frame_rate * 3))

    fov = 60

    for index, id in enumerate(frame_ids[:-horizon]):
        img_path = os.path.join(train_img_root, f"{id}.jpg")
        img = cv2.imread(img_path)

        frame_height, frame_width, _ = img.shape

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
        print(
            "trajectory",
            trajectory.shape,
            (trajectory.min(), trajectory.max()),
        )

        # 3x3 matrix
        intrinsic_matrix = estimate_intrinsics(
            fov_x=fov,
            fov_y=fov,
            height=frame_height,
            width=frame_width,
        )

        offsets = (0.0, 1.5, 0.2)

        # 4x4 matrix
        extrinsic_matrix = np.array(
            [
                [1, 0, 0, offsets[0]],
                [0, 1, 0, offsets[1]],
                [0, 0, 1, offsets[2]],
                [0, 0, 0, 1],
            ]
        )

        img_trajectory = plot_steering_trajectory(
            img,
            trajectory,
            intrinsic_matrix,
            extrinsic_matrix,
            track=True,
            line=True,
            interpolation_samples=2,
        )

        img_trajectory = cv2.resize(img_trajectory, (0, 0), fx=0.5, fy=0.5)

        cv2.imshow("img", img_trajectory)

        cv2.imwrite(
            os.path.join(train_visual_root, f"{id}.jpg"), img_trajectory
        )

        key = cv2.waitKey(ms_delta)
        # key = cv2.waitKey(1)

        if ord("q") == key:
            exit()


if __name__ == "__main__":
    # TODO: make a similar script for inference of the model
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=DEFAULT_VISUALIZE_CONFIG)
    parser.add_argument("--micro", action="store_true", default=False)

    args = parser.parse_args()
    video_lists, meta_configs = collect_videos(args.config, args.micro)
    print("video_lists", video_lists)
    print("meta_configs", meta_configs)

    for i in range(len(video_lists)):
        visualize(video_lists[i], meta_configs[i])
