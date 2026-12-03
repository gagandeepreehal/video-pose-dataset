import os
import time

import cv2
import numpy as np

from .camera import estimate_intrinsics
from .frame_extraction import (
    DEFAULT_FPS,
    IDX_WIDTH,
    INFO_INTERVAL,
    count_done_frames,
    special_video_setting_log,
)
from .pyslam.camera import PinholeCamera
from .pyslam.feature_tracker import feature_tracker_factory
from .pyslam.feature_tracker_configs import FeatureTrackerConfigs
from .pyslam.visual_odometry import VisualOdometry

NUM_FEATURES = 2000


def extract_pose(video_info):
    video_path = video_info.get("video_path", None)
    output_dir = video_info.get("output_dir", None)
    fps = video_info.get("freq", DEFAULT_FPS)
    discard_begin = video_info.get("start_discard", 90)
    discard_end = video_info.get("end_discard", 60)
    exception_file = video_info.get("exception_file", None)
    finish_log = video_info.get("finish_log", None)
    video_fov_x = video_info.get("video_fov_x", None)
    video_fov_y = video_info.get("video_fov_y", None)
    scale_factor = 1.0

    msg_file = exception_file

    if video_path is None or output_dir is None:
        print("skipping invalid video info...")
        return

    # TODO: Extract the pose and write it to the

    video = cv2.VideoCapture(video_path)
    video_fps = video.get(cv2.CAP_PROP_FPS)
    num_frames = int(
        fps * (video.get(7) // video_fps - discard_begin - discard_end)
    )
    idx_width = len(str(num_frames)) if IDX_WIDTH is None else IDX_WIDTH
    interval = video_fps / fps

    _, frame = video.read()

    img = frame.copy()
    frame_height, frame_width, _ = img.shape
    if special_video_setting_log(
        video_path, frame_height, frame_width, msg_file
    ):
        return
    del img
    first_log = True

    indices = np.array(
        [
            int(discard_begin * video_fps) + int(np.round(i * interval))
            for i in range(num_frames)
        ]
    )
    start_time = time.perf_counter()
    ids = list(range(num_frames))

    save_path = output_dir

    start_index = 0
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    else:
        start_index = count_done_frames(save_path) - 1

    intrinsics = estimate_intrinsics(
        fov_x=video_fov_x,
        fov_y=video_fov_y,
        width=frame_width,
        height=frame_height,
    )
    dist_coeff = np.array(
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]
    )
    print("intrinsics", intrinsics)
    fx = intrinsics[0, 0]
    fy = intrinsics[1, 1]
    cx = intrinsics[0, 2]
    cy = intrinsics[1, 2]
    cam = PinholeCamera(
        frame_width * scale_factor,
        frame_height * scale_factor,
        fx * scale_factor,
        fy * scale_factor,
        cx * scale_factor,
        cy * scale_factor,
        dist_coeff,
        fps,
    )
    print("cam", cam)
    tracker_config = FeatureTrackerConfigs.LK_SHI_TOMASI
    tracker_config["num_features"] = NUM_FEATURES

    feature_tracker = feature_tracker_factory(**tracker_config)
    vo = VisualOdometry(cam, None, feature_tracker)

    for img_id, id in enumerate(ids[start_index:]):
        video.set(cv2.CAP_PROP_POS_FRAMES, indices[id])
        _, frame = video.read()

        frame_g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        vo.track(frame_g, img_id)

        if img_id > 2:
            x, y, z = vo.traj3d_est[-1]
            rot = np.array(vo.cur_R, copy=True)
        else:
            x, y, z = 0.0, 0.0, 0.0
            rot = np.eye(3, 3)

        pose = np.eye(4, 4)
        pose[:3, :3] = rot
        pose[:3, 3] = [x, y, z]

        file_path = os.path.join(save_path, str(id).zfill(idx_width) + ".npy")

        np.save(file_path, pose)

        if (first_log) or ((id + 1) % INFO_INTERVAL == 0):
            first_log = False
            elapsed_time = time.perf_counter() - start_time
            eta = elapsed_time / (id + 1) * (len(indices) - id - 1)
            elapsed_time = time.strftime("%H:%M:%S", time.gmtime(elapsed_time))
            eta = time.strftime("%H:%M:%S", time.gmtime(eta))
            progress_bar = "\u2588" * int(
                (id + 1) / len(indices) * 20
            ) + " " * (20 - int((id + 1) / len(indices) * 20))
            print(
                "{} {}/{} Elapsed: {}\t ETA: {}".format(
                    progress_bar, id + 1, len(indices), elapsed_time, eta
                )
            )

    if finish_log is not None:
        with open(finish_log, "a") as f:
            f.write(video_info.get("video_id", video_path.split("/")[-1]))
            f.write("\n")
