import glob
import os
import random
from typing import Dict, List

import cv2
import numpy as np
import torch
from fastdtw import fastdtw
from torch.utils.data import Dataset
from tqdm import tqdm

from ..utils.camera import estimate_intrinsics
from ..utils.plot_trajectory import plot_steering_trajectory
from ..utils.trajectory_utils import get_trajectory


@torch.no_grad()
def eval(traj_gt, traj_pred, mask) -> Dict[str, float]:
    # TODO: move to eval.py
    # TODO: add L1, L2 and other metrics seen in VAD
    if (
        isinstance(traj_gt, np.ndarray)
        or isinstance(traj_pred, np.ndarray)
        or isinstance(mask, np.ndarray)
    ):
        traj_gt = torch.tensor(traj_gt)
        traj_pred = torch.tensor(traj_pred)
        mask = torch.tensor(mask)

    if len(traj_gt.shape) == 4:
        traj_gt = traj_gt[:, 0, :, :]  # TODO: vaidate
    # assert len(traj_gt.shape) == 3, f"Unexpected shape: {traj_gt.shape}"
    # assert len(traj_pred.shape) == 3, f"Unexpected shape: {traj_pred.shape}"
    # assert len(mask.shape) == 3, f"Unexpected shape: {mask.shape}"

    # B, N, TWO = traj_gt.shape
    THREE = traj_gt.shape[-1]

    assert THREE == 3, f"Trajectory must be 3D, got {traj_gt.shape}"

    # Ensure the tensors are of the same shape
    assert traj_gt.shape == traj_pred.shape, (
        "Shape mismatch between ground truth and predicted trajectories: "
        f"{traj_gt.shape}, {traj_pred.shape}"
    )

    # Compute the element-wise differences
    diff = traj_gt - traj_pred

    # Mean Absolute Error (MAE)
    mae = torch.mean(torch.abs(diff))

    # Mean Squared Error (MSE)
    mse = torch.mean(diff**2)

    # Root Mean Squared Error (RMSE)
    rmse = torch.sqrt(mse)

    # Mean Absolute Percentage Error (MAPE)
    mape = torch.mean(torch.abs(diff) / (torch.abs(traj_gt) + 1e-8)) * 100

    # Cosine Similarity (assuming trajectories are vectors)
    cosine_similarity = torch.nn.functional.cosine_similarity(
        traj_gt.view(-1), traj_pred.view(-1), dim=0
    )

    # Dynamic Time Warping (DTW) - using the 'fastdtw' library
    dtw_distance, _ = fastdtw(
        traj_gt.view(-1, 3).to(dtype=torch.float32).cpu().numpy(),
        traj_pred.view(-1, 3).to(dtype=torch.float32).cpu().numpy(),
    )
    # dtw_distance, _ = fastdtw(traj_gt.cpu().numpy(), traj_pred.cpu().numpy())
    dtw_distance = torch.tensor(dtw_distance)

    return {
        "MAE": mae.item(),
        "MSE": mse.item(),
        "RMSE": rmse.item(),
        "MAPE": mape.item(),
        "Cosine Similarity": cosine_similarity.item(),
        "DTW Distance": dtw_distance.item(),
    }


def filter_frames(
    ids: List[str],
    image_root: str,
    pose_root: str,
    horizon: int,
) -> List[str]:
    # TODO: acceleration filter
    # TODO: class balancing
    # TODO: run this as a pre-processing step and cache the output
    final_ids = []
    for index in tqdm(
        range(1, len(ids) - (horizon + 1)), desc="Filtering dataset"
    ):
        id = ids[index]
        youtuber, youtube_id, subindex = id.split("/")
        p_youtuber, p_youtube_id, p_subindex = ids[index - 1].split("/")
        l_youtuber, l_youtube_id, l_subindex = ids[index + horizon].split("/")

        # TODO: validate scene edge removal
        if youtuber != p_youtuber or youtuber != l_youtuber:
            continue

        if youtube_id != p_youtube_id or youtube_id != l_youtube_id:
            continue

        # Load trajectory
        trajectory_3d = get_trajectory(
            pose_root, ids[index : index + horizon + 1]
        )
        initial_pose = trajectory_3d[0, :, :]
        trajectory_3d = np.linalg.inv(initial_pose) @ trajectory_3d
        trajectory = trajectory_3d[:, :3, 3]

        trajectory_deltas = np.diff(trajectory, axis=0)

        # TODO: validate negative Z axis
        Z_AXIS_DELTAS = trajectory_deltas[:, 2]
        if (Z_AXIS_DELTAS < 0.0).any():
            continue

        img_path = os.path.join(image_root, f"{id}.jpg")
        if not os.path.isfile(img_path):
            continue

        # If all checks passed, add it to the final list
        final_ids.append(id)

    print("Original Dataset Size:", len(ids))
    print("New Dataset Size:", len(final_ids))
    return final_ids


class VideoPoseDataset(Dataset):

    def __init__(self):
        self.image_root = "OpenDV-YouTube/full_images"
        self.pose_root = "OpenDV-YouTube/full_pose"
        self.frame_rate = 10.0
        self.horizon = int(round(self.frame_rate * 3))  # 3 seconds

        ids = glob.glob(f"{self.pose_root}/*/*/*.npy")
        self.ids = [
            i.split(".npy")[0].split(f"{self.pose_root}/")[-1] for i in ids
        ]
        self.ids.sort()
        self.ids = filter_frames(
            self.ids, self.image_root, self.pose_root, self.horizon
        )
        self.trajectory_points = 6
        self.input_size = (512, 512)
        self.output_size = (self.trajectory_points, 3)  # 3D trajectory

    def __len__(self):
        return max(0, len(self.ids) - (self.horizon + 1))

    def __getitem__(self, idx):
        tag = self.ids[idx]
        # Load image
        img_path = os.path.join(self.image_root, f"{tag}.jpg")
        img = cv2.imread(img_path)

        # Resize image
        img_norm = cv2.resize(img, self.input_size)

        # normalize image
        img_norm = img_norm / 255.0  # 0 to 1

        # make img_norm from (H, W, C) to (C, H, W)
        img_norm = np.transpose(img_norm, (2, 0, 1))

        # Load trajectory
        trajectory_3d = get_trajectory(
            self.pose_root, self.ids[idx : idx + self.horizon + 1]
        )
        initial_pose = trajectory_3d[0, :, :]
        trajectory_3d = np.linalg.inv(initial_pose) @ trajectory_3d
        trajectory = trajectory_3d[:, :3, 3]

        # subsample trajectory
        trajectory = trajectory[:: self.horizon // self.trajectory_points, :]

        # TODO: valid_mask

        # convert from absolute to relative (Nx3)
        # trajectory = trajectory[1:] - trajectory[:-1]
        trajectory = np.diff(trajectory, axis=0)
        # trajectory = trajectory[:-1]

        assert trajectory.shape[0] == self.trajectory_points, trajectory.shape

        # convert to torch
        img_torch = torch.tensor(img)
        img_norm_torch = torch.tensor(img_norm).float()
        trajectory_torch = torch.tensor(trajectory).float()

        return img_torch, img_norm_torch, trajectory_torch


@torch.no_grad()
def visualize_frame(
    img_torch: torch.Tensor,
    trajectory_torch: torch.Tensor,
    trajectory_model_torch: torch.Tensor,
    fov: float = 60,
    index: int = -1,
) -> np.ndarray:
    img = img_torch.float().cpu().numpy().astype(np.uint8)
    trajectory = trajectory_torch.float().cpu().numpy()  # 6x3
    trajectory_model = trajectory_model_torch.float().cpu().numpy()  # 6x3

    if len(img.shape) > 3:
        N = img.shape[0]
        if index == -1:  # Randomize index
            index = random.randint(0, N - 1)

        img = img[index]
        trajectory = trajectory[index]
        trajectory_model = trajectory_model[index]

    # convert from relative to absolute
    trajectory = np.cumsum(trajectory, axis=0)
    trajectory_model = np.cumsum(trajectory_model, axis=0)

    frame_height, frame_width, _ = img.shape

    intrinsic_matrix = estimate_intrinsics(
        fov_x=fov,
        fov_y=fov,
        height=frame_height,
        width=frame_width,
    )

    offsets = (0.0, 1.5, 0.2)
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
        color=(0, 255, 0),  # green
    )
    img_trajectory = plot_steering_trajectory(
        img,
        trajectory_model,
        intrinsic_matrix,
        extrinsic_matrix,
        track=True,
        line=True,
        interpolation_samples=2,
        color=(0, 0, 255),  # red
    )

    img_trajectory = cv2.resize(img_trajectory, (0, 0), fx=0.25, fy=0.25)

    return img_trajectory
