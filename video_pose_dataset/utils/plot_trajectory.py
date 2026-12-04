"""

trajectory plotting utils: https://github.com/AdityaNG/general-navigation/blob/306fd4eed07a54b0fbc5b6df0ecd1dc78f8ba497/general_navigation/models/model_utils.py  # noqa
"""

import os
from typing import Tuple, cast

import cv2
import numpy as np

from .camera import apply_transform, project_world_to_image
from .trajectory_utils import (
    get_trajectory_rectangles_coords_3d,
    interpolate_trajectory,
)


def get_camera_trajectory_cropped(
    trajectory: np.ndarray,
    offsets: Tuple[float, float, float] = (0.0, 5.0, 3.0),
) -> np.ndarray:
    """
    Coordinate Frames:
        3D:
            x: horizontal plane
            y: vertical into the ground
            z: depth into the camera
        2D Image:
            px: x axis
            py: y axis
        2D Trajectory:
            xt -> x
            yt -> z
            height -> y

      Plots a trajectory onto a given frame image.
    """
    # trajectory_3D is (N,3)
    trajectory_3D = np.array(
        [
            trajectory[:, 0],
            np.zeros_like(trajectory[:, 0]),
            trajectory[:, 1],
        ]
    ).T

    extrinsics = np.array(
        [
            [1, 0, 0, -offsets[0]],
            [0, 1, 0, -offsets[1]],
            [0, 0, 1, -offsets[2]],
            [0, 0, 0, 1],
        ]
    )

    trajectory_3D_transformed = apply_transform(trajectory_3D, extrinsics)

    behind_cam = trajectory_3D_transformed[:, 2] < 0.0

    trajectory_3D = trajectory_3D[~behind_cam]

    trajectory_cropped = trajectory[~behind_cam]

    return trajectory_cropped


def plot_steering_trajectory(
    frame_img: np.ndarray,
    trajectory: np.ndarray,
    intrinsic_matrix: np.ndarray,
    extrinsic_matrix: np.ndarray,
    color: Tuple[int, int, int] = (0, 255, 0),
    method: str = "add_weighted",
    track: bool = False,
    line: bool = False,
    track_width: float = 1.5,
    interpolation_samples: int = 0,
    thickness: int = 2,
) -> np.ndarray:
    """
    Coordinate Frames:
        3D:
            x: horizontal plane
            y: vertical into the ground
            z: depth into the camera
        2D Image:
            px: x axis
            py: y axis
        2D Trajectory:
            xt -> x
            yt -> z
            height -> y

      Plots a trajectory onto a given frame image.
    """
    assert method in ("overlay", "mask", "add_weighted")

    h, w = frame_img.shape[:2]

    assert intrinsic_matrix.shape == (
        3,
        3,
    ), f"Incorrect shape: {intrinsic_matrix.shape}"

    assert extrinsic_matrix.shape == (
        4,
        4,
    ), f"Incorrect shape: {extrinsic_matrix.shape}"

    trajectory = interpolate_trajectory(
        trajectory, samples=interpolation_samples
    )

    # trajectory_3D is (N,3)
    trajectory_3D = np.array(
        [
            trajectory[:, 0],
            trajectory[:, 1],
            trajectory[:, 2],
        ]
    ).T

    trajectory_2D = project_world_to_image(
        trajectory_3D, intrinsic_matrix, extrinsic_matrix
    )

    # Filter out outliers
    trajectory_2D = trajectory_2D.astype(np.int16)

    rect_frame = np.zeros_like(frame_img)

    for point_index in range(1, trajectory_2D.shape[0]):
        px, py = trajectory_2D[point_index]
        px_p, py_p = trajectory_2D[point_index - 1]
        point_3D = trajectory_3D[point_index]
        prev_point_3D = trajectory_3D[point_index - 1]

        in_range = px_p in range(0, w) and py_p in range(0, h)

        if track and in_range:
            rect_coords_3D = get_trajectory_rectangles_coords_3d(
                point_3D, prev_point_3D, track_width
            )
            behind_cam_poly = rect_coords_3D[:, 2] < 0.0
            if behind_cam_poly.sum() == 0:
                rect_coords = project_world_to_image(
                    rect_coords_3D,
                    intrinsic_matrix,
                    extrinsic_matrix,
                )
                rect_coords = rect_coords.astype(np.int32)
                rect_frame = cv2.fillPoly(
                    rect_frame, pts=[rect_coords], color=color  # type: ignore
                )

        if line and in_range:
            frame_img = cv2.line(
                frame_img, (px_p, py_p), (px, py), color, thickness
            )
            rect_frame = cv2.line(
                rect_frame, (px_p, py_p), (px, py), color, thickness
            )

        cv2.circle(frame_img, (px, py), thickness * 2, color, -1)

    if method == "mask":
        mask = np.logical_and(
            rect_frame[:, :, 0] == color[0],
            rect_frame[:, :, 1] == color[1],
            rect_frame[:, :, 2] == color[2],
        )
        frame_img[mask] = color
    elif method == "overlay":
        frame_img += (0.2 * rect_frame).astype(np.uint8)
    elif method == "add_weighted":
        cv2.addWeighted(frame_img, 1.0, rect_frame, 0.5, 0.0, frame_img)
    return frame_img


def plot_bev_trajectory(
    trajectory: np.ndarray,
    image_size: Tuple[int, int],
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    grid_range: float = 20,  # meters
    line: bool = False,
) -> np.ndarray:
    WIDTH, HEIGHT = image_size
    traj_plot = np.ones((HEIGHT, WIDTH, 3), dtype=np.uint8) * 255

    Z = trajectory[:, 1]
    X = trajectory[:, 0]

    X_min, X_max = -grid_range, grid_range
    # Z_min, Z_max = -RAN, RAN
    Z_min, Z_max = -0.1 * grid_range, grid_range
    X = (X - X_min) / (X_max - X_min)
    Z = (Z - Z_min) / (Z_max - Z_min)

    # X = (X - lb) / (ub - lb)
    # Z = (Z - lb) / (ub - lb)

    for traj_index in range(1, X.shape[0]):
        u = int(round(np.clip((X[traj_index] * (WIDTH - 1)), -1, WIDTH + 1)))
        v = int(round(np.clip((Z[traj_index] * (HEIGHT - 1)), -1, HEIGHT + 1)))
        u_p = int(
            round(np.clip((X[traj_index - 1] * (WIDTH - 1)), -1, WIDTH + 1))
        )
        v_p = int(
            round(np.clip((Z[traj_index - 1] * (HEIGHT - 1)), -1, HEIGHT + 1))
        )

        if u not in range(WIDTH) or v not in range(HEIGHT):
            continue

        cv2.circle(traj_plot, (u, v), thickness, color, -1)

        if line:
            cv2.line(traj_plot, (u_p, v_p), (u, v), color, thickness)

    traj_plot = cast(np.ndarray, cv2.flip(traj_plot, 0))
    return traj_plot


def rotate_image(image: np.ndarray, angle: float):
    image_center = tuple(np.array(image.shape[1::-1]) / 2)
    rot_mat = cv2.getRotationMatrix2D(image_center, angle, 1.0)
    result = cv2.warpAffine(
        image, rot_mat, image.shape[1::-1], flags=cv2.INTER_LINEAR
    )
    return result


STEERING_IMG_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "media/steering.png")
)


def plot_carstate_frame(
    frame_img: np.ndarray,
    steering_gt: float = 0.0,
    steering_pred: float = 0.0,
    steering_img_path: str = STEERING_IMG_PATH,
) -> np.ndarray:

    frame_img_steering = np.zeros_like(frame_img)

    steering_dim = round(frame_img.shape[0] * 0.2)

    # Draw Steering GT
    assert os.path.isfile(
        steering_img_path
    ), f"File not found: {steering_img_path}"
    steering_img = cv2.imread(steering_img_path)
    steering_img = rotate_image(steering_img, round(steering_gt))
    x_steering_start = round(frame_img_steering.shape[0] * 0.1)
    y_steering_start = (
        (frame_img_steering.shape[1] // 2) - (steering_dim // 2) - steering_dim
    )
    frame_img_steering[
        x_steering_start : x_steering_start + steering_dim,
        y_steering_start : y_steering_start + steering_dim,
    ] = cv2.resize(steering_img, (steering_dim, steering_dim))
    frame_img = cv2.addWeighted(frame_img, 1.0, frame_img_steering, 2.5, 0.0)

    # Draw Steering Pred
    steering_img = cv2.imread(steering_img_path)
    steering_img = rotate_image(steering_img, round(steering_pred))
    x_steering_start = round(frame_img_steering.shape[0] * 0.1)
    y_steering_start = (
        (frame_img_steering.shape[1] // 2) - (steering_dim // 2) + steering_dim
    )
    frame_img_steering[
        x_steering_start : x_steering_start + steering_dim,
        y_steering_start : y_steering_start + steering_dim,
    ] = cv2.resize(steering_img, (steering_dim, steering_dim))
    frame_img = cv2.addWeighted(frame_img, 1.0, frame_img_steering, -2.5, 0.0)

    font = cv2.FONT_HERSHEY_SIMPLEX
    fontScale = 0.4
    color = (255, 0, 0)
    thickness = 1

    frame_img = cv2.putText(
        frame_img,
        "steering_gt: " + str(round(steering_gt, 2)),
        (10, 15),
        font,
        fontScale,
        color,
        thickness,
        cv2.LINE_AA,
    )
    frame_img = cv2.putText(
        frame_img,
        "steer_pred: " + str(round(steering_pred, 2)),
        (10, 25),
        font,
        fontScale,
        color,
        thickness,
        cv2.LINE_AA,
    )

    return frame_img
