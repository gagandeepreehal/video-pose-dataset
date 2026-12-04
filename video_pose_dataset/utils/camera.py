"""

trajectory plotting utils: https://github.com/AdityaNG/general-navigation/blob/306fd4eed07a54b0fbc5b6df0ecd1dc78f8ba497/general_navigation/models/model_utils.py  # noqa
"""

from typing import Optional, Tuple

import numpy as np


def estimate_intrinsics(
    fov_x: float,  # degrees
    fov_y: float,  # degrees
    height: int,  # pixels
    width: int,  # pixels
) -> np.ndarray:
    """
    The intrinsic matrix can be extimated from the FOV and image dimensions

    :param fov_x: FOV on x axis in degrees
    :type fov_x: float
    :param fov_y: FOV on y axis in degrees
    :type fov_y: float
    :param height: Height in pixels
    :type height: int
    :param width: Width in pixels
    :type width: int
    :returns: (3,3) intrinsic matrix
    """
    fov_x = np.deg2rad(fov_x)
    fov_y = np.deg2rad(fov_y)

    if fov_x == 0.0 or fov_y == 0.0:
        raise ZeroDivisionError("fov can't be zero")

    c_x = width / 2.0
    c_y = height / 2.0
    f_x = c_x / np.tan(fov_x / 2.0)
    f_y = c_y / np.tan(fov_y / 2.0)

    intrinsic_matrix = np.array(
        [
            [f_x, 0, c_x],
            [0, f_y, c_y],
            [0, 0, 1],
        ],
        dtype=np.float16,
    )

    return intrinsic_matrix


def apply_transform(
    points_3D: np.ndarray,
    transform_matrix: np.ndarray,
) -> np.ndarray:
    """
    Takes an (N,3) list of 3D points
    transform_matrix is (4,4)
    Returns an (N,3) list of 2D points on the camera plane

    :param points_3D: (N,3) list of 3D points
    :type points_3D: np.ndarray
    :param transform_matrix: (4,4) matrix
    :type transform_matrix: np.ndarray
    :returns: (N,3) list of 2D points on the camera plane
    """

    # points_3D is (N, 3)
    # points_3D_homo is (N, 4)
    # extrinsic_matrix is (4, 4)
    points_3D_homo = np.array(
        [
            points_3D[:, 0],
            points_3D[:, 1],
            points_3D[:, 2],
            np.ones_like(points_3D[:, 0]),
        ]
    ).T

    # points_3D_homo_transformed is (N, 4)
    points_3D_homo_transformed = (transform_matrix @ points_3D_homo.T).T

    return points_3D_homo_transformed[:, :3]


def project_world_to_image(
    points_3D: np.ndarray,
    intrinsic_matrix: np.ndarray,
    extrinsic_matrix: np.ndarray,
) -> np.ndarray:
    """
    Takes an (N,3) list of 3D points
    intrinsic_matrix is (3,3)
    Returns an (N,3) list of 2D points on the camera plane

    :param points_3D: (N,3) list of 3D points
    :type points_3D: np.ndarray
    :param intrinsic_matrix: (3,3) intrinsics
    :type intrinsic_matrix: np.ndarray
    :param extrinsic_matrix: offsets to adjust the trajectory by
    :type extrinsic_matrix: np.ndarray
    :returns: (N,3) list of 2D points on the camera plane
    """
    if len(intrinsic_matrix.shape) != 2 or intrinsic_matrix.shape != (3, 3):
        raise ValueError(
            "intrinsic_matrix expected shape (3, 3), "
            + f"got {intrinsic_matrix.shape}"
        )
    # trajectory is (N, 3)
    # trajectory_3D_homo is (N, 4)
    # extrinsic_matrix is (4, 4)
    points_3D_homo = np.array(
        [
            points_3D[:, 0],
            points_3D[:, 1],
            points_3D[:, 2],
            np.ones_like(points_3D[:, 0]),
        ]
    ).T
    # intrinsics_homo is (3, 4)
    intrinsics_homo = np.hstack((intrinsic_matrix, np.zeros((3, 1))))

    # trajectory_2D_homo is (N, 3)
    trajectory_2D_homo = (
        intrinsics_homo @ extrinsic_matrix @ points_3D_homo.T
    ).T
    # trajectory_2D is (N, 2)
    points_2D = np.array(
        [
            trajectory_2D_homo[:, 0] / trajectory_2D_homo[:, 2],
            trajectory_2D_homo[:, 1] / trajectory_2D_homo[:, 2],
        ]
    ).T

    return points_2D


def project_image_to_world(
    image: np.ndarray,
    depth: np.ndarray,
    intrinsics: np.ndarray,
    subsample: int = 1,
    mask: Optional[np.ndarray] = None,
    bounds: float = 80,  # meters
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Takes depth and the image as input and produces 3D pointcloud with color occupancy
    https://github.com/AdityaNG/socc_plotter/blob/2fda52641d2353e56b4f8fd280e789105981ff1b/socc_plotter/socc.py#L10-L77  # noqa

    Args:
        image (np.ndarray): (HxWx3) uint8
        depth (np.ndarray): (HxW) float32
        intrinsics (Optional[np):ndarray]): 3x3
        subsample (int): to reduce the size of the pointcloud
        mask ( Optional[np.ndarray]): default to all ones mask
        bounds (float): bounds of the point cloud to clip to in meters

    Returns:
        Tuple[np.ndarray, np.ndarray]: points, colors
    """

    HEIGHT, WIDTH = depth.shape

    assert subsample >= 1 and isinstance(
        subsample, int
    ), "subsample must be a positive int"

    fx = intrinsics[0, 0]
    fy = intrinsics[1, 1]
    cx = intrinsics[0, 2]
    cy = intrinsics[1, 2]
    points = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)

    if mask is None:
        # default to full mask
        mask = np.ones((HEIGHT, WIDTH), dtype=bool)

    U, V = np.ix_(
        np.arange(HEIGHT), np.arange(WIDTH)
    )  # pylint: disable=unbalanced-tuple-unpacking
    Z = depth.copy()

    X = (V - cx) * Z / fx
    Y = (U - cy) * Z / fy

    points[:, :, 0] = X
    points[:, :, 1] = Y
    points[:, :, 2] = Z

    colors = image.copy()

    points = points.reshape(-1, 3)
    colors = colors.reshape(-1, 3)

    # subsample
    points = points[::subsample, :]
    colors = colors[::subsample, :]

    points = points.clip(-bounds, bounds)

    return (points, colors)


def create_transform(
    x: float, y: float, z: float, roll: float, pitch: float, yaw: float
) -> np.ndarray:
    """Creates a 4x4 transformation matrix.

    This function takes the following arguments:
        x (float): The x translation in meters.
        y (float): The y translation in meters.
        z (float): The z translation in meters.
        roll (float): The roll angle in degrees.
        pitch (float): The pitch angle in degrees.
        yaw (float): The yaw angle in degrees.

    Returns:
        A 4x4 numpy array representing the transformation matrix.
    """
    roll = np.deg2rad(roll)
    pitch = np.deg2rad(pitch)
    yaw = np.deg2rad(yaw)

    rotation_matrix = np.array(
        [
            [np.cos(yaw), -np.sin(yaw), 0.0],
            [np.sin(yaw), np.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    transformation_matrix = np.array(
        [
            [
                rotation_matrix[0, 0],
                rotation_matrix[0, 1],
                rotation_matrix[0, 2],
                x,
            ],
            [
                rotation_matrix[1, 0],
                rotation_matrix[1, 1],
                rotation_matrix[1, 2],
                y,
            ],
            [
                rotation_matrix[2, 0],
                rotation_matrix[2, 1],
                rotation_matrix[2, 2],
                z,
            ],
            [0, 0, 0, 1],
        ]
    )

    return transformation_matrix
