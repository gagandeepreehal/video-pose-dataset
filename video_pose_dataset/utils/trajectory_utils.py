"""

trajectory plotting utils: https://github.com/AdityaNG/general-navigation/blob/306fd4eed07a54b0fbc5b6df0ecd1dc78f8ba497/general_navigation/models/model_utils.py  # noqa
"""

import os
from typing import List

import numpy as np


def calculate_jerk(accelerations: np.ndarray, timestep: float) -> np.ndarray:
    """
    Calculate the per point jerk vectors for a given set of accelerations.

    Args:
    accelerations (np.ndarray): Input acceleration array of shape (N, M)
    where N is the number of points and M is the dimensionality of each point.

    Returns:
    np.ndarray: Jerk vectors for each point, shape (N-2, M) since the first
                and last points do not have defined jerks.
    """
    if len(accelerations.shape) != 2:
        raise ValueError(
            "Input accelerations must be of shape (N, M), "
            f"got {accelerations.shape}"
        )

    N, M = accelerations.shape
    if N < 3:
        raise ValueError(
            "At least three data points are required to calculate jerk."
        )

    # Calculate the jerk by differentiating the acceleration data
    jerks = np.diff(accelerations, axis=0) / timestep

    return jerks


def is_plausible_trajectory(trajectory: np.ndarray, timestep: float) -> float:
    """
    Evaluate the plausibility of a trajectory based on its acceleration
    and jerk.

    Args:
    trajectory (np.ndarray): Input trajectory array of shape (N, 3)
    representing the car's position over time.

    Returns:
    float: Probability (0 to 1) that the trajectory is real.
    """
    if len(trajectory.shape) != 2 or trajectory.shape[1] != 3:
        raise ValueError(
            f"Input trajectory must be of shape (N, 3), got {trajectory.shape}"
        )

    # Define the expected maximum absolute values for acceleration and jerk
    max_acceleration = np.array([20, 20, 30])  # m/s²
    max_jerk = np.array([50, 50, 70])  # m/s³

    # Calculate acceleration vectors
    acceleration = acceleration_vectors(trajectory, timestep)
    # Calculate jerk vectors
    jerk = calculate_jerk(acceleration, timestep)

    # Flatten the acceleration and jerk arrays
    flattened_acceleration = np.abs(acceleration).flatten()
    flattened_jerk = np.abs(jerk).flatten()

    # Check if the calculated values are within the acceptable ranges
    acceleration_exceeds = np.any(
        flattened_acceleration
        > np.repeat(max_acceleration, len(trajectory) - 2)
    )
    jerk_exceeds = np.any(
        flattened_jerk > np.repeat(max_jerk, len(trajectory) - 3)
    )

    # Calculate the probability
    if acceleration_exceeds or jerk_exceeds:
        return 0.0  # Implausible trajectory
    else:
        return 1.0  # Plausible trajectory


def acceleration_vectors(data: np.ndarray, timestep: float) -> np.ndarray:
    """
    Calculate the per point acceleration vectors for a given trajectory.

    Args:
    data (np.ndarray): Input data array of shape (N, M)
    where N is the number of points and M is the dimensionality of each point.

    Returns:
    np.ndarray: Acceleration vectors for each point, shape (N-2, M)
    since the first and last points do not have defined accelerations.
    """
    if len(data.shape) != 2:
        raise ValueError(
            f"Input data must be of shape (N, M), got {data.shape}"
        )

    N, M = data.shape
    if N < 3:
        raise ValueError(
            "At least three data points are required to calculate acceleration"
        )

    # Calculate the velocity by differentiating the position data
    velocities = np.diff(data, axis=0) / timestep

    # Calculate the acceleration by differentiating the velocity data
    accelerations = np.diff(velocities, axis=0) / timestep

    return accelerations


def mean_acceleration(data: np.ndarray, timestep: float) -> np.ndarray:
    """
    Calculate the mean acceleration for each axis in a given trajectory.

    Args:
    data (np.ndarray): Input data array of shape (N, M)
    where N is the number of points and M is the dimensionality of each point.

    Returns:
    np.ndarray: Mean acceleration for each axis.
    """
    if len(data.shape) != 2:
        raise ValueError(
            f"Input data must be of shape (N, M), got {data.shape}"
        )

    N, M = data.shape
    if N < 3:
        raise ValueError(
            "At least three data points are required "
            "to calculate acceleration."
        )

    # Calculate the velocity by differentiating the position data
    velocities = np.diff(data, axis=0) / timestep

    # Calculate the acceleration by differentiating the velocity data
    accelerations = np.diff(velocities, axis=0) / timestep

    # Calculate the mean acceleration for each dimension
    mean_accelerations = np.mean(accelerations, axis=0)

    return mean_accelerations


def rolling_average(data: np.ndarray, window_size: int) -> np.ndarray:
    """
    Calculate the rolling average of a given data array.

    Args:
    data (np.ndarray): Input data array.
    window_size (int): The window size for the rolling average.

    Returns:
    np.ndarray: The smoothed data array with the rolling average applied.
    """
    if len(data.shape) != 2:
        raise ValueError(
            f"Input data must be of shape (N, D), got {data.shape}"
        )

    N, D = data.shape
    smoothed_data = np.zeros((N, D))

    # Calculate the cumulative sum along each dimension
    cumsum = np.cumsum(np.insert(data, 0, 0, axis=0), axis=0)

    # Compute the rolling average for each dimension
    for dim in range(D):
        smoothed_data[window_size - 1 :, dim] = (
            cumsum[window_size:, dim] - cumsum[:-window_size, dim]
        ) / window_size
        for i in range(window_size - 1):
            smoothed_data[i, dim] = np.mean(data[: i + 1, dim])

    return smoothed_data


def get_trajectory(
    pose_root: str,
    ids: List[str],
) -> np.ndarray:
    trajectory = []

    for id in ids:
        pose_path = os.path.join(pose_root, f"{id}.npy")
        pose = np.load(pose_path)
        trajectory.append(pose)

    return np.array(trajectory)


def interpolate_trajectory(
    trajectory: np.ndarray,
    samples: int = 0,
) -> np.ndarray:
    """
    Interpolates the trajectory (N, 2) to (M, 2)
    Where M = N*(S+1)+1

    :param trajectory: (N,2) numpy trajectory
    :type trajectory: np.ndarray
    :param samples: number of samples
    :type samples: int
    :returns: (M,2) interpolated numpy trajectory
    """
    assert trajectory.shape[0] > 0, "Empty trajectory"
    # Calculate the number of segments
    num_segments = trajectory.shape[0] - 1

    # Generate the interpolated trajectory
    interpolated_trajectory = np.zeros((num_segments * (samples + 1) + 1, 3))

    # Fill in the interpolated points
    for i in range(num_segments):
        start = trajectory[i]
        end = trajectory[i + 1]
        interpolated_trajectory[
            i * (samples + 1) : (i + 1) * (samples + 1)
        ] = np.linspace(start, end, samples + 2)[:-1]

    # Add the last point
    interpolated_trajectory[-1] = trajectory[-1]

    return interpolated_trajectory


def get_trajectory_rectangles_coords_3d(
    Pi: np.ndarray, Pj: np.ndarray, width: float
) -> np.ndarray:
    # Pi = Pi.reshape(4, 1)
    # Pj = Pj.reshape(4, 1)
    x_i, y_i = Pi[0], Pi[2]
    x_j, y_j = Pj[0], Pj[2]
    points_2D = get_trajectory_rectangle_coords(x_i, y_i, x_j, y_j, width)
    points_3D_l = []
    for index in range(points_2D.shape[0]):
        # point_2D = points_2D[index]
        point_3D = Pi.copy()
        point_3D[0] = points_2D[index, 0]
        point_3D[2] = points_2D[index, 1]

        points_3D_l.append(point_3D)

    points_3D = np.array(points_3D_l)
    return points_3D


def get_trajectory_rectangle_coords(
    x_i: float, y_i: float, x_j: float, y_j: float, width: float
) -> np.ndarray:
    """
    Takes two adjacent points on the trajecotry and returns the corners of
    a rectange that encompass the two points.
    """
    Pi = np.array([x_i, y_i])
    Pj = np.array([x_j, y_j])
    height = np.linalg.norm(Pi - Pj)
    diagonal = (width**2 + height**2) ** 0.5
    D = diagonal / 2.0

    M = ((Pi + Pj) / 2.0).reshape((2,))
    theta = np.arctan2(Pi[1] - Pj[1], Pi[0] - Pj[0])
    theta += np.pi / 4.0
    points = np.array(
        [
            M
            + np.array(
                [
                    D * np.sin(theta + 0 * np.pi / 2.0),
                    D * np.cos(theta + 0 * np.pi / 2.0),
                ]
            ),
            M
            + np.array(
                [
                    D * np.sin(theta + 1 * np.pi / 2.0),
                    D * np.cos(theta + 1 * np.pi / 2.0),
                ]
            ),
            M
            + np.array(
                [
                    D * np.sin(theta + 2 * np.pi / 2.0),
                    D * np.cos(theta + 2 * np.pi / 2.0),
                ]
            ),
            M
            + np.array(
                [
                    D * np.sin(theta + 3 * np.pi / 2.0),
                    D * np.cos(theta + 3 * np.pi / 2.0),
                ]
            ),
        ]
    )
    return points
