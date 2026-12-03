"""Local-video dataset preparation using the bundled pySLAM visual odometry."""

import json
import math
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np


def camera_matrix(width, height, fov_x=90.0, intrinsics=None):
    if intrinsics is not None:
        values = [float(intrinsics[key]) for key in ("fx", "fy", "cx", "cy")]
        if not all(math.isfinite(value) for value in values) or min(values[:2]) <= 0:
            raise ValueError(
                "Camera focal lengths must be positive and all intrinsics finite"
            )
        fx, fy, cx, cy = values
    else:
        if not math.isfinite(fov_x) or not 0 < fov_x < 180:
            raise ValueError(
                "Horizontal field of view must be between 0 and 180 degrees"
            )
        fx = fy = width / (2 * math.tan(math.radians(fov_x) / 2))
        cx, cy = width / 2, height / 2
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)


class PoseEstimator:
    """Adapt pySLAM VO to local frames, reporting frames without reliable motion."""

    def __init__(self, width, height, intrinsic):
        from .utils.pyslam.camera import PinholeCamera

        self.camera = PinholeCamera(
            width,
            height,
            intrinsic[0, 0],
            intrinsic[1, 1],
            intrinsic[0, 2],
            intrinsic[1, 2],
            np.zeros(5),
        )
        self.pose = np.eye(4)
        self.vo = None
        self.previous = None

    def update(self, image):
        from .utils.pyslam.feature_tracker import feature_tracker_factory
        from .utils.pyslam.feature_tracker_configs import FeatureTrackerConfigs
        from .utils.pyslam.visual_odometry import VisualOdometry

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        points = cv2.goodFeaturesToTrack(gray, 2000, 0.01, 3)
        if points is None or len(points) < 8:
            self.vo = None
            self.previous = None
            return self.pose.copy(), "insufficient_features"
        if self.previous is not None and np.array_equal(gray, self.previous):
            return self.pose.copy(), "no_motion"
        if self.vo is None:
            tracker = feature_tracker_factory(
                **dict(FeatureTrackerConfigs.LK_SHI_TOMASI)
            )
            self.vo = VisualOdometry(self.camera, None, tracker)
            self.vo.cur_R = self.pose[:3, :3].copy()
            self.vo.cur_t = self.pose[:3, 3:4].copy()
            self.vo.track(gray, 0)
            self.previous = gray
            return self.pose.copy(), "initializing"
        try:
            self.vo.track(gray, 1)
            if self.vo.num_inliers is None or self.vo.num_inliers < 8:
                raise ValueError("Too few inliers to estimate motion")
            # Validate the recovered geometry, rather than only RANSAC support.
            relative_rotation = self.pose[:3, :3].T @ self.vo.cur_R
            relative_translation = self.pose[:3, :3].T @ (
                self.vo.cur_t.ravel() - self.pose[:3, 3]
            )
            reference = self.vo.kpn_ref
            current = self.vo.kpn_cur
            current_projection = np.column_stack(
                (relative_rotation.T, -relative_rotation.T @ relative_translation)
            )
            homogeneous = cv2.triangulatePoints(
                np.eye(3, 4), current_projection, reference.T, current.T
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                points = (homogeneous[:3] / homogeneous[3]).T
            current_points = (
                points @ relative_rotation - relative_translation @ relative_rotation
            )
            valid = (self.vo.mask_match.ravel() != 0) & np.isfinite(points).all(axis=1)
            valid &= (points[:, 2] > 0) & (current_points[:, 2] > 0)
            if np.count_nonzero(valid) < 8:
                raise ValueError("Too few triangulated points in front of both cameras")
            reference_rays = np.column_stack(
                (reference[valid], np.ones(np.count_nonzero(valid)))
            )
            current_rays = np.column_stack(
                (current[valid], np.ones(np.count_nonzero(valid)))
            )
            rotated = current_rays @ relative_rotation.T
            cosine = np.sum(reference_rays * rotated, axis=1) / (
                np.linalg.norm(reference_rays, axis=1) * np.linalg.norm(rotated, axis=1)
            )
            parallax = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
            if np.median(parallax) < 0.05:
                raise ValueError("Insufficient rotation-compensated parallax")
            pose = np.eye(4)
            pose[:3, :3] = self.vo.cur_R
            pose[:3, 3] = self.vo.cur_t.ravel()
            if not np.isfinite(pose).all():
                raise ValueError("Pose estimate is not finite")
        except (cv2.error, ValueError):
            # Keep the last accepted pose, then initialize on the next usable frame.
            self.vo = None
            self.previous = None
            return self.pose.copy(), "tracking_lost"
        self.pose = pose
        self.previous = gray
        return self.pose.copy(), "tracked"


def extract_video(
    video,
    output_dir,
    fps=5.0,
    fov_x=90.0,
    poses=False,
    intrinsics=None,
    start=0.0,
    end=None,
):
    """Write sampled frames, optional camera-to-world poses and a JSON manifest.

    Input timestamps are nominal frame-index/source-FPS times. This routine is
    intended for constant-frame-rate videos. Translation is up to monocular scale.
    Existing output directories are rejected to prevent mixing different runs.
    """
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Sampling FPS must be positive and finite")
    if not math.isfinite(start) or start < 0:
        raise ValueError("Start must be a nonnegative time in seconds")
    if end is not None and (not math.isfinite(end) or end <= start):
        raise ValueError("End must be finite and later than start")
    video, output_dir = Path(video), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")
    if not video.is_file():
        raise FileNotFoundError(video)
    capture = cv2.VideoCapture(str(video))
    temporary = None
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {video}")
        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        advertised_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not math.isfinite(source_fps) or source_fps <= 0:
            raise ValueError("Video has no valid frame rate")
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(
            tempfile.mkdtemp(prefix="." + output_dir.name + "-", dir=output_dir.parent)
        )
        (temporary / "frames").mkdir()
        if poses:
            (temporary / "poses").mkdir()
        records = []
        effective_fps = min(fps, source_fps)
        next_time = start
        index = 0
        estimator = None
        intrinsic = None
        frame_size = None
        while True:
            ok, image = capture.read()
            if not ok:
                if math.isfinite(advertised_frames) and advertised_frames > index + 1:
                    raise ValueError(
                        "Video ended before its advertised frame count; decode may be truncated"
                    )
                break
            timestamp = index / source_fps
            source_index = index
            index += 1
            if end is not None and timestamp >= end:
                break
            if timestamp + 1e-9 < next_time:
                continue
            next_time += 1 / effective_fps
            height, width = image.shape[:2]
            if frame_size is None:
                frame_size = (width, height)
                intrinsic = camera_matrix(width, height, fov_x, intrinsics)
                if poses:
                    estimator = PoseEstimator(width, height, intrinsic)
            elif frame_size != (width, height):
                raise ValueError("Video dimensions changed during decoding")
            stem = f"{len(records):09d}"
            image_name = f"frames/{stem}.jpg"
            if not cv2.imwrite(str(temporary / image_name), image):
                raise OSError(f"Could not write frame {source_index}")
            record = dict(
                source_frame=source_index, timestamp_seconds=timestamp, image=image_name
            )
            if poses:
                pose, status = estimator.update(image)
                record.update(pose=f"poses/{stem}.npy", status=status)
                np.save(temporary / record["pose"], pose)
            records.append(record)
        if not records:
            raise ValueError("No frames in the requested time range")
        manifest = dict(
            source_video=video.name,
            source_fps=source_fps,
            requested_fps=fps,
            sampling_fps=effective_fps,
            timestamp_basis="source_frame / source_fps (constant frame rate)",
            frame_count=len(records),
            image_size=list(frame_size),
            intrinsics=intrinsic.tolist(),
            frames=records,
        )
        if poses:
            manifest.update(
                translation_units="arbitrary",
                pose_convention="camera_to_world; initial camera frame; x right, y down, z forward",
                pose_method="pySLAM monocular visual odometry; unit translation per accepted step",
            )
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if output_dir.exists():
            raise FileExistsError(f"Output already exists: {output_dir}")
        temporary.rename(output_dir)
        temporary = None
        return manifest
    finally:
        capture.release()
        if temporary is not None:
            shutil.rmtree(temporary)


def create_demo_video(path, frame_count=30):
    """Project a synthetic 3D point cloud into a moving camera, using no data downloads."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    width, height = 640, 360
    rng = np.random.default_rng(17)
    points = np.column_stack(
        (rng.uniform(-9, 9, 1400), rng.uniform(-5, 5, 1400), rng.uniform(5, 24, 1400))
    )
    colors = rng.integers(80, 255, (len(points), 3))
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (width, height)
    )
    if not writer.isOpened():
        raise OSError("MJPG video encoding is unavailable")
    try:
        for frame in range(frame_count):
            camera_points = points - np.array([frame * 0.04, 0, frame * 0.025])
            pixels = camera_points[:, :2] / camera_points[:, 2:3] * 320 + [320, 180]
            image = np.zeros((height, width, 3), dtype=np.uint8)
            for (x, y), color in zip(pixels, colors):
                if 4 <= x < width - 4 and 4 <= y < height - 4:
                    cv2.circle(
                        image, (round(x), round(y)), 2, tuple(map(int, color)), -1
                    )
            writer.write(image)
    finally:
        writer.release()
    return path
