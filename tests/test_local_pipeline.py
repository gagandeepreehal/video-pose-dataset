from pathlib import Path

import cv2
import numpy as np
import pytest


def test_synthetic_video_to_frames_and_poses(tmp_path):
    from video_pose_dataset.local_pipeline import create_demo_video, extract_video

    video = tmp_path / "input.avi"
    create_demo_video(video)
    result = extract_video(video, tmp_path / "dataset", fps=5, fov_x=90, poses=True)
    assert result["frame_count"] >= 10
    assert result["translation_units"] == "arbitrary"
    assert sum(f["status"] == "tracked" for f in result["frames"]) >= 5
    assert (
        np.linalg.norm(
            np.load(tmp_path / "dataset" / result["frames"][-1]["pose"])[:3, 3]
        )
        > 0
    )
    for frame in result["frames"]:
        assert cv2.imread(str(tmp_path / "dataset" / frame["image"])) is not None
        pose = np.load(tmp_path / "dataset" / frame["pose"])
        assert pose.shape == (4, 4) and np.isfinite(pose).all()
        np.testing.assert_allclose(pose[3], [0, 0, 0, 1])
    with pytest.raises(FileExistsError):
        extract_video(video, tmp_path / "dataset", poses=True)


def test_invalid_sampling_and_input(tmp_path):
    from video_pose_dataset.local_pipeline import extract_video

    for fps in [0, -1, float("nan")]:
        with pytest.raises(ValueError):
            extract_video(tmp_path / "none.avi", tmp_path / "out", fps=fps)
    with pytest.raises((ValueError, FileNotFoundError)):
        extract_video(tmp_path / "none.avi", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_blank_video_has_no_fabricated_motion(tmp_path):
    from video_pose_dataset.local_pipeline import extract_video

    video = tmp_path / "blank.avi"
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120)
    )
    assert writer.isOpened()
    for _ in range(12):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()
    result = extract_video(video, tmp_path / "out", fps=5, poses=True)
    assert all(frame["status"] == "insufficient_features" for frame in result["frames"])
    for frame in result["frames"]:
        np.testing.assert_array_equal(
            np.load(tmp_path / "out" / frame["pose"]), np.eye(4)
        )


def test_frames_only_and_high_requested_rate(tmp_path):
    from video_pose_dataset.local_pipeline import create_demo_video, extract_video

    video = tmp_path / "in.avi"
    create_demo_video(video, frame_count=8)
    result = extract_video(video, tmp_path / "out", fps=100)
    assert result["frame_count"] == 8
    assert len({f["source_frame"] for f in result["frames"]}) == 8
    assert all("pose" not in frame for frame in result["frames"])


def test_camera_calibration_and_empty_window_cleanup(tmp_path):
    from video_pose_dataset.local_pipeline import (
        camera_matrix,
        create_demo_video,
        extract_video,
    )

    intrinsic = {"fx": 300, "fy": 310, "cx": 160, "cy": 120}
    matrix = camera_matrix(320, 240, intrinsics=intrinsic)
    np.testing.assert_array_equal(matrix, [[300, 0, 160], [0, 310, 120], [0, 0, 1]])
    with pytest.raises(ValueError):
        camera_matrix(320, 240, intrinsics=dict(intrinsic, fx=-1))
    video = tmp_path / "short.avi"
    create_demo_video(video, frame_count=8)
    with pytest.raises(ValueError, match="No frames"):
        extract_video(video, tmp_path / "out", start=10)
    assert not (tmp_path / "out").exists()
    assert not list(tmp_path.glob(".out-*"))


def test_selected_time_window_preserves_source_timestamps(tmp_path):
    from video_pose_dataset.local_pipeline import create_demo_video, extract_video

    video = tmp_path / "short.avi"
    create_demo_video(video, frame_count=15)
    result = extract_video(video, tmp_path / "out", fps=5, start=0.4, end=1.0)
    assert [f["source_frame"] for f in result["frames"]] == [4, 6, 8]
    assert [f["timestamp_seconds"] for f in result["frames"]] == [0.4, 0.6, 0.8]


def test_installed_cli_commands_and_failure_exit(tmp_path):
    import json
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-m",
            "video_pose_dataset",
            "demo",
            "--output-dir",
            str(tmp_path / "demo"),
        ],
        check=True,
        capture_output=True,
    )
    manifest = json.loads((tmp_path / "demo/dataset/manifest.json").read_text())
    assert manifest["translation_units"] == "arbitrary"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "video_pose_dataset",
            "frames",
            str(tmp_path / "missing.mp4"),
            "--output-dir",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1 and not (tmp_path / "out").exists()


def test_pure_rotation_does_not_create_translation():
    from video_pose_dataset.local_pipeline import PoseEstimator, camera_matrix

    intrinsic = camera_matrix(640, 360)
    frame = np.zeros((360, 640, 3), np.uint8)
    for x, y in np.random.default_rng(7).integers((20, 20), (620, 340), (500, 2)):
        cv2.circle(frame, (int(x), int(y)), 2, (255, 255, 255), -1)
    angle = np.deg2rad(2)
    rotation = np.array(
        [
            [np.cos(angle), 0, np.sin(angle)],
            [0, 1, 0],
            [-np.sin(angle), 0, np.cos(angle)],
        ]
    )
    warped = cv2.warpPerspective(
        frame, intrinsic @ rotation @ np.linalg.inv(intrinsic), (640, 360)
    )
    estimator = PoseEstimator(640, 360, intrinsic)
    estimator.update(frame)
    pose, status = estimator.update(warped)
    assert status == "tracking_lost"
    np.testing.assert_array_equal(pose[:3, 3], [0, 0, 0])


def test_truncated_video_is_not_committed(tmp_path):
    from video_pose_dataset.local_pipeline import create_demo_video, extract_video

    original = create_demo_video(tmp_path / "original.avi")
    damaged = tmp_path / "damaged.avi"
    content = original.read_bytes()
    damaged.write_bytes(content[: len(content) // 2])
    with pytest.raises(ValueError, match="ended before"):
        extract_video(damaged, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_failed_demo_can_be_retried(tmp_path, monkeypatch):
    from video_pose_dataset.cli import main

    def unavailable_encoder(path):
        raise OSError("encoder unavailable")

    monkeypatch.setattr(
        "video_pose_dataset.local_pipeline.create_demo_video", unavailable_encoder
    )
    with pytest.raises(SystemExit) as error:
        main(["demo", "--output-dir", str(tmp_path / "demo")])
    assert error.value.code == 1
    assert not (tmp_path / "demo").exists()
