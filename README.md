# Video Pose Dataset

Extract frames and estimate relative camera motion from local videos. The CPU workflow uses OpenCV and pySLAM visual odometry. It runs on your own video files or on a synthetic demo generated locally.

## Install

Use Python 3.10 or later. From a checkout, run:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

To install a built wheel, pass its filename to `python -m pip install`. Linux systems may also need the OpenGL and GLib runtime libraries used by OpenCV.

## Run the demo

```bash
video-pose-dataset demo --output-dir outputs/demo
```

This generates a short video at `outputs/demo/input.avi` and processes it to create `outputs/demo/dataset/`. Open the manifest to inspect the sampled frames and tracking statuses.

## Process a local video

```bash
video-pose-dataset frames input.mp4 --output-dir outputs/frames --fps 5
video-pose-dataset pose input.mp4 --output-dir outputs/pose --fps 5 --fov-x 90
```

The output directory contains a `manifest.json` with source frame indices and timestamps, and `frames/` with JPEG images. The pose command also writes NumPy pose arrays under `poses/` and records tracking status in the manifest. The monocular trajectory uses arbitrary translation units.

Use `--intrinsics camera.json` in place of `--fov-x` to provide calibration for the input video resolution. The JSON file takes `fx`, `fy`, `cx`, and `cy` in pixels. For example, a 1280×720 video might use:

```json
{"fx": 700.0, "fy": 700.0, "cx": 640.0, "cy": 360.0}
```

Use `--start` and `--end` to select times in seconds. Outputs use nominal source-frame/FPS timestamps for constant-frame-rate input. Use rectified pinhole-camera video. Translation is normalized separately at each accepted motion step and cannot provide metric distances or recover changes in speed. Initializing, tracking-lost and insufficient-feature rows retain the last accepted pose and must be excluded when selecting motion labels. Existing output directories are rejected so runs cannot mix. After tracking loss, motion across the gap is unknown. The adapter checks positive-depth triangulation and rejects median rotation-compensated parallax below 0.05 degrees. These checks do not establish trajectory accuracy. Texture, camera calibration, and frame-to-frame overlap affect pose quality. Use the manifest to inspect tracking status before using the results as labels.

## Legacy experiments

The original OpenDV batch, training, inference, and visualization scripts are retained as experimental workflows. They use their own expected dataset layout. The repository ships the local demo, with no trained checkpoint or OpenDV footage. See [legacy experiments](docs/legacy.md) for dependencies and configuration.

## Development and licensing

Install with `python -m pip install -e ".[test]"` and run `python -m pytest`. See [Contributing](CONTRIBUTING.md) for the source and wheel checks.

Project-owned code is available separately under the [MIT License](LICENSE-MIT). The combined source and wheel distributions, including pySLAM, are distributed under [GPL-3.0-or-later](LICENSE). Bundled pySLAM, GenAD, and other reused code retain their respective terms and credits. [Third-party notices](THIRD_PARTY_NOTICES.md)
