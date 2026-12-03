# Legacy experiments

The original research scripts are included for users working with the earlier dataset layout. The supported local-video workflow is described in the [README](https://github.com/gagandeepreehal/video-pose-dataset#readme).

## OpenDV metadata and downloads

Install the download extra and provide an OpenDV metadata CSV obtained under the applicable terms. The download workflow uses the external `yt-dlp` command, and some formats also require FFmpeg.

```bash
python -m pip install '.[download]'
mkdir -p data/videos outputs
python -m video_pose_dataset.scripts.meta_preprocess --csv_path data/opendv_youtube.csv --json_path data/opendv_metadata.json
```

The JSON configs in `video_pose_dataset/configs/` are examples for the batch scripts. They use `data/` for input paths and `outputs/` for generated files. Copy a config and pass it with `--config` to use other paths. Review download permissions and dataset terms before running the downloader. [OpenDV toolkit](https://github.com/OpenDriveLab/DriveAGI/tree/main/opendv)

Install `.[decord]` if a legacy batch config selects the optional Decord backend and your platform has a compatible build.

## Model training and inference

Install `.[train]` for the legacy PyTorch, torchvision, Lightning, logging and evaluation dependencies. The batch outputs and configuration used by the older training workflow differ from the new local-video manifest. See the script arguments and data-loading code before adapting a training run.

```bash
python -m video_pose_dataset.scripts.train --help
python -m video_pose_dataset.scripts.infer --help
```

Inference needs a compatible checkpoint and CUDA. The older inference and visualization scripts also use an OpenCV GUI. The supported CPU demo uses the local visual-odometry pipeline.
