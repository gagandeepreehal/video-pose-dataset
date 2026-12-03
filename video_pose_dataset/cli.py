"""Prepare frame-aligned relative pose datasets from local videos."""

import argparse
import json
import tempfile
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("frames", "pose"):
        command = commands.add_parser(name)
        command.add_argument("video", type=Path)
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument("--fps", type=float, default=5)
        command.add_argument("--start", type=float, default=0, help="Start in seconds")
        command.add_argument("--end", type=float, help="Exclusive end in seconds")
        camera = command.add_mutually_exclusive_group()
        camera.add_argument(
            "--fov-x", type=float, default=90, help="Horizontal FOV in degrees"
        )
        camera.add_argument(
            "--intrinsics",
            type=Path,
            help="JSON with fx, fy, cx, cy for source resolution",
        )
    demo = commands.add_parser(
        "demo", help="Generate a synthetic video and a pose dataset"
    )
    demo.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    from .local_pipeline import create_demo_video, extract_video

    try:
        if args.command == "demo":
            if args.output_dir.exists():
                raise FileExistsError(f"Output already exists: {args.output_dir}")
            args.output_dir.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                prefix=".video-demo-", dir=args.output_dir.parent
            ) as staging:
                staged = Path(staging)
                video = create_demo_video(staged / "input.avi")
                manifest = extract_video(video, staged / "dataset", poses=True)
                if args.output_dir.exists():
                    raise FileExistsError(f"Output already exists: {args.output_dir}")
                staged.rename(args.output_dir)
        else:
            intrinsic = (
                json.loads(args.intrinsics.read_text()) if args.intrinsics else None
            )
            manifest = extract_video(
                args.video,
                args.output_dir,
                args.fps,
                args.fov_x,
                args.command == "pose",
                intrinsic,
                args.start,
                args.end,
            )
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Saved {manifest['frame_count']} frames to {args.output_dir}")


if __name__ == "__main__":
    main()
