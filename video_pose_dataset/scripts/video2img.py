"""
This script is used for preprocessing OpenDV-YouTube meta data, from raw video
files to image files.
The script is a part of the [`GenAD`](https://arxiv.org/abs/2403.09630) project
"""

import argparse
import json
import os
import time
from multiprocessing import Pool

from tqdm import tqdm

from ..base import DEFAULT_VIDEO2IMG_CONFIG
from ..utils.download import POSSIBLE_EXTS, youtuber_formatize
from ..utils.easydict import EasyDict
from ..utils.frame_extraction import extract_frames


def collect_unfinished_videos(config, micro=False):
    configs = EasyDict(json.load(open(config, "r")))
    root = {"train": configs.train_img_root, "val": configs.val_img_root}

    meta_infos = json.load(open(configs.meta_info, "r"))
    if micro:
        meta_infos = meta_infos[:3]
    if os.path.exists(configs.finish_log):
        finish_log = set(open(configs.finish_log, "r").readlines())
        finish_log = {x.strip() for x in finish_log}
    else:
        finish_log = set()

    unfinished_videos = []
    print("collecting unfinished videos...")
    for video_meta in tqdm(meta_infos):
        if video_meta["videoid"] in finish_log:
            continue
        video_path = os.path.join(
            configs.video_root,
            youtuber_formatize(video_meta["youtuber"]),
            video_meta["videoid"],
        )
        for ext in POSSIBLE_EXTS:
            if os.path.exists(f"{video_path}.{ext}"):
                break
        if not os.path.exists(f"{video_path}.{ext}"):
            raise ValueError(
                f"Video {video_meta['videoid']} not found."
                "maybe something wrong in the download process?"
            )

        video_info = {
            "video_id": video_meta["videoid"],
            "video_path": f"{video_path}.{ext}",
            "output_dir": os.path.join(
                root[video_meta["split"].lower()],
                youtuber_formatize(video_meta["youtuber"]),
                video_meta["videoid"],
            ),
            "freq": configs.frame_rate,
            "start_discard": video_meta["start_discard"],
            "end_discard": video_meta["end_discard"],
            "exception_file": configs.exception_file,
            "finish_log": configs.finish_log,
        }
        unfinished_videos.append(video_info)

    return unfinished_videos, EasyDict(configs)


def convert_multiprocess(video_lists, configs):
    video_count = len(video_lists)
    with Pool(configs.num_workers) as p:
        current_time = time.perf_counter()
        for _ in tqdm(p.imap(extract_frames, video_lists), total=video_count):
            pass
        end_time = time.perf_counter()
        print(end_time - current_time)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=DEFAULT_VIDEO2IMG_CONFIG)
    parser.add_argument("--micro", action="store_true", default=False)

    args = parser.parse_args()
    video_lists, meta_configs = collect_unfinished_videos(
        args.config, args.micro
    )

    convert_multiprocess(video_lists, meta_configs)
