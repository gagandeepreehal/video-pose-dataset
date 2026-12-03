"""
This script is used for downloading OpenDV-YouTube raw data.
The script is a part of the [`GenAD`](https://arxiv.org/abs/2403.09630)
project.
"""

import json
import os
import time
from multiprocessing import Pool
from typing import Dict

from tqdm import tqdm

from ..base import DEFAULT_DOWNLOAD_CONFIG
from ..utils.download import POSSIBLE_EXTS, youtuber_formatize
from ..utils.easydict import EasyDict

CONFIGS: Dict[str, object] = dict()


def single_download(vid_info):
    url = vid_info["link"]
    filename = vid_info["videoid"]
    folder = youtuber_formatize(vid_info["youtuber"])
    path = os.path.join(CONFIGS.root, folder)

    for ext in POSSIBLE_EXTS:
        if os.path.exists(f"{path}/{filename}.{ext}"):
            print(f"Video {filename} already exists in {path}. Skipping...")
            return
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

    try:
        ret = os.system(
            f"{CONFIGS.method} -f '{CONFIGS.format}' -o '{path}/{filename}.%(ext)s' {url}"  # noqa
        )
        if ret != 0:
            raise Exception("ERROR: Video unavailable or network error.")
    except Exception as e:
        with open(CONFIGS.exception_file, "a") as f:
            f.write("Error downloading video [{}]: {}\n".format(filename, e))
        return


def multiple_download(video_list, configs):
    global CONFIGS

    video_count = len(video_list)
    CONFIGS["method"] = configs["method"]
    assert CONFIGS["method"] in [
        "youtube-dl",
        "yt-dlp",
    ], "Only support `youtube-dl` and `yt-dlp`."
    CONFIGS["format"] = (
        configs["format"]
        if configs["method"] == "youtube-dl"
        else configs["format_for_ytdlp"]
    )
    CONFIGS["root"] = configs.root
    CONFIGS["exception_file"] = configs.exception_file
    CONFIGS = EasyDict(CONFIGS)
    finished = 0
    with Pool(configs.num_workers) as p:
        current_time = time.perf_counter()
        for _ in tqdm(p.imap(single_download, video_list), total=video_count):
            finished += 1
            working_time = time.perf_counter() - current_time
            eta = working_time / finished * (video_count - finished)
            eta = time.strftime("%H:%M:%S", time.gmtime(eta))
            print(
                "Finished {}/{} videos. ETA: {}.".format(
                    finished, video_count, eta
                )
            )
        end_time = time.perf_counter()
        print(end_time - current_time)


def check_status(video_list, configs):
    if "exception_file" not in configs:
        print("No exception file specified. Skipping...")
        return

    print("Checking download status...")
    with open(configs.exception_file, "a") as f:
        f.write("\n\nChecking download status...\n")

    for vid_info in tqdm(video_list):
        exists = False
        path = os.path.join(
            configs.root, youtuber_formatize(vid_info["youtuber"])
        )
        for ext in POSSIBLE_EXTS:
            if os.path.exists(
                "{}/{}.{}".format(path, vid_info["videoid"], ext)
            ):
                exists = True
                break
        if not exists:
            with open(configs.exception_file, "a") as f:
                f.write(
                    f"Video [{vid_info['videoid']}] not found in [{path}].\n"
                )

    with open(configs.exception_file, "a") as f:
        f.write("\nChecking download status finished.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default=DEFAULT_DOWNLOAD_CONFIG,
        help="Path to the config file. should be a `json` file.",
    )
    args = parser.parse_args()

    configs = EasyDict(json.load(open(args.config, "r")))
    with open(configs.exception_file, "w") as f:  # type: ignore
        f.write("")

    video_list = json.load(open(configs.pop("video_list"), "r"))
    if not os.path.exists(configs.root):  # type: ignore
        os.makedirs(configs.root, exist_ok=True)  # type: ignore

    multiple_download(video_list, configs)
    check_status(video_list, configs)
