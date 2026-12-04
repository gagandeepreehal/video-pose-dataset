"""
video_pose_dataset base module.

This is the principal module of the video_pose_dataset project.
here you put your main classes and objects.
"""

import os

# example constant variable
NAME = "video_pose_dataset"

INSTALL_PATH = os.path.abspath(os.path.dirname(__file__))

DEFAULT_CSV = os.path.join("data", "opendv_youtube.csv")
DEFAULT_DOWNLOAD_CONFIG = os.path.join(
    INSTALL_PATH, "configs", "download.json"
)
DEFAULT_VIDEO2IMG_CONFIG = os.path.join(
    INSTALL_PATH, "configs", "video2img.json"
)
DEFAULT_POSE_CONFIG = os.path.join(INSTALL_PATH, "configs", "pose.json")
DEFAULT_VISUALIZE_CONFIG = os.path.join(
    INSTALL_PATH, "configs", "visualize.json"
)
DEFAULT_INFER_CONFIG = os.path.join(INSTALL_PATH, "configs", "infer.json")
