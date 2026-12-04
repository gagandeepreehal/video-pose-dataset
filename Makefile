.PHONY: install test build demo

PYTHON ?= python3
OUTPUT_DIR ?= outputs/demo

install:
	$(PYTHON) -m pip install -e '.[test]' build

test:
	$(PYTHON) -m pytest

build:
	$(PYTHON) -m build

demo:
	$(PYTHON) -m video_pose_dataset demo --output-dir "$(OUTPUT_DIR)"
