# Contributing

Use Python 3.10 or later and install the checkout with test and build tools:

```bash
python -m pip install -e ".[test]" build
python -m pytest
python -m build
```

Run the installed-wheel demo from outside the checkout to verify that it uses the installed package:

```bash
python -m pip install --force-reinstall --no-deps dist/*.whl
cd /tmp
MPLBACKEND=Agg video-pose-dataset demo --output-dir video-pose-demo
```

Use generated fixtures or local footage cleared for use. Keep input videos, datasets, model weights, logs, and generated results outside version control. Preserve file-level attribution and the corresponding entries in [third-party notices](THIRD_PARTY_NOTICES.md) for any reused code.
