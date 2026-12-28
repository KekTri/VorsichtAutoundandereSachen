# VorsichtAuto

## Models

Models live in `models/` and are tracked with DVC.
- [YOLOv8](https://docs.ultralytics.com/models/yolov8): nano and small model

## Datasets

Raw datasets live in `data/raw/` and are tracked with DVC. For each dataset there is either a link to the whole dataset or a script on how to reproduce the exact dataset.

- [KITTI](https://www.cvlibs.net/datasets/kitti/): limited version of 1.500 images downloaded with a script (`uv run download-kitti`)

## Benchmarking

To benchmark different models on different datasets there is a script that runs inferences and computes latency, throughput and qualitative metrics. In GitHub actions, this script is also run to show current metrics.

Try it locally with by running
```bash
uv run benchmark
```

Results (with default presets) are shown directly in the terminal.

To save results to a file, change device, models, datasets and other settings, set the specific flag. Show all flags with
```bash
uv run benchmark --help
```

## Tools

### Managing dependencies and virtual environments - uv

To update packages and/or create a virtual environment run
```bash
uv sync
```

To add packages, run
```bash
uv add <package>
```

To run a python command in the created virtual environment, either run
```bash
uv run <command to run, e.g. python main.py>
```
or activate virtual environment
```bash
.venv/bin/activate
```

### Using dvc

Use dvc with
```bash
uv run dvc
```

Run
```bash
uv run dvc pull
```
to get the latest data from the GCS bucket.

To add artifacts or track changes run
```bash
uv run dvc add data/<path to data or model>
```
This will create a `.dvc` file and write the actual data to `.gitignore` in `/data`.

We then track the dvc changes in git:
```bash
git add data/<path to data/model>.dvc data/.gitignore
```