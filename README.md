# VorsichtAuto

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