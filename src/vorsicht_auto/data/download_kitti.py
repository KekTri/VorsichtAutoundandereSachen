import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/kitti.zip"

NUM_IMAGES = {"train": 1200, "val": 300}
SEED = 42

DOWNLOAD_FILE = Path(".cache/kitti/kitti.zip")
DATA_DIR = Path("data/raw/kitti")


def download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"Already downloaded: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} ...")
    partial = dest.with_suffix(".part")
    urllib.request.urlretrieve(url, partial)
    partial.rename(dest)


def select_files(zip_names: list[str]) -> list[str]:
    available = set(zip_names)
    selected = ["kitti.yaml"]
    for split, num_images in NUM_IMAGES.items():
        images = sorted(
            name for name in zip_names
            if name.startswith(f"images/{split}/") and not name.endswith("/")
        )
        for image in random.Random(SEED).sample(images, num_images):
            label = "labels/" + image.removeprefix("images/").rsplit(".", 1)[0] + ".txt"
            selected.append(image)
            if label in available: # images without objects
                selected.append(label)
    return selected


def main() -> None:
    download(URL, DOWNLOAD_FILE)

    shutil.rmtree(DATA_DIR, ignore_errors=True)
    DATA_DIR.mkdir(parents=True)
    with zipfile.ZipFile(DOWNLOAD_FILE) as z:
        files = select_files(z.namelist())
        z.extractall(DATA_DIR, members=files)

    # remove path: and download:
    yaml_file = DATA_DIR / "kitti.yaml"
    lines = yaml_file.read_text().splitlines(keepends=True)
    yaml_file.write_text("".join(l for l in lines if not l.startswith(("path:", "download:"))))

    print(f"Extracted {len(files)} files to {DATA_DIR}")


if __name__ == "__main__":
    main()
