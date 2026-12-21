import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from tabulate import tabulate
from ultralytics import YOLO
from ultralytics.data.utils import IMG_FORMATS, check_det_dataset

Batch = list[np.ndarray]


@dataclass(frozen=True)
class Settings:
    device: str
    imgsz: int
    warmup: int
    repeats: int


@dataclass(frozen=True)
class Speed:
    batch_size: int
    latency_p50_ms: float
    latency_p95_ms: float
    throughput_img_s: float


@dataclass(frozen=True)
class Quality:
    precision: float
    recall: float
    map50: float
    map50_95: float


@dataclass(frozen=True)
class ModelResult:
    model: str
    params_m: float
    size_mb: float
    speed: list[Speed]
    quality: Quality | None


def pick_device(device: str | None) -> str:
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.mps.is_available():
        return "mps"
    return "cpu"


def synchronize(device: str) -> None:
    # GPU calls are asynchronous
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def list_images(image_dir: Path) -> list[Path]:
    return sorted(f for f in image_dir.iterdir() if f.suffix[1:].lower() in IMG_FORMATS)


def read_image(file: Path, resolution: tuple[int, int]) -> np.ndarray:
    image = cv2.imread(str(file))
    if image is None:
        raise ValueError(f"Could not read {file}")
    return cv2.resize(image, resolution)  # one size for all images, like a real camera


def load_images(image_dir: Path, num_images: int, resolution: tuple[int, int]) -> list[np.ndarray]:
    files = list_images(image_dir)
    if len(files) < num_images:
        raise ValueError(f"Only {len(files)} images in {image_dir}")
    return [read_image(f, resolution) for f in files[:num_images]]


def make_batches(images: list[np.ndarray], batch_size: int) -> list[Batch]:
    # full batches only
    batches = [images[i:i + batch_size] for i in range(0, len(images) - batch_size + 1, batch_size)]
    if not batches:
        raise ValueError(f"Batch size {batch_size} > number of images {len(images)}")
    return batches


def time_predictions(model: YOLO, batches: list[Batch], settings: Settings) -> list[float]:
    times = []
    for i in range(settings.warmup + settings.repeats * len(batches)):
        start = time.perf_counter()
        model.predict(batches[i % len(batches)], device=settings.device, imgsz=settings.imgsz, verbose=False)
        synchronize(settings.device)
        if i >= settings.warmup:
            times.append(time.perf_counter() - start)
    return times


def benchmark_speed(model: YOLO, images: list[np.ndarray], batch_size: int, settings: Settings) -> Speed:
    times = time_predictions(model, make_batches(images, batch_size), settings)
    p50, p95 = np.percentile(times, [50, 95]) * 1000
    return Speed(batch_size, float(p50), float(p95), len(times) * batch_size / sum(times))


def count_params(model: YOLO) -> int:
    assert isinstance(model.model, torch.nn.Module)
    return sum(p.numel() for p in model.model.parameters())


def evaluate_quality(
    model: YOLO, data_file: Path, class_names: dict[int, str], settings: Settings
) -> Quality | None:
    if model.names != class_names:
        return None
    box = model.val(data=str(data_file), device=settings.device, imgsz=settings.imgsz, plots=False, verbose=False).box
    return Quality(box.mp, box.mr, box.map50, box.map)


def benchmark_model(
    model_file: Path,
    images: list[np.ndarray],
    batch_sizes: list[int],
    data_file: Path,
    class_names: dict[int, str],
    settings: Settings,
) -> ModelResult:
    model = YOLO(model_file)
    return ModelResult(
        model=model_file.name,
        params_m=count_params(model) / 1e6,
        size_mb=model_file.stat().st_size / 1e6,
        speed=[benchmark_speed(model, images, bs, settings) for bs in batch_sizes],
        quality=evaluate_quality(model, data_file, class_names, settings),
    )


def table_row(result: ModelResult, speed: Speed) -> dict[str, str | float | None]:
    quality = result.quality
    return {
        "model": result.model,
        "params [M]": result.params_m,
        "size [MB]": result.size_mb,
        "batch": speed.batch_size,
        "p50 [ms]": speed.latency_p50_ms,
        "p95 [ms]": speed.latency_p95_ms,
        "img/s": round(speed.throughput_img_s),
        "P": quality.precision if quality else None,
        "R": quality.recall if quality else None,
        "mAP50": quality.map50 if quality else None,
    }


def format_table(results: list[ModelResult], tablefmt: str = "simple") -> str:
    rows = [table_row(result, speed) for result in results for speed in result.speed]
    table = tabulate(rows, headers="keys", tablefmt=tablefmt, floatfmt=".2f", missingval="n/a")
    if any(r.quality is None for r in results):
        table += "\n\nn/a: model classes differ from dataset classes (fine-tune on the dataset first)"
    return table


def append_markdown(file: Path, results: list[ModelResult], settings: Settings) -> None:
    heading = f"## Benchmark ({settings.device}, imgsz {settings.imgsz})"
    with file.open("a") as f:
        f.write(f"{heading}\n\n{format_table(results, 'github')}\n")


def save_json(file: Path, args: argparse.Namespace, settings: Settings, results: list[ModelResult]) -> None:
    output = {"args": vars(args), "settings": asdict(settings), "results": [asdict(r) for r in results]}
    file.write_text(json.dumps(output, indent=2, default=str))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark YOLO models: size, speed and detection quality")
    parser.add_argument("--model", type=Path, nargs="+", default=[Path("models/yolov8n.pt")])
    parser.add_argument("--data", type=Path, default=Path("data/raw/kitti/kitti.yaml"), help="dataset yaml")
    parser.add_argument("--num-images", type=int, default=100, help="val images for speed")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--resolution", type=int, nargs=2, default=[1242, 375], metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--imgsz", type=int, default=640, help="model input size")
    parser.add_argument("--device", help="cpu, mps or cuda (default: auto)")
    parser.add_argument("--warmup", type=int, default=5, help="untimed batches per batch size")
    parser.add_argument("--repeats", type=int, default=5, help="timed passes over all images")
    parser.add_argument("--output", type=Path, help="also save results as JSON")
    parser.add_argument("--markdown", type=Path, help="also append results as Markdown (e.g. $GITHUB_STEP_SUMMARY)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = Settings(pick_device(args.device), args.imgsz, args.warmup, args.repeats)
    data = check_det_dataset(args.data)
    images = load_images(Path(data["val"]), args.num_images, tuple(args.resolution))

    results = [
        benchmark_model(model_file, images, args.batch_sizes, args.data, data["names"], settings)
        for model_file in args.model
    ]

    print("\n" + format_table(results))
    if args.output:
        save_json(args.output, args, settings, results)
    if args.markdown:
        append_markdown(args.markdown, results, settings)


if __name__ == "__main__":
    main()
