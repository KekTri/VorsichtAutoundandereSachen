"""Benchmark latency and throughput of a YOLO model on KITTI val images.

    uv run benchmark                                   # defaults below
    uv run benchmark --device cpu --batch-sizes 1 8    # compare devices / batches

Results are printed and written to metrics/benchmark.json.

What we measure:
  - Latency:    time for ONE image (batch size 1), as a distribution (mean, p50, p95)
  - Throughput: images per second when feeding BATCHES of images
"""

import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

DEFAULT_MODEL = Path("models/yolov8n.pt")
DEFAULT_IMAGES = Path("data/raw/kitti/images/val")
OUTPUT_FILE = Path("metrics/benchmark.json")

CAMERA_RESOLUTION = (1242, 375)
WARMUP_BATCHES = 3

TIMING_NOTE = "end-to-end per call: preprocessing + inference + NMS, images already in memory"

def pick_device(requested: str | None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def synchronize(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def run_inference(
    model: YOLO, images: list[np.ndarray], device: str, imgsz: int,
) -> list:
    return model.predict(
        images, device=device, imgsz=imgsz, verbose=False
    )


def load_images(image_dir: Path, num_images: int) -> list[np.ndarray]:
    files = sorted(image_dir.glob("*.png"))
    if len(files) < num_images:
        raise ValueError(f"Only {len(files)} images in {image_dir}, need {num_images}")

    images = []
    for file in files[:num_images]:
        image = cv2.imread(str(file))
        if image is None:
            raise ValueError(f"Could not read image {file}")
        images.append(cv2.resize(image, CAMERA_RESOLUTION))
    return images


def warm_up(
    model: YOLO, images: list[np.ndarray], device: str, imgsz: int, runs: int
) -> None:
    for r in range(runs):
        image = images[r % len(images)]  # works even if runs > len(images)
        run_inference(model=model, images=[image], device=device, imgsz=imgsz)
    synchronize(device)


def measure_latency(
    model: YOLO, images: list[np.ndarray], device: str, imgsz: int
) -> list[float]:
    latency = []
    for image in images:
        start = time.perf_counter()
        run_inference(model=model, images=[image], device=device, imgsz=imgsz)
        synchronize(device)
        latency.append(time.perf_counter() - start)

    return [l * 1000 for l in latency]


def summarize_latency(latencies_ms: list[float]) -> dict[str, float]:
    return {
        "mean": float(np.mean(latencies_ms)),
        "std": float(np.std(latencies_ms)),
        "min": float(np.min(latencies_ms)),
        "p50": float(np.percentile(latencies_ms, 50)),
        "p95": float(np.percentile(latencies_ms, 95)),
        "max": float(np.max(latencies_ms)),
    }


def measure_throughput(
    model: YOLO,
    images: list[np.ndarray],
    device: str,
    imgsz: int,
    batch_size: int,
    repeats: int,
) -> float:
    num_batches = len(images) // batch_size
    if num_batches == 0:
        raise ValueError(f"batch size {batch_size} > number of images {len(images)}")
    # Only full batches: a smaller last batch has a new shape (recompilation
    # on GPU) and would not be representative.
    batches = [
        images[b * batch_size:(b + 1) * batch_size] for b in range(num_batches)
    ]

    # Every new batch shape is slow the first time (memory allocation, kernel
    # compilation), so warm up each batch size separately.
    for b in range(WARMUP_BATCHES):
        run_inference(model=model, images=batches[b % num_batches], device=device, imgsz=imgsz)
    synchronize(device)

    throughputs = []
    for _ in range(repeats):
        start = time.perf_counter()
        for batch in batches:
            run_inference(model=model, images=batch, device=device, imgsz=imgsz)
        synchronize(device)
        elapsed = time.perf_counter() - start
        # Count processed images, not len(images): leftovers are skipped
        throughputs.append(num_batches * batch_size / elapsed)

    return float(np.median(throughputs))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--num-images", type=int, default=100)
    parser.add_argument("--device", default=None, help="cpu, mps or cuda (default: auto)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=10, help="unmeasured runs")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--repeats", type=int, default=5, help="throughput passes (median)")
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    return parser.parse_args()


def environment_info(device: str) -> dict[str, str]:
    return {
        "device": device,
        "machine": platform.machine(),
        "processor": platform.processor(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "opencv": cv2.__version__,
    }


def main() -> None:
    args = parse_args()
    device = pick_device(args.device)

    print(f"Loading model {args.model} on {device}")
    model = YOLO(args.model)
    images = load_images(args.images, args.num_images)
    print(f"Loaded {len(images)} images from {args.images}")

    warm_up(model, images, device, args.imgsz, args.warmup)

    latency = summarize_latency(measure_latency(model, images, device, args.imgsz))
    throughput = {
        str(bs): measure_throughput(model, images, device, args.imgsz, bs, args.repeats)
        for bs in args.batch_sizes
    }

    results = {
        "model": str(args.model),
        "timing": TIMING_NOTE,
        "config": {
            "num_images": len(images),
            "camera_resolution": list(CAMERA_RESOLUTION),
            "imgsz": args.imgsz,
            "warmup_runs": args.warmup,
            "warmup_batches_per_batch_size": WARMUP_BATCHES,
            "throughput_repeats": args.repeats,
        },
        "environment": environment_info(device),
        "latency_ms": latency,
        "throughput_img_per_s": throughput,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")

    print("\nLatency (batch size 1) [ms]")
    for name, value in latency.items():
        print(f"  {name:>6}: {value:8.2f}")
    print("Throughput [images/s]")
    for bs, value in throughput.items():
        print(f"  batch {bs:>3}: {value:8.1f}")
    print(f"\nWritten to {args.output}")


if __name__ == "__main__":
    main()
