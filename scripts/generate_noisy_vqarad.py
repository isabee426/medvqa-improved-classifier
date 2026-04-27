"""Generate Gaussian-noise-corrupted VQA-RAD test images + side-by-side comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from datasets import load_dataset
from tqdm import tqdm


def add_gaussian_noise(img: Image.Image, sigma: float = 25.0) -> Image.Image:
    arr = np.array(img).astype(np.float32)
    noise = np.random.normal(0, sigma, arr.shape)
    noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy)


def make_side_by_side(original: Image.Image, noisy: Image.Image) -> Image.Image:
    w = max(original.width, noisy.width)
    h = max(original.height, noisy.height)
    canvas = Image.new("RGB", (w * 2 + 10, h), (255, 255, 255))
    canvas.paste(original.resize((w, h)), (0, 0))
    canvas.paste(noisy.resize((w, h)), (w + 10, 0))
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sigma", type=float, default=25.0, help="Noise std dev (0-255 scale)")
    parser.add_argument("--output-dir", type=str, default="outputs/noisy_vqarad")
    parser.add_argument("--n-comparisons", type=int, default=8, help="Number of side-by-side examples to save")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    out = Path(args.output_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "comparisons").mkdir(parents=True, exist_ok=True)

    ds = load_dataset("flaviagiammarino/vqa-rad", split="test")
    print(f"Loaded {len(ds)} test examples")

    records = []
    comparison_indices = sorted(np.random.choice(len(ds), size=min(args.n_comparisons, len(ds)), replace=False))

    for i, row in enumerate(tqdm(ds, desc="Corrupting")):
        img = row["image"].convert("RGB")
        noisy = add_gaussian_noise(img, sigma=args.sigma)

        fname = f"{i:04d}.png"
        noisy.save(out / "images" / fname)

        records.append({
            "id": f"noisy_{i}",
            "image_path": f"images/{fname}",
            "question": row["question"],
            "answer": row["answer"],
            "corruption": "gaussian_noise",
            "sigma": args.sigma,
        })

        if i in comparison_indices:
            sbs = make_side_by_side(img, noisy)
            sbs.save(out / "comparisons" / f"compare_{i:04d}.png")

    with open(out / "metadata.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    print(f"\nDone! Saved to {out}/")
    print(f"  {len(records)} noisy images in {out}/images/")
    print(f"  {len(comparison_indices)} side-by-side comparisons in {out}/comparisons/")
    print(f"  metadata: {out}/metadata.jsonl")


if __name__ == "__main__":
    main()
