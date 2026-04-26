"""Command-line app that batch-generates handwriting samples from a CSV.

Mirrors the inference pipeline in ``demo.ipynb`` but is driven by
``data/Train_Label.csv`` (columns: ``Images``, ``Text``). For every row the
script renders a styled handwriting image and writes it to ``--output-dir``
using the exact filename from the ``Images`` column.

GPU only: this script aborts immediately if no CUDA device is available.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate handwriting images for every row in a CSV. "
            "Each output file is saved using the exact filename from the "
            "CSV's 'Images' column."
        )
    )
    parser.add_argument(
        "--csv",
        default="data/Train_Label.csv",
        help="Path to the labels CSV (must have 'Images' and 'Text' columns).",
    )
    parser.add_argument(
        "--model-path",
        default="files/iam_model.pth",
        help="Path to the pretrained generator checkpoint (.pth).",
    )
    parser.add_argument(
        "--data-path",
        default="files/IAM-32.pickle",
        help="Path to the style-reference dataset pickle.",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory where generated images are written.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override the default batch size from params.py.",
    )
    parser.add_argument(
        "--num-examples",
        type=int,
        default=None,
        help="Override the default number of style examples per writer.",
    )
    parser.add_argument(
        "--style-index",
        type=int,
        default=0,
        help=(
            "Index of the writer style to use from the style dataset "
            "(default: 0)."
        ),
    )
    parser.add_argument(
        "--style-folder",
        default=None,
        help=(
            "Folder containing your own handwriting sample images. "
            "When set, this is used instead of --style-index."
        ),
    )
    parser.add_argument(
        "--style-num-samples",
        type=int,
        default=None,
        help=(
            "Number of style images to sample from --style-folder. "
            "Defaults to --num-examples."
        ),
    )
    parser.add_argument(
        "--style-random-sample",
        action="store_true",
        help=(
            "Randomly sample images from --style-folder. "
            "Default behavior is deterministic (alphabetical first N)."
        ),
    )
    parser.add_argument(
        "--max-img-width",
        type=int,
        default=800,
        help="Maximum width of the generated text-only image canvas.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only process the first N rows (0 means all rows).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output files that already exist (default: skip).",
    )
    parser.add_argument(
        "--fail-on-duplicate",
        action="store_true",
        help="Abort if the CSV contains duplicate filenames in the 'Images' column.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed for reproducible style sampling.",
    )
    return parser.parse_args()


def require_cuda():
    import torch

    if not torch.cuda.is_available():
        print(
            "ERROR: CUDA GPU is required but not available. "
            "This app runs on GPU only.",
            file=sys.stderr,
        )
        sys.exit(1)

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    device = torch.device("cuda")
    print(f"Using device: cuda:{torch.cuda.current_device()} "
          f"({torch.cuda.get_device_name(torch.cuda.current_device())})")
    return device


def load_rows(csv_path: Path) -> list[tuple[str, str]]:
    if not csv_path.exists():
        print(f"ERROR: CSV not found: {csv_path}", file=sys.stderr)
        sys.exit(1)

    rows: list[tuple[str, str]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "Images" not in reader.fieldnames \
                or "Text" not in reader.fieldnames:
            print(
                f"ERROR: CSV must have 'Images' and 'Text' columns, got: "
                f"{reader.fieldnames}",
                file=sys.stderr,
            )
            sys.exit(1)

        for line_no, row in enumerate(reader, start=2):
            fname = (row.get("Images") or "").strip()
            text = (row.get("Text") or "").strip()
            if not fname:
                print(f"Warning: line {line_no}: empty filename, skipping.")
                continue
            if not text:
                print(f"Warning: line {line_no}: empty text for {fname}, skipping.")
                continue
            rows.append((fname, text))
    return rows


def check_duplicates(rows: list[tuple[str, str]], fail: bool) -> None:
    counts = Counter(fname for fname, _ in rows)
    dupes = {f: c for f, c in counts.items() if c > 1}
    if not dupes:
        return

    summary = ", ".join(f"{f} (x{c})" for f, c in list(dupes.items())[:5])
    msg = (
        f"CSV contains {len(dupes)} duplicate filename(s) in 'Images' "
        f"(e.g. {summary}). Filenames are preserved exactly, so later rows "
        "will overwrite earlier ones."
    )
    if fail:
        print(f"ERROR: {msg}", file=sys.stderr)
        sys.exit(1)
    print(f"Warning: {msg}")


def build_text_only_page(model, style_tensor, tokens, device, max_img_width, resolution):
    import numpy as np
    from models.model import get_page_from_words

    eval_text_encode, eval_len_text = model.netconverter.encode(tokens)
    eval_text_encode = eval_text_encode.to(device).repeat(style_tensor.shape[0], 1, 1)
    fakes = model.netG.Eval(style_tensor, eval_text_encode)

    word_images = []
    for idx, fake_word in enumerate(fakes):
        word_width = int(eval_len_text[idx]) * resolution
        word = (fake_word[0, 0, :, :word_width].detach().cpu().numpy() + 1) / 2
        word_images.append(word)

    page = get_page_from_words(word_images, MAX_IMG_WIDTH=max_img_width)
    return np.clip(page, 0, 255).astype("uint8")


def load_custom_style_samples(style_folder, num_samples, device, random_sample, seed):
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from data.dataset import crop_, get_transform

    image_paths = [
        p for p in sorted(style_folder.iterdir())
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    ]
    if not image_paths:
        print(
            f"ERROR: no supported image files found in --style-folder: {style_folder}",
            file=sys.stderr,
        )
        sys.exit(1)

    if random_sample:
        rng = np.random.default_rng(seed)
        idxs = rng.choice(
            len(image_paths),
            size=num_samples,
            replace=len(image_paths) <= num_samples,
        )
        selected_paths = [image_paths[int(i)] for i in idxs]
    else:
        if len(image_paths) >= num_samples:
            selected_paths = image_paths[:num_samples]
        else:
            repeats = (num_samples + len(image_paths) - 1) // len(image_paths)
            selected_paths = (image_paths * repeats)[:num_samples]

    imgs = [np.array(Image.open(p).convert("L")) for p in selected_paths]
    imgs = [crop_(im) for im in imgs]
    imgs = [cv2.resize(img, (int(32 * (img.shape[1] / img.shape[0])), 32)) for img in imgs]

    max_width = 192
    transform = get_transform(grayscale=True)
    imgs_pad = []
    for img in imgs:
        img = 255 - img
        img_height, img_width = img.shape[0], img.shape[1]
        out_img = np.zeros((img_height, max_width), dtype="float32")
        out_img[:, :img_width] = img[:, :max_width]
        img = 255 - out_img
        imgs_pad.append(transform(Image.fromarray(img)))

    style_tensor = torch.cat(imgs_pad, 0).unsqueeze(0).to(device)
    return style_tensor, selected_paths


def main() -> None:
    args = parse_args()

    device = require_cuda()

    import cv2
    import numpy as np
    import torch

    if args.seed is not None:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        np.random.seed(args.seed)

    from data.dataset import TextDatasetval
    from models.model import TRGAN
    from params import NUM_EXAMPLES, batch_size as default_batch_size
    from params import resolution

    batch_size = args.batch_size or default_batch_size
    num_examples = args.num_examples or NUM_EXAMPLES

    csv_path = Path(args.csv)
    rows = load_rows(csv_path)
    print(f"Loaded {len(rows)} valid rows from {csv_path}.")

    if args.limit and args.limit > 0:
        rows = rows[: args.limit]
        print(f"Processing first {len(rows)} rows (--limit {args.limit}).")

    if not rows:
        print("No rows to process. Exiting.")
        return

    check_duplicates(rows, fail=args.fail_on_duplicate)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Writing outputs to: {out_dir.resolve()}")

    if args.style_folder:
        style_folder = Path(args.style_folder)
        if not style_folder.is_dir():
            print(
                f"ERROR: --style-folder does not exist or is not a directory: "
                f"{style_folder}",
                file=sys.stderr,
            )
            sys.exit(1)

        style_num_samples = args.style_num_samples or num_examples
        if style_num_samples <= 0:
            print("ERROR: --style-num-samples must be > 0.", file=sys.stderr)
            sys.exit(1)
        style_tensor, selected_style_paths = load_custom_style_samples(
            style_folder=style_folder,
            num_samples=style_num_samples,
            device=device,
            random_sample=args.style_random_sample,
            seed=args.seed,
        )
        print(
            f"Using custom style folder: {style_folder} "
            f"(num_samples={style_num_samples}, random_sample={args.style_random_sample})."
        )
        preview_names = ", ".join(p.name for p in selected_style_paths[:8])
        if len(selected_style_paths) > 8:
            preview_names += ", ..."
        print(f"Selected style files: {preview_names}")
    else:
        print(
            f"Loading style dataset from {args.data_path} "
            f"(num_examples={num_examples})..."
        )
        dataset_obj = TextDatasetval(base_path=args.data_path, num_examples=num_examples)
        if args.style_index < 0 or args.style_index >= len(dataset_obj):
            print(
                f"ERROR: --style-index must be in [0, {len(dataset_obj) - 1}], "
                f"got {args.style_index}.",
                file=sys.stderr,
            )
            sys.exit(1)

        style_item = dataset_obj[args.style_index]
        style_tensor = style_item["simg"].unsqueeze(0).to(device)
        print(
            f"Using style index {args.style_index} "
            f"(fixed style for all generated outputs)."
        )

    print(f"Loading model from {args.model_path}...")
    model = TRGAN(batch_size=batch_size)
    model.netG.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()

    try:
        from tqdm import tqdm  # type: ignore[reportMissingModuleSource]
        progress = tqdm(rows, desc="Generating", unit="img")
    except ImportError:
        progress = rows

    generated = 0
    skipped = 0
    failed = 0

    for fname, text in progress:
        out_path = out_dir / fname

        if out_path.exists() and not args.overwrite:
            skipped += 1
            continue

        try:
            tokens = [t.encode() for t in text.split(" ") if t]
            if not tokens:
                print(f"Warning: no tokens for {fname!r}, skipping.")
                failed += 1
                continue

            with torch.no_grad():
                page = build_text_only_page(
                    model=model,
                    style_tensor=style_tensor,
                    tokens=tokens,
                    device=device,
                    max_img_width=args.max_img_width,
                    resolution=resolution,
                )

            ok = cv2.imwrite(str(out_path), page)
            if not ok:
                print(f"Error: cv2.imwrite returned False for {out_path}")
                failed += 1
                continue
            generated += 1
        except Exception as exc:
            print(f"Error generating {fname!r}: {exc}", file=sys.stderr)
            failed += 1

    print(
        f"\nDone. Generated: {generated}, Skipped (already existed): {skipped}, "
        f"Failed: {failed}."
    )
    print(f"Output directory: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
