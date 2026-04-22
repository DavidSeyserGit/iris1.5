"""Download the LLaVA-Pretrain alignment dataset (BLIP 558K).

Fetches ``liuhaotian/LLaVA-Pretrain`` from the Hugging Face Hub and extracts
``images.zip``. Resulting layout::

    <dest>/
      blip_laion_cc_sbu_558k.json
      images/
        00000/xxxxx.jpg
        ...

Usage::

    python download_llava_pretrain.py --dest data/llava_pretrain
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download


REPO_ID = "liuhaotian/LLaVA-Pretrain"
ANNOTATIONS_FILE = "blip_laion_cc_sbu_558k.json"
IMAGES_ZIP = "images.zip"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=str, default="data/llava_pretrain",
                   help="Destination directory (default: data/llava_pretrain)")
    p.add_argument("--skip_images", action="store_true",
                   help="Only download the JSON annotations, not images.zip.")
    p.add_argument("--keep_zip", action="store_true",
                   help="Do not delete images.zip after extraction.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    print(f"[download] {REPO_ID}/{ANNOTATIONS_FILE} -> {dest}")
    ann_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=ANNOTATIONS_FILE,
        repo_type="dataset",
        local_dir=str(dest),
    )
    print(f"[ok] annotations at: {ann_path}")

    if args.skip_images:
        print("[skip] images.zip (per --skip_images)")
        return

    images_dir = dest / "images"
    if images_dir.exists() and any(images_dir.iterdir()):
        print(f"[skip] {images_dir} already populated")
        return

    print(f"[download] {REPO_ID}/{IMAGES_ZIP} -> {dest}  (this is ~20+ GB)")
    zip_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=IMAGES_ZIP,
        repo_type="dataset",
        local_dir=str(dest),
    )
    print(f"[ok] images.zip at: {zip_path}")

    print(f"[extract] -> {images_dir}")
    images_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(images_dir)
    print("[ok] extracted")

    if not args.keep_zip:
        Path(zip_path).unlink(missing_ok=True)
        print(f"[cleanup] removed {zip_path}")

    print(f"\nDone. Set in iris-2.yaml:\n"
          f"  llava_annotations: {ann_path}\n"
          f"  image_root:        {images_dir}")


if __name__ == "__main__":
    main()
