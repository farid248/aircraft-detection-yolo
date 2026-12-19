#!/usr/bin/env python3
"""Download the Airbus Aircraft Detection sample dataset (Kaggle, ~92 MB).

The dataset is NOT redistributed in this repository (CC BY-NC-SA 4.0).
Run this script once before `prepare_dataset.py`.

Kaggle reference:
  https://www.kaggle.com/datasets/airbusgeo/airbus-aircrafts-sample-dataset

No Kaggle account is required: the public download endpoint is used.
"""
import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://www.kaggle.com/api/v1/datasets/download/airbusgeo/airbus-aircrafts-sample-dataset"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("dataset_raw"))
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    zip_path = args.out / "airbus_sample.zip"

    if (args.out / "annotations.csv").exists():
        print("dataset already downloaded — nothing to do")
        return

    print(f"downloading {URL}")
    urllib.request.urlretrieve(URL, zip_path)

    print("extracting ...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(args.out)
    zip_path.unlink()

    n_imgs = len(list((args.out / "images").glob("*.jpg")))
    print(f"done: {n_imgs} images in {args.out}/images, "
          f"annotations at {args.out}/annotations.csv")
    if n_imgs == 0:
        sys.exit("ERROR: no images found after extraction")


if __name__ == "__main__":
    main()
