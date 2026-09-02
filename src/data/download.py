"""Data download module."""

import json
import os
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

from src.utils.config import load_config, ensure_dir
from src.utils.logging import logger


class DataDownloader:
    """Download and extract datasets."""

    def __init__(self):
        self.config = load_config("data")
        self.paths_config = load_config("paths")
        self.raw_dir = Path(self.paths_config["raw_data"])
        self.metadata_dir = Path(self.paths_config["metadata_dir"])
        ensure_dir(self.raw_dir)
        ensure_dir(self.metadata_dir)

    def download_file(self, url: str, dest_path: Path, desc: str = "Downloading") -> None:
        """Download a file with progress bar."""
        if dest_path.exists():
            logger.info(f"File already exists: {dest_path}")
            return

        logger.info(f"Downloading from: {url}")
        try:
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            logger.error(f"Download failed: {e}")
            raise

        total_size = int(response.headers.get("content-length", 0))
        with open(dest_path, "wb") as f:
            with tqdm(total=total_size, unit="B", unit_scale=True, desc=desc) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    pbar.update(len(chunk))

        logger.info(f"Downloaded: {dest_path}")

    def download_food101(self) -> Path | None:
        """Download Food-101 dataset. Returns None if download fails."""
        food101_config = self.config["dataset"]["food101"]
        url = food101_config["url"] + food101_config["archive_name"]
        archive_path = self.raw_dir / food101_config["archive_name"]

        try:
            self.download_file(url, archive_path, "Food-101")
        except Exception as e:
            logger.warning(f"Failed to download Food-101: {e}")
            logger.info("Will use TFDS or synthetic data instead")
            return None

        # Extract
        extract_dir = self.raw_dir / "food-101"
        if not extract_dir.exists():
            logger.info("Extracting Food-101...")
            try:
                if archive_path.suffix == ".tar.gz":
                    with tarfile.open(archive_path, "r:gz") as tar:
                        tar.extractall(path=self.raw_dir)
                elif archive_path.suffix == ".zip":
                    with zipfile.ZipFile(archive_path, "r") as zip_ref:
                        zip_ref.extractall(self.raw_dir)
                logger.info(f"Extracted to: {extract_dir}")
            except Exception as e:
                logger.error(f"Extraction failed: {e}")
                return None

        return extract_dir

    def download_food101_via_tfds(self) -> Path | None:
        """Download Food-101 via TensorFlow Datasets."""
        try:
            import tensorflow_datasets as tfds
            logger.info("Downloading Food-101 via TensorFlow Datasets...")
            
            # Download and prepare
            ds_info = tfds.load(
                "food101",
                data_dir=str(self.raw_dir / "tfds"),
                with_info=True,
                as_supervised=True,
            )
            
            logger.info("Food-101 downloaded via TFDS")
            return self.raw_dir / "tfds" / "food101"
            
        except ImportError:
            logger.warning("tensorflow_datasets not installed")
            return None
        except Exception as e:
            logger.warning(f"TFDS download failed: {e}")
            return None

    def get_food101_classes(self) -> list[str]:
        """Get Food-101 class names."""
        food101_dir = self.raw_dir / "food-101"
        meta_file = food101_dir / "meta" / "classes.txt"

        if meta_file.exists():
            with open(meta_file, "r") as f:
                return [line.strip() for line in f if line.strip()]

        # Fallback: use directory listing
        if food101_dir.exists():
            images_dir = food101_dir / "images"
            if images_dir.exists():
                classes = sorted([
                    d.name for d in images_dir.iterdir()
                    if d.is_dir()
                ])
                return classes

        return []

    def get_food101_train_test_split(self) -> dict[str, list[str]]:
        """Get official Food-101 train/test split."""
        food101_dir = self.raw_dir / "food-101"
        meta_dir = food101_dir / "meta"

        splits = {"train": [], "test": []}

        for split_name in ["train", "test"]:
            split_file = meta_dir / f"{split_name}.txt"
            if split_file.exists():
                with open(split_file, "r") as f:
                    splits[split_name] = [line.strip() for line in f if line.strip()]

        return splits

    def save_metadata(self, metadata: dict[str, Any], filename: str = "dataset_metadata.json") -> None:
        """Save dataset metadata."""
        metadata_path = self.metadata_dir / filename
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved metadata to: {metadata_path}")

    def download_all(self) -> dict[str, Any]:
        """Download all datasets and return metadata."""
        logger.info("Starting dataset download...")

        # Try direct download first
        food101_dir = self.download_food101()
        
        # If direct download fails, try TFDS
        if food101_dir is None:
            food101_dir = self.download_food101_via_tfds()

        if food101_dir is not None:
            classes = self.get_food101_classes()
            splits = self.get_food101_train_test_split()
        else:
            logger.warning("Could not download Food-101 dataset")
            classes = []
            splits = {"train": [], "test": []}

        metadata = {
            "food101": {
                "source": self.config["dataset"]["food101"]["url"],
                "num_classes": len(classes),
                "classes": classes,
                "splits": {k: len(v) for k, v in splits.items()},
                "local_path": str(food101_dir) if food101_dir else None,
            },
            "custom_classes": self.config["dataset"]["custom_classes"],
        }

        self.save_metadata(metadata)
        logger.info("Dataset download complete!")
        return metadata


if __name__ == "__main__":
    downloader = DataDownloader()
    metadata = downloader.download_all()
    print(f"Downloaded {metadata['food101']['num_classes']} food classes")
