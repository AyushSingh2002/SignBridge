"""
download_dataset.py — Download INCLUDE sign language videos from Zenodo.

Downloads selected category zip files (e.g., Greetings, Days_and_Time, Pronouns)
and extracts them into ml/data/raw_videos.

Usage:
  python ml/scripts/download_dataset.py --categories Greetings Days_and_Time
  python ml/scripts/download_dataset.py --all
"""

import os
import sys
import zipfile
import urllib.request
import argparse

ZENODO_BASE_URL = "https://zenodo.org/records/4010759/files/"

# Available categories on Zenodo for INCLUDE dataset and their zip split counts
CATEGORIES = {
    "Greetings": 2,
    "Days_and_Time": 3,
    "Pronouns": 2,
    "Animals": 2,
    "Clothes": 2,
    "Colours": 2,
    "Electronics": 2,
    "Jobs": 2,
    "Means_of_Transportation": 2,
    "Seasons": 1,
    "Adjectives": 8,
    "Home": 4,
    "People": 5,
    "Places": 4,
    "Society": 3,
}

DEFAULT_CATEGORIES = ["Greetings", "Days_and_Time", "Pronouns"]

def download_file(url, target_path):
    """Download a file with progress bar."""
    print(f"Downloading {url} -> {target_path}")
    def _progress(count, block_size, total_size):
        percent = int(count * block_size * 100 / total_size) if total_size > 0 else 0
        mb_downloaded = (count * block_size) / (1024 * 1024)
        mb_total = total_size / (1024 * 1024) if total_size > 0 else 0
        sys.stdout.write(f"\r  Progress: {percent}% ({mb_downloaded:.1f} MB / {mb_total:.1f} MB)")
        sys.stdout.flush()

    urllib.request.urlretrieve(url, target_path, reporthook=_progress)
    print("\n  Download complete!")

def download_and_extract(category, output_dir):
    """Download and extract all zip parts for a category."""
    if category not in CATEGORIES:
        print(f"Error: Category '{category}' not found. Available: {list(CATEGORIES.keys())}")
        return

    num_parts = CATEGORIES[category]
    category_dir = os.path.join(output_dir, category)
    os.makedirs(category_dir, exist_ok=True)

    print(f"\n==========================================")
    print(f" Processing Category: {category} ({num_parts} parts)")
    print(f"==========================================")

    for i in range(1, num_parts + 1):
        filename = f"{category}_{i}of{num_parts}.zip"
        url = f"{ZENODO_BASE_URL}{filename}?download=1"
        zip_path = os.path.join(output_dir, filename)

        if not os.path.exists(zip_path):
            download_file(url, zip_path)
        else:
            print(f"  Zip file {filename} already exists. Skipping download.")

        print(f"  Extracting {filename} into {category_dir}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(output_dir)
        print(f"  Extracted successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download INCLUDE ISL dataset from Zenodo")
    parser.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES,
                        help=f"Categories to download (default: {' '.join(DEFAULT_CATEGORIES)}). Available: {list(CATEGORIES.keys())}")
    parser.add_argument("--all", action="store_true", help="Download all dataset categories")
    parser.add_argument("--output", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw_videos"),
                        help="Output directory for raw videos")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    target_cats = list(CATEGORIES.keys()) if args.all else args.categories

    print(f"Starting dataset download for: {target_cats}")
    for cat in target_cats:
        download_and_extract(cat, args.output)

    print("\nAll downloads and extractions finished!")
