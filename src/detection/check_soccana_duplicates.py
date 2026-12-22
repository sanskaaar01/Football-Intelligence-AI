
from pathlib import Path
from collections import defaultdict
import hashlib

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "raw" / "soccana" / "V1"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def calculate_hash(path):
    hasher = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(chunk)

    return hasher.hexdigest()


def main():
    hash_map = defaultdict(list)

    for split in ["train", "test"]:
        image_dir = DATASET / "images" / split

        images = [
            p for p in image_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        ]

        print(f"\nChecking {split}: {len(images)} images")

        for index, image_path in enumerate(images, start=1):
            digest = calculate_hash(image_path)
            hash_map[digest].append((split, image_path))

            if index % 1000 == 0:
                print(f"Processed {index} images")

    duplicate_groups = [
        files for files in hash_map.values()
        if len(files) > 1
    ]

    cross_split = [
        group for group in duplicate_groups
        if len({split for split, _ in group}) > 1
    ]

    print("\n========== DUPLICATE REPORT ==========")
    print("Unique image hashes:", len(hash_map))
    print("Duplicate groups:", len(duplicate_groups))
    print("Cross-split duplicate groups:", len(cross_split))

    for group in cross_split[:20]:
        print("\nCross-split duplicate:")
        for split, path in group:
            print(split, path.name)


if __name__ == "__main__":
    main()
