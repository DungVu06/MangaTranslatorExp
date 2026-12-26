"""Read Manga109 COCO split metadata."""
import json
from pathlib import Path, PurePosixPath


def inspect_splits(dataset, splits):
    image_root = Path(dataset["images"])
    if not image_root.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_root}")

    previous_books = set()
    expected_categories = {(1, "frame"), (2, "text")}

    for split in splits:
        annotation_path = Path(dataset[f"{split}_annotations"])
        with annotation_path.open(encoding="utf-8") as file:
            coco = json.load(file)

        categories = {(category["id"], category["name"]) for category in coco["categories"]}
        if categories != expected_categories:
            raise ValueError(f"{split}: expected frame=1 and text=2 in COCO categories")

        images = coco["images"]
        if not images:
            raise ValueError(f"{split}: no images in {annotation_path}")

        books = set()
        for image in images:
            relative_path = PurePosixPath(image["file_name"])
            if relative_path.is_absolute() or len(relative_path.parts) < 2 or ".." in relative_path.parts:
                raise ValueError(f"{split}: expected a book-relative image path: {relative_path}")
            if not image_root.joinpath(*relative_path.parts).is_file():
                raise FileNotFoundError(f"{split}: image not found: {relative_path}")
            books.add(relative_path.parts[0])

        overlap = books & previous_books
        if overlap:
            raise ValueError(f"{split}: books already present in another split: {sorted(overlap)}")
        previous_books.update(books)
        print(f"{split}: {len(books)} books, {len(images)} images, {len(coco['annotations'])} annotations")
