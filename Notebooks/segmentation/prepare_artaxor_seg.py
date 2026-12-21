"""Convert the ArTaxOr instance segmentation data (COCO polygons) into the folder layout of Notebook 01.

Source: Geissmann, Q. (2024). ArTaxOr. Zenodo. https://doi.org/10.5281/zenodo.13919717 (CC BY 4.0).
1050 images of insects and other arthropods in natural habitats, each animal outlined by a polygon. The images come from
the "Arthropod Taxonomy Orders Object Detection Dataset" (https://doi.org/10.34740/kaggle/dsv/1240192).

usage: prepare_artaxor_seg.py <extracted ArTaxOr folder> <output folder, e.g. ../insect_dataset>

Output: images/{train,val,test}/*.jpg and labels/{train,val,test}/*.txt with one row per animal:
"0 x1 y1 x2 y2 ..." (class 0 = insect, coordinates relative to image width and height).
Split: 80 % training, 10 % validation, 10 % test, shuffled with seed 42 over the sorted file names.
Images are scaled down so that the longer side has at most 640 pixels (the model input is 256 x 256).
"""
import json
import random
import sys
from pathlib import Path

from PIL import Image

SEED, LONG_SIDE, SHARES = 42, 640, (0.8, 0.1)


def largest_polygon(segmentation):
    """the polygon with the largest area of one annotation as [(x, y), ...], or None (crowd masks and broken polygons)"""
    best, best_area = None, 0.0
    if not isinstance(segmentation, list):
        return None
    for part in segmentation:
        points = list(zip(part[0::2], part[1::2]))
        if len(points) < 3:
            continue
        area = abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]))) / 2
        if area > best_area:
            best, best_area = points, area
    return best


def main(source, out):
    """convert the extracted data set in source into the folder out: split, scaled images, label files and SOURCE.txt"""
    source, out = Path(source), Path(out)
    coco_file = next(source.rglob("instances_default.json"))
    coco = json.loads(coco_file.read_text(encoding="utf-8"))
    files = {p.name: p for p in source.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
    by_image = {}
    for a in coco["annotations"]:
        if not a.get("iscrowd"):
            by_image.setdefault(a["image_id"], []).append(a)

    # sorted first, so that the shuffle with the fixed seed gives the same split on every computer
    images = sorted((i for i in coco["images"] if Path(i["file_name"]).name in files), key=lambda i: i["file_name"])
    random.Random(SEED).shuffle(images)
    n_train, n_val = round(SHARES[0] * len(images)), round(SHARES[1] * len(images))
    splits = {"train": images[:n_train], "val": images[n_train:n_train + n_val], "test": images[n_train + n_val:]}

    counts = {}
    for split, items in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        instances = 0
        for number, item in enumerate(items):
            picture = Image.open(files[Path(item["file_name"]).name]).convert("RGB")
            width, height = picture.size
            scale = min(1.0, LONG_SIDE / max(width, height))
            if scale < 1.0:
                picture = picture.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)
            rows = []
            for a in by_image.get(item["id"], []):
                polygon = largest_polygon(a.get("segmentation"))
                if polygon:
                    # relative to the original size, so the values also hold for the scaled image; clipped to 0..1
                    values = " ".join(f"{min(max(x / width, 0), 1):.5f} {min(max(y / height, 0), 1):.5f}" for x, y in polygon)
                    rows.append("0 " + values)
            stem = f"{split}_{number:04d}"
            picture.save(out / "images" / split / f"{stem}.jpg", quality=90)
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
            instances += len(rows)
        counts[split] = {"images": len(items), "instances": instances}

    (out / "SOURCE.txt").write_text(
        "ArTaxOr instance segmentation data, converted by Notebooks/segmentation/prepare_artaxor_seg.py\n"
        "Geissmann, Q. (2024). ArTaxOr. Zenodo. https://doi.org/10.5281/zenodo.13919717\n"
        "License: Creative Commons Attribution 4.0 International (CC BY 4.0)\n"
        "Images from: Arthropod Taxonomy Orders Object Detection Dataset, https://doi.org/10.34740/kaggle/dsv/1240192\n"
        f"Changes: one class (insect), largest polygon per animal, longer image side at most {LONG_SIDE} px, "
        f"split 80/10/10 with seed {SEED}\n" + json.dumps(counts) + "\n", encoding="utf-8")
    print(json.dumps(counts))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
