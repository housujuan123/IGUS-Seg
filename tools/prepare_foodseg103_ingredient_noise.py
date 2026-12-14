
import argparse
import hashlib
import json
import os
import random
import re
from pathlib import Path


CONDITIONS = (
    ("clean", "clean", 0.0),
    ("drop025", "drop", 0.25),
    ("drop050", "drop", 0.50),
    ("add025", "add", 0.25),
    ("add050", "add", 0.50),
)
DESCRIPTION_RE = re.compile(r"^A photo of a\s+(.*?)\s+in the scene\.?$", re.IGNORECASE)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
EMPTY_PROMPT = "A photo of food in the scene"
ORIGINAL_EMPTY_PROMPT = "A photo of the scene without the expected object"


def image_key(filename):
    return Path(filename).stem


def parse_ingredients(description):
    """Parse the FoodSeg103 prompt without splitting multi-word class names."""
    if description.strip().casefold() in {
        EMPTY_PROMPT.casefold(),
        ORIGINAL_EMPTY_PROMPT.casefold(),
        "a photo of a in the scene",
    }:
        return []
    match = DESCRIPTION_RE.fullmatch(description.strip())
    if match is None:
        raise ValueError("Unexpected FoodSeg103 description: {!r}".format(description))
    body = match.group(1).strip()
    if not body:
        return []
    names = [name.strip() for name in body.split(",")]
    if any(not name for name in names):
        raise ValueError("Empty category inside description: {!r}".format(description))
    normalized = [name.casefold() for name in names]
    if len(normalized) != len(set(normalized)):
        raise ValueError("Repeated category inside description: {!r}".format(description))
    return names


def format_description(names, empty_prompt=EMPTY_PROMPT):
    if not names:
        return empty_prompt
    return "A photo of a {} in the scene".format(", ".join(names))


def load_description_file(path, allow_exact_duplicates=False):
    rows = {}
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            filename, separator, description = line.partition("\t")
            if not separator or not filename or not description:
                raise ValueError("Malformed line {} in {}".format(line_number, path))
            key = image_key(filename)
            if key in rows:
                if allow_exact_duplicates and rows[key][1] == description:
                    continue
                raise ValueError("Duplicate image key {!r} in {}".format(key, path))
            rows[key] = (filename, description, parse_ingredients(description))
    if not rows:
        raise ValueError("No descriptions in {}".format(path))
    return rows


def load_base_classes(path):
    with path.open("r", encoding="utf-8-sig") as handle:
        names = json.load(handle)
    if not isinstance(names, list) or not names or not all(isinstance(n, str) and n.strip() for n in names):
        raise ValueError("Base class JSON must contain a nonempty string list: {}".format(path))
    names = [name.strip() for name in names]
    if any("," in name for name in names):
        raise ValueError("Comma in a base class name is incompatible with this prompt format")
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("Duplicate base category in {}".format(path))
    return names


def load_mask_descriptions(annotation_dir, all_class_json, base_names):
    """Recreate the user's Split 2 prompt source from raw `ann_dir/all` masks.

    Original FoodSeg103 pixel IDs are 1-based indices into foodseg103.json.
    Only the Split 2 base-class subset enters the clean description, while
    every annotated class is retained for excluding false Add candidates.
    """
    import numpy as np
    from PIL import Image

    if not annotation_dir.is_dir():
        raise NotADirectoryError("Original annotation directory not found: {}".format(annotation_dir))
    all_names = load_base_classes(all_class_json)
    base_set = {name.casefold() for name in base_names}
    if not base_set <= {name.casefold() for name in all_names}:
        raise ValueError("Split base classes are not a subset of {}".format(all_class_json))
    clean_rows = {}
    all_rows = {}
    for mask_path in sorted(annotation_dir.glob("*.png")):
        key = image_key(mask_path.name)
        if key in clean_rows:
            raise ValueError("Duplicate annotation stem {!r} in {}".format(key, annotation_dir))
        with Image.open(mask_path) as image:
            mask = np.asarray(image)
        if mask.ndim != 2:
            raise ValueError("Expected a single-channel class-ID mask: {}".format(mask_path))
        pixel_ids = [int(value) for value in np.unique(mask)]
        unknown = [value for value in pixel_ids if value not in (0, 255) and not 1 <= value <= len(all_names)]
        if unknown:
            raise ValueError("Unknown original class IDs {} in {}".format(unknown, mask_path))
        present = [all_names[value - 1] for value in pixel_ids if 1 <= value <= len(all_names)]
        retained = [name for name in present if name.casefold() in base_set]
        clean_rows[key] = (
            mask_path.name,
            format_description(retained, ORIGINAL_EMPTY_PROMPT),
            retained,
        )
        all_rows[key] = (
            mask_path.name,
            format_description(present, ORIGINAL_EMPTY_PROMPT),
            present,
        )
    if not clean_rows:
        raise ValueError("No PNG masks found in {}".format(annotation_dir))
    return clean_rows, all_rows


def load_train_image_keys(path):
    if not path.is_dir():
        raise NotADirectoryError("Training image directory not found: {}".format(path))
    keys = set()
    for item in path.rglob("*"):
        if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES:
            key = item.stem
            if key in keys:
                raise ValueError("Duplicate training image stem {!r} under {}".format(key, path))
            keys.add(key)
    if not keys:
        raise ValueError("No training images found under {}".format(path))
    return keys


def keyed_rng(seed, purpose, key):
    material = "{}:{}:{}".format(seed, purpose, key).encode("utf-8")
    value = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
    return random.Random(value)


def perturb_ingredients(names, all_true_names, base_names, mode, probability, seed, key):
    """Return (new_names, deleted_count, added_count)."""
    if mode == "clean":
        return list(names), 0, 0
    if not 0.0 <= probability <= 1.0:
        raise ValueError("Probability must be in [0, 1]")
    if mode == "drop":
        event_rng = keyed_rng(seed, "drop", key)
        kept = [name for name in names if event_rng.random() >= probability]
        return kept, len(names) - len(kept), 0
    if mode == "add":
        event_rng = keyed_rng(seed, "add-events", key)
        add_count = sum(event_rng.random() < probability for _ in names)
        excluded = {name.casefold() for name in all_true_names}
        excluded.update(name.casefold() for name in names)
        candidates = [name for name in base_names if name.casefold() not in excluded]
        if add_count > len(candidates):
            raise ValueError("Not enough false base classes for image {!r}".format(key))
        label_rng = keyed_rng(seed, "add-labels", key)
        label_rng.shuffle(candidates)
        added = candidates[:add_count]
        return list(names) + added, 0, add_count
    raise ValueError("Unknown perturbation mode: {}".format(mode))


def generate_condition(clean_rows, all_rows, train_keys, base_names, condition, mode, probability, seed,
                       empty_prompt=EMPTY_PROMPT):
    lines = []
    source_total = result_total = deleted_total = added_total = 0
    changed_images = empty_images = 0
    for key, (filename, original_text, names) in clean_rows.items():
        if key not in train_keys:
            lines.append("{}\t{}".format(filename, original_text))
            continue
        all_true = all_rows[key][2]
        updated, deleted, added = perturb_ingredients(
            names, all_true, base_names, mode, probability, seed, key
        )
        text = original_text if condition == "clean" or (not deleted and not added) else format_description(updated, empty_prompt)
        lines.append("{}\t{}".format(filename, text))
        source_total += len(names)
        result_total += len(updated)
        deleted_total += deleted
        added_total += added
        changed_images += int(bool(deleted or added))
        empty_images += int(not updated)
    count = len(train_keys)
    stats = {
        "condition": condition,
        "mode": mode,
        "probability_per_original_ingredient": probability,
        "training_images": count,
        "changed_images": changed_images,
        "changed_image_fraction": changed_images / count,
        "source_mean_ingredients": source_total / count,
        "result_mean_ingredients": result_total / count,
        "deleted_items": deleted_total,
        "added_items": added_total,
        "realized_deletion_fraction": deleted_total / source_total if source_total else 0.0,
        "realized_additions_per_original_item": added_total / source_total if source_total else 0.0,
        "empty_training_images": empty_images,
        "empty_training_image_fraction": empty_images / count,
        "non_training_rows_copied": len(clean_rows) - count,
    }
    return lines, stats


def write_new_text(path, contents, overwrite):
    if path.exists() and not overwrite:
        raise FileExistsError("Output exists: {} (pass --overwrite to replace it)".format(path))
    temp = path.with_name(path.name + ".tmp")
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(contents)
        os.replace(str(temp), str(path))
    finally:
        if temp.exists():
            temp.unlink()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--data-root", type=Path, default=Path("DETECTRON2_DATASETS"))
    parser.add_argument("--class-json", type=Path, default=None)
    parser.add_argument("--source-text", type=Path, default=None,
                        help="Existing clean text; defaults to ingredient_splitN_train.txt. Ignored in mask mode.")
    parser.add_argument("--unfiltered-text", type=Path, default=None,
                        help="Full-category text for excluding real classes from false additions.")
    parser.add_argument("--annotation-dir", type=Path, default=None,
                        help="Split 2 original ann_dir/all masks; rebuild clean and full labels from their pixel IDs.")
    parser.add_argument("--all-class-json", type=Path, default=Path("datasets/foodseg103.json"),
                        help="Original 103-class list indexed by mask pixel ID minus one.")
    parser.add_argument("--train-image-dir", type=Path, required=True,
                        help="Exact image directory registered as FoodSeg103 train; only these image keys are perturbed.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    source = args.source_text or args.data_root / "ingredient" / "ingredient_split{}_train.txt".format(args.split)
    unfiltered = args.unfiltered_text or args.data_root / "ingredient" / "ingredient_allclass.txt"
    class_json = args.class_json or Path("datasets/foodseg103_split{}_train.json".format(args.split))
    output_dir = args.output_dir or args.data_root / "ingredient" / "noise_foodseg103_split{}".format(args.split)

    base_names = load_base_classes(class_json)
    if args.annotation_dir is not None:
        if args.split != 2:
            raise ValueError("Original mask-derived generation is currently specified for Split 2 only")
        if args.source_text is not None or args.unfiltered_text is not None:
            raise ValueError("--annotation-dir cannot be combined with --source-text or --unfiltered-text")
        clean_rows, all_rows = load_mask_descriptions(args.annotation_dir, args.all_class_json, base_names)
        source = args.annotation_dir
        unfiltered = args.annotation_dir
        empty_prompt = ORIGINAL_EMPTY_PROMPT
        source_mode = "original_masks"
    else:
        clean_rows = load_description_file(source)
        all_rows = load_description_file(unfiltered, allow_exact_duplicates=True)
        empty_prompt = (ORIGINAL_EMPTY_PROMPT if any(
            text.strip().casefold() == ORIGINAL_EMPTY_PROMPT.casefold()
            for _, text, _ in clean_rows.values()
        ) else EMPTY_PROMPT)
        source_mode = "existing_text"
    train_keys = load_train_image_keys(args.train_image_dir)
    missing_clean = train_keys - clean_rows.keys()
    missing_all = train_keys - all_rows.keys()
    if missing_clean or missing_all:
        raise ValueError(
            "Missing training descriptions: filtered={}, unfiltered={}; examples: {}".format(
                len(missing_clean), len(missing_all), sorted(missing_clean | missing_all)[:5]
            )
        )
    base_set = {name.casefold() for name in base_names}
    invalid = [(key, name) for key in train_keys for name in clean_rows[key][2]
               if name.casefold() not in base_set]
    if invalid:
        raise ValueError("Filtered training description has non-base category: {}".format(invalid[:5]))

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {condition: output_dir / "ingredient_split{}_train_{}.txt".format(args.split, condition)
               for condition, _, _ in CONDITIONS}
    summary_path = output_dir / "statistics.json"
    existing = [str(path) for path in list(outputs.values()) + [summary_path] if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError("Output already exists (pass --overwrite): {}".format(existing))

    summary = {
        "schema_version": 1,
        "dataset": "FoodSeg103",
        "split": args.split,
        "seed": args.seed,
        "source_mode": source_mode,
        "source_descriptions": str(source),
        "unfiltered_descriptions": str(unfiltered),
        "empty_prompt_for_newly_empty_lists": empty_prompt,
        "base_class_json": str(class_json),
        "train_image_dir": str(args.train_image_dir),
        "source_rows": len(clean_rows),
        "conditions": {},
    }
    for condition, mode, probability in CONDITIONS:
        lines, stats = generate_condition(
            clean_rows, all_rows, train_keys, base_names, condition, mode, probability, args.seed,
            empty_prompt=empty_prompt,
        )
        path = outputs[condition]
        write_new_text(path, "\n".join(lines) + "\n", args.overwrite)
        stats["text_file"] = str(path)
        summary["conditions"][condition] = stats
        print("{}: changed={}/{}, mean={:.3f}, empty={}, file={}".format(
            condition, stats["changed_images"], stats["training_images"],
            stats["result_mean_ingredients"], stats["empty_training_images"], path
        ))
    write_new_text(summary_path, json.dumps(summary, indent=2, ensure_ascii=False) + "\n", args.overwrite)
    print("Statistics: {}".format(summary_path))


if __name__ == "__main__":
    main()
