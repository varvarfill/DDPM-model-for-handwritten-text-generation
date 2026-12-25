from __future__ import annotations

import argparse
from collections import Counter, OrderedDict, defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader as TorchDataLoader
from torch.utils.data import Dataset as TorchDataset


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _split_name(split: str) -> str:
    split = "val" if split == "validation" else split
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be 'train', 'val'/'validation' or 'test'")
    return split


def _polygons(value: Any) -> tuple[tuple[tuple[float, float], ...], ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("Expected polygon segmentation, not empty data or RLE")
    if isinstance(value[0], (int, float)):
        value = [value]
    result = []
    for flat in value:
        array = np.asarray(flat, dtype=np.float64)
        if array.ndim != 1 or array.size < 6 or array.size % 2:
            raise ValueError("A word polygon requires >= 3 coordinate pairs")
        points = array.reshape(-1, 2)
        if not np.isfinite(points).all():
            raise ValueError("Non-finite polygon coordinates")
        area = abs(np.dot(points[:, 0], np.roll(points[:, 1], 1))
                   - np.dot(points[:, 1], np.roll(points[:, 0], 1))) / 2
        if area <= 0:
            raise ValueError("Zero-area word polygon")
        result.append(tuple((float(x), float(y)) for x, y in points))
    return tuple(result)


def _bounds(polygons: Sequence) -> tuple[float, float, float, float]:
    points = np.asarray([p for polygon in polygons for p in polygon])
    return (float(points[:, 0].min()), float(points[:, 1].min()),
            float(points[:, 0].max()), float(points[:, 1].max()))


def _resized_size(box: Sequence[int], height: int) -> tuple[int, int]:
    left, top, right, bottom = box
    return max(1, round((right - left) * height / (bottom - top))), height


@dataclass(frozen=True)
class PreprocessConfig:
    height: int = 128
    max_width: int =  512
    channels: int = 1
    size_multiple: int = 16
    margin: int = 4                 # source-page pixels, BEFORE resizing
    mask_background: bool = True   # whiten outside selected word polygons
    page_cache_size: int = 2       # decoded pages per worker
    max_line_residual: float | None = 1.0

    def __post_init__(self) -> None:
        for field in ("height", "max_width", "size_multiple"):
            value = getattr(self, field)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{field} must be a positive integer")
        if self.channels not in (1, 3):
            raise ValueError("channels must be 1 (L) or 3 (RGB)")
        if self.height % self.size_multiple or self.max_width % self.size_multiple:
            raise ValueError("height and max_width must be divisible by size_multiple")
        for field in ("margin", "page_cache_size"):
            value = getattr(self, field)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{field} must be a nonnegative integer")
        if self.max_line_residual is not None and (
            not math.isfinite(self.max_line_residual) or self.max_line_residual <= 0
        ):
            raise ValueError("max_line_residual must be positive or None")


@dataclass(frozen=True)
class LineRecord:
    sample_id: str
    image_id: int | str
    group_id: int | str
    file_name: str
    bbox: tuple[int, int, int, int]  # Pillow xyxy, right/bottom exclusive
    source_size: tuple[int, int]    # width, height in annotation coordinates
    text: str
    polygons: tuple
    annotation_indices: tuple[int, ...]  # original JSON array indices, zero-based


class DataSet(TorchDataset):

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        config: PreprocessConfig | None = None,
        *,
        images_dir: str | Path | None = None,
        annotation_path: str | Path | None = None,
        page_metadata: Mapping[str, Mapping[str, Any]] | None = None,
        check_files: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.split = _split_name(split)
        self.config = config or PreprocessConfig()
        self.images_dir = (Path(images_dir).expanduser().resolve()
                           if images_dir is not None else self.data_dir / "images")
        self.annotation_path = (Path(annotation_path).expanduser().resolve()
                                if annotation_path is not None
                                else self.data_dir / f"annotations_{self.split}.json")
        self.page_metadata = {k: dict(v) for k, v in (page_metadata or {}).items()}
        self._page_cache: OrderedDict[str, Image.Image] = OrderedDict()
        self.records: list[LineRecord] = []
        self.stats: Counter = Counter()
        self.rejections: list[dict[str, Any]] = []
        data = _read_json(self.annotation_path)
        categories = {c["id"]: c["name"] for c in data["categories"]}
        pupil_ids = {key for key, name in categories.items() if name == "pupil_text"}
        if not pupil_ids:
            raise ValueError("No 'pupil_text' category in annotation JSON")
        images = {image["id"]: image for image in data["images"]}
        if len(images) != len(data["images"]):
            raise ValueError("Duplicate images[].id inside one split")
        self.page_files = frozenset(image["file_name"] for image in images.values())
        self.stats.update(pages=len(images), annotations=len(data["annotations"]))
        # All members are retained until validation: dropping just one illegible
        # word would silently create an incorrect image/text pair for its line.
        groups: dict[tuple, list[tuple[int, dict]]] = defaultdict(list)
        for index, ann in enumerate(data["annotations"]):
            if ann["category_id"] not in pupil_ids:
                continue
            self.stats["pupil_words"] += 1
            if ann["image_id"] not in images:
                raise ValueError(f"Annotation {index} references an unknown image_id")
            group_id = ann.get("group_id")
            if group_id is None:
                self.stats["words_without_group"] += 1
                continue
            if not isinstance(group_id, (int, str)) or isinstance(group_id, bool):
                raise ValueError(f"Unsupported group_id at annotation {index}")
            groups[(ann["image_id"], group_id)].append((index, ann))
        self.stats["candidate_groups"] = len(groups)
        for (image_id, group_id), members in groups.items():
            image = images[image_id]
            source_width, source_height = int(image["width"]), int(image["height"])
            if source_width <= 0 or source_height <= 0:
                raise ValueError(f"Invalid dimensions for image {image_id}")
            words = []
            reason = None
            for index, ann in members:
                attrs = ann.get("attributes") or {}
                text = attrs.get("translation")
                if not isinstance(text, str) or not text.strip():
                    reason = "missing_text"
                    break
                if attrs.get("occluded", False):
                    reason = "occluded"
                    break
                try:
                    polygons = _polygons(ann.get("segmentation"))
                except (ValueError, TypeError):
                    reason = "invalid_polygon"
                    break
                box = _bounds(polygons)
                # Do not train on a clipped word with the original full text.
                if (box[0] < 0 or box[1] < 0 or box[2] > source_width
                        or box[3] > source_height):
                    reason = "out_of_bounds"
                    break
                words.append((box, " ".join(text.split()), polygons, index))
            if reason:
                self._reject(reason, image, group_id, members)
                continue
            words.sort(key=lambda word: (word[0][0], word[0][1], word[3]))
            if self._suspicious_line([word[0] for word in words]):
                self._reject("line_geometry", image, group_id, members)
                continue
            polygons = tuple(p for word in words for p in word[2])
            x0, y0, x1, y1 = _bounds(polygons)
            margin = self.config.margin
            bbox = (max(0, math.floor(x0) - margin), max(0, math.floor(y0) - margin),
                    min(source_width, math.ceil(x1) + margin),
                    min(source_height, math.ceil(y1) + margin))
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                self._reject("empty_crop", image, group_id, members)
                continue
            resized_width, _ = _resized_size(bbox, self.config.height)
            if resized_width > self.config.max_width:
                self._reject("too_wide", image, group_id, members)
                continue
            self.records.append(LineRecord(
                sample_id=json.dumps([self.split, image_id, group_id], ensure_ascii=False),
                image_id=image_id, group_id=group_id, file_name=image["file_name"],
                bbox=bbox, source_size=(source_width, source_height),
                text=" ".join(word[1] for word in words), polygons=polygons,
                annotation_indices=tuple(word[3] for word in words),
            ))
        self.records.sort(key=lambda r: (r.file_name, r.bbox[1], r.bbox[0], r.sample_id))
        self.stats["accepted_lines"] = len(self.records)
        # Resolve all paths once, also rejecting ambiguous directory layouts.
        names = {record.file_name for record in self.records}
        self._paths = {name: self._resolve_image(name) for name in names}
        if check_files:
            missing = [str(path) for path in self._paths.values() if not path.is_file()]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} source images missing. First: {missing[:3]}. "
                    "Set images_dir to the extracted images directory."
                )
        if not self.records:
            raise ValueError(f"No usable lines. Filtering statistics: {dict(self.stats)}")

    def _reject(self, reason: str, image: dict, group_id: int | str,
                members: list[tuple[int, dict]]) -> None:
        self.stats[f"rejected_{reason}"] += 1
        self.rejections.append({"reason": reason, "file_name": image["file_name"],
                                "page_id": image["id"], "group_id": group_id,
                                "annotation_indices": [index for index, _ in members]})

    def _resolve_image(self, name: str) -> Path:
        path = (self.images_dir / name).resolve()
        if not path.is_relative_to(self.images_dir.resolve()):
            raise ValueError(f"file_name must stay inside images_dir: {name!r}")
        return path

    def _suspicious_line(self, boxes: Sequence) -> bool:
        """Conservative heuristic, not a guarantee of correct group membership."""
        threshold = self.config.max_line_residual
        if threshold is None or len(boxes) < 3:
            return False
        b = np.asarray(boxes, dtype=np.float64)
        centers = (b[:, :2] + b[:, 2:]) / 2
        x = centers[:, 0] - centers[:, 0].mean()
        y = centers[:, 1] - centers[:, 1].mean()
        slope = float(np.dot(x, y) / np.dot(x, x)) if np.dot(x, x) > 0 else 0.0
        residual = np.max(np.abs(y - slope * x))
        typical_height = max(1.0, float(np.median(b[:, 3] - b[:, 1])))
        return bool(residual / typical_height > threshold)

    def __len__(self) -> int:
        return len(self.records)

    def _load_page(self, record: LineRecord) -> Image.Image:
        name = record.file_name
        if name in self._page_cache:
            self._page_cache.move_to_end(name)
            return self._page_cache[name]
        path = self._paths[name]
        try:
            with Image.open(path) as source:
                # COCO coordinates refer to the stored raster. Applying EXIF
                # rotation without transforming polygons would break alignment.
                if source.size != record.source_size:
                    raise ValueError(
                        f"Raster size {source.size} != JSON {record.source_size}. "
                        "Use original, unrotated/unresized pages."
                    )
                mode = "L" if self.config.channels == 1 else "RGB"
                if "A" in source.getbands() or "transparency" in source.info:
                    rgba = source.convert("RGBA")
                    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    page = Image.alpha_composite(background, rgba).convert(mode)
                else:
                    page = source.convert(mode)
        except (OSError, ValueError) as error:
            raise RuntimeError(f"Could not load {path}: {error}") from error
        if self.config.page_cache_size:
            self._page_cache[name] = page
            while len(self._page_cache) > self.config.page_cache_size:
                self._page_cache.popitem(last=False)
        return page

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        crop = self._load_page(record).crop(record.bbox)
        if self.config.mask_background:
            mask = Image.new("L", crop.size, 0)
            draw = ImageDraw.Draw(mask)
            left, top = record.bbox[:2]
            for polygon in record.polygons:
                draw.polygon([(x - left, y - top) for x, y in polygon], fill=255)
            white = Image.new(crop.mode, crop.size, 255 if crop.mode == "L" else (255, 255, 255))
            crop = Image.composite(crop, white, mask)
        crop = crop.resize(_resized_size(record.bbox, self.config.height), Image.Resampling.LANCZOS)
        array = np.asarray(crop, dtype=np.float32)
        if array.ndim == 2:
            array = array[:, :, None]
        image = torch.from_numpy(array.transpose(2, 0, 1).copy()).div_(127.5).sub_(1.0)
        extra = self.page_metadata.get(record.file_name, {})
        return {
            "image": image,
            "text": record.text,
            "sample_id": record.sample_id,
            "split": self.split,
            "page_id": record.image_id,
            "group_id": record.group_id,
            "file_name": record.file_name,
            "image_path": str(self._paths[record.file_name]),
            "bbox": record.bbox,
            "annotation_indices": record.annotation_indices,
            "writer_id": extra.get("writer_id"),
            "document_id": extra.get("document_id"),
        }

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_page_cache"] = OrderedDict()  # spawn workers do not serialize images
        return state

    def summary(self) -> dict[str, Any]:
        return {"split": self.split, "annotation_path": str(self.annotation_path),
                "config": asdict(self.config), "counts": dict(self.stats),
                "rejection_examples": self.rejections[:5]}


class LineCollator:
    def __init__(self, config: PreprocessConfig, *, pad_to_max_width: bool = True,
                 tokenizer: Callable | None = None) -> None:
        self.config = config
        self.pad_to_max_width = pad_to_max_width
        self.tokenizer = tokenizer

    def __call__(self, samples: list[dict]) -> dict[str, Any]:
        if not samples:
            raise ValueError("Cannot collate an empty batch")
        widths = [sample["image"].shape[-1] for sample in samples]
        step = self.config.size_multiple
        width = self.config.max_width if self.pad_to_max_width else math.ceil(max(widths) / step) * step
        if width < max(widths) or width > self.config.max_width:
            raise ValueError("Sample is wider than the configured canvas")
        batch_size = len(samples)
        images = torch.full((batch_size, self.config.channels, self.config.height, width), 1.0)
        image_mask = torch.zeros((batch_size, 1, self.config.height, width), dtype=torch.bool)
        for i, sample in enumerate(samples):
            image = sample["image"]
            if image.ndim != 3 or image.shape[:2] != (self.config.channels, self.config.height):
                raise ValueError("Sample shape does not match collator config")
            images[i, :, :, :widths[i]] = image
            image_mask[i, :, :, :widths[i]] = True
        result = {
            "images": images,
            "image_mask": image_mask,
            "widths": torch.tensor(widths, dtype=torch.long),
            "texts": [sample["text"] for sample in samples],
            "metadata": [{k: v for k, v in sample.items() if k not in {"image", "text"}}
                         for sample in samples],
        }
        if self.tokenizer is not None:
            tokens = dict(self.tokenizer(result["texts"], padding=True,
                                         truncation=False, return_tensors="pt"))
            if "input_ids" not in tokens or "attention_mask" not in tokens:
                raise ValueError("tokenizer must return input_ids and attention_mask")
            ids, mask = tokens["input_ids"], tokens["attention_mask"]
            if (not isinstance(ids, torch.Tensor) or not isinstance(mask, torch.Tensor)
                    or ids.ndim != 2 or mask.shape != ids.shape or ids.shape[0] != batch_size):
                raise ValueError("Tokenizer outputs must have matching shapes [B, L]")
            result["tokens"] = tokens
        return result


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


class DataLoader(TorchDataLoader):

    def __init__(self, dataset: DataSet, batch_size: int = 8, *,
                 shuffle: bool | None = None, num_workers: int = 0,
                 pad_to_max_width: bool = True, tokenizer: Callable | None = None,
                 seed: int = 42, **kwargs: Any) -> None:
        if "collate_fn" in kwargs:
            raise ValueError("This loader supplies LineCollator; use torch DataLoader for a custom collator")
        if shuffle is None:
            shuffle = dataset.split == "train" and kwargs.get("sampler") is None
        kwargs.setdefault("worker_init_fn", seed_worker)
        kwargs.setdefault("generator", torch.Generator().manual_seed(seed))
        if num_workers:
            kwargs.setdefault("persistent_workers", True)
        super().__init__(dataset, batch_size=batch_size, shuffle=shuffle,
                         num_workers=num_workers,
                         collate_fn=LineCollator(dataset.config,
                                               pad_to_max_width=pad_to_max_width,
                                               tokenizer=tokenizer), **kwargs)


def check_split_overlap(data_dir: str | Path) -> dict[str, int]:
    root = Path(data_dir).expanduser()
    names = {split: {image["file_name"] for image in
                     _read_json(root / f"annotations_{split}.json")["images"]}
             for split in ("train", "val", "test")}
    counts = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = names[a] & names[b]
        counts[f"{a}_{b}"] = len(overlap)
        if overlap:
            raise ValueError(f"Page leakage between {a} and {b}: {sorted(overlap)[:5]}")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect school_notebooks_RU line preprocessing")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path)
    parser.add_argument("--split", default="train", choices=("train", "val", "validation", "test"))
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--max-width", type=int, default=1024)
    parser.add_argument("--channels", type=int, choices=(1, 3), default=1)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--check-splits", action="store_true")
    parser.add_argument("--annotations-only", action="store_true",
                        help="Do not require local source images or read a batch")
    args = parser.parse_args()
    config = PreprocessConfig(height=args.height, max_width=args.max_width, channels=args.channels)
    dataset = DataSet(args.data_dir, args.split, config, images_dir=args.images_dir,
                      check_files=not args.annotations_only)
    report = dataset.summary()
    if args.check_splits:
        report["split_overlaps"] = check_split_overlap(args.data_dir)
    if not args.annotations_only:
        batch = next(iter(DataLoader(dataset, batch_size=2, shuffle=False)))
        report["batch_shape"] = list(batch["images"].shape)
        report["example_texts"] = batch["texts"]
    output = json.dumps(report, ensure_ascii=False, indent=2)
    print(output)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
