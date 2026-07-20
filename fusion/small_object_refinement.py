from __future__ import annotations

import argparse
import json
import shutil
import tarfile
from itertools import zip_longest
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

Box = Dict[str, Any]
XYXY = Tuple[float, float, float, float]


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def bbox_to_xyxy(box: Box) -> XYXY:
    x1 = float(box["top_left_x"])
    y1 = float(box["top_left_y"])
    x2 = x1 + float(box["width"])
    y2 = y1 + float(box["height"])
    return (
        max(0.0, min(1.0, x1)),
        max(0.0, min(1.0, y1)),
        max(0.0, min(1.0, x2)),
        max(0.0, min(1.0, y2)),
    )


def area_xyxy(box: XYXY) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou_xyxy(a: XYXY, b: XYXY) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = area_xyxy(a) + area_xyxy(b) - inter
    return inter / union if union > 0.0 else 0.0


def best_match(
    base: Box,
    candidates: List[Box],
    confidence_threshold: float,
    iou_threshold: float,
) -> Optional[Box]:
    base_xyxy = bbox_to_xyxy(base)
    base_class = int(base["class_idx"])
    best: Optional[Box] = None
    best_iou = iou_threshold

    for candidate in candidates:
        if int(candidate["class_idx"]) != base_class:
            continue
        if float(candidate.get("confidence", 0.0)) < confidence_threshold:
            continue
        value = iou_xyxy(base_xyxy, bbox_to_xyxy(candidate))
        if value >= best_iou:
            best_iou = value
            best = candidate
    return best


def weighted_coordinates(
    base: Box,
    test4: Optional[Box],
    r768: Optional[Box],
    base_weight: float,
    test4_weight: float,
    r768_weight: float,
) -> XYXY:
    components: List[Tuple[Box, float]] = [(base, base_weight)]
    if test4 is not None:
        components.append((test4, test4_weight))
    if r768 is not None:
        components.append((r768, r768_weight))

    total = 0.0
    sx1 = sy1 = sx2 = sy2 = 0.0
    for box, model_weight in components:
        x1, y1, x2, y2 = bbox_to_xyxy(box)
        confidence = max(1e-9, float(box.get("confidence", 0.0)))
        weight = confidence * model_weight
        sx1 += x1 * weight
        sy1 += y1 * weight
        sx2 += x2 * weight
        sy2 += y2 * weight
        total += weight

    if total <= 0.0:
        return bbox_to_xyxy(base)

    x1, y1, x2, y2 = sx1 / total, sy1 / total, sx2 / total, sy2 / total
    return (
        max(0.0, min(1.0, min(x1, x2))),
        max(0.0, min(1.0, min(y1, y2))),
        max(0.0, min(1.0, max(x1, x2))),
        max(0.0, min(1.0, max(y1, y2))),
    )


def refine_row(
    base_boxes: List[Box],
    test4_boxes: List[Box],
    r768_boxes: List[Box],
    small_area: float,
    conf_test4: float,
    conf_r768: float,
    match_iou: float,
    base_weight: float,
    test4_weight: float,
    r768_weight: float,
    require_both: bool,
) -> Tuple[List[Box], int, int]:
    output: List[Box] = []
    small_count = 0
    adjusted_count = 0

    for original in base_boxes:
        box = dict(original)
        if area_xyxy(bbox_to_xyxy(box)) > small_area:
            output.append(box)
            continue

        small_count += 1
        match_test4 = best_match(box, test4_boxes, conf_test4, match_iou)
        match_r768 = best_match(box, r768_boxes, conf_r768, match_iou)

        if require_both and (match_test4 is None or match_r768 is None):
            output.append(box)
            continue
        if match_test4 is None and match_r768 is None:
            output.append(box)
            continue

        x1, y1, x2, y2 = weighted_coordinates(
            box,
            match_test4,
            match_r768,
            base_weight,
            test4_weight,
            r768_weight,
        )
        box["top_left_x"] = x1
        box["top_left_y"] = y1
        box["width"] = max(0.0, x2 - x1)
        box["height"] = max(0.0, y2 - y1)
        # Preserve the successful 0.4049 confidence/ranking exactly.
        box["confidence"] = float(original.get("confidence", 0.0))
        box["ground_truth"] = False
        box["task_name"] = "object_detection/predictions"
        output.append(box)
        adjusted_count += 1

    return output, small_count, adjusted_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Keep the 0.4049 base output unchanged except for coordinate refinement "
            "of small boxes using test4 and RF-DETR r768."
        )
    )
    parser.add_argument("--base-jsonl", required=True)
    parser.add_argument("--test4-jsonl", required=True)
    parser.add_argument("--r768-jsonl", required=True)
    parser.add_argument("--template-dir", required=True)
    parser.add_argument("--template-parquet", required=True)
    parser.add_argument("--out-dir", default="fusion_final_small_refine")

    parser.add_argument("--small-area", type=float, default=0.0012)
    parser.add_argument("--conf-test4", type=float, default=0.12)
    parser.add_argument("--conf-r768", type=float, default=0.12)
    parser.add_argument("--match-iou", type=float, default=0.50)
    parser.add_argument("--base-weight", type=float, default=1.00)
    parser.add_argument("--test4-weight", type=float, default=1.30)
    parser.add_argument("--r768-weight", type=float, default=1.10)
    parser.add_argument(
        "--require-both",
        action="store_true",
        help="Only refine when both specialist models match the base box.",
    )
    args = parser.parse_args()

    base_path = Path(args.base_jsonl)
    test4_path = Path(args.test4_jsonl)
    r768_path = Path(args.r768_jsonl)
    template_dir = Path(args.template_dir)
    template_parquet = Path(args.template_parquet)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading parquet schema...")
    schema = pq.ParquetFile(template_parquet).schema_arrow
    print("Refining small-object coordinates only...")

    output_rows: List[Dict[str, Any]] = []
    total_small = 0
    total_adjusted = 0
    output_jsonl = out_dir / "annotations.jsonl"

    iterators = (
        read_jsonl(base_path),
        read_jsonl(test4_path),
        read_jsonl(r768_path),
    )

    with output_jsonl.open("w", encoding="utf-8") as output_handle:
        for index, rows in enumerate(zip_longest(*iterators), start=1):
            base_row, test4_row, r768_row = rows
            if base_row is None or test4_row is None or r768_row is None:
                raise ValueError("The three JSONL files do not have the same row count.")

            sample_index = int(base_row["sample_index"])
            if sample_index != int(test4_row["sample_index"]) or sample_index != int(
                r768_row["sample_index"]
            ):
                raise ValueError(f"sample_index mismatch at row {index}")

            refined, small_count, adjusted_count = refine_row(
                base_boxes=base_row.get("bboxes") or [],
                test4_boxes=test4_row.get("bboxes") or [],
                r768_boxes=r768_row.get("bboxes") or [],
                small_area=args.small_area,
                conf_test4=args.conf_test4,
                conf_r768=args.conf_r768,
                match_iou=args.match_iou,
                base_weight=args.base_weight,
                test4_weight=args.test4_weight,
                r768_weight=args.r768_weight,
                require_both=args.require_both,
            )
            total_small += small_count
            total_adjusted += adjusted_count

            output_row = dict(base_row)
            output_row["bboxes"] = refined
            output_rows.append(output_row)
            output_handle.write(
                json.dumps(
                    output_row,
                    ensure_ascii=False,
                    allow_nan=False,
                    separators=(",", ":"),
                )
                + "\n"
            )

            if index % 1000 == 0:
                print(f"processed {index} images")

    print("Writing annotations.parquet...")
    table = pa.Table.from_pylist(output_rows, schema=schema)
    pq.write_table(table, out_dir / "annotations.parquet", compression="zstd")

    print("Copying metadata files...")
    for filename in ["dataset_info.json", "configuration.json", "environment.json"]:
        source = template_dir / filename
        if not source.exists():
            raise FileNotFoundError(f"Missing {source}")
        shutil.copy2(source, out_dir / filename)

    config_path = out_dir / "configuration.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["project_name"] = "AICITY_T6_FINAL_SMALL_COORDINATE_REFINE"
        config["small_coordinate_refine"] = {
            "small_area": args.small_area,
            "conf_test4": args.conf_test4,
            "conf_r768": args.conf_r768,
            "match_iou": args.match_iou,
            "base_weight": args.base_weight,
            "test4_weight": args.test4_weight,
            "r768_weight": args.r768_weight,
            "require_both": args.require_both,
            "preserve_base_confidence": True,
            "add_new_boxes": False,
        }
        config_path.write_text(
            json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception as exc:
        print(f"Warning: failed to update configuration.json: {exc}")

    archive_path = out_dir.with_suffix(".tar.gz")
    print(f"Creating {archive_path}...")
    with tarfile.open(archive_path, "w:gz") as archive:
        for filename in [
            "annotations.parquet",
            "annotations.jsonl",
            "dataset_info.json",
            "configuration.json",
            "environment.json",
        ]:
            archive.add(out_dir / filename, arcname=filename)

    print("\nDone")
    print(f"Base small boxes    : {total_small:,}")
    print(f"Adjusted small boxes: {total_adjusted:,}")
    print("Medium/large boxes  : preserved exactly")
    print("Confidence ranking  : preserved exactly")
    print(f"Submit file         : {archive_path}")


if __name__ == "__main__":
    main()
