from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

try:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
except ImportError as exc:
    raise ImportError(
        "pycocotools is required. Install it with: uv add pycocotools "
        "or: uv pip install pycocotools"
    ) from exc


def parse_run(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(
            '--run must use the format "Model name=/path/to/output_dir"'
        )

    name, raw_path = value.split("=", 1)
    name = name.strip()
    path = Path(raw_path.strip()).expanduser().resolve()

    if not name:
        raise argparse.ArgumentTypeError("Model name cannot be empty.")

    return name, path


def image_key(row: dict[str, Any]) -> str:
    remote_path = row.get("remote_path")
    if remote_path:
        return Path(str(remote_path)).name

    file_path = row.get("file_path")
    if file_path:
        return Path(str(file_path)).name

    sample_index = row.get("sample_index")
    if sample_index is not None:
        return f"sample_index:{sample_index}"

    raise ValueError("Cannot identify an image row: remote_path/file_path/sample_index missing.")


def clamp_box(
    x: float,
    y: float,
    w: float,
    h: float,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float] | None:
    x1 = max(0.0, min(float(image_width), x))
    y1 = max(0.0, min(float(image_height), y))
    x2 = max(0.0, min(float(image_width), x + w))
    y2 = max(0.0, min(float(image_height), y + h))

    new_w = x2 - x1
    new_h = y2 - y1

    if new_w <= 0.0 or new_h <= 0.0:
        return None

    return x1, y1, new_w, new_h


def normalized_box_to_pixels(
    box: dict[str, Any],
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float] | None:
    x = float(box["top_left_x"]) * image_width
    y = float(box["top_left_y"]) * image_height
    w = float(box["width"]) * image_width
    h = float(box["height"]) * image_height
    return clamp_box(x, y, w, h, image_width, image_height)


def load_labeled_gt(
    gt_jsonl: Path,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[int, str],
    int,
]:
    rows_by_key: dict[str, dict[str, Any]] = {}
    categories: dict[int, str] = {}
    gt_count = 0

    with gt_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue

            row = json.loads(line)
            gt_boxes = [
                box
                for box in (row.get("bboxes") or [])
                if box.get("ground_truth") is True
                and box.get("task_name") == "object_detection"
            ]

            # Only evaluate images with public ground truth.
            if not gt_boxes:
                continue

            key = image_key(row)
            row = dict(row)
            row["_gt_boxes"] = gt_boxes
            rows_by_key[key] = row

            for box in gt_boxes:
                class_idx = int(box["class_idx"])
                categories[class_idx] = str(box["class_name"])
                gt_count += 1

    return rows_by_key, categories, gt_count


def load_predictions(prediction_jsonl: Path) -> dict[str, list[dict[str, Any]]]:
    predictions_by_key: dict[str, list[dict[str, Any]]] = {}

    with prediction_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue

            row = json.loads(line)
            key = image_key(row)
            predictions = [
                box
                for box in (row.get("bboxes") or [])
                if box.get("ground_truth") is False
                and str(box.get("task_name", "")).endswith("/predictions")
            ]
            predictions_by_key[key] = predictions

    return predictions_by_key


def build_coco_ground_truth(
    labeled_rows: dict[str, dict[str, Any]],
    categories: dict[int, str],
) -> tuple[COCO, dict[str, int]]:
    coco_dataset: dict[str, Any] = {
        "info": {"description": "ECCV cross-city labeled sample subset"},
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {"id": class_idx + 1, "name": class_name}
            for class_idx, class_name in sorted(categories.items())
        ],
    }

    key_to_image_id: dict[str, int] = {}
    annotation_id = 1

    for image_id, (key, row) in enumerate(sorted(labeled_rows.items()), start=1):
        width = int(row["width"])
        height = int(row["height"])
        key_to_image_id[key] = image_id

        coco_dataset["images"].append(
            {
                "id": image_id,
                "file_name": key,
                "width": width,
                "height": height,
            }
        )

        for box in row["_gt_boxes"]:
            pixel_box = normalized_box_to_pixels(box, width, height)
            if pixel_box is None:
                continue

            x, y, w, h = pixel_box
            coco_dataset["annotations"].append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": int(box["class_idx"]) + 1,
                    "bbox": [x, y, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
            annotation_id += 1

    coco_gt = COCO()
    coco_gt.dataset = coco_dataset
    coco_gt.createIndex()
    return coco_gt, key_to_image_id


def build_coco_predictions(
    predictions_by_key: dict[str, list[dict[str, Any]]],
    labeled_rows: dict[str, dict[str, Any]],
    key_to_image_id: dict[str, int],
) -> list[dict[str, Any]]:
    coco_predictions: list[dict[str, Any]] = []

    for key, row in labeled_rows.items():
        width = int(row["width"])
        height = int(row["height"])
        image_id = key_to_image_id[key]

        for box in predictions_by_key.get(key, []):
            pixel_box = normalized_box_to_pixels(box, width, height)
            if pixel_box is None:
                continue

            x, y, w, h = pixel_box
            confidence = float(box.get("confidence", 0.0))

            coco_predictions.append(
                {
                    "image_id": image_id,
                    "category_id": int(box["class_idx"]) + 1,
                    "bbox": [x, y, w, h],
                    "score": confidence,
                }
            )

    return coco_predictions


def evaluate_run(
    coco_gt: COCO,
    predictions: list[dict[str, Any]],
) -> dict[str, float]:
    if not predictions:
        raise ValueError("No predictions were found on the labeled subset.")

    coco_dt = coco_gt.loadRes(predictions)
    evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")
    evaluator.params.imgIds = sorted(coco_gt.getImgIds())
    evaluator.params.maxDets = [1, 10, 100]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    stats = evaluator.stats
    return {
        "mAP": float(stats[0]),
        "mAP50": float(stats[1]),
        "mAP75": float(stats[2]),
        "mAP_s": float(stats[3]),
        "mAP_m": float(stats[4]),
        "mAP_l": float(stats[5]),
        "AR@1": float(stats[6]),
        "AR@10": float(stats[7]),
        "AR@100": float(stats[8]),
        "AR_s": float(stats[9]),
        "AR_m": float(stats[10]),
        "AR_l": float(stats[11]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Hafnia model outputs on only the labeled subset of the "
            "300-image sample dataset using COCO metrics."
        )
    )
    parser.add_argument(
        "--gt-dataset-path",
        required=True,
        help="Path to the original Hafnia sample dataset.",
    )
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        type=parse_run,
        metavar='"NAME=/path/to/output_dir"',
        help="Repeat once for every model output.",
    )
    parser.add_argument(
        "--csv",
        default="outputs/sample_model_metrics.csv",
        help="CSV path for the summary.",
    )
    args = parser.parse_args()

    gt_dataset_path = Path(args.gt_dataset_path).expanduser().resolve()
    gt_jsonl = gt_dataset_path / "annotations.jsonl"
    csv_path = Path(args.csv).expanduser().resolve()

    if not gt_jsonl.exists():
        raise FileNotFoundError(f"GT annotations not found: {gt_jsonl}")

    labeled_rows, categories, gt_count = load_labeled_gt(gt_jsonl)
    if not labeled_rows:
        raise ValueError("No labeled images were found in the GT dataset.")

    print(f"Labeled images : {len(labeled_rows)}")
    print(f"GT boxes       : {gt_count}")
    print(f"Categories     : {len(categories)}")

    coco_gt, key_to_image_id = build_coco_ground_truth(
        labeled_rows=labeled_rows,
        categories=categories,
    )

    results: list[dict[str, Any]] = []

    for model_name, prediction_dir in args.run:
        prediction_jsonl = prediction_dir / "annotations.jsonl"
        if not prediction_jsonl.exists():
            raise FileNotFoundError(
                f"Prediction annotations not found for '{model_name}': "
                f"{prediction_jsonl}"
            )

        predictions_by_key = load_predictions(prediction_jsonl)
        missing_labeled_images = set(labeled_rows) - set(predictions_by_key)
        if missing_labeled_images:
            raise ValueError(
                f"'{model_name}' is missing {len(missing_labeled_images)} "
                "labeled images."
            )

        coco_predictions = build_coco_predictions(
            predictions_by_key=predictions_by_key,
            labeled_rows=labeled_rows,
            key_to_image_id=key_to_image_id,
        )

        print(f"\nEvaluating: {model_name}")
        print(f"  Prediction folder       : {prediction_dir}")
        print(f"  Labeled images evaluated: {len(labeled_rows)}")
        print(f"  Prediction boxes used   : {len(coco_predictions)}")

        metrics = evaluate_run(coco_gt, coco_predictions)
        result: dict[str, Any] = {
            "Method": model_name,
            "Images": len(labeled_rows),
            "GT boxes": gt_count,
            "Prediction boxes": len(coco_predictions),
            **metrics,
        }
        results.append(result)

    baseline_map = results[0]["mAP"]
    for result in results:
        result["Delta mAP"] = result["mAP"] - baseline_map

    columns = [
        "Method",
        "mAP",
        "mAP50",
        "mAP75",
        "AR@100",
        "Delta mAP",
        "AR@1",
        "AR@10",
        "mAP_s",
        "mAP_m",
        "mAP_l",
        "AR_s",
        "AR_m",
        "AR_l",
        "Images",
        "GT boxes",
        "Prediction boxes",
    ]

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)

    print("\nSummary")
    header = (
        f"{'Method':<26}"
        f"{'mAP':>10}"
        f"{'mAP50':>10}"
        f"{'mAP75':>10}"
        f"{'AR@100':>10}"
        f"{'Delta':>10}"
    )
    print(header)
    print("-" * len(header))

    for result in results:
        print(
            f"{result['Method']:<26}"
            f"{result['mAP']:>10.4f}"
            f"{result['mAP50']:>10.4f}"
            f"{result['mAP75']:>10.4f}"
            f"{result['AR@100']:>10.4f}"
            f"{result['Delta mAP']:>10.4f}"
        )

    print(f"\nCSV written to: {csv_path}")
    print(
        "Evaluation subset: "
        f"{len(labeled_rows)} labeled images, {gt_count} GT objects."
    )


if __name__ == "__main__":
    main()
