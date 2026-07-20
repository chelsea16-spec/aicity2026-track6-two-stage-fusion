from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError as exc:
    raise ImportError("Install Pillow with: uv pip install pillow") from exc


Row = Dict[str, Any]
Box = Dict[str, Any]
XYXY = Tuple[float, float, float, float]
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def read_jsonl(path: Path) -> Iterable[Row]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def image_key(row: Row) -> str:
    if row.get("remote_path"):
        return Path(str(row["remote_path"])).name
    if row.get("file_path"):
        return Path(str(row["file_path"])).name
    if row.get("sample_index") is not None:
        return f"sample_index:{row['sample_index']}"
    raise ValueError("Row has no remote_path, file_path, or sample_index.")


def load_rows(path: Path) -> Dict[str, Row]:
    rows: Dict[str, Row] = {}
    for row in read_jsonl(path):
        key = image_key(row)
        if key in rows:
            raise ValueError(f"Duplicate image key in {path}: {key}")
        rows[key] = row
    return rows


def gt_boxes(row: Row) -> List[Box]:
    return [
        box
        for box in (row.get("bboxes") or [])
        if box.get("ground_truth") is True
        and box.get("task_name") == "object_detection"
    ]


def prediction_boxes(row: Row) -> List[Box]:
    return [
        box
        for box in (row.get("bboxes") or [])
        if box.get("ground_truth") is False
        and str(box.get("task_name", "")).endswith("/predictions")
    ]


def bbox_to_xyxy(box: Box) -> XYXY:
    x1 = float(box["top_left_x"])
    y1 = float(box["top_left_y"])
    x2 = x1 + float(box["width"])
    y2 = y1 + float(box["height"])

    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))
    x2 = max(0.0, min(1.0, x2))
    y2 = max(0.0, min(1.0, y2))

    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def iou_xyxy(a: XYXY, b: XYXY) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def area(box: Box) -> float:
    x1, y1, x2, y2 = bbox_to_xyxy(box)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def class_name(box: Box) -> str:
    return str(box.get("class_name", box.get("class_idx", "Object"))).split(".")[-1]


def best_match(
    target: Box,
    predictions: List[Box],
    confidence_threshold: float,
    same_class_only: bool,
) -> Tuple[Optional[Box], float]:
    target_xyxy = bbox_to_xyxy(target)
    target_class = int(target["class_idx"])

    best_box: Optional[Box] = None
    best_iou = 0.0

    for prediction in predictions:
        if float(prediction.get("confidence", 0.0)) < confidence_threshold:
            continue
        if same_class_only and int(prediction["class_idx"]) != target_class:
            continue

        value = iou_xyxy(target_xyxy, bbox_to_xyxy(prediction))
        if value > best_iou:
            best_iou = value
            best_box = prediction

    return best_box, best_iou


def build_image_index(data_dir: Path) -> Tuple[Dict[str, Path], Dict[str, Path]]:
    exact: Dict[str, Path] = {}
    hash_index: Dict[str, Path] = {}
    hash_pattern = re.compile(r"([0-9a-fA-F]{32})$")

    for path in data_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue

        exact.setdefault(path.name, path)
        match = hash_pattern.search(path.stem)
        if match:
            hash_index.setdefault(match.group(1).lower(), path)

    return exact, hash_index


def find_image(
    key: str,
    exact_index: Dict[str, Path],
    hash_index: Dict[str, Path],
) -> Path:
    if key in exact_index:
        return exact_index[key]

    stem = Path(key).stem.lower()
    if stem in hash_index:
        return hash_index[stem]

    for name, path in exact_index.items():
        if name.endswith(key) or stem in Path(name).stem.lower():
            return path

    raise FileNotFoundError(f"Image not found for: {key}")


def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
        if bold
        else Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def crop_bounds(
    target: Box,
    expansion: float = 6.0,
    minimum_fraction: float = 0.05,
) -> XYXY:
    x1, y1, x2, y2 = bbox_to_xyxy(target)
    width = max(x2 - x1, minimum_fraction)
    height = max(y2 - y1, minimum_fraction)
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0

    crop_width = min(1.0, width * expansion)
    crop_height = min(1.0, height * expansion)

    crop_x1 = max(0.0, center_x - crop_width / 2.0)
    crop_y1 = max(0.0, center_y - crop_height / 2.0)
    crop_x2 = min(1.0, center_x + crop_width / 2.0)
    crop_y2 = min(1.0, center_y + crop_height / 2.0)

    if crop_x2 - crop_x1 < crop_width:
        if crop_x1 == 0.0:
            crop_x2 = min(1.0, crop_width)
        else:
            crop_x1 = max(0.0, 1.0 - crop_width)

    if crop_y2 - crop_y1 < crop_height:
        if crop_y1 == 0.0:
            crop_y2 = min(1.0, crop_height)
        else:
            crop_y1 = max(0.0, 1.0 - crop_height)

    return crop_x1, crop_y1, crop_x2, crop_y2


def remap_box(box: Box, bounds: XYXY) -> Optional[Box]:
    crop_x1, crop_y1, crop_x2, crop_y2 = bounds
    crop_width = crop_x2 - crop_x1
    crop_height = crop_y2 - crop_y1
    if crop_width <= 0.0 or crop_height <= 0.0:
        return None

    x1, y1, x2, y2 = bbox_to_xyxy(box)
    if min(x2, crop_x2) <= max(x1, crop_x1):
        return None
    if min(y2, crop_y2) <= max(y1, crop_y1):
        return None

    output = dict(box)
    output["top_left_x"] = (x1 - crop_x1) / crop_width
    output["top_left_y"] = (y1 - crop_y1) / crop_height
    output["width"] = (x2 - x1) / crop_width
    output["height"] = (y2 - y1) / crop_height
    return output


def normalized_to_pixels(box: Box, width: int, height: int) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox_to_xyxy(box)
    return (
        int(round(x1 * width)),
        int(round(y1 * height)),
        int(round(x2 * width)),
        int(round(y2 * height)),
    )


def draw_text_box(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    background: Tuple[int, int, int],
) -> None:
    x, y = xy
    text_bbox = draw.textbbox((x, y), text, font=font)
    padding = 4
    draw.rectangle(
        (
            text_bbox[0] - padding,
            text_bbox[1] - padding,
            text_bbox[2] + padding,
            text_bbox[3] + padding,
        ),
        fill=background,
    )
    draw.text((x, y), text, font=font, fill=(255, 255, 255))


def render_target_panel(
    original_image: Image.Image,
    target: Box,
    prediction: Optional[Box],
    prediction_iou: float,
    title: str,
    hit_threshold: float,
    panel_width: int,
    show_gt_as_prediction: bool = False,
) -> Image.Image:
    bounds = crop_bounds(target)
    crop_x1, crop_y1, crop_x2, crop_y2 = bounds

    pixel_bounds = (
        int(round(crop_x1 * original_image.width)),
        int(round(crop_y1 * original_image.height)),
        int(round(crop_x2 * original_image.width)),
        int(round(crop_y2 * original_image.height)),
    )
    image = original_image.crop(pixel_bounds).convert("RGB")

    target_remapped = remap_box(target, bounds)
    if target_remapped is None:
        raise RuntimeError("Target box vanished during remapping.")

    prediction_remapped = remap_box(prediction, bounds) if prediction is not None else None

    target_height = round(image.height * panel_width / image.width)
    image = image.resize((panel_width, target_height), Image.Resampling.LANCZOS)

    draw = ImageDraw.Draw(image)
    line_width = max(4, panel_width // 220)
    label_font = load_font(max(16, panel_width // 52), bold=True)
    note_font = load_font(max(18, panel_width // 46), bold=True)

    target_coords = normalized_to_pixels(target_remapped, image.width, image.height)
    draw.rectangle(target_coords, outline=(255, 190, 0), width=line_width)

    if show_gt_as_prediction:
        draw_text_box(
            draw,
            (target_coords[0], max(4, target_coords[1] - label_font.size - 8)),
            f"GT: {class_name(target)}",
            label_font,
            (45, 150, 75),
        )
        status = "Ground truth target"
        status_color = (45, 150, 75)
    elif prediction_remapped is None:
        status = "MISS: no detection"
        status_color = (190, 45, 45)
    else:
        prediction_coords = normalized_to_pixels(
            prediction_remapped,
            image.width,
            image.height,
        )
        is_correct_class = int(prediction["class_idx"]) == int(target["class_idx"])
        is_hit = is_correct_class and prediction_iou >= hit_threshold

        if is_hit:
            box_color = (0, 185, 220)
            status = (
                f"HIT: {class_name(prediction)} "
                f"{float(prediction.get('confidence', 0.0)):.2f}, "
                f"IoU {prediction_iou:.2f}"
            )
            status_color = (0, 145, 175)
        elif is_correct_class:
            box_color = (220, 75, 40)
            status = (
                f"MISS: low IoU {prediction_iou:.2f}, "
                f"conf {float(prediction.get('confidence', 0.0)):.2f}"
            )
            status_color = (190, 70, 35)
        else:
            box_color = (200, 55, 150)
            status = (
                f"WRONG CLASS: {class_name(prediction)} "
                f"{float(prediction.get('confidence', 0.0)):.2f}, "
                f"IoU {prediction_iou:.2f}"
            )
            status_color = (170, 45, 125)

        draw.rectangle(prediction_coords, outline=box_color, width=line_width)
        draw_text_box(
            draw,
            (
                prediction_coords[0],
                max(4, prediction_coords[1] - label_font.size - 8),
            ),
            class_name(prediction),
            label_font,
            box_color,
        )

    header_height = max(60, panel_width // 13)
    footer_height = max(58, panel_width // 14)
    canvas = Image.new(
        "RGB",
        (panel_width, image.height + header_height + footer_height),
        (248, 248, 248),
    )
    canvas.paste(image, (0, header_height))

    canvas_draw = ImageDraw.Draw(canvas)
    title_font = load_font(max(22, panel_width // 36), bold=True)

    title_bbox = canvas_draw.textbbox((0, 0), title, font=title_font)
    title_x = max(8, (panel_width - (title_bbox[2] - title_bbox[0])) // 2)
    title_y = max(6, (header_height - (title_bbox[3] - title_bbox[1])) // 2)
    canvas_draw.text((title_x, title_y), title, font=title_font, fill=(25, 25, 25))

    status_bbox = canvas_draw.textbbox((0, 0), status, font=note_font)
    status_x = max(8, (panel_width - (status_bbox[2] - status_bbox[0])) // 2)
    status_y = header_height + image.height + max(
        6,
        (footer_height - (status_bbox[3] - status_bbox[1])) // 2,
    )
    canvas_draw.text(
        (status_x, status_y),
        status,
        font=note_font,
        fill=status_color,
    )

    return canvas


def make_grid(panels: List[Image.Image], columns: int = 3) -> Image.Image:
    cell_width = max(panel.width for panel in panels)
    cell_height = max(panel.height for panel in panels)
    rows = math.ceil(len(panels) / columns)

    grid = Image.new(
        "RGB",
        (cell_width * columns, cell_height * rows),
        (255, 255, 255),
    )

    for index, panel in enumerate(panels):
        row = index // columns
        column = index % columns
        x = column * cell_width + (cell_width - panel.width) // 2
        y = row * cell_height + (cell_height - panel.height) // 2
        grid.paste(panel, (x, y))

    return grid


def evaluate_target(
    target: Box,
    rows: Dict[str, Row],
    key: str,
    confidence_threshold: float,
) -> Dict[str, Any]:
    predictions = prediction_boxes(rows[key])
    same_box, same_iou = best_match(
        target,
        predictions,
        confidence_threshold,
        same_class_only=True,
    )
    any_box, any_iou = best_match(
        target,
        predictions,
        confidence_threshold,
        same_class_only=False,
    )
    return {
        "same_box": same_box,
        "same_iou": same_iou,
        "any_box": any_box,
        "any_iou": any_iou,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create clean qualitative figures for four single models and the "
            "1/2/3/4-source ablation progression."
        )
    )
    parser.add_argument("--dataset-path", required=True)

    parser.add_argument("--rfdetr-e3-jsonl", required=True)
    parser.add_argument("--rfdetr-e10-jsonl", required=True)
    parser.add_argument("--deim640-jsonl", required=True)
    parser.add_argument("--deim800-jsonl", required=True)

    parser.add_argument("--two-model-jsonl", required=True)
    parser.add_argument("--three-model-jsonl", required=True)
    parser.add_argument("--final-jsonl", required=True)

    parser.add_argument("--output-dir", default="outputs/clean_ablation_examples")
    parser.add_argument("--number-of-recovery-cases", type=int, default=5)
    parser.add_argument("--number-of-refine-cases", type=int, default=3)
    parser.add_argument("--confidence-threshold", type=float, default=0.25)
    parser.add_argument("--hit-iou", type=float, default=0.50)
    parser.add_argument(
        "--strict-miss-any-iou",
        type=float,
        default=0.30,
        help=(
            "For teacher recovery cases, the DEIM640 baseline must have no "
            "prediction of any class overlapping the GT above this IoU."
        ),
    )
    parser.add_argument("--small-area", type=float, default=0.0012)
    parser.add_argument("--min-refine-iou-gain", type=float, default=0.10)
    parser.add_argument("--panel-width", type=int, default=1400)
    args = parser.parse_args()

    dataset_path = Path(args.dataset_path).expanduser().resolve()
    gt_path = dataset_path / "annotations.jsonl"
    data_dir = dataset_path / "data"

    named_paths = {
        "RF-DETR e3": Path(args.rfdetr_e3_jsonl).expanduser().resolve(),
        "RF-DETR e10": Path(args.rfdetr_e10_jsonl).expanduser().resolve(),
        "DEIMv2 r640": Path(args.deim640_jsonl).expanduser().resolve(),
        "DEIMv2 r800": Path(args.deim800_jsonl).expanduser().resolve(),
        "Two-model WBF": Path(args.two_model_jsonl).expanduser().resolve(),
        "Three-model WBF": Path(args.three_model_jsonl).expanduser().resolve(),
        "Final method": Path(args.final_jsonl).expanduser().resolve(),
    }

    for path in [gt_path, *named_paths.values()]:
        if not path.exists():
            raise FileNotFoundError(path)
    if not data_dir.exists():
        raise FileNotFoundError(data_dir)

    gt_rows = load_rows(gt_path)
    rows_by_name = {
        name: load_rows(path)
        for name, path in named_paths.items()
    }

    common_keys = set(gt_rows)
    for rows in rows_by_name.values():
        common_keys &= set(rows)
    if not common_keys:
        raise RuntimeError("No common image keys across the input files.")

    recovery_candidates: List[Dict[str, Any]] = []
    refine_candidates: List[Dict[str, Any]] = []

    for key in sorted(common_keys):
        for target_index, target in enumerate(gt_boxes(gt_rows[key])):
            results = {
                name: evaluate_target(
                    target,
                    rows,
                    key,
                    args.confidence_threshold,
                )
                for name, rows in rows_by_name.items()
            }

            baseline = results["DEIMv2 r640"]
            three = results["Three-model WBF"]
            final = results["Final method"]

            strict_baseline_miss = baseline["any_iou"] < args.strict_miss_any_iou
            three_hit = three["same_iou"] >= args.hit_iou
            final_hit = final["same_iou"] >= args.hit_iou

            if strict_baseline_miss and three_hit and final_hit:
                final_conf = (
                    float(final["same_box"].get("confidence", 0.0))
                    if final["same_box"] is not None
                    else 0.0
                )
                score = (
                    0.55 * final["same_iou"]
                    + 0.35 * final_conf
                    + 0.10 * three["same_iou"]
                )
                recovery_candidates.append(
                    {
                        "key": key,
                        "target_index": target_index,
                        "target": target,
                        "results": results,
                        "score": score,
                    }
                )

            if area(target) <= args.small_area:
                three_iou = three["same_iou"]
                final_iou = final["same_iou"]
                gain = final_iou - three_iou
                if (
                    final_iou >= args.hit_iou
                    and gain >= args.min_refine_iou_gain
                ):
                    refine_candidates.append(
                        {
                            "key": key,
                            "target_index": target_index,
                            "target": target,
                            "results": results,
                            "gain": gain,
                            "score": gain + 0.20 * final_iou,
                        }
                    )

    recovery_candidates.sort(key=lambda item: item["score"], reverse=True)
    refine_candidates.sort(key=lambda item: item["score"], reverse=True)

    def select_unique(
        candidates: List[Dict[str, Any]],
        count: int,
    ) -> List[Dict[str, Any]]:
        selected: List[Dict[str, Any]] = []
        used_images = set()
        class_counts: Dict[int, int] = {}

        for item in candidates:
            key = item["key"]
            class_idx = int(item["target"]["class_idx"])
            if key in used_images:
                continue
            if class_counts.get(class_idx, 0) >= 2:
                continue

            selected.append(item)
            used_images.add(key)
            class_counts[class_idx] = class_counts.get(class_idx, 0) + 1

            if len(selected) >= count:
                break

        return selected

    selected_recovery = select_unique(
        recovery_candidates,
        args.number_of_recovery_cases,
    )
    selected_refine = select_unique(
        refine_candidates,
        args.number_of_refine_cases,
    )

    if not selected_recovery:
        raise RuntimeError(
            "No strict recovery cases found. Try increasing "
            "--strict-miss-any-iou to 0.40 or lowering "
            "--confidence-threshold to 0.15."
        )

    output_dir = Path(args.output_dir).expanduser().resolve()
    recovery_dir = output_dir / "strict_recovery"
    refine_dir = output_dir / "refinement"
    recovery_dir.mkdir(parents=True, exist_ok=True)
    refine_dir.mkdir(parents=True, exist_ok=True)

    exact_index, hash_index = build_image_index(data_dir)
    csv_rows: List[Dict[str, Any]] = []

    single_names = [
        "RF-DETR e3",
        "DEIMv2 r640",
        "DEIMv2 r800",
        "RF-DETR e10",
    ]
    progression_names = [
        "DEIMv2 r640",
        "Two-model WBF",
        "Three-model WBF",
        "Final method",
    ]

    for case_number, item in enumerate(selected_recovery, start=1):
        key = item["key"]
        target = item["target"]
        results = item["results"]
        image_path = find_image(key, exact_index, hash_index)
        image = Image.open(image_path).convert("RGB")

        target_slug = re.sub(
            r"[^a-zA-Z0-9_-]+",
            "_",
            class_name(target).lower(),
        ).strip("_")
        case_dir = recovery_dir / f"case_{case_number:02d}_{target_slug}"
        single_model_dir = case_dir / "single_models"
        case_dir.mkdir(parents=True, exist_ok=True)
        single_model_dir.mkdir(parents=True, exist_ok=True)

        # Save Ground Truth as one standalone image.
        ground_truth_panel = render_target_panel(
            original_image=image,
            target=target,
            prediction=None,
            prediction_iou=1.0,
            title="Ground Truth",
            hit_threshold=args.hit_iou,
            panel_width=args.panel_width,
            show_gt_as_prediction=True,
        )
        ground_truth_path = case_dir / "00_ground_truth.png"
        ground_truth_panel.save(ground_truth_path)

        # Save the progressive ablation stages as separate images.
        progression_paths: Dict[str, str] = {}
        progression_file_names = {
            "DEIMv2 r640": "01_deimv2_r640.png",
            "Two-model WBF": "02_two_model_wbf.png",
            "Three-model WBF": "03_three_model_wbf.png",
            "Final method": "04_final_method.png",
        }

        for name in progression_names:
            result = results[name]

            # Prefer the correct-class match. If none exists, show the most
            # overlapping prediction of any class so the failure remains visible.
            prediction = result["same_box"] or result["any_box"]
            prediction_iou = (
                result["same_iou"]
                if result["same_box"] is not None
                else result["any_iou"]
            )

            panel = render_target_panel(
                original_image=image,
                target=target,
                prediction=prediction,
                prediction_iou=prediction_iou,
                title=name,
                hit_threshold=args.hit_iou,
                panel_width=args.panel_width,
            )
            panel_path = case_dir / progression_file_names[name]
            panel.save(panel_path)
            progression_paths[name] = str(panel_path)

        # Save the four single-model predictions as separate images.
        single_model_paths: Dict[str, str] = {}
        single_file_names = {
            "RF-DETR e3": "01_rfdetr_e3.png",
            "DEIMv2 r640": "02_deimv2_r640.png",
            "DEIMv2 r800": "03_deimv2_r800.png",
            "RF-DETR e10": "04_rfdetr_e10.png",
        }

        for name in single_names:
            result = results[name]
            prediction = result["any_box"]
            prediction_iou = result["any_iou"]

            panel = render_target_panel(
                original_image=image,
                target=target,
                prediction=prediction,
                prediction_iou=prediction_iou,
                title=name,
                hit_threshold=args.hit_iou,
                panel_width=args.panel_width,
            )
            panel_path = single_model_dir / single_file_names[name]
            panel.save(panel_path)
            single_model_paths[name] = str(panel_path)

        row: Dict[str, Any] = {
            "case": case_number,
            "image_key": key,
            "image_path": str(image_path),
            "target_class": class_name(target),
            "target_area": area(target),
            "case_folder": str(case_dir),
            "ground_truth_image": str(ground_truth_path),
            "deimv2_r640_image": progression_paths["DEIMv2 r640"],
            "two_model_wbf_image": progression_paths["Two-model WBF"],
            "three_model_wbf_image": progression_paths["Three-model WBF"],
            "final_method_image": progression_paths["Final method"],
            "single_rfdetr_e3_image": single_model_paths["RF-DETR e3"],
            "single_deimv2_r800_image": single_model_paths["DEIMv2 r800"],
            "single_rfdetr_e10_image": single_model_paths["RF-DETR e10"],
        }
        for name, result in results.items():
            prefix = name.lower().replace(" ", "_").replace("-", "_")
            row[f"{prefix}_same_class_iou"] = result["same_iou"]
            row[f"{prefix}_any_class_iou"] = result["any_iou"]
        csv_rows.append(row)

        print(
            f"Recovery {case_number}: {class_name(target)} | "
            f"saved standalone images to {case_dir}"
        )

    for case_number, item in enumerate(selected_refine, start=1):
        key = item["key"]
        target = item["target"]
        results = item["results"]
        image_path = find_image(key, exact_index, hash_index)
        image = Image.open(image_path).convert("RGB")

        target_slug = re.sub(
            r"[^a-zA-Z0-9_-]+",
            "_",
            class_name(target).lower(),
        ).strip("_")
        case_dir = refine_dir / f"refine_{case_number:02d}_{target_slug}"
        case_dir.mkdir(parents=True, exist_ok=True)

        panels_to_save = [
            (
                "00_ground_truth.png",
                render_target_panel(
                    original_image=image,
                    target=target,
                    prediction=None,
                    prediction_iou=1.0,
                    title="Ground Truth",
                    hit_threshold=args.hit_iou,
                    panel_width=args.panel_width,
                    show_gt_as_prediction=True,
                ),
            ),
            (
                "01_three_model_wbf.png",
                render_target_panel(
                    original_image=image,
                    target=target,
                    prediction=results["Three-model WBF"]["same_box"],
                    prediction_iou=results["Three-model WBF"]["same_iou"],
                    title="Three-model WBF",
                    hit_threshold=args.hit_iou,
                    panel_width=args.panel_width,
                ),
            ),
            (
                "02_final_small_object_refine.png",
                render_target_panel(
                    original_image=image,
                    target=target,
                    prediction=results["Final method"]["same_box"],
                    prediction_iou=results["Final method"]["same_iou"],
                    title="Final + Small-object Refine",
                    hit_threshold=args.hit_iou,
                    panel_width=args.panel_width,
                ),
            ),
        ]

        for file_name, panel in panels_to_save:
            panel.save(case_dir / file_name)

        print(
            f"Refine {case_number}: {class_name(target)} | "
            f"IoU {results['Three-model WBF']['same_iou']:.3f} -> "
            f"{results['Final method']['same_iou']:.3f} | "
            f"saved standalone images to {case_dir}"
        )

    csv_path = output_dir / "strict_recovery_cases.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print("\nDone")
    print(f"Strict recovery candidates: {len(recovery_candidates)}")
    print(f"Selected recovery cases   : {len(selected_recovery)}")
    print(f"Refinement candidates     : {len(refine_candidates)}")
    print(f"Selected refinement cases : {len(selected_refine)}")
    print(f"Output directory          : {output_dir}")


if __name__ == "__main__":
    main()
