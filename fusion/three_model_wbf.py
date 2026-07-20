from __future__ import annotations

import argparse
import json
import shutil
import tarfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

Box = Dict[str, Any]
XYXY = Tuple[float, float, float, float]


def iou_xyxy(a: XYXY, b: XYXY) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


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


def xyxy_area(box: XYXY) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def clean_box(box: Box, source: str) -> Optional[Box]:
    x1, y1, x2, y2 = bbox_to_xyxy(box)
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return None
    out = dict(box)
    out["top_left_x"] = x1
    out["top_left_y"] = y1
    out["width"] = w
    out["height"] = h
    out["ground_truth"] = False
    out["task_name"] = "object_detection/predictions"
    out["_source"] = source
    return out


def size_bucket(area: float, small_area: float, medium_area: float) -> str:
    if area <= small_area:
        return "small"
    if area <= medium_area:
        return "medium"
    return "large"


def source_weight(
    source: str,
    area: float,
    weights: Dict[str, Dict[str, float]],
    small_area: float,
    medium_area: float,
) -> float:
    bucket = size_bucket(area, small_area, medium_area)
    return float(weights.get(bucket, {}).get(source, 1.0))


def box_weight(
    box: Box,
    weights: Dict[str, Dict[str, float]],
    small_area: float,
    medium_area: float,
) -> float:
    area = xyxy_area(bbox_to_xyxy(box))
    return source_weight(str(box.get("_source", "")), area, weights, small_area, medium_area)


def rank_score(
    box: Box,
    weights: Dict[str, Dict[str, float]],
    small_area: float,
    medium_area: float,
) -> float:
    return float(box.get("confidence", 0.0)) * box_weight(box, weights, small_area, medium_area)


def best_per_source(
    cluster: List[Box],
    weights: Dict[str, Dict[str, float]],
    small_area: float,
    medium_area: float,
) -> List[Box]:
    """Keep only the strongest box from each source in one cluster.

    This prevents one model from contributing multiple near-duplicate boxes and
    overpowering the other models in coordinate and confidence fusion.
    """
    selected: Dict[str, Box] = {}
    for box in cluster:
        source = str(box.get("_source", ""))
        old = selected.get(source)
        if old is None or rank_score(box, weights, small_area, medium_area) > rank_score(
            old, weights, small_area, medium_area
        ):
            selected[source] = box
    return list(selected.values())


def weighted_cluster_box(
    cluster: List[Box],
    weights: Dict[str, Dict[str, float]],
    small_area: float,
    medium_area: float,
) -> XYXY:
    unique = best_per_source(cluster, weights, small_area, medium_area)
    total = 0.0
    sx1 = sy1 = sx2 = sy2 = 0.0

    for box in unique:
        x1, y1, x2, y2 = bbox_to_xyxy(box)
        confidence = float(box.get("confidence", 0.0))
        weight = max(1e-9, confidence * box_weight(box, weights, small_area, medium_area))
        sx1 += x1 * weight
        sy1 += y1 * weight
        sx2 += x2 * weight
        sy2 += y2 * weight
        total += weight

    if total <= 0:
        return bbox_to_xyxy(unique[0])

    x1 = max(0.0, min(1.0, sx1 / total))
    y1 = max(0.0, min(1.0, sy1 / total))
    x2 = max(0.0, min(1.0, sx2 / total))
    y2 = max(0.0, min(1.0, sy2 / total))
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


def pair_iou_threshold(
    current: XYXY,
    reference: XYXY,
    small_area: float,
    medium_area: float,
    iou_small: float,
    iou_medium: float,
    iou_large: float,
) -> float:
    # Use the smaller box to select the threshold. Small objects are highly
    # sensitive to a few pixels of displacement, so they need a lower threshold.
    area = min(xyxy_area(current), xyxy_area(reference))
    bucket = size_bucket(area, small_area, medium_area)
    if bucket == "small":
        return iou_small
    if bucket == "medium":
        return iou_medium
    return iou_large


def add_box_to_clusters(
    box: Box,
    clusters: List[List[Box]],
    cluster_boxes: List[XYXY],
    weights: Dict[str, Dict[str, float]],
    small_area: float,
    medium_area: float,
    iou_small: float,
    iou_medium: float,
    iou_large: float,
    allow_create: bool,
) -> None:
    current = bbox_to_xyxy(box)
    best_iou = -1.0
    best_index = -1

    for index, reference in enumerate(cluster_boxes):
        threshold = pair_iou_threshold(
            current,
            reference,
            small_area,
            medium_area,
            iou_small,
            iou_medium,
            iou_large,
        )
        value = iou_xyxy(current, reference)
        if value >= threshold and value > best_iou:
            best_iou = value
            best_index = index

    if best_index >= 0:
        clusters[best_index].append(box)
        cluster_boxes[best_index] = weighted_cluster_box(
            clusters[best_index], weights, small_area, medium_area
        )
    elif allow_create:
        clusters.append([box])
        cluster_boxes.append(current)


def fused_confidence(
    cluster: List[Box],
    fused_box: XYXY,
    all_sources: Set[str],
    weights: Dict[str, Dict[str, float]],
    small_area: float,
    medium_area: float,
    score_mode: str,
    singleton_penalty: float,
    consensus_mix: float,
) -> float:
    unique = best_per_source(cluster, weights, small_area, medium_area)
    area = xyxy_area(fused_box)
    bucket = size_bucket(area, small_area, medium_area)

    confidences = [float(box.get("confidence", 0.0)) for box in unique]
    weighted_sum = 0.0
    present_weight = 0.0
    for box in unique:
        source = str(box.get("_source", ""))
        weight = float(weights[bucket].get(source, 1.0))
        weighted_sum += float(box.get("confidence", 0.0)) * weight
        present_weight += weight

    weighted_mean = weighted_sum / max(present_weight, 1e-9)
    max_confidence = max(confidences)

    if score_mode == "max":
        return max_confidence
    if score_mode == "avg":
        return weighted_mean

    # Consensus mode: retain the strong model score, but move clusters confirmed
    # by multiple models upward in the ranking and softly penalize singletons.
    total_weight = sum(float(weights[bucket].get(source, 1.0)) for source in all_sources)
    coverage = min(1.0, present_weight / max(total_weight, 1e-9))
    base = consensus_mix * max_confidence + (1.0 - consensus_mix) * weighted_mean
    agreement_factor = singleton_penalty + (1.0 - singleton_penalty) * coverage
    return max(0.0, min(1.0, base * agreement_factor))


def classwise_wbf(
    boxes: List[Box],
    weights: Dict[str, Dict[str, float]],
    all_sources: Set[str],
    create_sources: Set[str],
    max_per_image: int,
    small_area: float,
    medium_area: float,
    iou_small: float,
    iou_medium: float,
    iou_large: float,
    score_mode: str,
    singleton_penalty: float,
    consensus_mix: float,
) -> Tuple[List[Box], Dict[int, int]]:
    by_class: Dict[int, List[Box]] = {}
    for box in boxes:
        by_class.setdefault(int(box["class_idx"]), []).append(box)

    fused_all: List[Box] = []
    agreement_histogram = {1: 0, 2: 0, 3: 0}

    for class_boxes in by_class.values():
        creators = [box for box in class_boxes if str(box.get("_source", "")) in create_sources]
        helpers = [box for box in class_boxes if str(box.get("_source", "")) not in create_sources]
        creators.sort(
            key=lambda box: rank_score(box, weights, small_area, medium_area), reverse=True
        )
        helpers.sort(
            key=lambda box: rank_score(box, weights, small_area, medium_area), reverse=True
        )

        clusters: List[List[Box]] = []
        cluster_boxes: List[XYXY] = []

        for box in creators:
            add_box_to_clusters(
                box,
                clusters,
                cluster_boxes,
                weights,
                small_area,
                medium_area,
                iou_small,
                iou_medium,
                iou_large,
                allow_create=True,
            )
        for box in helpers:
            add_box_to_clusters(
                box,
                clusters,
                cluster_boxes,
                weights,
                small_area,
                medium_area,
                iou_small,
                iou_medium,
                iou_large,
                allow_create=False,
            )

        for cluster in clusters:
            unique = best_per_source(cluster, weights, small_area, medium_area)
            fused_box = weighted_cluster_box(unique, weights, small_area, medium_area)
            best_box = max(
                unique,
                key=lambda box: rank_score(box, weights, small_area, medium_area),
            )
            out = dict(best_box)
            x1, y1, x2, y2 = fused_box
            out["top_left_x"] = x1
            out["top_left_y"] = y1
            out["width"] = max(0.0, x2 - x1)
            out["height"] = max(0.0, y2 - y1)
            out["confidence"] = fused_confidence(
                unique,
                fused_box,
                all_sources,
                weights,
                small_area,
                medium_area,
                score_mode,
                singleton_penalty,
                consensus_mix,
            )
            out["ground_truth"] = False
            out["task_name"] = "object_detection/predictions"
            out.pop("_source", None)

            source_count = min(3, len({str(box.get("_source", "")) for box in unique}))
            agreement_histogram[source_count] += 1
            if out["width"] > 0 and out["height"] > 0:
                fused_all.append(out)

    fused_all.sort(key=lambda box: float(box.get("confidence", 0.0)), reverse=True)
    if max_per_image > 0:
        fused_all = fused_all[:max_per_image]
    return fused_all, agreement_histogram


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Three-model size-aware, consensus-aware WBF for Hafnia outputs"
    )
    parser.add_argument("--deim-jsonl", required=True)
    parser.add_argument("--rfdetr-jsonl", required=True)
    parser.add_argument("--extra-jsonl", default=None)
    parser.add_argument("--extra-source", default="extra")
    parser.add_argument("--template-dir", required=True)
    parser.add_argument("--template-parquet", required=True)
    parser.add_argument("--out-dir", default="fusion_output_v2")

    parser.add_argument("--conf-deim", type=float, default=0.04)
    parser.add_argument("--conf-rfdetr", type=float, default=0.05)
    parser.add_argument("--conf-extra", type=float, default=0.08)
    parser.add_argument("--max-per-image", type=int, default=300)

    parser.add_argument("--small-area", type=float, default=0.0012)
    parser.add_argument("--medium-area", type=float, default=0.0100)
    parser.add_argument("--iou-small", type=float, default=0.45)
    parser.add_argument("--iou-medium", type=float, default=0.52)
    parser.add_argument("--iou-large", type=float, default=0.58)

    # Default weights follow the supplied leaderboard metrics:
    # RF-DETR and DEIM800 are stronger on small objects; DEIM640 is stronger on large.
    parser.add_argument("--deim-weight-small", type=float, default=0.70)
    parser.add_argument("--rfdetr-weight-small", type=float, default=1.30)
    parser.add_argument("--extra-weight-small", type=float, default=1.10)
    parser.add_argument("--deim-weight-medium", type=float, default=1.00)
    parser.add_argument("--rfdetr-weight-medium", type=float, default=1.10)
    parser.add_argument("--extra-weight-medium", type=float, default=0.90)
    parser.add_argument("--deim-weight-large", type=float, default=1.25)
    parser.add_argument("--rfdetr-weight-large", type=float, default=0.85)
    parser.add_argument("--extra-weight-large", type=float, default=0.60)

    parser.add_argument("--score-mode", choices=["max", "avg", "consensus"], default="consensus")
    parser.add_argument("--singleton-penalty", type=float, default=0.72)
    parser.add_argument("--consensus-mix", type=float, default=0.65)
    parser.add_argument("--extra-can-create", action="store_true")
    parser.add_argument("--rf-helper-only", action="store_true")
    args = parser.parse_args()

    deim_jsonl = Path(args.deim_jsonl)
    rfdetr_jsonl = Path(args.rfdetr_jsonl)
    extra_jsonl = Path(args.extra_jsonl) if args.extra_jsonl else None
    template_dir = Path(args.template_dir)
    template_parquet = Path(args.template_parquet)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    weights = {
        "small": {
            "deim": args.deim_weight_small,
            "rfdetr": args.rfdetr_weight_small,
            args.extra_source: args.extra_weight_small,
        },
        "medium": {
            "deim": args.deim_weight_medium,
            "rfdetr": args.rfdetr_weight_medium,
            args.extra_source: args.extra_weight_medium,
        },
        "large": {
            "deim": args.deim_weight_large,
            "rfdetr": args.rfdetr_weight_large,
            args.extra_source: args.extra_weight_large,
        },
    }
    all_sources = {"deim", "rfdetr"}
    if extra_jsonl is not None:
        all_sources.add(args.extra_source)

    create_sources = {"deim"}
    if not args.rf_helper_only:
        create_sources.add("rfdetr")
    if args.extra_can_create and extra_jsonl is not None:
        create_sources.add(args.extra_source)

    schema = pq.ParquetFile(template_parquet).schema_arrow
    fused_rows: List[Dict[str, Any]] = []
    output_jsonl = out_dir / "annotations.jsonl"

    totals = {"deim": 0, "rfdetr": 0, args.extra_source: 0, "fused": 0}
    agreement_total = {1: 0, 2: 0, 3: 0}

    deim_iter = read_jsonl(deim_jsonl)
    rfdetr_iter = read_jsonl(rfdetr_jsonl)
    extra_iter = read_jsonl(extra_jsonl) if extra_jsonl is not None else None

    with output_jsonl.open("w", encoding="utf-8") as output_file:
        for index, (deim_row, rf_row) in enumerate(zip(deim_iter, rfdetr_iter), start=1):
            extra_row = next(extra_iter) if extra_iter is not None else None
            sample_index = int(deim_row["sample_index"])
            if sample_index != int(rf_row["sample_index"]):
                raise ValueError(f"sample_index mismatch at row {index}")
            if extra_row is not None and sample_index != int(extra_row["sample_index"]):
                raise ValueError(f"extra sample_index mismatch at row {index}")

            candidates: List[Box] = []
            for box in deim_row.get("bboxes") or []:
                if float(box.get("confidence", 0.0)) >= args.conf_deim:
                    cleaned = clean_box(box, "deim")
                    if cleaned is not None:
                        candidates.append(cleaned)
                        totals["deim"] += 1
            for box in rf_row.get("bboxes") or []:
                if float(box.get("confidence", 0.0)) >= args.conf_rfdetr:
                    cleaned = clean_box(box, "rfdetr")
                    if cleaned is not None:
                        candidates.append(cleaned)
                        totals["rfdetr"] += 1
            if extra_row is not None:
                for box in extra_row.get("bboxes") or []:
                    if float(box.get("confidence", 0.0)) >= args.conf_extra:
                        cleaned = clean_box(box, args.extra_source)
                        if cleaned is not None:
                            candidates.append(cleaned)
                            totals[args.extra_source] += 1

            fused, histogram = classwise_wbf(
                candidates,
                weights,
                all_sources,
                create_sources,
                args.max_per_image,
                args.small_area,
                args.medium_area,
                args.iou_small,
                args.iou_medium,
                args.iou_large,
                args.score_mode,
                args.singleton_penalty,
                args.consensus_mix,
            )
            totals["fused"] += len(fused)
            for count in agreement_total:
                agreement_total[count] += histogram[count]

            output_row = dict(deim_row)
            output_row["bboxes"] = fused
            fused_rows.append(output_row)
            output_file.write(
                json.dumps(output_row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                + "\n"
            )
            if index % 1000 == 0:
                print(f"processed {index} images")

    table = pa.Table.from_pylist(fused_rows, schema=schema)
    pq.write_table(table, out_dir / "annotations.parquet", compression="zstd")

    for filename in ["dataset_info.json", "configuration.json", "environment.json"]:
        source = template_dir / filename
        if not source.exists():
            raise FileNotFoundError(f"Missing {source}")
        shutil.copy2(source, out_dir / filename)

    configuration_path = out_dir / "configuration.json"
    try:
        configuration = json.loads(configuration_path.read_text(encoding="utf-8"))
        configuration["project_name"] = "AICITY_T6_3MODEL_SIZE_CONSENSUS_WBF"
        configuration["fusion_v2"] = {
            "thresholds": {
                "deim": args.conf_deim,
                "rfdetr": args.conf_rfdetr,
                args.extra_source: args.conf_extra if extra_jsonl is not None else None,
            },
            "areas": {"small": args.small_area, "medium": args.medium_area},
            "ious": {
                "small": args.iou_small,
                "medium": args.iou_medium,
                "large": args.iou_large,
            },
            "weights": weights,
            "score_mode": args.score_mode,
            "singleton_penalty": args.singleton_penalty,
            "consensus_mix": args.consensus_mix,
            "create_sources": sorted(create_sources),
            "max_per_image": args.max_per_image,
        }
        configuration_path.write_text(
            json.dumps(configuration, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception as exception:
        print(f"Warning: failed to update configuration.json: {exception}")

    archive_path = out_dir.with_suffix(".tar.gz")
    with tarfile.open(archive_path, "w:gz") as archive:
        for filename in [
            "annotations.parquet",
            "annotations.jsonl",
            "dataset_info.json",
            "configuration.json",
            "environment.json",
        ]:
            archive.add(out_dir / filename, arcname=filename)

    image_count = max(1, len(fused_rows))
    print("\nDone")
    print(f"DEIM boxes      : {totals['deim']:,}")
    print(f"RF-DETR boxes   : {totals['rfdetr']:,}")
    if extra_jsonl is not None:
        print(f"{args.extra_source} boxes: {totals[args.extra_source]:,}")
    print(f"Fused boxes     : {totals['fused']:,}")
    print(f"Boxes/image     : {totals['fused'] / image_count:.2f}")
    print(f"1-source groups : {agreement_total[1]:,}")
    print(f"2-source groups : {agreement_total[2]:,}")
    print(f"3-source groups : {agreement_total[3]:,}")
    print(f"Submit file     : {archive_path}")


if __name__ == "__main__":
    main()
