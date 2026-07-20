from __future__ import annotations

import argparse
import json
import shutil
import tarfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import pyarrow as pa
import pyarrow.parquet as pq


def iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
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


def bbox_to_xyxy(box: Dict[str, Any]) -> Tuple[float, float, float, float]:
    x1 = float(box["top_left_x"])
    y1 = float(box["top_left_y"])
    x2 = x1 + float(box["width"])
    y2 = y1 + float(box["height"])
    # Hafnia output 這裡是 normalized 0~1 座標；clip 是避免極少數框超界
    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))
    x2 = max(0.0, min(1.0, x2))
    y2 = max(0.0, min(1.0, y2))
    return x1, y1, x2, y2


def clean_box(box: Dict[str, Any], source: str) -> Dict[str, Any] | None:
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


def classwise_nms(
    boxes: List[Dict[str, Any]],
    iou_thr: float,
    deim_weight: float,
    rfdetr_weight: float,
    max_per_image: int,
) -> List[Dict[str, Any]]:
    by_cls: Dict[int, List[Dict[str, Any]]] = {}
    for b in boxes:
        by_cls.setdefault(int(b["class_idx"]), []).append(b)

    kept_all: List[Dict[str, Any]] = []
    for cls_idx, cls_boxes in by_cls.items():
        def rank_score(b: Dict[str, Any]) -> float:
            w = deim_weight if b.get("_source") == "deim" else rfdetr_weight
            return float(b.get("confidence", 0.0)) * w

        cls_boxes.sort(key=rank_score, reverse=True)
        kept_xyxy: List[Tuple[float, float, float, float]] = []
        kept: List[Dict[str, Any]] = []

        for b in cls_boxes:
            cur = bbox_to_xyxy(b)
            if all(iou_xyxy(cur, prev) < iou_thr for prev in kept_xyxy):
                b = dict(b)
                b.pop("_source", None)
                kept.append(b)
                kept_xyxy.append(cur)

        kept_all.extend(kept)

    kept_all.sort(key=lambda b: float(b.get("confidence", 0.0)), reverse=True)
    if max_per_image > 0:
        kept_all = kept_all[:max_per_image]
    return kept_all

def classwise_wbf(
    boxes: List[Dict[str, Any]],
    iou_thr: float,
    deim_weight: float,
    rfdetr_weight: float,
    max_per_image: int,
) -> List[Dict[str, Any]]:
    by_cls: Dict[int, List[Dict[str, Any]]] = {}
    for b in boxes:
        by_cls.setdefault(int(b["class_idx"]), []).append(b)

    fused_all: List[Dict[str, Any]] = []

    for cls_idx, cls_boxes in by_cls.items():
        def model_weight(b: Dict[str, Any]) -> float:
            return deim_weight if b.get("_source") == "deim" else rfdetr_weight

        def rank_score(b: Dict[str, Any]) -> float:
            return float(b.get("confidence", 0.0)) * model_weight(b)

        cls_boxes.sort(key=rank_score, reverse=True)

        clusters: List[List[Dict[str, Any]]] = []
        cluster_boxes_xyxy: List[Tuple[float, float, float, float]] = []

        for b in cls_boxes:
            cur = bbox_to_xyxy(b)

            best_iou = 0.0
            best_idx = -1
            for i, cxyxy in enumerate(cluster_boxes_xyxy):
                val = iou_xyxy(cur, cxyxy)
                if val > best_iou:
                    best_iou = val
                    best_idx = i

            if best_idx >= 0 and best_iou >= iou_thr:
                clusters[best_idx].append(b)
                cluster_boxes_xyxy[best_idx] = weighted_cluster_box(
                    clusters[best_idx],
                    deim_weight=deim_weight,
                    rfdetr_weight=rfdetr_weight,
                )
            else:
                clusters.append([b])
                cluster_boxes_xyxy.append(cur)

        for cluster in clusters:
            fused_xyxy = weighted_cluster_box(
                cluster,
                deim_weight=deim_weight,
                rfdetr_weight=rfdetr_weight,
            )

            # 用 cluster 裡 rank_score 最高的 box 當模板，保留 class_name/class_idx 等欄位
            best_box = max(cluster, key=rank_score)
            out = dict(best_box)

            x1, y1, x2, y2 = fused_xyxy
            out["top_left_x"] = x1
            out["top_left_y"] = y1
            out["width"] = max(0.0, x2 - x1)
            out["height"] = max(0.0, y2 - y1)

            # 保守做法：confidence 保留 cluster 裡最高原始 confidence
            # 避免 WBF 平均後把好框分數拉低
            out["confidence"] = max(float(b.get("confidence", 0.0)) for b in cluster)

            out["ground_truth"] = False
            out["task_name"] = "object_detection/predictions"
            out.pop("_source", None)

            if out["width"] > 0 and out["height"] > 0:
                fused_all.append(out)

    fused_all.sort(key=lambda b: float(b.get("confidence", 0.0)), reverse=True)
    if max_per_image > 0:
        fused_all = fused_all[:max_per_image]

    return fused_all


def weighted_cluster_box(
    cluster: List[Dict[str, Any]],
    deim_weight: float,
    rfdetr_weight: float,
) -> Tuple[float, float, float, float]:
    total = 0.0
    sx1 = sy1 = sx2 = sy2 = 0.0

    for b in cluster:
        x1, y1, x2, y2 = bbox_to_xyxy(b)
        mw = deim_weight if b.get("_source") == "deim" else rfdetr_weight
        score = float(b.get("confidence", 0.0))
        w = max(1e-9, score * mw)

        sx1 += x1 * w
        sy1 += y1 * w
        sx2 += x2 * w
        sy2 += y2 * w
        total += w

    if total <= 0:
        return bbox_to_xyxy(cluster[0])

    x1 = max(0.0, min(1.0, sx1 / total))
    y1 = max(0.0, min(1.0, sy1 / total))
    x2 = max(0.0, min(1.0, sx2 / total))
    y2 = max(0.0, min(1.0, sy2 / total))

    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    return x1, y1, x2, y2


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser(description="Late fusion for Hafnia AI City annotations.jsonl outputs")
    parser.add_argument("--deim-jsonl", required=True, help="DEIMv2 output annotations.jsonl")
    parser.add_argument("--rfdetr-jsonl", required=True, help="RF-DETR output annotations.jsonl")
    parser.add_argument("--template-dir", required=True, help="DEIMv2 output folder with dataset_info/configuration/environment")
    parser.add_argument("--template-parquet", required=True, help="DEIMv2 output annotations.parquet, only used for schema")
    parser.add_argument("--out-dir", default="fusion_output")
    parser.add_argument("--conf-deim", type=float, default=0.05)
    parser.add_argument("--conf-rfdetr", type=float, default=0.08)
    parser.add_argument("--iou", type=float, default=0.55)
    parser.add_argument("--deim-weight", type=float, default=1.10)
    parser.add_argument("--rfdetr-weight", type=float, default=1.00)
    parser.add_argument("--max-per-image", type=int, default=200)
    parser.add_argument("--method", choices=["nms", "wbf"], default="nms")
    args = parser.parse_args()

    deim_jsonl = Path(args.deim_jsonl)
    rf_jsonl = Path(args.rfdetr_jsonl)
    template_dir = Path(args.template_dir)
    template_parquet = Path(args.template_parquet)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading parquet schema...")
    schema = pq.ParquetFile(template_parquet).schema_arrow

    fused_rows: List[Dict[str, Any]] = []
    out_jsonl_path = out_dir / "annotations.jsonl"

    total_deim = 0
    total_rf = 0
    total_fused = 0

    print("Fusing jsonl rows...")
    with out_jsonl_path.open("w", encoding="utf-8") as out_f:
        for idx, (drow, rrow) in enumerate(zip(read_jsonl(deim_jsonl), read_jsonl(rf_jsonl)), start=1):
            if int(drow["sample_index"]) != int(rrow["sample_index"]):
                raise ValueError(
                    f"sample_index mismatch at row {idx}: "
                    f"DEIM={drow['sample_index']}, RF={rrow['sample_index']}"
                )

            candidates: List[Dict[str, Any]] = []
            for b in drow.get("bboxes") or []:
                if float(b.get("confidence", 0.0)) >= args.conf_deim:
                    cb = clean_box(b, "deim")
                    if cb is not None:
                        candidates.append(cb)
                        total_deim += 1

            for b in rrow.get("bboxes") or []:
                if float(b.get("confidence", 0.0)) >= args.conf_rfdetr:
                    cb = clean_box(b, "rfdetr")
                    if cb is not None:
                        candidates.append(cb)
                        total_rf += 1

            if args.method == "wbf":
                fused_bboxes = classwise_wbf(
                    candidates,
                    iou_thr=args.iou,
                    deim_weight=args.deim_weight,
                    rfdetr_weight=args.rfdetr_weight,
                    max_per_image=args.max_per_image,
                )
            else:
                fused_bboxes = classwise_nms(
                    candidates,
                    iou_thr=args.iou,
                    deim_weight=args.deim_weight,
                    rfdetr_weight=args.rfdetr_weight,
                    max_per_image=args.max_per_image,
                )

            total_fused += len(fused_bboxes)

            out_row = dict(drow)  # 用 DEIMv2 的 row 當模板，只替換 bboxes
            out_row["bboxes"] = fused_bboxes
            fused_rows.append(out_row)
            out_f.write(json.dumps(out_row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")

            if idx % 1000 == 0:
                print(f"processed {idx} images")

    print("Writing annotations.parquet...")
    table = pa.Table.from_pylist(fused_rows, schema=schema)
    pq.write_table(table, out_dir / "annotations.parquet", compression="zstd")

    print("Copying metadata files...")
    for fname in ["dataset_info.json", "configuration.json", "environment.json"]:
        src = template_dir / fname
        if not src.exists():
            raise FileNotFoundError(f"Missing {src}")
        shutil.copy2(src, out_dir / fname)

    # 只改 configuration 的 project_name，方便辨識；評分主要看 annotations.*
    cfg_path = out_dir / "configuration.json"
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["project_name"] = f"AICITY_T6_FUSION_DEIMv2_RFDETR_{args.method.upper()}"
        cfg["fusion"] = {
            "method": args.method,
            "conf_deim": args.conf_deim,
            "conf_rfdetr": args.conf_rfdetr,
            "iou": args.iou,
            "deim_weight": args.deim_weight,
            "rfdetr_weight": args.rfdetr_weight,
            "max_per_image": args.max_per_image,
        }
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        print(f"Warning: failed to update configuration.json: {exc}")

    tar_path = out_dir.with_suffix(".tar.gz")
    print(f"Creating {tar_path}...")
    with tarfile.open(tar_path, "w:gz") as tar:
        for fname in ["annotations.parquet", "annotations.jsonl", "dataset_info.json", "configuration.json", "environment.json"]:
            tar.add(out_dir / fname, arcname=fname)

    print("\nDone")
    method_name = args.method.upper()
    print(f"DEIM boxes before fusion   : {total_deim:,}")
    print(f"RF-DETR boxes before fusion: {total_rf:,}")
    print(f"Fused boxes after {method_name}   : {total_fused:,}")
    print(f"Avg boxes/image         : {total_fused / max(1, len(fused_rows)):.2f}")
    print(f"Output folder           : {out_dir}")
    print(f"Submit file             : {tar_path}")


if __name__ == "__main__":
    main()
