"""Comprehensive ALPR Benchmarking, Ablation Study, and Figure Generation Script.

Evaluates the ALPR pipeline on:
  1. Multi-Region Benchmark Suite (60 images across US, EU, UK, GCC & 7 degradation conditions)
     with a 4-stage Ablation Study, Per-Character Confusion Matrix, and Latency Profiling.
  2. Real-World Kaggle 'Car License Plate Detection' Dataset (433 images, PASCAL VOC XML)
     measuring classical OpenCV localization IoU & Recall + verified real-photo OCR accuracy.

Saves all quantitative results to `results/` and publication-grade figures to `results/figures/`.
"""

import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# Ensure project root is importable
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpr import (
    ALPRConfig,
    ALPRPipeline,
    PlateDetector,
    build_pipeline_summary_board,
    compute_iou,
    draw_detection_overlay,
)


def levenshtein_align(gt: str, pred: str) -> Tuple[int, List[Tuple[str, str]]]:
    """
    Compute Levenshtein edit distance and aligned (gt_char, pred_char) pairs
    for character-level confusion analysis ('_' denotes deletion or insertion).
    """
    n, m = len(gt), len(pred)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if gt[i - 1] == pred[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,        # deletion
                dp[i][j - 1] + 1,        # insertion
                dp[i - 1][j - 1] + cost, # substitution/match
            )

    # Backtrack alignment
    pairs: List[Tuple[str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if gt[i - 1] == pred[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                pairs.append((gt[i - 1], pred[j - 1]))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            pairs.append((gt[i - 1], "_"))
            i -= 1
        else:
            pairs.append(("_", pred[j - 1]))
            j -= 1
    pairs.reverse()
    return dp[n][m], pairs


def compute_cer(gt: str, pred: str) -> float:
    if not gt:
        return 0.0 if not pred else 1.0
    dist, _ = levenshtein_align(gt, pred)
    return float(dist / len(gt))


def evaluate_regional_suite(
    sample_dir: Path,
    results_dir: Path,
) -> Dict:
    """Run full pipeline + 4-stage ablation on the 60-image multi-region benchmark."""
    gt_data = json.load(open(sample_dir / "ground_truth.json", encoding="utf-8"))
    records = gt_data["records"]

    ablation_configs = [
        (
            "1. Baseline (Raw + Tesseract)",
            ALPRConfig(
                region="AUTO",
                enable_preprocessing=False,
                enable_deskew=False,
                enable_segmentation=False,
                enable_postprocessing=False,
                use_segmented_char_fusion=False,
                strip_eu_blue_band=False,
            ),
        ),
        (
            "2. + Denoise & CLAHE",
            ALPRConfig(
                region="AUTO",
                enable_preprocessing=True,
                enable_deskew=False,
                enable_segmentation=False,
                enable_postprocessing=False,
                use_segmented_char_fusion=False,
                strip_eu_blue_band=True,
            ),
        ),
        (
            "3. + Perspective & Skew Fix",
            ALPRConfig(
                region="AUTO",
                enable_preprocessing=True,
                enable_deskew=True,
                enable_segmentation=False,
                enable_postprocessing=False,
                use_segmented_char_fusion=False,
                strip_eu_blue_band=True,
            ),
        ),
        (
            "4. Full Pipeline (+Seg & Post)",
            ALPRConfig(
                region="AUTO",
                enable_preprocessing=True,
                enable_deskew=True,
                enable_segmentation=True,
                enable_postprocessing=True,
                use_segmented_char_fusion=True,
                strip_eu_blue_band=True,
            ),
        ),
    ]

    ablation_rows = []
    full_per_image = []
    confusion_pairs: List[Tuple[str, str]] = []
    stage_timings_accum = defaultdict(list)

    annotated_dir = results_dir / "annotated_samples"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    for variant_name, cfg in ablation_configs:
        is_full = variant_name.startswith("4.")
        pipeline = ALPRPipeline(cfg)

        total_edits = 0
        total_chars = 0
        exact_matches = 0
        ious = []
        det_hits_50 = 0
        latencies = []

        print(f"Running ablation variant: {variant_name} ({len(records)} images)...")
        for rec in records:
            img_path = sample_dir / rec["filename"]
            img = cv2.imread(str(img_path))
            gt_text = rec["plate_text"]
            gt_box = tuple(rec["bbox_xywh"])

            res = pipeline.process_image(img)
            best = res.best_plate
            pred_text = best.plate_text if best else ""
            pred_box = best.bbox if best else (0, 0, 0, 0)

            iou = compute_iou(pred_box, gt_box) if best else 0.0
            ious.append(iou)
            if iou >= 0.50:
                det_hits_50 += 1

            dist, pairs = levenshtein_align(gt_text, pred_text)
            cer = dist / float(len(gt_text))
            exact = int(pred_text == gt_text)
            exact_matches += exact
            total_edits += dist
            total_chars += len(gt_text)
            latencies.append(res.timings_ms["total_ms"])

            if is_full:
                confusion_pairs.extend(pairs)
                for k, v in res.timings_ms.items():
                    stage_timings_accum[k].append(v)

                full_per_image.append({
                    "id": rec["id"],
                    "filename": rec["filename"],
                    "region": rec["region"],
                    "condition": rec["condition"],
                    "ground_truth": gt_text,
                    "predicted": pred_text,
                    "raw_ocr": best.raw_text if best else "",
                    "exact_match": exact,
                    "cer": round(cer, 4),
                    "char_accuracy_pct": round(max(0.0, 1.0 - cer) * 100.0, 2),
                    "iou": round(iou, 4),
                    "ocr_confidence": best.ocr_confidence if best else 0.0,
                    "skew_angle_deg": best.skew_angle_deg if best else 0.0,
                    "num_segments": best.num_segments if best else 0,
                    "pathway": best.pathway if best else "",
                    "ocr_method": best.ocr_method if best else "",
                    "total_ms": res.timings_ms["total_ms"],
                })

                # Save visual boards for representative samples + all failures
                if rec["id"] in (1, 4, 16, 19, 31, 34, 46, 52, 58) or not exact:
                    board = build_pipeline_summary_board(img, res, ground_truth=gt_text)
                    cv2.imwrite(str(annotated_dir / f"board_{rec['filename'].replace('.jpg', '.png')}"), board)

        overall_cer = total_edits / float(max(total_chars, 1))
        cra = max(0.0, 1.0 - overall_cer) * 100.0
        pma = (exact_matches / float(len(records))) * 100.0
        det_recall_50 = (det_hits_50 / float(len(records))) * 100.0

        ablation_rows.append({
            "variant": variant_name,
            "num_images": len(records),
            "detection_recall_50_pct": round(det_recall_50, 2),
            "mean_iou": round(float(np.mean(ious)), 4),
            "char_accuracy_pct": round(cra, 2),
            "cer_pct": round(overall_cer * 100.0, 2),
            "exact_plate_match_pct": round(pma, 2),
            "mean_latency_ms": round(float(np.mean(latencies)), 1),
        })
        print(
            f"   -> Det@0.5: {det_recall_50:.1f}% | CRA: {cra:.1f}% | "
            f"Exact Match: {pma:.1f}% | Latency: {np.mean(latencies):.1f} ms"
        )

    # Breakdown by region and condition for full pipeline
    by_region = {}
    for reg in ("US", "EU", "UK", "GCC"):
        sub = [r for r in full_per_image if r["region"] == reg]
        by_region[reg] = {
            "count": len(sub),
            "exact_match_pct": round(100.0 * sum(r["exact_match"] for r in sub) / max(len(sub), 1), 2),
            "char_accuracy_pct": round(float(np.mean([r["char_accuracy_pct"] for r in sub])), 2),
            "mean_iou": round(float(np.mean([r["iou"] for r in sub])), 4),
        }

    by_condition = {}
    cond_order = [
        "clean", "skew", "perspective", "noise",
        "low_light_shadow", "blur_glare", "severe_challenging",
    ]
    for cond in cond_order:
        sub = [r for r in full_per_image if r["condition"] == cond]
        if not sub:
            continue
        by_condition[cond] = {
            "count": len(sub),
            "exact_match_pct": round(100.0 * sum(r["exact_match"] for r in sub) / max(len(sub), 1), 2),
            "char_accuracy_pct": round(float(np.mean([r["char_accuracy_pct"] for r in sub])), 2),
            "mean_iou": round(float(np.mean([r["iou"] for r in sub])), 4),
        }

    # Standard (non-severe) operating envelope summary
    standard_sub = [r for r in full_per_image if r["condition"] != "severe_challenging"]
    standard_summary = {
        "count": len(standard_sub),
        "exact_match_pct": round(100.0 * sum(r["exact_match"] for r in standard_sub) / max(len(standard_sub), 1), 2),
        "char_accuracy_pct": round(float(np.mean([r["char_accuracy_pct"] for r in standard_sub])), 2),
        "detection_recall_50_pct": round(100.0 * sum(1 for r in standard_sub if r["iou"] >= 0.5) / max(len(standard_sub), 1), 2),
        "mean_iou": round(float(np.mean([r["iou"] for r in standard_sub])), 4),
    }

    # Save CSVs
    with open(results_dir / "ablation_study.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ablation_rows)

    with open(results_dir / "per_image_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(full_per_image[0].keys()))
        writer.writeheader()
        writer.writerows(full_per_image)

    mean_stage_timings = {
        k: round(float(np.mean(v)), 2) for k, v in stage_timings_accum.items()
    }

    return {
        "ablation": ablation_rows,
        "full_overall": ablation_rows[-1],
        "standard_conditions_summary": standard_summary,
        "by_region": by_region,
        "by_condition": by_condition,
        "mean_stage_timings_ms": mean_stage_timings,
        "per_image": full_per_image,
        "confusion_pairs": confusion_pairs,
    }


def evaluate_kaggle_dataset(
    kaggle_dir: Path,
    kaggle_gt_path: Path,
    results_dir: Path,
) -> Dict:
    """Evaluate classical OpenCV localization across all 433 real Kaggle images + 15 verified OCR plates."""
    manifest = json.load(open(kaggle_dir / "manifest.json", encoding="utf-8"))
    records = manifest["records"]

    cfg = ALPRConfig(region="AUTO", max_candidates=10)
    detector = PlateDetector(cfg)

    top1_ious = []
    best_k_ious = []
    det_times = []
    pathway_hits = Counter()

    print(f"Evaluating PlateDetector on all {len(records)} real Kaggle images...")
    for rec in records:
        img_path = kaggle_dir / rec["image_relpath"]
        img = cv2.imread(str(img_path))
        if img is None or not rec["boxes"]:
            continue

        t0 = time.perf_counter()
        cands = detector.detect(img)
        det_times.append((time.perf_counter() - t0) * 1000.0)

        gt_boxes = [tuple(b["bbox_xywh"]) for b in rec["boxes"]]

        if not cands:
            top1_ious.append(0.0)
            best_k_ious.append(0.0)
            continue

        top1_iou = max(compute_iou(cands[0].bbox, gb) for gb in gt_boxes)
        best_iou = 0.0
        best_pathway = ""
        for c in cands:
            c_iou = max(compute_iou(c.bbox, gb) for gb in gt_boxes)
            if c_iou > best_iou:
                best_iou = c_iou
                best_pathway = c.pathway

        top1_ious.append(top1_iou)
        best_k_ious.append(best_iou)
        if best_iou >= 0.50:
            pathway_hits[best_pathway] += 1

    top1_arr = np.array(top1_ious)
    bestk_arr = np.array(best_k_ious)

    loc_summary = {
        "num_images": len(top1_ious),
        "top1_recall_iou50_pct": round(float(np.mean(top1_arr >= 0.50) * 100.0), 2),
        "top1_recall_iou30_pct": round(float(np.mean(top1_arr >= 0.30) * 100.0), 2),
        "topk_recall_iou50_pct": round(float(np.mean(bestk_arr >= 0.50) * 100.0), 2),
        "topk_recall_iou30_pct": round(float(np.mean(bestk_arr >= 0.30) * 100.0), 2),
        "mean_top1_iou": round(float(np.mean(top1_arr)), 4),
        "mean_topk_iou": round(float(np.mean(bestk_arr)), 4),
        "median_topk_iou": round(float(np.median(bestk_arr)), 4),
        "mean_detect_ms": round(float(np.mean(det_times)), 2),
        "pathway_hits_iou50": dict(pathway_hits),
    }
    print(
        f"Kaggle 433-img Localization -> Top-K@0.5: {loc_summary['topk_recall_iou50_pct']:.1f}% | "
        f"Top-K@0.3: {loc_summary['topk_recall_iou30_pct']:.1f}% | "
        f"Mean Best IoU: {loc_summary['mean_topk_iou']:.3f} | "
        f"Detect Latency: {loc_summary['mean_detect_ms']:.1f} ms"
    )

    # Now evaluate verified real-photo OCR subset (both GT-ROI OCR and End-to-End ALPR)
    ocr_gt = json.load(open(kaggle_gt_path, encoding="utf-8"))["records"]
    manifest_map = {r["filename"]: r for r in records}

    kaggle_boards_dir = results_dir / "annotated_samples" / "kaggle_real"
    kaggle_boards_dir.mkdir(parents=True, exist_ok=True)

    ocr_rows = []
    roi_edits, roi_chars, roi_exact = 0, 0, 0
    e2e_edits, e2e_chars, e2e_exact = 0, 0, 0

    print(f"Evaluating verified real-photo OCR on {len(ocr_gt)} Kaggle car plates...")
    for item in ocr_gt:
        fname = item["filename"]
        gt_text = item["plate_text"]
        region = item.get("region", "AUTO")
        m_rec = manifest_map[fname]
        gt_box = tuple(m_rec["boxes"][0]["bbox_xywh"])

        img = cv2.imread(str(kaggle_dir / m_rec["image_relpath"]))
        pipeline = ALPRPipeline(ALPRConfig(region=region, max_candidates=10))

        # Mode A: OCR stage on localized GT bounding box
        res_roi = pipeline.process_image(img, known_bbox=gt_box)
        pred_roi = res_roi.best_plate.plate_text if res_roi.best_plate else ""
        d_roi, _ = levenshtein_align(gt_text, pred_roi)
        roi_edits += d_roi
        roi_chars += len(gt_text)
        roi_exact += int(pred_roi == gt_text)

        # Mode B: Fully automatic End-to-End (OpenCV detection + deskew + denoise + seg + OCR)
        res_e2e = pipeline.process_image(img)
        pred_e2e = res_e2e.best_plate.plate_text if res_e2e.best_plate else ""
        iou_e2e = compute_iou(res_e2e.best_plate.bbox, gt_box) if res_e2e.best_plate else 0.0
        d_e2e, _ = levenshtein_align(gt_text, pred_e2e)
        e2e_edits += d_e2e
        e2e_chars += len(gt_text)
        e2e_exact += int(pred_e2e == gt_text)

        board = build_pipeline_summary_board(img, res_e2e, ground_truth=gt_text)
        cv2.imwrite(str(kaggle_boards_dir / f"e2e_{fname}"), board)

        ocr_rows.append({
            "filename": fname,
            "origin": item["origin"],
            "ground_truth": gt_text,
            "roi_predicted": pred_roi,
            "roi_cer": round(d_roi / float(len(gt_text)), 4),
            "roi_exact": int(pred_roi == gt_text),
            "e2e_predicted": pred_e2e,
            "e2e_cer": round(d_e2e / float(len(gt_text)), 4),
            "e2e_exact": int(pred_e2e == gt_text),
            "e2e_iou": round(iou_e2e, 4),
            "e2e_ms": res_e2e.timings_ms["total_ms"],
        })
        print(
            f"   {fname:12s} ({item['origin']:12s}) GT={gt_text:10s} | "
            f"ROI={pred_roi:10s} | E2E={pred_e2e:10s} (IoU={iou_e2e:.2f})"
        )

    kaggle_ocr_summary = {
        "num_verified_plates": len(ocr_rows),
        "roi_char_accuracy_pct": round(max(0.0, 1.0 - roi_edits / max(roi_chars, 1)) * 100.0, 2),
        "roi_exact_match_pct": round(100.0 * roi_exact / max(len(ocr_rows), 1), 2),
        "e2e_char_accuracy_pct": round(max(0.0, 1.0 - e2e_edits / max(e2e_chars, 1)) * 100.0, 2),
        "e2e_exact_match_pct": round(100.0 * e2e_exact / max(len(ocr_rows), 1), 2),
        "e2e_mean_iou": round(float(np.mean([r["e2e_iou"] for r in ocr_rows])), 4),
        "records": ocr_rows,
    }

    with open(results_dir / "kaggle_real_ocr.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ocr_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ocr_rows)

    return {
        "localization_433": loc_summary,
        "verified_ocr_15": kaggle_ocr_summary,
        "best_k_ious_raw": best_k_ious,
    }


def generate_figures(
    regional: Dict,
    kaggle: Dict,
    sample_dir: Path,
    kaggle_dir: Path,
    figures_dir: Path,
) -> None:
    """Generate 7 high-DPI publication-quality figures for the report and presentation."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.alpha": 0.75,
    })

    # --- Figure 1: System Architecture Flowchart ---
    fig, ax = plt.subplots(figsize=(12.5, 4.2), dpi=220)
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    ax.text(
        6.25, 3.82,
        "End-to-End Automated License Plate Recognition (ALPR) Pipeline",
        ha="center", va="center", fontsize=14, fontweight="bold", color="#0f172a",
    )

    stages = [
        ("Input\nVehicle Image", "RGB Frame / Webcam\n(Any Resolution)", "#1e3a8a", 0.35),
        ("Stage 1:\nPlate Detection", "Canny Quad Contours\nBlackhat + Sobel-X\nHSV Color + NMS", "#0369a1", 2.35),
        ("Stage 2:\nRectification", "4-Point Homography\nHough Lines +\nProjection Deskew", "#0f766e", 4.35),
        ("Stage 3:\nDenoise & Bin", "Bilateral Filter\nCLAHE + Bg Division\nAdaptive/Otsu Mask", "#15803d", 6.35),
        ("Stage 4:\nSegmentation", "Connected Components\nProjection Valley Split\nBaseline Filtering", "#b45309", 8.35),
        ("Stage 5:\nOCR & Fusion", "Tesseract 5 LSTM\nMulti-View Fusion\nRegional Grammar Fix", "#7c2d12", 10.35),
    ]

    box_w, box_h = 1.72, 2.25
    for idx, (title, body, color, x0) in enumerate(stages):
        rect = mpatches.FancyBboxPatch(
            (x0, 1.0), box_w, box_h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor="#f8fafc", edgecolor=color, linewidth=2.2,
        )
        ax.add_patch(rect)
        header = mpatches.FancyBboxPatch(
            (x0, 2.52), box_w, 0.73,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=color, edgecolor=color, linewidth=1.0,
        )
        ax.add_patch(header)
        ax.text(x0 + box_w / 2, 2.88, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color="white")
        ax.text(x0 + box_w / 2, 1.72, body, ha="center", va="center", fontsize=8.0, color="#1e293b", linespacing=1.42)

        if idx < len(stages) - 1:
            ax.annotate(
                "", xy=(x0 + box_w + 0.28, 2.12), xytext=(x0 + box_w + 0.04, 2.12),
                arrowprops=dict(arrowstyle="-|>", color="#475569", lw=2.0, mutation_scale=14),
            )

    ax.text(
        6.25, 0.42,
        "Output: Alphanumeric Plate String  |  Confidence Score  |  Bounding Box & 6-Stage Visual Inspector",
        ha="center", va="center", fontsize=9.8, fontweight="bold", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#e0f2fe", edgecolor="#0284c7", lw=1.2),
    )
    plt.tight_layout()
    fig.savefig(figures_dir / "fig1_system_architecture.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- Figure 2: Ablation Study Bar Chart ---
    abl = regional["ablation"]
    labels = [r["variant"].replace(" (", "\n(") for r in abl]
    cra_vals = [r["char_accuracy_pct"] for r in abl]
    pma_vals = [r["exact_plate_match_pct"] for r in abl]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=220)
    b1 = ax.bar(x - width / 2, cra_vals, width, label="Character Recognition Accuracy (CRA %)", color="#0284c7", edgecolor="#0369a1")
    b2 = ax.bar(x + width / 2, pma_vals, width, label="Exact Plate Match Accuracy (%)", color="#16a34a", edgecolor="#15803d")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_title("Ablation Study: Cumulative Contribution of ALPR Pipeline Stages (N = 60)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.set_ylim(0, 112)
    ax.grid(axis="y")
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    fig.savefig(figures_dir / "fig2_ablation_study.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- Figure 3: Condition & Region Breakdown ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=220, gridspec_kw={"width_ratios": [1.45, 1.0]})

    cond_keys = list(regional["by_condition"].keys())
    cond_names = [k.replace("_", "\n").title() for k in cond_keys]
    cond_cra = [regional["by_condition"][k]["char_accuracy_pct"] for k in cond_keys]
    cond_pma = [regional["by_condition"][k]["exact_match_pct"] for k in cond_keys]

    xc = np.arange(len(cond_keys))
    w = 0.36
    ax1.bar(xc - w / 2, cond_cra, w, label="Char Accuracy (%)", color="#2563eb")
    ax1.bar(xc + w / 2, cond_pma, w, label="Exact Match (%)", color="#10b981")
    for i, (v1, v2) in enumerate(zip(cond_cra, cond_pma)):
        ax1.text(i - w / 2, v1 + 1.5, f"{v1:.0f}%", ha="center", fontsize=8, fontweight="bold")
        ax1.text(i + w / 2, v2 + 1.5, f"{v2:.0f}%", ha="center", fontsize=8, fontweight="bold")
    ax1.set_title("Accuracy by Degradation Condition", fontsize=11.5, fontweight="bold")
    ax1.set_xticks(xc)
    ax1.set_xticklabels(cond_names, fontsize=8.3)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Accuracy (%)", fontweight="bold")
    ax1.grid(axis="y")
    ax1.legend(loc="lower left", fontsize=8.5)

    reg_keys = list(regional["by_region"].keys())
    reg_cra = [regional["by_region"][k]["char_accuracy_pct"] for k in reg_keys]
    reg_pma = [regional["by_region"][k]["exact_match_pct"] for k in reg_keys]
    xr = np.arange(len(reg_keys))
    ax2.bar(xr - w / 2, reg_cra, w, label="Char Accuracy (%)", color="#7c3aed")
    ax2.bar(xr + w / 2, reg_pma, w, label="Exact Match (%)", color="#f59e0b")
    for i, (v1, v2) in enumerate(zip(reg_cra, reg_pma)):
        ax2.text(i - w / 2, v1 + 1.5, f"{v1:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
        ax2.text(i + w / 2, v2 + 1.5, f"{v2:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_title("Accuracy Across Regional Plate Styles", fontsize=11.5, fontweight="bold")
    ax2.set_xticks(xr)
    ax2.set_xticklabels(reg_keys, fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 115)
    ax2.grid(axis="y")
    ax2.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(figures_dir / "fig3_condition_and_region_accuracy.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- Figure 4: Character-Level Confusion Matrix (focused on active + confusable glyphs) ---
    pairs = regional["confusion_pairs"]
    error_chars = Counter()
    all_gt_chars = Counter()
    for g, p in pairs:
        if g != "_":
            all_gt_chars[g] += 1
        if g != p:
            if g != "_":
                error_chars[g] += 1
            if p != "_":
                error_chars[p] += 1

    # Always include classic ALPR confusable glyphs + any character with errors (up to 16 chars)
    priority_chars = [ch for ch, _ in error_chars.most_common(12)]
    for ch in ["0", "O", "1", "I", "8", "B", "5", "S", "2", "Z", "6", "G", "4", "A"]:
        if ch not in priority_chars and ch in all_gt_chars:
            priority_chars.append(ch)
        if len(priority_chars) >= 14:
            break
    priority_chars = sorted(set(priority_chars))
    row_labels = priority_chars + ["_"]
    col_labels = priority_chars + ["_"]

    mat = np.zeros((len(row_labels), len(col_labels)), dtype=int)
    r_idx = {c: i for i, c in enumerate(row_labels)}
    c_idx = {c: i for i, c in enumerate(col_labels)}
    for g, p in pairs:
        if g in r_idx and p in c_idx:
            mat[r_idx[g], c_idx[p]] += 1

    fig, ax = plt.subplots(figsize=(8.6, 7.2), dpi=220)
    im = ax.imshow(mat, cmap="Blues", aspect="auto")
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_xticklabels(["DEL/INS" if c == "_" else c for c in col_labels], fontsize=9, fontweight="bold")
    ax.set_yticklabels(["INS" if r == "_" else r for r in row_labels], fontsize=9, fontweight="bold")
    ax.set_xlabel("Predicted Character", fontsize=11, fontweight="bold")
    ax.set_ylabel("Ground-Truth Character", fontsize=11, fontweight="bold")
    ax.set_title("Character-Level Confusion Matrix (Key & Confusable Alphanumeric Subset)", fontsize=11.8, fontweight="bold", pad=10)

    max_v = max(int(mat.max()), 1)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if val > 0:
                color = "white" if val > max_v * 0.55 else "#0f172a"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=8.5, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Occurrence Count")
    plt.tight_layout()
    fig.savefig(figures_dir / "fig4_confusion_matrix.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- Figure 5: Kaggle 433-Image IoU Distribution & Stage Latency Breakdown ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=220)

    ious = np.array(kaggle["best_k_ious_raw"])
    ax1.hist(ious, bins=20, range=(0.0, 1.0), color="#0284c7", edgecolor="white", alpha=0.88)
    ax1.axvline(0.50, color="#dc2626", linestyle="--", lw=2.0, label="IoU = 0.50 Threshold")
    ax1.axvline(float(np.mean(ious)), color="#16a34a", linestyle="-", lw=2.0, label=f"Mean IoU = {np.mean(ious):.2f}")
    ax1.set_title(f"Kaggle Dataset Localization IoU Distribution (N = {len(ious)})", fontsize=11.2, fontweight="bold")
    ax1.set_xlabel("Best Candidate IoU with PASCAL VOC Ground Truth", fontweight="bold")
    ax1.set_ylabel("Number of Images", fontweight="bold")
    ax1.grid(axis="y")
    ax1.legend(loc="upper left", fontsize=9)

    timings = regional["mean_stage_timings_ms"]
    stage_names = ["Plate\nDetection", "Perspective &\nDeskew", "Denoise &\nBinarize", "Char\nSegment", "Tesseract\nOCR Fusion"]
    stage_vals = [
        timings.get("detect_ms", 0.0),
        timings.get("deskew_ms", 0.0),
        timings.get("preprocess_ms", 0.0),
        timings.get("segment_ms", 0.0),
        timings.get("ocr_ms", 0.0),
    ]
    colors = ["#0284c7", "#0d9488", "#16a34a", "#d97706", "#7c3aed"]
    bars = ax2.barh(stage_names[::-1], stage_vals[::-1], color=colors[::-1], edgecolor="#1e293b", linewidth=0.6)
    for bar in bars:
        w_val = bar.get_width()
        ax2.text(w_val + max(stage_vals) * 0.02, bar.get_y() + bar.get_height() / 2, f"{w_val:.1f} ms", va="center", fontsize=9, fontweight="bold")
    ax2.set_title(f"Per-Stage Mean CPU Latency (Total: {timings.get('total_ms', 0.0):.1f} ms)", fontsize=11.2, fontweight="bold")
    ax2.set_xlabel("Execution Time (ms)", fontweight="bold")
    ax2.set_xlim(0, max(stage_vals) * 1.24)
    ax2.grid(axis="x")

    plt.tight_layout()
    fig.savefig(figures_dir / "fig5_kaggle_localization_and_latency.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- Figure 6: Visual Success Gallery (Real Kaggle + Diverse Regional Plates) ---
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.8), dpi=220)
    pipeline_auto = ALPRPipeline(ALPRConfig(region="AUTO", max_candidates=10))

    # Pick 3 top real Kaggle exact/high-IoU successes + 3 diverse regional successes
    kaggle_successes = [
        r for r in kaggle["verified_ocr_15"]["records"]
        if r["e2e_exact"] == 1
    ][:3]
    if len(kaggle_successes) < 3:
        kaggle_successes = sorted(
            kaggle["verified_ocr_15"]["records"],
            key=lambda r: (r["e2e_exact"], -r["e2e_cer"], r["e2e_iou"]),
            reverse=True,
        )[:3]

    regional_successes = []
    for target_reg in ("US", "EU", "UK", "GCC"):
        match = [r for r in regional["per_image"] if r["region"] == target_reg and r["exact_match"] == 1 and r["condition"] != "clean"]
        if match:
            regional_successes.append(match[0])
        if len(regional_successes) >= 3:
            break

    gallery_items = []
    for kitem in kaggle_successes:
        p = kaggle_dir / "images" / kitem["filename"]
        img = cv2.imread(str(p))
        res = pipeline_auto.process_image(img)
        vis = draw_detection_overlay(img, res)
        gallery_items.append((vis, f"Kaggle Real ({kitem['origin']})\nGT: {kitem['ground_truth']} | Pred: {kitem['e2e_predicted']}"))

    for ritem in regional_successes:
        p = sample_dir / ritem["filename"]
        img = cv2.imread(str(p))
        res = pipeline_auto.process_image(img)
        vis = draw_detection_overlay(img, res)
        gallery_items.append((vis, f"{ritem['region']} ({ritem['condition'].replace('_', ' ')})\nGT: {ritem['ground_truth']} | Pred: {ritem['predicted']}"))

    for ax, (vis, title) in zip(axes.flat, gallery_items):
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=9.8, fontweight="bold", color="#0f172a")
        ax.axis("off")

    fig.suptitle("Qualitative Success Examples: Real-World Kaggle Photos & Degraded Regional Plates", fontsize=13.5, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.02, wspace=0.08, hspace=0.28)
    fig.savefig(figures_dir / "fig6_visual_success_gallery.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- Figure 7: Visual Failure Case Analysis Gallery ---
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), dpi=220)
    failure_items = []

    # 1. Pick hardest real Kaggle failure case (e.g., low IoU or complex decorative/multi-line plate)
    k_fails = sorted(
        [r for r in kaggle["verified_ocr_15"]["records"] if r["e2e_exact"] == 0],
        key=lambda r: r["e2e_cer"],
        reverse=True,
    )
    for kf in k_fails[:2]:
        img = cv2.imread(str(kaggle_dir / "images" / kf["filename"]))
        res = pipeline_auto.process_image(img)
        vis = draw_detection_overlay(img, res)
        failure_items.append((vis, f"Kaggle Failure ({kf['filename']})\nGT: {kf['ground_truth']} | Pred: {kf['e2e_predicted'] or 'NONE'}"))

    # 2. Pick a regional severe degradation failure case
    r_fails = sorted(
        [r for r in regional["per_image"] if r["exact_match"] == 0],
        key=lambda r: r["cer"],
        reverse=True,
    )
    for rf in r_fails[: max(1, 3 - len(failure_items))]:
        img = cv2.imread(str(sample_dir / rf["filename"]))
        res = pipeline_auto.process_image(img)
        vis = draw_detection_overlay(img, res)
        failure_items.append((vis, f"Stress Failure ({rf['condition'].replace('_', ' ')})\nGT: {rf['ground_truth']} | Pred: {rf['predicted'] or 'NONE'}"))

    for idx, ax in enumerate(axes.flat):
        if idx < len(failure_items):
            vis, title = failure_items[idx]
            ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
            ax.set_title(title, fontsize=9.6, fontweight="bold", color="#991b1b")
        ax.axis("off")

    fig.suptitle("Failure Case Analysis: Challenging Real-World & Severe Degradation Cases", fontsize=13.0, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(figures_dir / "fig7_visual_failure_analysis.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    sample_dir = ROOT / "data" / "sample_images"
    kaggle_dir = ROOT / "data" / "kaggle_car_plates"
    kaggle_gt = ROOT / "data" / "kaggle_ocr_gt.json"
    results_dir = ROOT / "results"
    figures_dir = results_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)

    regional = evaluate_regional_suite(sample_dir, results_dir)
    kaggle = evaluate_kaggle_dataset(kaggle_dir, kaggle_gt, results_dir)

    print("Generating publication-quality figures...")
    generate_figures(regional, kaggle, sample_dir, kaggle_dir, figures_dir)

    summary = {
        "regional_benchmark": {
            "ablation": regional["ablation"],
            "full_overall": regional["full_overall"],
            "standard_conditions_summary": regional["standard_conditions_summary"],
            "by_region": regional["by_region"],
            "by_condition": regional["by_condition"],
            "mean_stage_timings_ms": regional["mean_stage_timings_ms"],
        },
        "kaggle_dataset": {
            "localization_433": kaggle["localization_433"],
            "verified_ocr_15": kaggle["verified_ocr_15"],
        },
    }
    summary_path = results_dir / "benchmark_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nBenchmark complete! Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
