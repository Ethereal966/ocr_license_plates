"""Generate a realistic diverse regional license plate benchmark dataset with ground truth.

Creates realistic car-bumper scenes containing US, EU, UK, and GCC license plates
under controlled real-world degradations (clean, skew, perspective warp, noise,
uneven illumination/shadow, blur, glare) with exact bounding-box and text ground truth.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_plate_font(size: int) -> ImageFont.FreeTypeFont:
    """Load a bold condensed/sans-serif Windows or Linux font suitable for plates."""
    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\bahnschrift.ttf",
        r"C:\Windows\Fonts\consolab.ttf",
        r"C:\Windows\Fonts\verdanab.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _render_plate(
    text: str,
    region: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Render a realistic regional license plate as a BGR numpy array."""
    if region == "US":
        w, h = 320, 155
        bg_color = (242, 245, 248)
        border_color = (45, 65, 110)
        text_color = (22, 32, 72)
        img = Image.new("RGB", (w, h), bg_color)
        draw = ImageDraw.Draw(img)
        # Subtle top state header band
        draw.rectangle([4, 4, w - 5, h - 5], outline=border_color, width=4)
        draw.rectangle([8, 8, w - 9, 30], fill=(35, 85, 155))
        small_font = _load_plate_font(15)
        draw.text((w // 2, 19), "CALIFORNIA", fill=(245, 245, 245), font=small_font, anchor="mm")
        font = _load_plate_font(62)
        display_text = text[:3] + " " + text[3:] if len(text) == 7 and text[0].isalpha() else text
        draw.text((w // 2, int(h * 0.60)), display_text, fill=text_color, font=font, anchor="mm")
        # Mounting bolts
        for bx in (45, w - 45):
            draw.ellipse([bx - 5, 13, bx + 5, 23], fill=(175, 180, 185), outline=(90, 95, 100))

    elif region == "EU":
        w, h = 440, 102
        bg_color = (246, 247, 249)
        img = Image.new("RGB", (w, h), bg_color)
        draw = ImageDraw.Draw(img)
        draw.rectangle([2, 2, w - 3, h - 3], outline=(25, 25, 28), width=4)
        # Left EU blue band
        band_w = 46
        draw.rectangle([4, 4, band_w, h - 5], fill=(18, 62, 165))
        # Circle of tiny yellow EU stars
        cx, cy, r = band_w // 2 + 2, 30, 12
        for k in range(12):
            ang = 2 * math.pi * k / 12.0
            sx, sy = cx + r * math.cos(ang), cy + r * math.sin(ang)
            draw.ellipse([sx - 1.5, sy - 1.5, sx + 1.5, sy + 1.5], fill=(250, 215, 30))
        band_font = _load_plate_font(22)
        draw.text((band_w // 2 + 2, h - 22), "D", fill=(255, 255, 255), font=band_font, anchor="mm")
        font = _load_plate_font(64)
        display_text = f"{text[:3]} {text[3:]}" if len(text) >= 6 else text
        draw.text(((band_w + w) // 2, h // 2 + 2), display_text, fill=(18, 18, 22), font=font, anchor="mm")

    elif region == "UK":
        w, h = 430, 102
        # UK rear yellow reflective plate
        bg_color = (242, 206, 48)
        img = Image.new("RGB", (w, h), bg_color)
        draw = ImageDraw.Draw(img)
        draw.rectangle([2, 2, w - 3, h - 3], outline=(25, 25, 25), width=4)
        font = _load_plate_font(66)
        display_text = f"{text[:4]} {text[4:]}" if len(text) == 7 else text
        draw.text((w // 2, h // 2 + 2), display_text, fill=(16, 16, 18), font=font, anchor="mm")

    else:  # GCC / International white alphanumeric plate
        w, h = 410, 108
        bg_color = (244, 246, 248)
        img = Image.new("RGB", (w, h), bg_color)
        draw = ImageDraw.Draw(img)
        draw.rectangle([2, 2, w - 3, h - 3], outline=(28, 30, 34), width=4)
        # Right-side country emblem bar (light green/gray accent)
        draw.line([(w - 48, 5), (w - 48, h - 5)], fill=(35, 35, 38), width=3)
        draw.rectangle([w - 45, 5, w - 5, h - 5], fill=(220, 232, 225))
        small_font = _load_plate_font(16)
        draw.text((w - 25, h // 2), "KSA", fill=(20, 95, 45), font=small_font, anchor="mm")
        font = _load_plate_font(62)
        display_text = f"{text[:4]} {text[4:]}" if len(text) == 7 else text
        draw.text(((w - 48) // 2, h // 2 + 2), display_text, fill=(18, 20, 24), font=font, anchor="mm")

    rgb = np.array(img, dtype=np.uint8)
    # Add very slight metallic plate sheen
    grad = np.linspace(-8, 8, w, dtype=np.float32)[None, :, None]
    rgb = np.clip(rgb.astype(np.float32) + grad * rng.uniform(0.4, 1.0), 0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _compose_vehicle_scene(
    plate_bgr: np.ndarray,
    condition: str,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, List[int], Dict]:
    """Mount a rendered plate onto a realistic car rear/front bumper background with degradations."""
    scene_w, scene_h = 800, 520

    # Random realistic car body color (silver, navy, charcoal, maroon, slate, forest green, dark red)
    body_palette = [
        (72, 62, 55),
        (95, 78, 65),
        (55, 55, 115),
        (115, 112, 108),
        (48, 68, 52),
        (85, 58, 45),
        (60, 62, 66),
    ]
    base_color = np.array(body_palette[int(rng.integers(0, len(body_palette)))], dtype=np.float32)

    # Vertical metallic paint gradient + road surface at bottom
    scene = np.zeros((scene_h, scene_w, 3), dtype=np.float32)
    for y in range(scene_h):
        shade = 0.78 + 0.35 * math.sin((y / float(scene_h)) * math.pi)
        scene[y, :, :] = np.clip(base_color * shade, 15, 220)

    # Asphalt road strip at bottom and rear window at top
    scene[:95, :] = np.clip(base_color * 0.38, 12, 80)
    scene[435:, :] = np.array([75, 75, 78], dtype=np.float32)
    scene = scene.astype(np.uint8)

    # Draw realistic bumper lines, recessed plate housing, tail lights, and grille clutter
    cv2.line(scene, (0, 95), (scene_w, 95), (30, 30, 34), 4)
    cv2.line(scene, (0, 385), (scene_w, 385), (28, 28, 32), 5)
    # Tail lights on left and right
    cv2.rectangle(scene, (18, 130), (145, 215), (35, 35, 175), -1)
    cv2.rectangle(scene, (18, 130), (145, 215), (22, 22, 90), 3)
    cv2.rectangle(scene, (scene_w - 145, 130), (scene_w - 18, 215), (35, 35, 175), -1)
    cv2.rectangle(scene, (scene_w - 145, 130), (scene_w - 18, 215), (22, 22, 90), 3)
    # Lower bumper vent bars (challenging distractor edges!)
    for vy in range(400, 428, 8):
        cv2.line(scene, (190, vy), (610, vy), (25, 25, 28), 3)

    # Scale plate to realistic size inside scene
    scale = float(rng.uniform(0.62, 0.85))
    ph, pw = plate_bgr.shape[:2]
    tw = int(round(pw * scale))
    th = int(round(ph * scale))
    plate_scaled = cv2.resize(plate_bgr, (tw, th), interpolation=cv2.INTER_AREA)

    # Position near center-lower bumper with slight random offset
    cx = scene_w // 2 + int(rng.integers(-45, 46))
    cy = 268 + int(rng.integers(-22, 25))
    x0 = max(40, min(scene_w - tw - 40, cx - tw // 2))
    y0 = max(115, min(scene_h - th - 95, cy - th // 2))

    # Recessed bumper frame around plate
    cv2.rectangle(scene, (x0 - 10, y0 - 10), (x0 + tw + 10, y0 + th + 10), (35, 36, 40), -1)

    # Compute homography warp for clean/skew/perspective conditions
    src_pts = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np.float32)
    dst_pts = np.array(
        [[x0, y0], [x0 + tw, y0], [x0 + tw, y0 + th], [x0, y0 + th]],
        dtype=np.float32,
    )

    meta: Dict = {"condition": condition, "true_skew_deg": 0.0}

    if condition == "skew":
        angle = float(rng.choice([-1, 1]) * rng.uniform(6.0, 14.0))
        meta["true_skew_deg"] = round(angle, 2)
        rad = math.radians(angle)
        center = np.array([x0 + tw / 2.0, y0 + th / 2.0], dtype=np.float32)
        rot_m = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]], dtype=np.float32)
        dst_pts = (dst_pts - center) @ rot_m.T + center
    elif condition == "perspective":
        # Simulate camera viewing plate from an oblique angle
        dx = float(rng.uniform(10.0, 22.0)) * float(rng.choice([-1, 1]))
        dy = float(rng.uniform(6.0, 14.0)) * float(rng.choice([-1, 1]))
        dst_pts[0] += [dx * 0.5, dy]
        dst_pts[1] += [-dx * 0.3, -dy * 0.4]
        dst_pts[2] += [dx * 0.4, dy * 0.5]
        dst_pts[3] += [-dx * 0.5, -dy * 0.7]

    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_plate = cv2.warpPerspective(plate_scaled, H, (scene_w, scene_h))
    mask = cv2.warpPerspective(np.full((th, tw), 255, dtype=np.uint8), H, (scene_w, scene_h))
    scene[mask > 127] = warped_plate[mask > 127]

    # Ground-truth axis-aligned bounding box
    xmin = max(0, int(math.floor(dst_pts[:, 0].min())))
    ymin = max(0, int(math.floor(dst_pts[:, 1].min())))
    xmax = min(scene_w, int(math.ceil(dst_pts[:, 0].max())))
    ymax = min(scene_h, int(math.ceil(dst_pts[:, 1].max())))
    bbox_xywh = [xmin, ymin, max(1, xmax - xmin), max(1, ymax - ymin)]

    # Apply photometric/sensor degradations
    if condition == "noise":
        noise = rng.normal(0, 18.0, scene.shape).astype(np.float32)
        scene = np.clip(scene.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        # Mild salt-and-pepper impulses (1.2%)
        sp = rng.random(scene.shape[:2])
        scene[sp < 0.006] = 0
        scene[sp > 0.994] = 255
    elif condition == "low_light_shadow":
        # Diagonal cast shadow + dim evening lighting
        yy, xx = np.mgrid[0:scene_h, 0:scene_w]
        shadow = np.where((xx + 1.1 * yy) < (scene_w * 0.52 + 1.1 * scene_h * 0.5), 0.48, 0.78)
        shadow = cv2.GaussianBlur(shadow.astype(np.float32), (31, 31), 0)
        scene = np.clip(scene.astype(np.float32) * shadow[:, :, None], 0, 255).astype(np.uint8)
    elif condition == "blur_glare":
        # Mild camera defocus + specular glare spot near one edge
        scene = cv2.GaussianBlur(scene, (5, 5), 1.15)
        yy, xx = np.mgrid[0:scene_h, 0:scene_w]
        gx = xmin + int(bbox_xywh[2] * rng.uniform(0.15, 0.85))
        gy = ymin + int(bbox_xywh[3] * rng.uniform(0.25, 0.75))
        glare = 85.0 * np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * 48.0 ** 2))
        scene = np.clip(scene.astype(np.float32) + glare[:, :, None], 0, 255).astype(np.uint8)
    elif condition == "severe_challenging":
        # Deliberately harsh stress test (steep tilt + heavy blur + strong noise) to analyze failure cases
        scene = cv2.GaussianBlur(scene, (9, 9), 2.4)
        noise = rng.normal(0, 30.0, scene.shape).astype(np.float32)
        scene = np.clip(scene.astype(np.float32) * 0.52 + noise, 0, 255).astype(np.uint8)

    # Mild JPEG compression artifacts across all scenes for realism
    _, enc = cv2.imencode(".jpg", scene, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    scene = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return scene, bbox_xywh, meta


def generate_dataset(output_dir: Path, seed: int = 42) -> Path:
    """Generate 60 realistic multi-region test images covering clean and degraded scenarios."""
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Curated diverse regional plate strings (avoiding ambiguous formatting while testing hard chars like 0/O, B/8, S/5, 1/I)
    plate_catalog: List[Tuple[str, str]] = [
        # US (15 plates)
        ("ABC1234", "US"), ("KTR8492", "US"), ("7XMP309", "US"), ("BHW5610", "US"), ("NVR2748", "US"),
        ("MGD9035", "US"), ("4JKL821", "US"), ("SYZ6154", "US"), ("DWP3890", "US"), ("FHT7426", "US"),
        ("8QRT519", "US"), ("VCN4082", "US"), ("PEX6371", "US"), ("ZUB2958", "US"), ("RKA5017", "US"),
        # EU (15 plates)
        ("KPC1313", "EU"), ("BMA2048", "EU"), ("MHK7592", "EU"), ("FTR4816", "EU"), ("HAM9031", "EU"),
        ("STG5264", "EU"), ("DUS8375", "EU"), ("FRA6190", "EU"), ("KBN3407", "EU"), ("WOB2859", "EU"),
        ("LPZ7143", "EU"), ("AUG5920", "EU"), ("NBG4681", "EU"), ("DDN8024", "EU"), ("BON3756", "EU"),
        # UK (15 plates)
        ("AB12CDE", "UK"), ("YK21HVR", "UK"), ("LD68MNP", "UK"), ("RX19KWT", "UK"), ("GJ70BZF", "UK"),
        ("BD64XPL", "UK"), ("CN17SRF", "UK"), ("EF22TVK", "UK"), ("HN69WDM", "UK"), ("KP15JGR", "UK"),
        ("MA20ZCH", "UK"), ("NV66PTX", "UK"), ("OV18FBL", "UK"), ("RJ71DYM", "UK"), ("WK23NSQ", "UK"),
        # GCC (15 plates)
        ("4829KSA", "GCC"), ("7315RUH", "GCC"), ("2904JED", "GCC"), ("6183DMM", "GCC"), ("5472BHR", "GCC"),
        ("8051DXB", "GCC"), ("3694AUH", "GCC"), ("9217MCT", "GCC"), ("1548KWT", "GCC"), ("4063SHJ", "GCC"),
        ("7820ABH", "GCC"), ("6395TBF", "GCC"), ("2174MDN", "GCC"), ("8539QSM", "GCC"), ("3940HAF", "GCC"),
    ]

    # Distribute conditions evenly across each region (15 plates per region)
    region_conditions = [
        "clean", "clean", "clean",
        "skew", "skew", "skew",
        "perspective", "perspective",
        "noise", "noise",
        "low_light_shadow", "low_light_shadow",
        "blur_glare", "blur_glare",
        "severe_challenging",
    ]

    records = []
    region_counters = {"US": 0, "EU": 0, "UK": 0, "GCC": 0}

    for idx, (text, region) in enumerate(plate_catalog, start=1):
        c_idx = region_counters[region]
        region_counters[region] += 1
        condition = region_conditions[c_idx]

        plate_bgr = _render_plate(text, region, rng)
        scene_bgr, bbox, meta = _compose_vehicle_scene(plate_bgr, condition, rng)

        filename = f"sample_{idx:02d}_{region.lower()}_{condition}.jpg"
        out_path = output_dir / filename
        cv2.imwrite(str(out_path), scene_bgr)

        records.append({
            "id": idx,
            "filename": filename,
            "plate_text": text,
            "region": region,
            "condition": condition,
            "bbox_xywh": bbox,
            "true_skew_deg": meta["true_skew_deg"],
        })

    gt_path = output_dir / "ground_truth.json"
    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "description": "Multi-region ALPR benchmark suite (US, EU, UK, GCC) under controlled degradations",
                "num_samples": len(records),
                "regions": ["US", "EU", "UK", "GCC"],
                "conditions": sorted(list(set(region_conditions))),
                "records": records,
            },
            f,
            indent=2,
        )
    print(f"Generated {len(records)} diverse regional test images in {output_dir}")
    return gt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate regional ALPR test benchmark.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "sample_images",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate_dataset(args.output_dir, seed=args.seed)


if __name__ == "__main__":
    main()
