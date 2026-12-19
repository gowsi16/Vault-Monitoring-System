"""Segmented person appearance attribute extraction & comparison for Re-ID."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _hsv_colour_name(pixels_bgr: np.ndarray) -> str:
    if pixels_bgr is None or pixels_bgr.shape[0] < 8:
        return "Unknown"
    hsv = cv2.cvtColor(pixels_bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    h, s, v = np.median(hsv, axis=0)
    if v < 45:
        return "Black"
    if s < 42:
        return "White" if v > 200 else "Grey"
    prefix = "Dark " if v < 115 else ("Light " if (v > 185 and s < 140) else "")
    hue_name = ("Red", "Orange", "Yellow", "Green", "Cyan", "Blue", "Purple", "Red")[
        int(np.searchsorted([8, 22, 34, 85, 100, 132, 165], h))
    ]
    return f"{prefix}{hue_name}"


def _region_pixels(crop_bgr: np.ndarray, mask: np.ndarray | None, y_start: int, y_end: int, x_start: int, x_end: int) -> np.ndarray:
    sub = crop_bgr[y_start:y_end, x_start:x_end]
    if sub.size == 0:
        return np.empty((0, 3), dtype=np.uint8)
    if mask is not None:
        m = mask[y_start:y_end, x_start:x_end] > 0
        if np.count_nonzero(m) >= 12:
            return sub[m]
    return sub.reshape(-1, 3)


def _region_pattern(crop_bgr: np.ndarray, mask: np.ndarray | None, y_start: int, y_end: int, x_start: int, x_end: int) -> str:
    sub = crop_bgr[y_start:y_end, x_start:x_end]
    if sub.shape[0] < 12 or sub.shape[1] < 12:
        return "Plain"
    gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    if mask is not None:
        m = mask[y_start:y_end, x_start:x_end] > 0
        if np.count_nonzero(m) >= 16:
            mx = float(gx[m].mean())
            my = float(gy[m].mean())
        else:
            mx, my = float(gx.mean()), float(gy.mean())
    else:
        mx, my = float(gx.mean()), float(gy.mean())
    hits = int(mx > 46.0) + int(my > 46.0)
    return ("Plain", "Stripes", "Checks / Patterned")[hits]


def _classify_sleeve_length(crop_bgr: np.ndarray, mask: np.ndarray | None, y0: int, y1: int) -> str:
    if mask is None or (y1 - y0) < 16 or crop_bgr.shape[1] < 16:
        return "Shirt / Top"
    mid_y = y0 + (y1 - y0) // 2
    sub_mask = mask[mid_y:y1, :] > 0
    if sub_mask.size == 0:
        return "Shirt / Top"
    fg_cols = np.where(sub_mask.any(axis=0))[0]
    if len(fg_cols) == 0:
        return "Shirt / Top"
    span_ratio = (fg_cols[-1] - fg_cols[0] + 1) / float(max(1, crop_bgr.shape[1]))
    # Compare forearm skin luminance/saturation vs torso center colour if segmented
    upper_pix = _region_pixels(crop_bgr, mask, y0, mid_y, int(crop_bgr.shape[1] * 0.25), int(crop_bgr.shape[1] * 0.75))
    lower_outer = _region_pixels(crop_bgr, mask, mid_y, y1, 0, crop_bgr.shape[1])
    if span_ratio >= 0.72:
        return "Jacket / Long-Sleeve"
    if upper_pix.shape[0] >= 12 and lower_outer.shape[0] >= 12:
        col_diff = float(np.linalg.norm(np.median(upper_pix, axis=0) - np.median(lower_outer, axis=0)))
        if col_diff > 45.0:
            return "Short-Sleeve / T-Shirt"
    return "Long-Sleeve / Top"


def _classify_lower_garment(mask: np.ndarray | None, y0: int, y1: int, h: int, w: int) -> str:
    if mask is None or (y1 - y0) < 16:
        return "Trousers / Pants"
    calf_y0 = y0 + int((y1 - y0) * 0.58)
    calf_mask = mask[calf_y0:y1, :] > 0
    thigh_mask = mask[y0:calf_y0, :] > 0
    if thigh_mask.size == 0 or calf_mask.size == 0:
        return "Trousers / Pants"
    thigh_fill = float(np.count_nonzero(thigh_mask)) / float(max(1, thigh_mask.size))
    calf_fill = float(np.count_nonzero(calf_mask)) / float(max(1, calf_mask.size))
    if thigh_fill > 0.20 and calf_fill < thigh_fill * 0.55:
        return "Shorts / Knee-Length"
    return "Full Pants / Trousers"


def extract_appearance_features(
    crop_bgr: np.ndarray,
    mask_crop: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extract upper body, lower body, hair, proportions, shoes, and accessory attributes."""
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.shape[0] < 24 or crop_bgr.shape[1] < 12:
        return {
            "upper_body": {"shirt_colour": "Unknown", "clothing_type": "Unknown", "pattern": "Unknown"},
            "lower_body": {"pant_colour": "Unknown", "clothing_type": "Unknown", "pattern": "Unknown"},
            "other": {
                "hair_appearance": "Unknown",
                "body_proportions": "Unknown",
                "shoes": "Unknown",
                "accessories": "None",
                "distinctive_details": "Crop too small",
            },
            "aspect_wh": 0.0,
            "segmented": bool(mask_crop is not None),
            "summary": "Appearance unavailable",
        }

    h, w = crop_bgr.shape[:2]
    head_end = max(2, int(round(h * 0.17)))
    upper_end = max(head_end + 4, int(round(h * 0.53)))
    lower_end = max(upper_end + 4, int(round(h * 0.88)))
    x_mid_l, x_mid_r = int(round(w * 0.22)), max(int(round(w * 0.22)) + 2, int(round(w * 0.78)))

    # Upper Body
    shirt_pix = _region_pixels(crop_bgr, mask_crop, head_end, upper_end, x_mid_l, x_mid_r)
    shirt_colour = _hsv_colour_name(shirt_pix)
    shirt_pattern = _region_pattern(crop_bgr, mask_crop, head_end, upper_end, x_mid_l, x_mid_r)
    shirt_type = _classify_sleeve_length(crop_bgr, mask_crop, head_end, upper_end)

    # Lower Body
    pant_pix = _region_pixels(crop_bgr, mask_crop, upper_end, lower_end, x_mid_l, x_mid_r)
    pant_colour = _hsv_colour_name(pant_pix)
    pant_pattern = _region_pattern(crop_bgr, mask_crop, upper_end, lower_end, x_mid_l, x_mid_r)
    pant_type = _classify_lower_garment(mask_crop, upper_end, lower_end, h, w)

    # Head / Hair Appearance (top half of head slice)
    hair_end = max(2, int(round(h * 0.10)))
    hair_pix = _region_pixels(crop_bgr, mask_crop, 0, hair_end, int(w * 0.25), max(int(w * 0.25) + 2, int(w * 0.75)))
    hair_col = _hsv_colour_name(hair_pix)
    hair_desc = f"{hair_col} Hair / Headwear" if hair_col not in ("Unknown", "Black", "Grey") else f"{hair_col} Hair"

    # Footwear (bottom 12%)
    shoe_pix = _region_pixels(crop_bgr, mask_crop, lower_end, h, int(w * 0.15), max(int(w * 0.15) + 2, int(w * 0.85)))
    shoe_col = _hsv_colour_name(shoe_pix)
    shoes_desc = f"{shoe_col} Footwear" if shoe_col != "Unknown" else "Unknown Footwear"

    # Body proportions & foreground fill
    wh_ratio = round(w / float(max(1, h)), 2)
    fg_fill = float(np.count_nonzero(mask_crop)) / float(max(1, mask_crop.size)) if mask_crop is not None else 0.55
    build = "Slim" if wh_ratio < 0.36 else ("Broad / Seated" if wh_ratio > 0.56 else "Medium")

    # Visible accessories / distinctive cues (bag shoulder straps, bright headwear, contrasting belt/badge)
    accessories: list[str] = []
    if hair_col not in ("Black", "Dark Brown", "Grey", "Unknown"):
        accessories.append(f"Possible Headwear / Cap ({hair_col})")
    torso_edges = _region_pattern(crop_bgr, mask_crop, head_end, upper_end, 0, w)
    if shirt_pattern == "Plain" and torso_edges != "Plain":
        accessories.append("Possible Strap / Bag Contrast")
    if wh_ratio > 0.48 and fg_fill > 0.52 and shirt_type == "Jacket / Long-Sleeve":
        accessories.append("Layered Outerwear / Carried Item")
    acc_str = ", ".join(accessories) if accessories else "None Observed"

    summary = (
        f"Upper: {shirt_colour} {shirt_type} ({shirt_pattern}) | "
        f"Lower: {pant_colour} {pant_type} ({pant_pattern}) | "
        f"Shoes: {shoes_desc} | {hair_desc} | {build} (W/H {wh_ratio:.2f})"
    )

    return {
        "upper_body": {
            "shirt_colour": shirt_colour,
            "clothing_type": shirt_type,
            "pattern": shirt_pattern,
        },
        "lower_body": {
            "pant_colour": pant_colour,
            "clothing_type": pant_type,
            "pattern": pant_pattern,
        },
        "other": {
            "hair_appearance": hair_desc,
            "body_proportions": f"{build} (W/H {wh_ratio:.2f}, FG {fg_fill:.2f})",
            "shoes": shoes_desc,
            "accessories": acc_str,
            "distinctive_details": f"{shirt_colour}/{pant_colour}, {shirt_pattern}/{pant_pattern}",
        },
        "aspect_wh": wh_ratio,
        "segmented": bool(mask_crop is not None),
        "summary": summary,
    }


def _base_hue_token(colour_str: str) -> str:
    tokens = (colour_str or "").strip().split()
    return tokens[-1] if tokens else "Unknown"


def compute_attribute_similarity(feat_a: dict[str, Any], feat_b: dict[str, Any]) -> float:
    """Weighted clothing/appearance compatibility score [0.0, 1.0]."""
    if not feat_a or not feat_b:
        return 0.5
    ua, ub = feat_a.get("upper_body", {}), feat_b.get("upper_body", {})
    la, lb = feat_a.get("lower_body", {}), feat_b.get("lower_body", {})
    oa, ob = feat_a.get("other", {}), feat_b.get("other", {})

    score = 0.0
    # Upper shirt colour (0.35 weight)
    ca, cb = ua.get("shirt_colour", "Unknown"), ub.get("shirt_colour", "Unknown")
    if ca == "Unknown" or cb == "Unknown":
        score += 0.175
    elif ca == cb:
        score += 0.35
    elif _base_hue_token(ca) == _base_hue_token(cb):
        score += 0.25

    # Lower pant colour (0.30 weight)
    pa, pb = la.get("pant_colour", "Unknown"), lb.get("pant_colour", "Unknown")
    if pa == "Unknown" or pb == "Unknown":
        score += 0.15
    elif pa == pb:
        score += 0.30
    elif _base_hue_token(pa) == _base_hue_token(pb):
        score += 0.21

    # Patterns & garment types (0.20 weight)
    if ua.get("pattern") == ub.get("pattern"):
        score += 0.08
    if la.get("clothing_type") == lb.get("clothing_type"):
        score += 0.06
    if ua.get("clothing_type") == ub.get("clothing_type"):
        score += 0.06

    # Shoes & proportions (0.15 weight)
    if oa.get("shoes") == ob.get("shoes"):
        score += 0.08
    wa, wb = float(feat_a.get("aspect_wh") or 0.0), float(feat_b.get("aspect_wh") or 0.0)
    if wa > 0.0 and wb > 0.0 and abs(wa - wb) <= 0.18:
        score += 0.07

    return round(min(1.0, max(0.0, score)), 4)
