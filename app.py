import base64
from collections import deque
from datetime import datetime
from io import BytesIO

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
import streamlit as st
from streamlit.elements import image as st_image
from streamlit_drawable_canvas import st_canvas
import torch
import torch.nn as nn
import torch.nn.functional as F

# Compatibility patch for streamlit-drawable-canvas on newer Streamlit versions
if not hasattr(st_image, "image_to_url"):
    def _image_to_url(image, width, clamp, channels, output_format, image_id):
        if isinstance(image, np.ndarray):
            pil_img = Image.fromarray(image.astype(np.uint8))
        else:
            pil_img = image
        buf = BytesIO()
        pil_img.save(buf, format=output_format or "PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{b64}"

    st_image.image_to_url = _image_to_url


st.set_page_config(
    page_title="Handwritten OCR & Explainable CNN Suite",
    page_icon="✍️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .status-card {
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        background-color: #F8FAFC;
        margin-bottom: 0.75rem;
    }
    .badge-high {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background-color: #DCFCE7;
        color: #166534;
    }
    .badge-mid {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background-color: #FEF3C7;
        color: #92400E;
    }
    .badge-low {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background-color: #FEE2E2;
        color: #991B1B;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

LOOKALIKE_CLUSTERS = [
    ({"0", "O", "Q", "D"}, "Rounded closed-loop shapes can overlap in quick handwriting."),
    ({"1", "I", "L", "l", "t"}, "Vertical stroke glyphs share very similar aspect ratios at 28×28."),
    ({"2", "Z"}, "Diagonal-base strokes often converge when cursive rounding occurs."),
    ({"5", "S"}, "Curved vs. angular upper turns blur easily at low spatial resolution."),
    ({"6", "G", "b"}, "Lower-loop geometry overlaps when the top curve closes slightly."),
    ({"8", "B"}, "Double-loop structure causes competition if the left stem curves."),
    ({"9", "q", "g"}, "Upper loop with descender differs mainly in tail slant or hook."),
    ({"4", "A", "H"}, "Open-top vs. closed-peak crossbars share intersecting center strokes."),
    ({"C", "G"}, "Short inward crossbars on 'G' can resemble an open 'C'."),
    ({"F", "P", "f"}, "High horizontal bars resemble closed upper loops when strokes thicken."),
    ({"K", "X"}, "Meeting diagonal vertices share strong central edge activations."),
    ({"M", "N", "W"}, "Multi-diagonal peaks activate similar orientation filters."),
    ({"U", "V"}, "Rounded vs. pointed bottoms blur when scaled into 20×20 pixel boxes."),
    ({"a", "e", "d"}, "Compact rounded bowls share similar inner-hole density."),
    ({"h", "n", "r"}, "Stem-and-arch strokes overlap when the ascender height is short."),
]

MERGED_CASE_PAIRS = [
    "C/c", "I/i", "J/j", "K/k", "L/l", "M/m", "O/o", "P/p",
    "S/s", "U/u", "V/v", "W/w", "X/x", "Y/y", "Z/z",
]
DISTINCT_LOWERCASE = ["a", "b", "d", "e", "f", "g", "h", "n", "q", "r", "t"]


class HandwrittenCNN(nn.Module):
    def __init__(self, num_classes: int = 47):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.20),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 192),
            nn.BatchNorm1d(192),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(192, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


@st.cache_resource
def load_model(checkpoint_path: str = "emnist_cnn.pth"):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    classes = checkpoint["classes"]
    mean = float(checkpoint["mean"])
    std = float(checkpoint["std"])

    model = HandwrittenCNN(num_classes=len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, classes, mean, std


def load_font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def resize_max_dim(pil_img: Image.Image, max_dim: int = 900) -> Image.Image:
    w, h = pil_img.size
    if max(w, h) <= max_dim:
        return pil_img
    scale = max_dim / float(max(w, h))
    return pil_img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)


def to_grayscale_safe(pil_img: Image.Image) -> Image.Image:
    if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
        rgba = pil_img.convert("RGBA")
        arr = np.array(rgba, dtype=np.uint8)
        opaque_mask = arr[:, :, 3] > 128
        if opaque_mask.any():
            rgb_mean = float(arr[opaque_mask, :3].mean())
            bg_color = (0, 0, 0, 255) if rgb_mean > 160 else (255, 255, 255, 255)
        else:
            bg_color = (255, 255, 255, 255)
        bg = Image.new("RGBA", rgba.size, bg_color)
        return Image.alpha_composite(bg, rgba).convert("L")
    return pil_img.convert("L")


def otsu_threshold(gray_arr: np.ndarray) -> int:
    hist = np.bincount(gray_arr.ravel(), minlength=256).astype(np.float64)
    total = gray_arr.size
    if total == 0:
        return 25
    sum_total = float(np.dot(np.arange(256), hist))
    sum_bg = 0.0
    weight_bg = 0.0
    max_var = -1.0
    best_t = 40
    for t in range(256):
        weight_bg += hist[t]
        if weight_bg == 0.0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0.0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        between_var = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if between_var > max_var:
            max_var = between_var
            best_t = t
    return int(np.clip(best_t, 25, 190))


def normalize_foreground(pil_img: Image.Image, auto_invert: bool = True, thicken: bool = False):
    pil_img = resize_max_dim(pil_img, max_dim=900)
    gray = to_grayscale_safe(pil_img)
    arr = np.array(gray, dtype=np.uint8)

    if int(arr.max()) - int(arr.min()) < 18:
        return gray, arr, 25, False

    inverted = False
    if auto_invert:
        border_pixels = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
        if float(np.median(border_pixels)) > 127.0:
            gray = ImageOps.invert(gray)
            arr = np.array(gray, dtype=np.uint8)
            inverted = True
        thr = otsu_threshold(arr)
        fg_pixels = arr[arr > thr]
        if fg_pixels.size > 0:
            low = thr * 0.5
            high = max(low + 1.0, min(255.0, float(np.percentile(fg_pixels, 90))))
            arr_f = np.clip((arr.astype(np.float32) - low) / (high - low) * 255.0, 0.0, 255.0)
            arr_f[arr < thr * 0.65] = 0.0
            arr = arr_f.astype(np.uint8)
            gray = Image.fromarray(arr, mode="L")
        thr = 35
    else:
        thr = 25

    if thicken:
        gray = gray.filter(ImageFilter.MaxFilter(3))
        arr = np.array(gray, dtype=np.uint8)

    return gray, arr, thr, inverted


def crop_to_emnist_tensor(gray_img: Image.Image, bbox: tuple[int, int, int, int], mean: float, std: float):
    x_min, y_min, x_max, y_max = bbox
    cropped = gray_img.crop((x_min, y_min, x_max + 1, y_max + 1))

    w, h = cropped.size
    scale = 20.0 / max(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas_28 = Image.new("L", (28, 28), color=0)
    paste_x = (28 - new_w) // 2
    paste_y = (28 - new_h) // 2
    canvas_28.paste(resized, (paste_x, paste_y))

    norm_arr = (np.array(canvas_28, dtype=np.float32) / 255.0 - mean) / std
    tensor = torch.from_numpy(norm_arr).unsqueeze(0).unsqueeze(0)
    return tensor, cropped, canvas_28


def preprocess_single(
    pil_img: Image.Image,
    mean: float,
    std: float,
    auto_invert: bool = True,
    thicken: bool = False,
):
    gray, arr, thr, inverted = normalize_foreground(pil_img, auto_invert=auto_invert, thicken=thicken)
    ys, xs = np.where(arr > thr)
    if len(xs) == 0 or len(ys) == 0:
        return None

    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    tensor, cropped, canvas_28 = crop_to_emnist_tensor(gray, bbox, mean, std)
    return {
        "tensor": tensor,
        "raw_gray": to_grayscale_safe(resize_max_dim(pil_img, max_dim=400)),
        "clean_gray": gray,
        "crop": cropped,
        "canvas_28": canvas_28,
        "bbox": bbox,
        "inverted": inverted,
        "threshold": thr,
    }


def merge_overlapping_boxes(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    if not boxes:
        return []
    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        new_merged = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            x1, y1, x2, y2 = merged[i]
            used[i] = True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                X1, Y1, X2, Y2 = merged[j]
                w1, h1 = x2 - x1 + 1, y2 - y1 + 1
                w2, h2 = X2 - X1 + 1, Y2 - Y1 + 1
                overlap_x = min(x2, X2) - max(x1, X1) + 1
                overlap_y = min(y2, Y2) - max(y1, Y1) + 1
                gap_y = max(0, max(y1, Y1) - min(y2, Y2) - 1)
                gap_x = max(0, max(x1, X1) - min(x2, X2) - 1)

                intersects = (
                    overlap_x >= 0.25 * min(w1, w2)
                    and overlap_y >= 0.15 * min(h1, h2)
                )
                cx1, cx2 = (x1 + x2) / 2.0, (X1 + X2) / 2.0
                horiz_aligned = (
                    overlap_x >= 0.40 * min(w1, w2)
                    or abs(cx1 - cx2) <= 0.35 * max(w1, w2)
                )
                is_small_fragment = min(h1, h2) <= 0.45 * max(h1, h2) or min(w1, w2) <= 0.45 * max(w1, w2)
                stacked_close = (
                    horiz_aligned
                    and gap_x <= 0
                    and (
                        (is_small_fragment and gap_y <= 0.45 * max(h1, h2))
                        or gap_y <= 0.12 * max(h1, h2)
                    )
                )

                if intersects or stacked_close:
                    x1 = min(x1, X1)
                    y1 = min(y1, Y1)
                    x2 = max(x2, X2)
                    y2 = max(y2, Y2)
                    used[j] = True
                    changed = True
            new_merged.append((x1, y1, x2, y2))
        merged = new_merged
    return merged


def group_and_sort_boxes(boxes: list[tuple[int, int, int, int]]) -> list[list[tuple[int, int, int, int]]]:
    if not boxes:
        return []
    by_y = sorted(boxes, key=lambda b: (b[1] + b[3]) / 2.0)
    rows: list[list[tuple[int, int, int, int]]] = []
    for box in by_y:
        yc = (box[1] + box[3]) / 2.0
        placed = False
        for row in rows:
            r_y1 = float(np.median([b[1] for b in row]))
            r_y2 = float(np.median([b[3] for b in row]))
            r_yc = (r_y1 + r_y2) / 2.0
            r_h = max(1.0, r_y2 - r_y1)
            if abs(yc - r_yc) <= 0.65 * max(r_h, float(box[3] - box[1])):
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])
    for row in rows:
        row.sort(key=lambda b: b[0])
    rows.sort(key=lambda r: float(np.median([(b[1] + b[3]) / 2.0 for b in r])))
    return rows


def segment_characters(
    gray_arr: np.ndarray,
    threshold: int = 25,
    min_area_px: int = 20,
    merge_stacked: bool = True,
    max_chars: int = 48,
) -> list[list[tuple[int, int, int, int]]]:
    mask = gray_arr > threshold
    if not mask.any():
        return []

    h, w = mask.shape
    mask_list = mask.tolist()
    visited = [[False] * w for _ in range(h)]
    raw_boxes: list[tuple[int, int, int, int, int]] = []
    neighbors = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    for y in range(h):
        row = mask_list[y]
        vrow = visited[y]
        for x in range(w):
            if row[x] and not vrow[x]:
                q = deque([(x, y)])
                vrow[x] = True
                min_x = max_x = x
                min_y = max_y = y
                area = 0
                while q:
                    cx, cy = q.popleft()
                    area += 1
                    if cx < min_x:
                        min_x = cx
                    elif cx > max_x:
                        max_x = cx
                    if cy < min_y:
                        min_y = cy
                    elif cy > max_y:
                        max_y = cy
                    for dx, dy in neighbors:
                        nx, ny = cx + dx, cy + dy
                        if 0 <= nx < w and 0 <= ny < h and mask_list[ny][nx] and not visited[ny][nx]:
                            visited[ny][nx] = True
                            q.append((nx, ny))
                bw = max_x - min_x + 1
                bh = max_y - min_y + 1
                if area >= min_area_px and max(bw, bh) >= 6:
                    raw_boxes.append((min_x, min_y, max_x, max_y, area))

    if not raw_boxes:
        return []

    raw_boxes.sort(key=lambda item: item[4], reverse=True)
    boxes = [item[:4] for item in raw_boxes[: max_chars * 2]]

    if merge_stacked:
        boxes = merge_overlapping_boxes(boxes)

    boxes = boxes[:max_chars]
    return group_and_sort_boxes(boxes)


def make_sample_character(char: str) -> Image.Image:
    img = Image.new("L", (180, 180), color=0)
    draw = ImageDraw.Draw(img)
    font = load_font(120)
    bbox = draw.textbbox((0, 0), char, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((180 - tw) // 2 - bbox[0], (180 - th) // 2 - bbox[1]), char, fill=255, font=font)
    return img


def make_sample_word(text: str) -> Image.Image:
    width = max(640, len(text) * 86 + 60)
    img = Image.new("L", (width, 200), color=0)
    draw = ImageDraw.Draw(img)
    font = load_font(96)
    char_widths = []
    for ch in text:
        if ch == " ":
            char_widths.append(52)
        else:
            bb = draw.textbbox((0, 0), ch, font=font)
            char_widths.append(max(24, bb[2] - bb[0]))
    letter_gap = 22
    total_w = sum(char_widths) + letter_gap * max(0, len(text) - 1)
    cursor_x = (width - total_w) // 2
    for ch, cw in zip(text, char_widths):
        if ch != " ":
            bb = draw.textbbox((0, 0), ch, font=font)
            th = bb[3] - bb[1]
            y = (200 - th) // 2 - bb[1]
            draw.text((cursor_x - bb[0], y), ch, fill=255, font=font)
        cursor_x += cw + letter_gap
    return img


def compute_gradcam(model: HandwrittenCNN, tensor_in: torch.Tensor, target_idx: int) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        feat_base = model.features[:14](tensor_in)
    feat_var = feat_base.detach().clone().requires_grad_(True)
    pooled = model.features[14:](feat_var)
    logits = model.classifier(pooled)
    score = logits[0, target_idx]
    model.zero_grad(set_to_none=True)
    score.backward()

    grads = feat_var.grad
    if grads is None:
        return np.zeros((14, 14), dtype=np.float32)

    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * feat_var.detach()).sum(dim=1, keepdim=False)).squeeze(0)
    cam_np = cam.cpu().numpy()
    cmin, cmax = float(cam_np.min()), float(cam_np.max())
    if cmax > cmin:
        return (cam_np - cmin) / (cmax - cmin)
    return np.zeros_like(cam_np, dtype=np.float32)


def apply_thermal_colormap(norm_map: np.ndarray) -> np.ndarray:
    v = np.clip(norm_map, 0.0, 1.0)
    stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    r = np.interp(v, stops, [15, 30, 250, 255, 220])
    g = np.interp(v, stops, [23, 144, 215, 120, 38])
    b = np.interp(v, stops, [42, 255, 50, 20, 38])
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def make_gradcam_overlay(canvas_28: Image.Image, cam_14: np.ndarray, size: int = 224) -> Image.Image:
    gray_up = np.array(canvas_28.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32)
    gray_rgb = np.stack([gray_up, gray_up, gray_up], axis=-1)

    cam_img = Image.fromarray((np.clip(cam_14, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    cam_up = np.array(cam_img.resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    heat_rgb = apply_thermal_colormap(cam_up).astype(np.float32)

    alpha = np.clip(0.22 + 0.56 * cam_up[..., None], 0.0, 0.76)
    blended = np.clip((1.0 - alpha) * gray_rgb + alpha * heat_rgb, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB")


def build_feature_grid(activations: torch.Tensor, num_maps: int = 16, cols: int = 8) -> Image.Image:
    act = activations.squeeze(0)[:num_maps].cpu().numpy()
    h, w = act.shape[1], act.shape[2]
    rows = (num_maps + cols - 1) // cols
    pad = 2
    grid = np.full((rows * (h + pad) + pad, cols * (w + pad) + pad), 35, dtype=np.uint8)

    for idx in range(num_maps):
        fmap = act[idx]
        fmin, fmax = float(fmap.min()), float(fmap.max())
        if fmax > fmin:
            fmap_norm = ((fmap - fmin) / (fmax - fmin) * 255.0).astype(np.uint8)
        else:
            fmap_norm = np.zeros_like(fmap, dtype=np.uint8)
        r, c = divmod(idx, cols)
        y0 = pad + r * (h + pad)
        x0 = pad + c * (w + pad)
        grid[y0 : y0 + h, x0 : x0 + w] = fmap_norm

    return Image.fromarray(grid).resize((cols * 56, rows * 56), Image.Resampling.NEAREST)


def frame_square_preview(pil_img: Image.Image, size: int = 168, pad_color: int = 15) -> Image.Image:
    w, h = pil_img.size
    side = max(w, h)
    sq = Image.new("L", (side, side), color=pad_color)
    sq.paste(pil_img, ((side - w) // 2, (side - h) // 2))
    return sq.resize((size, size), Image.Resampling.NEAREST)


def annotate_ocr_image(base_gray: Image.Image, detections: list[dict]) -> Image.Image:
    rgb = base_gray.convert("RGB")
    draw = ImageDraw.Draw(rgb)
    font = load_font(13)
    img_w, img_h = rgb.size

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        conf = det["confidence"]
        label = f"{det['char']} {conf:.0f}%"

        if conf >= 80.0:
            color = (22, 163, 74)
        elif conf >= 50.0:
            color = (217, 119, 6)
        else:
            color = (220, 38, 38)

        draw.rectangle([x1 - 2, y1 - 2, x2 + 2, y2 + 2], outline=color, width=2)
        bb = draw.textbbox((0, 0), label, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        tx = max(0, min(img_w - tw - 6, x1 - 2))
        ty = y1 - th - 8 if y1 >= th + 10 else min(img_h - th - 6, y2 + 4)
        draw.rectangle([tx, ty, tx + tw + 6, ty + th + 4], fill=color)
        draw.text((tx + 3, ty + 1), label, fill=(255, 255, 255), font=font)

    return rgb


def char_category(ch: str) -> str:
    if ch.isdigit():
        return "Digit (0–9)"
    if ch.isupper():
        return "Uppercase (A–Z)"
    return "Lowercase"


def get_lookalike_note(top1: str, top2: str) -> str | None:
    pair = {top1, top2}
    for cluster, note in LOOKALIKE_CLUSTERS:
        if pair.issubset(cluster):
            return note
    return None


def append_history(mode: str, source: str, prediction: str, confidence: float, margin: float | None, top2: str, status: str, actual: str = ""):
    st.session_state.history_counter += 1
    st.session_state.eval_history.insert(
        0,
        {
            "ID": st.session_state.history_counter,
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Mode": mode,
            "Source": source,
            "Prediction": prediction,
            "Confidence (%)": round(float(confidence), 1),
            "Margin (%)": round(float(margin), 1) if margin is not None else None,
            "Top-2": top2,
            "Status": status,
            "Actual Label": actual,
        },
    )


def render_log_controls(key_prefix: str, mode: str, source: str, prediction: str, confidence: float, margin: float | None, top2: str):
    st.caption("Log this result to track real-world accuracy in the **Session History** tab:")
    c1, c2, c3 = st.columns([1.05, 1.15, 1.05])
    if c1.button("✅ Mark Correct", key=f"{key_prefix}_ok", use_container_width=True):
        append_history(mode, source, prediction, confidence, margin, top2, "Correct", prediction)
        st.toast(f"Logged '{prediction}' as Correct")
    with c2.popover("❌ Flag Error", use_container_width=True):
        actual_val = st.text_input(
            "Intended character / text (optional)",
            key=f"{key_prefix}_actual_in",
            placeholder="e.g., 6 or BIT2026",
        )
        if st.button("Save Misclassification", key=f"{key_prefix}_save_err", type="primary", use_container_width=True):
            append_history(mode, source, prediction, confidence, margin, top2, "Incorrect", actual_val.strip())
            st.toast(f"Logged '{prediction}' as Incorrect")
    if c3.button("💾 Log Unreviewed", key=f"{key_prefix}_unrev", use_container_width=True):
        append_history(mode, source, prediction, confidence, margin, top2, "Unreviewed", "")
        st.toast(f"Saved '{prediction}' to Session History")


if "eval_history" not in st.session_state:
    st.session_state.eval_history = []
if "history_counter" not in st.session_state:
    st.session_state.history_counter = 0

model, classes, mean, std = load_model()

with st.sidebar:
    st.header("Workspace Controls")
    app_mode = st.radio(
        "Recognition Mode",
        ["Single Character", "Multi-Character OCR"],
    )

    if app_mode == "Single Character":
        input_source = st.radio(
            "Input Source",
            ["Draw on Canvas", "Upload Image", "Sample Presets"],
            key="single_src",
        )
    else:
        input_source = st.radio(
            "Input Source",
            ["Draw on Canvas", "Upload Image", "Sample Presets"],
            key="multi_src",
        )

    stroke_width = 16 if app_mode == "Single Character" else 12
    preset_char = "G"
    preset_word = "BIT2026"
    thicken_strokes = False
    space_factor = 0.85
    merge_stacked = True
    min_area_px = 20

    if input_source == "Draw on Canvas":
        stroke_width = st.slider(
            "Brush Thickness (px)",
            min_value=6,
            max_value=28,
            value=stroke_width,
            key=f"brush_{app_mode}",
        )
    elif input_source == "Upload Image":
        thicken_strokes = st.checkbox(
            "Thicken thin strokes (for photos)",
            value=False,
            key=f"thicken_{app_mode}",
        )
    else:
        if app_mode == "Single Character":
            preset_char = st.selectbox(
                "Sample Character",
                ["G", "7", "A", "e", "R", "4", "Q", "b", "9", "q"],
            )
        else:
            preset_word = st.selectbox(
                "Sample Word / Code",
                ["BIT2026", "AI 47", "CNN 9", "CODE 8", "HELLO"],
            )

    if app_mode == "Multi-Character OCR":
        with st.expander("Segmentation Settings"):
            space_factor = st.slider("Word Space Sensitivity", 0.45, 1.40, 0.85, 0.05)
            merge_stacked = st.checkbox("Merge detached strokes (e.g., T, i, 5)", value=True)
            min_area_px = st.slider("Min Noise Filter Area (px)", 8, 120, 20, 4)

    st.divider()
    st.markdown("**Model Specs**")
    st.caption(
        "• **Dataset:** EMNIST Balanced (47 classes)\n"
        "• **Backbone:** 4× `Conv2d` + `BatchNorm2d` + `MaxPool2d`\n"
        "• **Classifier:** `3136 → 192 → 47` with Dropout\n"
        "• **Explainability:** Grad-CAM (`features[13]`)"
    )

st.title("✍️ Handwritten OCR & Explainable CNN Suite")
st.markdown(
    "Single-character **Grad-CAM explainability**, automated **multi-character word/code OCR**, "
    "preprocessing pipeline X-ray, and live human-in-the-loop evaluation powered by PyTorch."
)

tab_main, tab_history, tab_arch = st.tabs(
    [
        "🔬 Inference & Explainability",
        f"📋 Session History ({len(st.session_state.eval_history)})",
        "🧠 Architecture & EMNIST Guide",
    ]
)

with tab_main:
    if app_mode == "Single Character":
        col_left, col_right = st.columns([0.95, 1.25], gap="large")
        raw_pil = None
        auto_invert = False

        with col_left:
            st.subheader("1. Character Input")
            if input_source == "Draw on Canvas":
                st.caption("Draw one digit or letter inside the pad below. Use the toolbar trash icon to clear.")
                canvas_res = st_canvas(
                    fill_color="rgba(255, 255, 255, 1.0)",
                    stroke_width=stroke_width,
                    stroke_color="#FFFFFF",
                    background_color="#000000",
                    height=280,
                    width=280,
                    drawing_mode="freedraw",
                    return_image_data=True,
                    key="single_canvas",
                )
                if canvas_res.image_data is not None:
                    rgba = canvas_res.image_data.astype(np.uint8)
                    raw_pil = Image.fromarray(rgba[:, :, :3])
            elif input_source == "Upload Image":
                uploaded = st.file_uploader(
                    "Upload PNG/JPG of a single character",
                    type=["png", "jpg", "jpeg"],
                    key="single_upload",
                )
                if uploaded is not None:
                    raw_pil = Image.open(uploaded)
                    auto_invert = True
                    st.image(raw_pil, caption="Uploaded Input", width=240)
            else:
                raw_pil = make_sample_character(preset_char)
                st.image(raw_pil, caption=f"Sample Preset: '{preset_char}'", width=240)

        with col_right:
            st.subheader("2. Prediction & Diagnostics")
            prep = (
                preprocess_single(raw_pil, mean, std, auto_invert=auto_invert, thicken=thicken_strokes)
                if raw_pil is not None
                else None
            )

            if prep is None:
                st.info("Draw a character, upload an image, or pick a preset to inspect predictions and Grad-CAM.")
            else:
                tensor_in = prep["tensor"]
                with torch.no_grad():
                    conv1_act = model.features[:3](tensor_in)
                    conv2_act = model.features[:14](tensor_in)
                    logits = model(tensor_in)
                    probs = F.softmax(logits, dim=1).squeeze(0)

                top5_probs, top5_idx = torch.topk(probs, k=5)
                top1_idx = int(top5_idx[0].item())
                top1_char = classes[top1_idx]
                top1_conf = float(top5_probs[0].item() * 100.0)
                top2_char = classes[int(top5_idx[1].item())]
                top2_conf = float(top5_probs[1].item() * 100.0)
                margin = top1_conf - top2_conf

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Prediction", f"'{top1_char}'")
                m2.metric("Confidence", f"{top1_conf:.1f}%")
                m3.metric("Top-1 vs Top-2 Margin", f"{margin:.1f}%")
                m4.metric("Group", char_category(top1_char).split(" ")[0])

                if margin >= 40.0 and top1_conf >= 75.0:
                    badge_html = '<span class="badge-high">High Certainty</span>'
                    verdict_text = f"Strong separation over runner-up <strong>'{top2_char}'</strong> ({top2_conf:.1f}%)."
                elif margin >= 15.0:
                    badge_html = '<span class="badge-mid">Moderate Certainty</span>'
                    verdict_text = f"Reasonable lead over runner-up <strong>'{top2_char}'</strong> ({top2_conf:.1f}%)."
                else:
                    badge_html = '<span class="badge-low">Ambiguous Prediction</span>'
                    verdict_text = (
                        f"Narrow gap between <strong>'{top1_char}'</strong> ({top1_conf:.1f}%) and "
                        f"<strong>'{top2_char}'</strong> ({top2_conf:.1f}%)."
                    )

                lookalike = get_lookalike_note(top1_char, top2_char)
                extra_note = f"<br><span style='color:#475569;font-size:0.86rem;'>Look-alike cue: {lookalike}</span>" if (lookalike and margin < 35.0) else ""
                st.markdown(
                    f'<div class="status-card">{badge_html}&nbsp;&nbsp;{verdict_text}{extra_note}</div>',
                    unsafe_allow_html=True,
                )

                top5_df = pd.DataFrame(
                    {
                        "Character": [f"'{classes[int(i.item())]}'" for i in top5_idx],
                        "Category": [char_category(classes[int(i.item())]) for i in top5_idx],
                        "Confidence (%)": [round(float(p.item() * 100.0), 2) for p in top5_probs],
                    }
                )
                st.bar_chart(top5_df.set_index("Character")["Confidence (%)"], height=190)

                render_log_controls(
                    key_prefix="single_log",
                    mode="Single",
                    source=input_source,
                    prediction=top1_char,
                    confidence=top1_conf,
                    margin=margin,
                    top2=top2_char,
                )

                st.divider()
                sub_xray, sub_maps, sub_table = st.tabs(
                    ["🔥 Pipeline X-Ray & Grad-CAM", "🧩 Conv2d Feature Maps", "📊 Top-5 Table"]
                )

                with sub_xray:
                    target_options = [
                        f"'{classes[int(top5_idx[k].item())]}' ({float(top5_probs[k].item() * 100.0):.1f}%)"
                        for k in range(5)
                    ]
                    sel_col, info_col = st.columns([1.2, 2.0])
                    selected_label = sel_col.selectbox(
                        "Inspect Grad-CAM attention for class:",
                        options=target_options,
                        index=0,
                        key="gradcam_target_sel",
                    )
                    sel_rank = target_options.index(selected_label)
                    sel_class_idx = int(top5_idx[sel_rank].item())
                    sel_char = classes[sel_class_idx]
                    inv_status = "Auto-inverted (light bg → dark)" if prep["inverted"] else "Dark bg preserved"
                    info_col.caption(
                        f"Showing final `Conv2d` saliency for **'{sel_char}'** • "
                        f"Preprocessing: {inv_status} • Tight bbox: `{prep['bbox']}`"
                    )

                    cam_14 = compute_gradcam(model, tensor_in, sel_class_idx)
                    overlay_img = make_gradcam_overlay(prep["canvas_28"], cam_14, size=224)

                    px1, px2, px3, px4 = st.columns(4)
                    px1.image(frame_square_preview(prep["raw_gray"], 224), caption="1. Raw Input", use_container_width=True)
                    px2.image(frame_square_preview(prep["crop"], 224, pad_color=0), caption="2. Tight Crop", use_container_width=True)
                    px3.image(
                        prep["canvas_28"].resize((224, 224), Image.Resampling.NEAREST),
                        caption="3. 28×28 Tensor",
                        use_container_width=True,
                    )
                    px4.image(overlay_img, caption=f"4. Grad-CAM ('{sel_char}')", use_container_width=True)

                with sub_maps:
                    st.image(
                        build_feature_grid(conv1_act, num_maps=16, cols=8),
                        caption="Block 1 Conv2d Activations (`28×28` — strokes, corners, and edges)",
                        use_container_width=True,
                    )
                    st.image(
                        build_feature_grid(conv2_act, num_maps=16, cols=8),
                        caption="Block 2 Final Conv2d Activations (`14×14` — loops, junctions, and character parts)",
                        use_container_width=True,
                    )

                with sub_table:
                    st.dataframe(top5_df, use_container_width=True, hide_index=True)

    else:
        st.subheader("1. Multi-Character Canvas / Image Input")
        raw_multi = None
        auto_invert_multi = False

        if input_source == "Draw on Canvas":
            st.caption(
                "Write a word, code, or short sequence spaced cleanly across the pad (e.g., `BIT 2026` or `AI47`)."
            )
            canvas_multi = st_canvas(
                fill_color="rgba(255, 255, 255, 1.0)",
                stroke_width=stroke_width,
                stroke_color="#FFFFFF",
                background_color="#000000",
                height=200,
                width=640,
                drawing_mode="freedraw",
                return_image_data=True,
                key="multi_canvas",
            )
            if canvas_multi.image_data is not None:
                rgba = canvas_multi.image_data.astype(np.uint8)
                raw_multi = Image.fromarray(rgba[:, :, :3])
        elif input_source == "Upload Image":
            uploaded_m = st.file_uploader(
                "Upload PNG/JPG containing multiple handwritten characters",
                type=["png", "jpg", "jpeg"],
                key="multi_upload",
            )
            if uploaded_m is not None:
                raw_multi = Image.open(uploaded_m)
                auto_invert_multi = True
        else:
            raw_multi = make_sample_word(preset_word)

        if raw_multi is not None:
            clean_gray, clean_arr, thr, inverted_m = normalize_foreground(
                raw_multi,
                auto_invert=auto_invert_multi,
                thicken=thicken_strokes,
            )
            rows = segment_characters(
                clean_arr,
                threshold=thr,
                min_area_px=min_area_px,
                merge_stacked=merge_stacked,
            )

            flat_boxes = [box for row in rows for box in row]
            if not flat_boxes:
                st.info("Draw a word or code on the pad, upload an image, or pick a preset word to run OCR.")
            else:
                char_items = []
                for row_idx, row in enumerate(rows):
                    for box in row:
                        tensor, _, canvas_28 = crop_to_emnist_tensor(clean_gray, box, mean, std)
                        char_items.append({"row": row_idx, "bbox": box, "tensor": tensor, "canvas_28": canvas_28})

                batch_tensor = torch.cat([item["tensor"] for item in char_items], dim=0)
                with torch.no_grad():
                    logits = model(batch_tensor)
                    probs = F.softmax(logits, dim=1)

                top2_p, top2_i = torch.topk(probs, k=2, dim=1)
                detections = []
                for idx, item in enumerate(char_items):
                    c1 = classes[int(top2_i[idx, 0].item())]
                    p1 = float(top2_p[idx, 0].item() * 100.0)
                    c2 = classes[int(top2_i[idx, 1].item())]
                    p2 = float(top2_p[idx, 1].item() * 100.0)
                    detections.append(
                        {
                            "row": item["row"],
                            "bbox": item["bbox"],
                            "canvas_28": item["canvas_28"],
                            "char": c1,
                            "confidence": p1,
                            "top2": c2,
                            "margin": p1 - p2,
                        }
                    )

                lines_out = []
                for row_idx in range(len(rows)):
                    row_dets = [d for d in detections if d["row"] == row_idx]
                    widths = [d["bbox"][2] - d["bbox"][0] + 1 for d in row_dets]
                    med_w = float(np.median(widths)) if widths else 30.0
                    space_thr = max(18.0, med_w * space_factor)
                    line_chars = []
                    for k, det in enumerate(row_dets):
                        if k > 0:
                            gap = det["bbox"][0] - row_dets[k - 1]["bbox"][2]
                            if gap > space_thr:
                                line_chars.append(" ")
                        line_chars.append(det["char"])
                    lines_out.append("".join(line_chars))

                reconstructed_text = "\n".join(lines_out)
                avg_conf = float(np.mean([d["confidence"] for d in detections]))
                low_conf_count = sum(1 for d in detections if d["confidence"] < 50.0)

                st.subheader("2. Reconstructed Text & Bounding-Box Detection")
                annotated_img = annotate_ocr_image(clean_gray, detections)
                st.image(annotated_img, caption="Detected characters (Green ≥ 80% • Amber 50–79% • Red < 50%)", use_container_width=True)

                o1, o2, o3 = st.columns([2.2, 0.9, 0.9])
                with o1:
                    st.caption("Recognized Output (click copy icon on right):")
                    st.code(reconstructed_text, language=None)
                o2.metric("Characters", len(detections))
                o3.metric("Avg Confidence", f"{avg_conf:.1f}%", delta=f"{low_conf_count} low-conf" if low_conf_count else "All ≥ 50%", delta_color="inverse" if low_conf_count else "normal")

                render_log_controls(
                    key_prefix="multi_log",
                    mode="Multi-OCR",
                    source=input_source,
                    prediction=reconstructed_text.replace("\n", " / "),
                    confidence=avg_conf,
                    margin=float(np.mean([d["margin"] for d in detections])),
                    top2="-",
                )

                st.divider()
                st.markdown("**Per-Character Segmentation & Confidence Strip**")
                max_cols = 8
                for start in range(0, len(detections), max_cols):
                    chunk = detections[start : start + max_cols]
                    cols = st.columns(max_cols)
                    for col, det in zip(cols, chunk):
                        with col:
                            st.image(
                                det["canvas_28"].resize((96, 96), Image.Resampling.NEAREST),
                                use_container_width=True,
                            )
                            st.markdown(
                                f"<div style='text-align:center;line-height:1.25;'>"
                                f"<b>'{det['char']}'</b><br>"
                                f"<span style='font-size:0.78rem;color:#475569;'>{det['confidence']:.0f}% (2nd: '{det['top2']}')</span>"
                                f"</div>",
                                unsafe_allow_html=True,
                            )

                with st.expander("View Full Per-Character OCR Table"):
                    ocr_df = pd.DataFrame(
                        [
                            {
                                "Index": idx + 1,
                                "Line": d["row"] + 1,
                                "Predicted": d["char"],
                                "Confidence (%)": round(d["confidence"], 1),
                                "Runner-Up": d["top2"],
                                "Margin (%)": round(d["margin"], 1),
                                "Bounding Box": str(d["bbox"]),
                            }
                            for idx, d in enumerate(detections)
                        ]
                    )
                    st.dataframe(ocr_df, use_container_width=True, hide_index=True)

with tab_history:
    st.subheader("Live Human-in-the-Loop Evaluation Log")
    history = st.session_state.eval_history

    if not history:
        st.info(
            "No predictions logged yet. Test characters or words in the **Inference & Explainability** tab "
            "and click **Mark Correct**, **Flag Error**, or **Log Unreviewed** to track real-world accuracy."
        )
    else:
        df_hist = pd.DataFrame(history)
        reviewed_df = df_hist[df_hist["Status"].isin(["Correct", "Incorrect"])]
        n_total = len(df_hist)
        n_reviewed = len(reviewed_df)
        n_correct = int((reviewed_df["Status"] == "Correct").sum())
        live_acc = (100.0 * n_correct / n_reviewed) if n_reviewed > 0 else 0.0
        avg_conf_all = float(df_hist["Confidence (%)"].mean())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Logged", n_total)
        k2.metric("Reviewed", n_reviewed)
        k3.metric("Live Accuracy", f"{live_acc:.1f}%" if n_reviewed > 0 else "—")
        k4.metric("Avg Confidence", f"{avg_conf_all:.1f}%")

        f_col, d_col, c_col = st.columns([1.4, 1.0, 0.8])
        status_filter = f_col.selectbox("Filter by status", ["All", "Correct", "Incorrect", "Unreviewed"], key="hist_filter")
        csv_bytes = df_hist.to_csv(index=False).encode("utf-8")
        d_col.download_button(
            "⬇️ Export CSV",
            data=csv_bytes,
            file_name="emnist_session_eval.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if c_col.button("🗑️ Clear Log", use_container_width=True):
            st.session_state.eval_history = []
            st.rerun()

        filtered_df = df_hist if status_filter == "All" else df_hist[df_hist["Status"] == status_filter]
        edited_df = st.data_editor(
            filtered_df,
            key="history_editor",
            use_container_width=True,
            hide_index=True,
            disabled=["ID", "Time", "Mode", "Source", "Prediction", "Confidence (%)", "Margin (%)", "Top-2"],
            column_config={
                "Status": st.column_config.SelectboxColumn(
                    "Status",
                    options=["Unreviewed", "Correct", "Incorrect"],
                    required=True,
                ),
                "Actual Label": st.column_config.TextColumn("Actual Label"),
            },
        )
        if st.button("Save Table Edits", key="save_hist_edits"):
            updates = {int(row["ID"]): (row["Status"], str(row["Actual Label"] or "")) for _, row in edited_df.iterrows()}
            for item in st.session_state.eval_history:
                if item["ID"] in updates:
                    item["Status"], item["Actual Label"] = updates[item["ID"]]
            st.toast("Evaluation log updated")
            st.rerun()

        if n_reviewed > 0:
            st.divider()
            g1, g2 = st.columns(2)
            with g1:
                st.markdown("**Average Confidence by Review Outcome**")
                conf_summary = reviewed_df.groupby("Status")["Confidence (%)"].mean()
                st.bar_chart(conf_summary, height=210)
            with g2:
                err_df = df_hist[df_hist["Status"] == "Incorrect"]
                st.markdown("**Flagged Misclassifications**")
                if err_df.empty:
                    st.success("Zero errors flagged so far in this session.")
                else:
                    show_cols = ["Prediction", "Actual Label", "Top-2", "Confidence (%)"]
                    st.dataframe(err_df[show_cols], use_container_width=True, hide_index=True)

with tab_arch:
    st.subheader("Network Architecture & Preprocessing Pipeline")
    a1, a2 = st.columns(2)

    with a1:
        st.markdown("**`HandwrittenCNN` Layer Summary**")
        arch_rows = [
            {"Stage": "Block 1", "Layers": "2× Conv2d(3×3) → BatchNorm2d → ReLU → MaxPool2d(2) → Dropout2d(0.15)", "Output Shape": "32 × 14 × 14"},
            {"Stage": "Block 2", "Layers": "2× Conv2d(3×3) → BatchNorm2d → ReLU → MaxPool2d(2) → Dropout2d(0.20)", "Output Shape": "64 × 7 × 7"},
            {"Stage": "Flatten", "Layers": "Reshape spatial feature volume", "Output Shape": "3,136"},
            {"Stage": "Dense Head", "Layers": "Linear(3136→192) → BatchNorm1d → ReLU → Dropout(0.35)", "Output Shape": "192"},
            {"Stage": "Output", "Layers": "Linear(192→47) → Softmax probabilities", "Output Shape": "47 classes"},
        ]
        st.dataframe(pd.DataFrame(arch_rows), use_container_width=True, hide_index=True)
        st.caption(
            "Grad-CAM hooks into the final convolutional activation (`features[:14]`, `64 × 14 × 14`) "
            "before the final pooling layer to keep spatial localization crisp."
        )

    with a2:
        st.markdown("**Why `EMNIST Balanced` (47 Classes)?**")
        st.markdown(
            "Unlike raw 62-class handwriting sets, `EMNIST Balanced` merges uppercase/lowercase pairs "
            "that are visually indistinguishable out of context and keeps separate labels only for distinct forms."
        )
        st.markdown(f"- **Digits (10):** `0–9`")
        st.markdown(f"- **Uppercase Letters (26):** `A–Z`")
        st.markdown(f"- **Distinct Lowercase (11):** `{', '.join(DISTINCT_LOWERCASE)}`")
        st.markdown(f"- **Merged Case Pairs (15):** `{', '.join(MERGED_CASE_PAIRS)}`")

    st.divider()
    st.markdown("**Known Visual Look-Alike Clusters**")
    cluster_rows = [
        {"Characters": " / ".join(sorted(group)), "Reason for Ambiguity": note}
        for group, note in LOOKALIKE_CLUSTERS[:8]
    ]
    st.dataframe(pd.DataFrame(cluster_rows), use_container_width=True, hide_index=True)