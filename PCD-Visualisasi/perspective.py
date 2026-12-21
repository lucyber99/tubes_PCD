"""Modul deteksi area dokumen dan koreksi perspektif (mengacu pada eksperimen_matlab)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _order_corners_matlab(quad_pts: np.ndarray) -> np.ndarray | None:
    """Mengurutkan 4 titik sudut menjadi [TL, TR, BR, BL] mengikuti logika findCorners.m.

    Langkah:
    1. Urutkan searah jarum jam terhadap centroid menggunakan atan2.
    2. Pilih sisi atas yang mengarah kiri-ke-kanan paling mendekati horizontal
       (dengan prioritas sisi pendek jika ada kandidat bersudut serupa, sesuai
       kertas catatan portrait pada findCorners.m, tanpa memutar kertas lanskap 90°).
    """
    pts = np.asarray(quad_pts, dtype=np.float64).reshape(4, 2)
    centroid = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])
    ordered = pts[np.argsort(angles)]

    # Evaluasi tiap sisi searah jarum jam (a -> b): sisi atas mengarah ke kanan (dx > 0)
    # sehingga |atan2d(dy, dx)| kecil.
    candidates: list[tuple[float, bool, int]] = []
    for s in range(4):
        a = ordered[s]
        b = ordered[(s + 1) % 4]
        d = ordered[(s + 2) % 4]
        is_shorter = np.linalg.norm(b - a) <= np.linalg.norm(d - b) * 1.05
        ang = abs(float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0]))))
        candidates.append((ang, is_shorter, s))

    # Prioritaskan sisi pendek yang mendekati horizontal (sesuai findCorners.m untuk portrait)
    portrait_edges = [c for c in candidates if c[1] and c[0] <= 55.0]
    if portrait_edges:
        best_idx = min(portrait_edges, key=lambda item: item[0])[2]
    else:
        # Fallback untuk kertas lanskap atau kemiringan ekstrem: pilih sisi paling horizontal
        best_idx = min(candidates, key=lambda item: item[0])[2]

    indices = [(best_idx + offset) % 4 for offset in range(4)]
    return ordered[indices].astype(np.float32)


def _quad_interior_angles_ok(pts: np.ndarray, min_deg: float = 35.0, max_deg: float = 145.0) -> bool:
    """Memeriksa sudut dalam segiempat agar tidak terlalu lancip atau tumpul (anti distorsi)."""
    for i in range(4):
        p_prev = pts[(i - 1) % 4]
        p_curr = pts[i]
        p_next = pts[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-3 or n2 < 1e-3:
            return False
        cos_theta = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        deg = float(np.degrees(np.arccos(cos_theta)))
        if deg < min_deg or deg > max_deg:
            return False
    return True


def validate_document_corners(
    corners: np.ndarray | None,
    image_shape: tuple[int, ...],
    min_area_ratio: float = 0.05,
    max_aspect_ratio: float = 5.5,
) -> tuple[bool, str]:
    """Memvalidasi 4 titik sudut dokumen agar tidak menghasilkan transformasi cacat."""
    if corners is None:
        return False, "Empat sudut dokumen tidak ditemukan."

    pts = np.asarray(corners, dtype=np.float32)
    if pts.shape != (4, 2) or not np.all(np.isfinite(pts)):
        return False, "Koordinat sudut dokumen tidak valid."

    height, width = image_shape[:2]
    img_area = float(height * width)
    if img_area <= 0:
        return False, "Dimensi gambar tidak valid."

    poly = pts.reshape(-1, 1, 2)
    if not cv2.isContourConvex(poly):
        return False, "Keempat sudut tidak membentuk segiempat cembung yang valid."

    if not _quad_interior_angles_ok(pts):
        return False, "Bentuk segiempat sudut terlalu miring atau tidak menyerupai bidang kertas."

    area = float(cv2.contourArea(poly))
    if area < min_area_ratio * img_area:
        return False, "Area dokumen yang terdeteksi terlalu kecil (< 5% luas gambar)."

    tl, tr, br, bl = pts
    out_w = max(float(np.linalg.norm(tr - tl)), float(np.linalg.norm(br - bl)))
    out_h = max(float(np.linalg.norm(bl - tl)), float(np.linalg.norm(br - tr)))
    if out_w < 32.0 or out_h < 32.0:
        return False, "Ukuran bidang hasil koreksi perspektif terlalu kecil."

    aspect = max(out_w / out_h, out_h / out_w)
    if aspect > max_aspect_ratio:
        return False, "Rasio aspek bidang dokumen terlalu ekstrem."

    return True, "Valid"


def _border_stats(mask: np.ndarray) -> tuple[int, float]:
    """Menghitung jumlah sudut gambar yang disentuh mask dan rasio tepi gambar yang tertutup mask."""
    h, w = mask.shape[:2]
    margin = max(2, int(round(0.02 * min(h, w))))
    corners = [
        np.any(mask[:margin, :margin] > 0),
        np.any(mask[:margin, w - margin :] > 0),
        np.any(mask[h - margin :, w - margin :] > 0),
        np.any(mask[h - margin :, :margin] > 0),
    ]
    corners_touched = int(sum(1 for flag in corners if flag))

    top = mask[0, :] > 0
    bottom = mask[h - 1, :] > 0
    left = mask[:, 0] > 0
    right = mask[:, w - 1] > 0
    border_pixels = int(top.sum() + bottom.sum() + left.sum() + right.sum())
    border_ratio = border_pixels / float(max(1, 2 * (h + w)))
    return corners_touched, border_ratio


def _intersect_lines(line1: tuple[float, float, float, float], line2: tuple[float, float, float, float]) -> np.ndarray | None:
    """Menghitung titik potong dua garis berparameter (vx, vy, x0, y0) dari cv2.fitLine."""
    vx1, vy1, x1, y1 = line1
    vx2, vy2, x2, y2 = line2
    det = vx1 * (-vy2) - vy1 * (-vx2)
    if abs(det) < 1e-6:
        return None
    dx = x2 - x1
    dy = y2 - y1
    t = (dx * (-vy2) - dy * (-vx2)) / det
    return np.array([x1 + t * vx1, y1 + t * vy1], dtype=np.float32)


def _refine_quad_from_contour(contour: np.ndarray, quad: np.ndarray, img_shape: tuple[int, int]) -> np.ndarray:
    """Mempertajam posisi 4 sudut dengan mencocokkan garis lurus pada tiap sisi kontur kertas."""
    pts_cnt = contour.reshape(-1, 2).astype(np.float64)
    h, w = img_shape[:2]
    max_shift = 0.08 * max(h, w)
    edge_lines: list[tuple[float, float, float, float] | None] = []

    for i in range(4):
        a = quad[i].astype(np.float64)
        b = quad[(i + 1) % 4].astype(np.float64)
        ab = b - a
        length = float(np.linalg.norm(ab))
        if length < 10.0:
            edge_lines.append(None)
            continue
        u = ab / length
        n = np.array([-u[1], u[0]])

        rel = pts_cnt - a
        proj = rel @ u
        perp = np.abs(rel @ n)
        # Ambil titik di bagian tengah sisi (t in [0.15, 0.85]) agar bebas lengkungan sudut morfologi
        band = max(4.0, 0.03 * length)
        inliers = pts_cnt[(proj >= 0.15 * length) & (proj <= 0.85 * length) & (perp <= band)]
        if len(inliers) < 6:
            edge_lines.append(None)
            continue

        line = cv2.fitLine(inliers.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        edge_lines.append((float(line[0]), float(line[1]), float(line[2]), float(line[3])))

    if any(line is None for line in edge_lines):
        return quad

    refined = np.zeros((4, 2), dtype=np.float32)
    for i in range(4):
        pt = _intersect_lines(edge_lines[(i - 1) % 4], edge_lines[i])  # type: ignore[arg-type]
        if pt is None or np.linalg.norm(pt - quad[i]) > max_shift:
            return quad
        refined[i] = pt

    refined[:, 0] = np.clip(refined[:, 0], 0.0, float(w - 1))
    refined[:, 1] = np.clip(refined[:, 1], 0.0, float(h - 1))
    if not cv2.isContourConvex(refined.reshape(-1, 1, 2)):
        return quad
    return refined


def _evaluate_binary_candidate(
    raw_mask: np.ndarray,
    gray_small: np.ndarray,
    se: np.ndarray,
    allow_fill_holes: bool = True,
) -> dict[str, Any] | None:
    """Mengevaluasi satu mask biner kandidat kertas dan menolak mask background meja."""
    h, w = raw_mask.shape[:2]
    total_pixels = float(h * w)

    # Tolak jika mask awal sudah menempel pada mayoritas tepi/sudut gambar (ciri khas meja/background)
    corners_raw, border_raw = _border_stats(raw_mask)
    if corners_raw >= 3 or border_raw > 0.55:
        return None

    bw = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, se)
    area_before_fill = float(np.count_nonzero(bw))

    if allow_fill_holes:
        ext_cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not ext_cnts:
            return None
        filled = np.zeros_like(bw)
        cv2.drawContours(filled, ext_cnts, -1, 255, thickness=cv2.FILLED)
        area_after_fill = float(np.count_nonzero(filled))
        # Jika fill_holes melonjak drastis (>35%), berarti mask mengelilingi lubang besar (meja melingkari kertas)
        if area_before_fill <= 0 or area_after_fill > 1.35 * area_before_fill:
            return None
        bw = filled

    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, se)

    # Ambil komponen terbesar (setara bwareafilt(bw, 1))
    num_labels, cc_labels, stats, _ = cv2.connectedComponentsWithStats(bw)
    if num_labels <= 1:
        return None
    largest_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = float(stats[largest_idx, cv2.CC_STAT_AREA])
    frac = area / total_pixels
    if frac < 0.08 or frac > 0.90:
        return None

    largest_mask = (cc_labels == largest_idx).astype(np.uint8) * 255
    corners_post, border_post = _border_stats(largest_mask)
    if corners_post >= 3 or border_post > 0.55:
        return None

    cnts, _ = cv2.findContours(largest_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    contour = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    if hull_area <= 0.0:
        return None

    solidity = min(1.0, area / hull_area)
    if solidity < 0.84:
        return None

    # Sederhanakan convex hull menjadi tepat 4 titik sudut (setara reducepoly)
    perim = float(cv2.arcLength(hull, True))
    quad_small: np.ndarray | None = None
    for tol in np.linspace(0.005, 0.15, 60):
        approx = cv2.approxPolyDP(hull, float(tol) * perim, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quad_small = approx.reshape(4, 2).astype(np.float32)
            break

    if quad_small is None:
        return None

    quad_refined = _refine_quad_from_contour(contour, quad_small, (h, w))
    if not _quad_interior_angles_ok(quad_refined):
        return None

    # Hitung IoU antara segiempat sudut dengan mask segmentasi untuk mencegah sudut melenceng ke meja
    quad_mask = np.zeros_like(largest_mask)
    cv2.fillConvexPoly(quad_mask, np.round(quad_refined).astype(np.int32), 255)
    inter = float(np.count_nonzero((largest_mask > 0) & (quad_mask > 0)))
    union = float(np.count_nonzero((largest_mask > 0) | (quad_mask > 0)))
    iou = inter / max(1.0, union)
    if iou < 0.82:
        return None

    # Prior kecerahan: kertas catatan umumnya lebih terang dibanding meja di sekitarnya
    in_vals = gray_small[quad_mask > 0]
    out_vals = gray_small[quad_mask == 0]
    brightness_bonus = 1.0
    if in_vals.size > 0 and out_vals.size > 0:
        diff = float(np.mean(in_vals) - np.mean(out_vals))
        brightness_bonus = 1.18 if diff > 10.0 else (0.85 if diff < -12.0 else 1.0)

    score = solidity * iou * float(np.sqrt(frac)) * brightness_bonus
    return {
        "score": score,
        "quad_small": quad_refined,
        "mask_small": largest_mask,
    }


def _build_illumination_normalized_features(smoothed_rgb: np.ndarray) -> np.ndarray:
    """Menghasilkan fitur Lab dengan L dinormalisasi untuk tahan bayangan/pencahayaan miring."""
    lab = cv2.cvtColor(smoothed_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    sigma = max(15.0, max(h, w) * 0.12)
    bg_l = cv2.GaussianBlur(lab[:, :, 0], (0, 0), sigmaX=sigma, sigmaY=sigma)
    l_norm = np.clip((lab[:, :, 0] / np.maximum(bg_l, 1.0)) * 128.0, 0, 255)
    # Bobot lebih besar pada kanal kecerahan ternormalisasi dan tetap pertahankan chroma (a, b)
    feats = np.stack([l_norm * 1.4, lab[:, :, 1], lab[:, :, 2]], axis=2)
    return feats.reshape((-1, 3)).astype(np.float32)


def _kmeans_candidates(
    features: np.ndarray,
    shape_hw: tuple[int, int],
    k_clusters: int,
    gray_small: np.ndarray,
    se: np.ndarray,
) -> list[dict[str, Any]]:
    """Menjalankan segmentasi K-means dan mengevaluasi tiap klaster."""
    h, w = shape_hw
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0)
    cv2.setRNGSeed(0)
    _, labels, _ = cv2.kmeans(
        features, k_clusters, None, criteria, attempts=3, flags=cv2.KMEANS_PP_CENTERS
    )
    label_map = labels.reshape((h, w))

    results: list[dict[str, Any]] = []
    for k in range(k_clusters):
        raw_mask = (label_map == k).astype(np.uint8) * 255
        cand = _evaluate_binary_candidate(raw_mask, gray_small, se, allow_fill_holes=True)
        if cand is not None:
            results.append(cand)
    return results


def _canny_contour_candidates(
    gray_small: np.ndarray, se: np.ndarray
) -> list[dict[str, Any]]:
    """Kandidat tambahan berbasis kontur tepi Canny (referensi eksperimen_lanjutan/eksperimen.py)."""
    blurred = cv2.GaussianBlur(gray_small, (5, 5), 0)
    edges = cv2.Canny(blurred, 30, 100)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = gray_small.shape[:2]
    results: list[dict[str, Any]] = []
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(c) < 0.08 * (h * w):
            continue
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mask, [c], -1, 255, thickness=cv2.FILLED)
        cand = _evaluate_binary_candidate(mask, gray_small, se, allow_fill_holes=False)
        if cand is not None:
            results.append(cand)
    return results


def find_document_corners(image_rgb: np.ndarray) -> dict[str, Any]:
    """Mendeteksi area dokumen dan 4 titik sudut mengacu pada eksperimen_matlab/findCorners.m.

    Perbaikan terhadap versi awal:
    - Menolak klaster background meja (yang menempel pada >= 3 sudut foto, > 55% tepi foto,
      atau membengkak akibat pengisian lubang di sekeliling kertas).
    - Menambahkan segmentasi tahan bayangan (Lab ternormalisasi) dan kandidat kontur Canny
      bila K-means RGB standar terpecah oleh pencahayaan tidak merata.
    - Memvalidasi kesesuaian segiempat (IoU >= 0.82 & sudut interior wajar) serta
      mempertajam sudut dengan line fitting pada sisi lurus kontur kertas.
    """
    orig_h, orig_w = image_rgb.shape[:2]
    sc = 4 if min(orig_h, orig_w) >= 200 else max(1, min(4, min(orig_h, orig_w) // 60))

    small_w = max(1, int(round(orig_w / sc)))
    small_h = max(1, int(round(orig_h / sc)))
    resized = cv2.resize(image_rgb, (small_w, small_h), interpolation=cv2.INTER_AREA)
    smoothed = cv2.GaussianBlur(resized, (0, 0), sigmaX=2.0, sigmaY=2.0)
    gray_small = cv2.cvtColor(smoothed, cv2.COLOR_RGB2GRAY)

    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))  # setara strel('disk', 5)

    # 1. Utama: K-means 3 klaster pada RGB (sesuai findCorners.m)
    rgb_features = smoothed.reshape((-1, 3)).astype(np.float32)
    candidates = _kmeans_candidates(rgb_features, (small_h, small_w), 3, gray_small, se)

    # 2. Tambahan: K-means pada Lab ternormalisasi (K=2 dan K=3) untuk kondisi bayangan/kontras rendah
    norm_features = _build_illumination_normalized_features(smoothed)
    candidates.extend(_kmeans_candidates(norm_features, (small_h, small_w), 2, gray_small, se))
    candidates.extend(_kmeans_candidates(norm_features, (small_h, small_w), 3, gray_small, se))

    # 3. Tambahan: kontur tepi Canny bila belum ada kandidat kuat
    if not candidates:
        candidates.extend(_canny_contour_candidates(gray_small, se))

    if not candidates:
        return {
            "success": False,
            "corners": None,
            "mask": None,
            "reason": "Tidak ditemukan bidang kertas catatan yang valid (area atau batas kertas tidak cukup jelas).",
        }

    best = max(candidates, key=lambda item: item["score"])
    ordered_small = _order_corners_matlab(best["quad_small"])
    mask_full = cv2.resize(best["mask_small"], (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

    if ordered_small is None:
        return {
            "success": False,
            "corners": None,
            "mask": mask_full,
            "reason": "Gagal mengurutkan keempat titik sudut dokumen.",
        }

    corners_full = ordered_small * float(sc)
    corners_full[:, 0] = np.clip(corners_full[:, 0], 0.0, float(orig_w - 1))
    corners_full[:, 1] = np.clip(corners_full[:, 1], 0.0, float(orig_h - 1))

    valid, msg = validate_document_corners(corners_full, image_rgb.shape)
    if not valid:
        return {
            "success": False,
            "corners": None,
            "mask": mask_full,
            "reason": msg,
        }

    return {
        "success": True,
        "corners": corners_full,
        "mask": mask_full,
        "reason": "Deteksi area dan 4 sudut dokumen berhasil.",
    }


def warp_perspective_document(
    image_rgb: np.ndarray, corners: np.ndarray
) -> tuple[np.ndarray, tuple[int, int]]:
    """Melakukan transformasi perspektif (homography) setara autoPerspective.m / fitgeotrans + imwarp."""
    valid, msg = validate_document_corners(corners, image_rgb.shape)
    if not valid:
        raise ValueError(msg)

    pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    tl, tr, br, bl = pts

    out_w = int(round(max(float(np.linalg.norm(tr - tl)), float(np.linalg.norm(br - bl)))))
    out_h = int(round(max(float(np.linalg.norm(bl - tl)), float(np.linalg.norm(br - tr)))))

    dst = np.array(
        [[0.0, 0.0], [float(out_w - 1), 0.0], [float(out_w - 1), float(out_h - 1)], [0.0, float(out_h - 1)]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(pts, dst)
    warped = cv2.warpPerspective(image_rgb, matrix, (out_w, out_h), flags=cv2.INTER_LINEAR)
    return warped, (out_w, out_h)


def crop_paper(image_array: np.ndarray) -> np.ndarray:
    """Memotong area luar kertas mengikuti logika eksperimen_matlab/cropPaper.m."""
    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY) if image_array.ndim == 3 else image_array
    orig_h, orig_w = gray.shape[:2]
    sc = 4 if min(orig_h, orig_w) >= 200 else max(1, min(4, min(orig_h, orig_w) // 60))

    small = cv2.resize(
        gray,
        (max(1, int(round(orig_w / sc))), max(1, int(round(orig_h / sc)))),
        interpolation=cv2.INTER_AREA,
    )
    sm = cv2.GaussianBlur(small, (0, 0), sigmaX=2.0, sigmaY=2.0)
    _, bw = cv2.threshold(sm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    ext_cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(bw)
    if ext_cnts:
        cv2.drawContours(filled, ext_cnts, -1, 255, thickness=cv2.FILLED)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))  # setara strel('disk', 3)
    bw = cv2.morphologyEx(filled, cv2.MORPH_OPEN, se)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(bw)
    if num_labels <= 1:
        return image_array.copy()

    largest_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = float(stats[largest_idx, cv2.CC_STAT_AREA])
    if area < 0.15 * float(bw.size):
        return image_array.copy()

    x = float(stats[largest_idx, cv2.CC_STAT_LEFT]) * sc
    y = float(stats[largest_idx, cv2.CC_STAT_TOP]) * sc
    w = float(stats[largest_idx, cv2.CC_STAT_WIDTH]) * sc
    h = float(stats[largest_idx, cv2.CC_STAT_HEIGHT]) * sc

    margin = 0.02 * min(w, h)
    x1 = max(0, int(round(x + margin)))
    y1 = max(0, int(round(y + margin)))
    x2 = min(orig_w, int(round(x + w - margin)))
    y2 = min(orig_h, int(round(y + h - margin)))
    if x2 <= x1 or y2 <= y1:
        return image_array.copy()

    return image_array[y1:y2, x1:x2].copy()


def draw_document_detection_overlay(
    image_rgb: np.ndarray,
    corners: np.ndarray | None,
    mask: np.ndarray | None = None,
    show_grid: bool = False,
) -> np.ndarray:
    """Membuat visualisasi deteksi area dokumen dan 4 titik sudut [TL, TR, BR, BL]."""
    canvas = image_rgb.copy()
    h, w = canvas.shape[:2]

    if mask is not None and mask.shape[:2] == (h, w):
        tint = canvas.copy()
        tint[mask > 0] = (
            0.78 * tint[mask > 0] + 0.22 * np.array([56, 189, 248], dtype=np.float32)
        ).astype(np.uint8)
        canvas = tint

    if show_grid:
        for pct in (20, 40, 60, 80):
            gx = int(round((pct / 100.0) * w))
            gy = int(round((pct / 100.0) * h))
            cv2.line(canvas, (gx, 0), (gx, h), (148, 163, 184), 1, cv2.LINE_AA)
            cv2.line(canvas, (0, gy), (w, gy), (148, 163, 184), 1, cv2.LINE_AA)
            font_scale = max(0.45, min(w, h) / 1400.0)
            cv2.putText(canvas, f"{pct}%", (gx + 4, 24), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (226, 232, 240), 2, cv2.LINE_AA)
            cv2.putText(canvas, f"{pct}%", (6, max(20, gy - 6)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (226, 232, 240), 2, cv2.LINE_AA)

    if corners is None:
        return canvas

    pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    pts_int = np.round(pts).astype(np.int32)

    overlay = canvas.copy()
    cv2.fillPoly(overlay, [pts_int], color=(37, 99, 235))
    canvas = cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0.0)

    thickness = max(2, int(round(min(h, w) / 220.0)))
    cv2.polylines(canvas, [pts_int], isClosed=True, color=(56, 189, 248), thickness=thickness, lineType=cv2.LINE_AA)

    radius = max(7, int(round(min(h, w) / 75.0)))
    font_scale = max(0.55, min(h, w) / 950.0)
    labels = ["1:TL", "2:TR", "3:BR", "4:BL"]
    for idx, (pt, label) in enumerate(zip(pts_int, labels)):
        cx, cy = int(pt[0]), int(pt[1])
        cv2.circle(canvas, (cx, cy), radius + 2, (15, 23, 42), -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), radius, (245, 158, 11) if idx == 0 else (34, 211, 238), -1, cv2.LINE_AA)
        tx = int(np.clip(cx + radius + 6, 8, max(8, w - 85)))
        ty = int(np.clip(cy + 6, 24, max(24, h - 10)))
        cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (15, 23, 42), 4, cv2.LINE_AA)
        cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (248, 250, 252), 2, cv2.LINE_AA)

    return canvas
