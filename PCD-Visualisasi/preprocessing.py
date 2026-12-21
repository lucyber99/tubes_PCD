"""Modul fungsi preprocessing citra catatan kuliah dan metrik kualitas citra."""

from __future__ import annotations

import re
from io import BytesIO
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


SUPPORTED_FORMATS = {"JPEG", "JPG", "PNG"}

COND_PERSPECTIVE = "Miring (Perspective / Skew)"
COND_LOWLIGHT = "Gelap (Low Illumination)"
COND_BLUR = "Blur (Blurred Image)"
COND_LOWCONTRAST = "Low Contrast"
COND_NORMAL = "Normal"

ALL_CONDITIONS = [
    COND_PERSPECTIVE,
    COND_LOWLIGHT,
    COND_BLUR,
    COND_LOWCONTRAST,
    COND_NORMAL,
]


def format_file_size(num_bytes: int) -> str:
    """Mengubah ukuran byte menjadi string yang mudah dibaca (KB atau MB)."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def load_and_validate_image(uploaded_file: Any) -> tuple[Image.Image, np.ndarray, dict[str, Any]]:
    """Membaca, memvalidasi, dan mengekstrak metadata file gambar upload.

    Args:
        uploaded_file: Objek file dari ``st.file_uploader`` atau stream sejenis.

    Returns:
        Tuple berisi:
        - ``pil_rgb``: Citra ``PIL.Image`` dalam mode RGB.
        - ``rgb_array``: Array NumPy ``uint8`` berdimensi (H, W, 3).
        - ``metadata``: Kamus informasi dimensi, format, mode warna, dan ukuran file.

    Raises:
        ValueError: Jika file kosong, rusak, atau formatnya tidak didukung.
    """
    if uploaded_file is None:
        raise ValueError("Tidak ada file gambar yang dipilih.")

    raw_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
    if not raw_bytes:
        raise ValueError("File gambar kosong atau tidak dapat dibaca.")

    try:
        with Image.open(BytesIO(raw_bytes)) as probe:
            image_format = (probe.format or "").upper()
            probe.verify()

        with Image.open(BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            original_mode = img.mode
            width, height = img.size
            if width <= 0 or height <= 0:
                raise ValueError("Dimensi gambar tidak valid.")
            if image_format and image_format not in SUPPORTED_FORMATS:
                raise ValueError(
                    f"Format gambar '{image_format}' tidak didukung. Gunakan JPG, JPEG, atau PNG."
                )
            pil_rgb = img.convert("RGB")
    except UnidentifiedImageError as exc:
        raise ValueError("File yang diunggah bukan gambar yang valid atau file rusak.") from exc
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Gagal memproses file gambar: {exc}") from exc

    rgb_array = np.array(pil_rgb, dtype=np.uint8)
    filename = getattr(uploaded_file, "name", "gambar_catatan")
    metadata = {
        "filename": filename,
        "format": image_format if image_format else "Tidak diketahui",
        "width": width,
        "height": height,
        "dimensions": f"{width} × {height} px",
        "size_bytes": len(raw_bytes),
        "size_formatted": format_file_size(len(raw_bytes)),
        "color_mode": original_mode,
    }
    return pil_rgb, rgb_array, metadata


def to_grayscale(image_rgb: np.ndarray) -> np.ndarray:
    """Mengonversi citra RGB menjadi citra grayscale 8-bit."""
    if image_rgb.ndim == 2:
        return image_rgb.astype(np.uint8, copy=True)
    if image_rgb.ndim == 3 and image_rgb.shape[2] == 4:
        return cv2.cvtColor(image_rgb, cv2.COLOR_RGBA2GRAY)
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)


def apply_otsu_threshold(gray_image: np.ndarray) -> tuple[np.ndarray, float]:
    """Menerapkan Otsu global thresholding pada citra grayscale.

    Returns:
        Tuple ``(citra_biner, nilai_threshold_otsu)``.
    """
    threshold_val, binary_image = cv2.threshold(
        gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return binary_image, float(threshold_val)


def run_baseline_pipeline(image_rgb: np.ndarray) -> dict[str, Any]:
    """Menjalankan pipeline Baseline: Input -> Grayscale -> Otsu Thresholding."""
    gray = to_grayscale(image_rgb)
    result, otsu_threshold = apply_otsu_threshold(gray)
    return {
        "gray": gray,
        "result": result,
        "otsu_threshold": otsu_threshold,
    }


def apply_sharpening(gray_image: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Meningkatkan ketajaman tepi tulisan menggunakan kernel konvolusi 3x3."""
    alpha = max(0.0, float(strength))
    if alpha == 0.0:
        return gray_image.copy()

    kernel = np.array(
        [
            [0.0, -alpha, 0.0],
            [-alpha, 1.0 + 4.0 * alpha, -alpha],
            [0.0, -alpha, 0.0],
        ],
        dtype=np.float32,
    )
    filtered = cv2.filter2D(gray_image, cv2.CV_32F, kernel)
    return np.clip(filtered, 0, 255).astype(np.uint8)


def apply_clahe(
    gray_image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: int = 8
) -> np.ndarray:
    """Meningkatkan kontras lokal menggunakan CLAHE (Contrast Limited Adaptive Histogram Equalization)."""
    safe_clip = max(0.1, float(clip_limit))
    safe_grid = max(1, int(tile_grid_size))
    clahe = cv2.createCLAHE(clipLimit=safe_clip, tileGridSize=(safe_grid, safe_grid))
    return clahe.apply(gray_image)


def apply_adaptive_threshold(
    gray_image: np.ndarray, block_size: int = 21, c_value: int = 10
) -> np.ndarray:
    """Menerapkan Adaptive Gaussian Thresholding untuk pencahayaan tidak merata."""
    safe_block = max(3, int(block_size))
    if safe_block % 2 == 0:
        safe_block += 1

    return cv2.adaptiveThreshold(
        gray_image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        safe_block,
        int(c_value),
    )


def run_proposed_pipeline(
    image_rgb: np.ndarray,
    sharpening_strength: float = 1.0,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid: int = 8,
    adaptive_block_size: int = 21,
    adaptive_c: int = 10,
) -> dict[str, np.ndarray]:
    """Menjalankan pipeline Metode Usulan: Grayscale -> Sharpening -> CLAHE -> Adaptive Thresholding."""
    gray = to_grayscale(image_rgb)
    sharpened = apply_sharpening(gray, strength=sharpening_strength)
    clahe_img = apply_clahe(
        sharpened, clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid
    )
    result = apply_adaptive_threshold(
        clahe_img, block_size=adaptive_block_size, c_value=adaptive_c
    )
    return {
        "gray": gray,
        "sharpened": sharpened,
        "clahe": clahe_img,
        "result": result,
    }


def _compute_normalized_sharpness(gray_image: np.ndarray) -> float:
    """Menghitung ketajaman ternormalisasi pada resolusi standar (max_side=800)."""
    h, w = gray_image.shape[:2]
    scale = min(1.0, 800.0 / float(max(1, max(h, w))))
    if scale < 1.0:
        resized = cv2.resize(gray_image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        resized = gray_image

    lo, hi = np.percentile(resized, (2.0, 98.0))
    norm = np.clip((resized.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1.0), 0, 255).astype(np.uint8)
    return float(cv2.Laplacian(norm, cv2.CV_64F).var())


def parse_condition_from_filename(filename: str) -> str | None:
    """Mengenali kondisi citra dari nama file (mengacu eksperimen_matlab/parseName.m)."""
    upper = re.sub(r"[_\-]+", " ", filename.upper())
    if any(tok in upper for tok in ("PERSPEKTIF", "MIRING", "SKEW")):
        return COND_PERSPECTIVE
    if any(tok in upper for tok in ("GELAP", "LOWLIGHT", "LOW LIGHT", "DARK")):
        return COND_LOWLIGHT
    if any(tok in upper for tok in ("BURAM", "BLUR")):
        return COND_BLUR
    if any(tok in upper for tok in ("KONTRAS RENDAH", "LOWCONTRAST", "LOW CONTRAST", "KONTRAS")):
        return COND_LOWCONTRAST
    if "NORMAL" in upper:
        return COND_NORMAL
    return None


def _is_perspective_skewed(corners: np.ndarray, image_shape: tuple[int, ...]) -> bool:
    """Memeriksa apakah 4 sudut dokumen menunjukkan kemiringan perspektif atau kertas utuh di atas meja."""
    h, w = image_shape[:2]
    img_area = float(h * w)
    quad_area = float(cv2.contourArea(corners.reshape(-1, 1, 2)))
    area_ratio = quad_area / max(1.0, img_area)

    tl, tr, br, bl = corners
    top_ang = abs(float(np.degrees(np.arctan2(tr[1] - tl[1], tr[0] - tl[0]))))
    left_dx = abs(float(bl[0] - tl[0])) / max(1.0, float(h))
    right_dx = abs(float(br[0] - tr[0])) / max(1.0, float(h))
    top_w = float(np.linalg.norm(tr - tl))
    bot_w = float(np.linalg.norm(br - bl))
    trapezoid_ratio = abs(top_w - bot_w) / max(1.0, max(top_w, bot_w))

    has_real_skew = (
        top_ang > 4.0
        or left_dx > 0.04
        or right_dx > 0.04
        or trapezoid_ratio > 0.05
    )
    if has_real_skew:
        return True

    # Tanpa kemiringan sudut, anggap perlu crop/perspektif hanya jika kertas benar-benar berada di dalam frame
    margin_x = 0.03 * float(w)
    margin_y = 0.03 * float(h)
    sides_inset = sum([
        min(tl[0], bl[0]) > margin_x,
        max(tr[0], br[0]) < (w - 1 - margin_x),
        min(tl[1], tr[1]) > margin_y,
        max(bl[1], br[1]) < (h - 1 - margin_y),
    ])
    return sides_inset >= 3 and area_ratio < 0.78


def detect_image_condition(
    image_rgb: np.ndarray,
    filename: str = "",
    perspective_detection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Mengklasifikasikan kondisi citra ke salah satu dari 5 kategori secara transparan."""
    from_name = parse_condition_from_filename(filename)
    if from_name is not None:
        return {
            "condition": from_name,
            "source": "nama_file",
            "reason": f"Terdeteksi dari pola nama file ({filename}).",
        }

    gray = to_grayscale(image_rgb)

    if (
        perspective_detection is not None
        and perspective_detection.get("success")
        and perspective_detection.get("corners") is not None
    ):
        corners = perspective_detection["corners"]
        if _is_perspective_skewed(corners, image_rgb.shape):
            quad_mask = np.zeros(gray.shape[:2], dtype=np.uint8)
            cv2.fillConvexPoly(quad_mask, np.round(corners).astype(np.int32), 255)
            in_vals = gray[quad_mask > 0]
            out_vals = gray[quad_mask == 0]
            if in_vals.size > 0 and out_vals.size > 0:
                in_mean = float(np.mean(in_vals))
                out_mean = float(np.mean(out_vals))
                # Pastikan objek yang terdeteksi memang kertas (lebih terang dari meja), bukan blok teks pada halaman gelap
                if in_mean > out_mean + 12.0 and float(np.percentile(in_vals, 85)) > 105.0:
                    return {
                        "condition": COND_PERSPECTIVE,
                        "source": "analisis_citra",
                        "reason": "Terdeteksi bidang kertas miring atau dikelilingi latar meja.",
                    }

    p05, p50, p95 = np.percentile(gray, (5.0, 50.0, 95.0))
    mean_val = float(np.mean(gray))
    contrast_span = float(p95 - p05)
    sharpness = _compute_normalized_sharpness(gray)

    if p50 < 105.0 or mean_val < 100.0:
        return {
            "condition": COND_LOWLIGHT,
            "source": "analisis_citra",
            "reason": f"Pencahayaan rendah (median intensitas {p50:.0f}, rata-rata {mean_val:.0f}).",
        }

    if contrast_span < 72.0:
        return {
            "condition": COND_LOWCONTRAST,
            "source": "analisis_citra",
            "reason": f"Rentang kontras sempit (P95 - P5 = {contrast_span:.1f}).",
        }

    if sharpness < 180.0:
        return {
            "condition": COND_BLUR,
            "source": "analisis_citra",
            "reason": f"Ketajaman tepi tulisan rendah (skor Laplacian ternormalisasi = {sharpness:.1f}).",
        }

    return {
        "condition": COND_NORMAL,
        "source": "analisis_citra",
        "reason": "Pencahayaan, ketajaman, dan kontras citra sudah berada pada kondisi baik.",
    }


def preprocess_low_light(image_rgb: np.ndarray) -> dict[str, Any]:
    """Kondisi Gelap: Adaptive Gamma Correction + Illumination Leveling + Soft Stretch + CLAHE."""
    gray = to_grayscale(image_rgb)
    smooth = cv2.bilateralFilter(gray, d=5, sigmaColor=20, sigmaSpace=20)

    p85 = float(np.percentile(smooth, 85))
    target_paper = 215.0
    gamma = float(np.clip(np.log(target_paper / 255.0) / np.log(max(p85, 18.0) / 255.0), 0.38, 0.85))
    gamma_img = np.clip(((smooth.astype(np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)

    k = max(21, (min(gray.shape[:2]) // 12) | 1)
    bg = cv2.medianBlur(cv2.dilate(smooth, np.ones((7, 7), np.uint8)), k)
    div_img = cv2.divide(smooth, np.maximum(bg, 10), scale=220)

    blended = cv2.addWeighted(div_img, 0.70, gamma_img, 0.30, 0)
    lo, hi = np.percentile(blended, (1.5, 98.5))
    balanced = np.clip((blended.astype(np.float32) - lo) * 205.0 / max(hi - lo, 1.0) + 25.0, 0, 240).astype(np.uint8)
    enhanced = apply_clahe(balanced, clip_limit=1.5, tile_grid_size=8)
    binary = apply_adaptive_threshold(enhanced, block_size=25, c_value=10)

    return {
        "condition": COND_LOWLIGHT,
        "problem_desc": "Foto memiliki pencahayaan rendah sehingga kertas tampak gelap dan tulisan kurang menonjol.",
        "method_name": f"Adaptive Gamma Correction (γ={gamma:.2f}) + Illumination Leveling + CLAHE",
        "method_detail": (
            "Menghaluskan noise gelap dengan bilateral filter, mengangkat pencahayaan dengan Gamma Correction "
            "dan normalisasi latar (background division) agar kertas terang tanpa overexposed, menjaga tinta tetap gelap, "
            "lalu mempertajam kontras lokal dengan CLAHE ringan dan Adaptive Thresholding."
        ),
        "gray": gray,
        "enhanced": enhanced,
        "binary": binary,
        "note": None,
    }


def _wiener_deblur_fft(gray_image: np.ndarray, sigma: float = 1.45, k_reg: float = 0.045) -> np.ndarray:
    """Restorasi blur ringan menggunakan Wiener Deconvolution di domain frekuensi FFT."""
    h, w = gray_image.shape[:2]
    pad = 24
    padded = cv2.copyMakeBorder(
        gray_image.astype(np.float32) / 255.0, pad, pad, pad, pad, cv2.BORDER_REFLECT
    )
    ph, pw = padded.shape
    fy = np.fft.fftfreq(ph)[:, None]
    fx = np.fft.fftfreq(pw)[None, :]

    psf_fft = np.exp(-2.0 * (np.pi ** 2) * (sigma ** 2) * (fx ** 2 + fy ** 2))
    img_fft = np.fft.fft2(padded)
    wiener_filter = np.conj(psf_fft) / (np.abs(psf_fft) ** 2 + k_reg)
    restored = np.real(np.fft.ifft2(img_fft * wiener_filter))
    cropped = restored[pad : pad + h, pad : pad + w]
    return np.clip(cropped * 255.0, 0, 255).astype(np.uint8)


def preprocess_blur(image_rgb: np.ndarray) -> dict[str, Any]:
    """Kondisi Blur: Bilateral Noise Guard + Wiener Deconvolution + Unsharp Masking."""
    gray = to_grayscale(image_rgb)
    sharpness_in = _compute_normalized_sharpness(gray)

    denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=14, sigmaSpace=14)
    wiener_img = _wiener_deblur_fft(denoised, sigma=1.45, k_reg=0.045)
    blurred_ref = cv2.GaussianBlur(wiener_img, (0, 0), sigmaX=1.2, sigmaY=1.2)
    enhanced = np.clip(
        cv2.addWeighted(wiener_img, 1.55, blurred_ref, -0.55, 0), 0, 255
    ).astype(np.uint8)
    binary = apply_adaptive_threshold(enhanced, block_size=21, c_value=8)

    note = None
    if sharpness_in < 30.0:
        note = (
            "Tingkat blur pada foto tergolong parah (detail tepi frekuensi tinggi sudah banyak hilang). "
            "Hasil menampilkan pemulihan terbaik tanpa mengarang detail huruf yang tidak ada di citra asli."
        )

    return {
        "condition": COND_BLUR,
        "problem_desc": "Tulisan tampak kabur/tidak fokus sehingga batas goresan huruf melebar.",
        "method_name": "Bilateral Filter + Wiener Deconvolution (FFT) + Unsharp Masking",
        "method_detail": (
            "Meredam noise sebelum penajaman dengan bilateral filter, memulihkan ketajaman fokus melalui "
            "Wiener Filter ter-regularisasi di domain frekuensi, lalu mempertegas tepi tulisan dengan Unsharp Masking terkendali."
        ),
        "gray": gray,
        "enhanced": enhanced,
        "binary": binary,
        "note": note,
    }


def preprocess_low_contrast(image_rgb: np.ndarray) -> dict[str, Any]:
    """Kondisi Low Contrast: Percentile Contrast Stretching + CLAHE."""
    gray = to_grayscale(image_rgb)
    lo, hi = np.percentile(gray, (1.5, 98.5))
    stretched = np.clip(
        (gray.astype(np.float32) - lo) * 235.0 / max(hi - lo, 1.0) + 10.0, 0, 255
    ).astype(np.uint8)
    enhanced = apply_clahe(stretched, clip_limit=2.0, tile_grid_size=8)
    binary = apply_adaptive_threshold(enhanced, block_size=25, c_value=10)

    return {
        "condition": COND_LOWCONTRAST,
        "problem_desc": "Perbedaan intensitas antara tinta tulisan dan kertas sangat kecil sehingga teks tampak pudar.",
        "method_name": "Contrast Stretching (P1.5–P98.5) + CLAHE",
        "method_detail": (
            "Meregangkan rentang dinamis piksel agar latar kertas lebih terang dan tinta tulisan lebih gelap, "
            "kemudian meratakan kontras lokal dengan CLAHE sebelum Adaptive Thresholding."
        ),
        "gray": gray,
        "enhanced": enhanced,
        "binary": binary,
        "note": None,
    }


def preprocess_normal(image_rgb: np.ndarray) -> dict[str, Any]:
    """Kondisi Normal: Konversi Grayscale Natural + Binarisasi Adaptif Ringan."""
    gray = to_grayscale(image_rgb)
    enhanced = gray.copy()
    gentle = cv2.GaussianBlur(gray, (0, 0), sigmaX=0.8, sigmaY=0.8)
    binary = apply_adaptive_threshold(gentle, block_size=25, c_value=10)

    return {
        "condition": COND_NORMAL,
        "problem_desc": "Foto sudah memiliki pencahayaan, ketajaman, dan kontras yang baik.",
        "method_name": "Natural Grayscale Preservation + Adaptive Thresholding Ringan",
        "method_detail": (
            "Mempertahankan tampilan grayscale alami tanpa over-sharpening atau perubahan kecerahan berlebih, "
            "lalu menerapkan smoothing ringan dan Adaptive Thresholding untuk keluaran biner siap OCR."
        ),
        "gray": gray,
        "enhanced": enhanced,
        "binary": binary,
        "note": None,
    }


def run_condition_preprocessing(image_rgb: np.ndarray, condition: str) -> dict[str, Any]:
    """Menjalankan pipeline preprocessing yang sesuai dengan kondisi citra non-perspektif."""
    if condition == COND_LOWLIGHT:
        return preprocess_low_light(image_rgb)
    if condition == COND_BLUR:
        return preprocess_blur(image_rgb)
    if condition == COND_LOWCONTRAST:
        return preprocess_low_contrast(image_rgb)
    return preprocess_normal(image_rgb)


def encode_image_to_png(image_array: np.ndarray) -> bytes:
    """Mengonversi array citra menjadi byte PNG tanpa kompresi lossy."""
    pil_image = Image.fromarray(image_array)
    buffer = BytesIO()
    pil_image.save(buffer, format="PNG")
    return buffer.getvalue()


def compute_rms_contrast(image_array: np.ndarray) -> float:
    """Menghitung RMS Contrast (standar deviasi intensitas piksel grayscale)."""
    gray = to_grayscale(image_array)
    return float(np.std(gray.astype(np.float64)))


def compute_psnr(reference_array: np.ndarray, target_array: np.ndarray) -> float:
    """Menghitung Peak Signal-to-Noise Ratio (dB) terhadap citra referensi."""
    ref_gray = to_grayscale(reference_array).astype(np.float64)
    tgt_gray = to_grayscale(target_array).astype(np.float64)
    if ref_gray.shape != tgt_gray.shape:
        tgt_gray = cv2.resize(
            tgt_gray, (ref_gray.shape[1], ref_gray.shape[0]), interpolation=cv2.INTER_NEAREST
        )
    mse = float(np.mean((ref_gray - tgt_gray) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def compute_ssim(reference_array: np.ndarray, target_array: np.ndarray) -> float:
    """Menghitung Structural Similarity Index (SSIM) terhadap citra referensi."""
    ref_gray = to_grayscale(reference_array).astype(np.float64)
    tgt_gray = to_grayscale(target_array).astype(np.float64)
    if ref_gray.shape != tgt_gray.shape:
        tgt_gray = cv2.resize(
            tgt_gray, (ref_gray.shape[1], ref_gray.shape[0]), interpolation=cv2.INTER_NEAREST
        )

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu1 = cv2.GaussianBlur(ref_gray, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(tgt_gray, (11, 11), 1.5)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(ref_gray ** 2, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(tgt_gray ** 2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(ref_gray * tgt_gray, (11, 11), 1.5) - mu1_mu2

    numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)

    ssim_map = numerator / denominator
    return float(np.mean(ssim_map))
