"""Dashboard Perbaikan Foto Catatan Kuliah Sebelum OCR (5 Kondisi Citra)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st

from perspective import (
    draw_document_detection_overlay,
    find_document_corners,
    validate_document_corners,
    warp_perspective_document,
)
from preprocessing import (
    ALL_CONDITIONS,
    COND_PERSPECTIVE,
    detect_image_condition,
    encode_image_to_png,
    load_and_validate_image,
    run_baseline_pipeline,
    run_condition_preprocessing,
    run_proposed_pipeline,
)


st.set_page_config(
    page_title="Perbaikan Kualitas Citra Catatan Kuliah",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed",
)


MINIMAL_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at top right, #122244 0%, #0B1324 52%, #080F1D 100%);
        color: #F1F5F9;
        font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
    }

    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }
    .stDeployButton {
        display: none;
    }
    footer {
        visibility: hidden;
    }

    .hero-box {
        background: linear-gradient(135deg, #111F3D 0%, #0E172C 70%, #13284F 100%);
        border: 1px solid rgba(59, 130, 246, 0.28);
        border-radius: 14px;
        padding: 1.35rem 1.65rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 28px rgba(2, 6, 23, 0.4);
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 0;
        line-height: 1.25;
    }
    .hero-desc {
        font-size: 0.95rem;
        color: #CBD5E1;
        margin: 0.45rem 0 0 0;
        line-height: 1.55;
    }

    .summary-card {
        background: rgba(17, 28, 51, 0.9);
        border: 1px solid rgba(59, 130, 246, 0.25);
        border-left: 4px solid #3B82F6;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin: 0.75rem 0 1.05rem 0;
    }
    .summary-badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.16);
        border: 1px solid rgba(56, 189, 248, 0.4);
        color: #7DD3FC;
        font-size: 0.75rem;
        font-weight: 700;
        padding: 0.16rem 0.6rem;
        border-radius: 999px;
        margin-bottom: 0.45rem;
    }
    .summary-line {
        font-size: 0.9rem;
        color: #E2E8F0;
        line-height: 1.55;
        margin: 0.18rem 0;
    }
    .summary-sub {
        font-size: 0.83rem;
        color: #94A3B8;
        margin-top: 0.35rem;
        line-height: 1.45;
    }

    .panel-header {
        background: #0F1930;
        border: 1px solid rgba(59, 130, 246, 0.25);
        border-bottom: none;
        border-radius: 10px 10px 0 0;
        padding: 0.58rem 0.9rem;
        font-size: 0.92rem;
        font-weight: 700;
        color: #E2E8F0;
    }

    .stage-subnote {
        font-size: 0.8rem;
        color: #94A3B8;
        margin-top: 0.2rem;
        margin-bottom: 0.65rem;
    }

    .empty-notice {
        background: rgba(15, 25, 48, 0.72);
        border: 1px dashed rgba(96, 165, 250, 0.45);
        border-radius: 12px;
        padding: 1.6rem 1.2rem;
        text-align: center;
        color: #CBD5E1;
        margin-top: 1rem;
        font-size: 0.94rem;
    }

    div[data-testid="stDownloadButton"] > button,
    div[data-testid="stButton"] > button[kind="primary"] {
        border-radius: 8px;
        font-weight: 600;
    }
</style>
"""


METHOD_BASELINE = "Baseline (Grayscale + Otsu)"
METHOD_PROPOSED = "Metode Usulan (Sesuai Kondisi)"
AUTO_CONDITION_OPTION = "Deteksi Otomatis"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
DATASET_CANDIDATE_DIRS = (
    "data",
    "dataset",
    "data_testing",
    "eksperimen_matlab/data",
    "eksperimen_lanjutan/data_testing",
)


class _LocalImageFile:
    """Adapter ringan agar file gambar dari folder dataset kompatibel dengan load_and_validate_image."""

    def __init__(self, path: Path) -> None:
        self.name = path.name
        self._bytes = path.read_bytes()
        self.size = len(self._bytes)

    def getvalue(self) -> bytes:
        return self._bytes


def _find_dataset_images() -> list[Path]:
    """Mencari file gambar yang tersedia di folder dataset lokal bila ada."""
    root = Path(__file__).resolve().parent
    found: list[Path] = []
    for rel_dir in DATASET_CANDIDATE_DIRS:
        folder = root / rel_dir
        if folder.is_dir():
            for path in sorted(folder.iterdir()):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    found.append(path)
    return found


def _default_manual_corners_pct(corners: np.ndarray | None, width: int, height: int) -> dict[str, tuple[float, float]]:
    """Mengonversi koordinat piksel ke persentase (0-100%) untuk kontrol sudut manual."""
    if corners is not None and corners.shape == (4, 2):
        return {
            "tl": (round(float(corners[0, 0]) / max(1, width) * 100.0, 1), round(float(corners[0, 1]) / max(1, height) * 100.0, 1)),
            "tr": (round(float(corners[1, 0]) / max(1, width) * 100.0, 1), round(float(corners[1, 1]) / max(1, height) * 100.0, 1)),
            "br": (round(float(corners[2, 0]) / max(1, width) * 100.0, 1), round(float(corners[2, 1]) / max(1, height) * 100.0, 1)),
            "bl": (round(float(corners[3, 0]) / max(1, width) * 100.0, 1), round(float(corners[3, 1]) / max(1, height) * 100.0, 1)),
        }
    return {
        "tl": (15.0, 12.0),
        "tr": (85.0, 12.0),
        "br": (85.0, 88.0),
        "bl": (15.0, 88.0),
    }


def _pct_to_pixel_corners(pct_dict: dict[str, tuple[float, float]], width: int, height: int) -> np.ndarray:
    """Mengonversi persentase sudut [TL, TR, BR, BL] menjadi koordinat piksel float32."""
    order = ("tl", "tr", "br", "bl")
    pts = [
        [pct_dict[k][0] / 100.0 * max(1, width - 1), pct_dict[k][1] / 100.0 * max(1, height - 1)]
        for k in order
    ]
    return np.array(pts, dtype=np.float32)


def _render_manual_corner_selector(
    image_rgb: np.ndarray,
    image_signature: str,
    auto_corners: np.ndarray | None,
    auto_success: bool,
) -> np.ndarray | None:
    """Menyediakan pemilihan/penyesuaian 4 sudut dokumen secara manual (setara pickCorners.m)."""
    h, w = image_rgb.shape[:2]
    manual_store = st.session_state.setdefault("manual_corners_by_img", {})

    if not auto_success:
        st.info(
            "Anda dapat menentukan 4 titik sudut dokumen secara manual di bawah ini "
            "(urutan: **1: Kiri-Atas → 2: Kanan-Atas → 3: Kanan-Bawah → 4: Kiri-Bawah**)."
        )

    use_manual = st.checkbox(
        "Pilih / sesuaikan 4 sudut dokumen secara manual",
        value=(not auto_success) or (image_signature in manual_store),
        key=f"use_manual_{image_signature}",
    )
    if not use_manual:
        return None

    initial = manual_store.get(image_signature) or _default_manual_corners_pct(auto_corners, w, h)
    with st.expander("Panel Pemilihan 4 Sudut Manual (Koordinat % Gambar)", expanded=True):
        c_img, c_ctrl = st.columns([1.3, 1.0], gap="medium")

        with c_ctrl:
            st.caption("Atur posisi X% (kiri→kanan) dan Y% (atas→bawah) untuk tiap sudut kertas:")
            tl_x = st.slider("1. Kiri-Atas (TL) - X%", 0.0, 100.0, float(initial["tl"][0]), 0.5, key=f"tlx_{image_signature}")
            tl_y = st.slider("1. Kiri-Atas (TL) - Y%", 0.0, 100.0, float(initial["tl"][1]), 0.5, key=f"tly_{image_signature}")
            tr_x = st.slider("2. Kanan-Atas (TR) - X%", 0.0, 100.0, float(initial["tr"][0]), 0.5, key=f"trx_{image_signature}")
            tr_y = st.slider("2. Kanan-Atas (TR) - Y%", 0.0, 100.0, float(initial["tr"][1]), 0.5, key=f"try_{image_signature}")
            br_x = st.slider("3. Kanan-Bawah (BR) - X%", 0.0, 100.0, float(initial["br"][0]), 0.5, key=f"brx_{image_signature}")
            br_y = st.slider("3. Kanan-Bawah (BR) - Y%", 0.0, 100.0, float(initial["br"][1]), 0.5, key=f"bry_{image_signature}")
            bl_x = st.slider("4. Kiri-Bawah (BL) - X%", 0.0, 100.0, float(initial["bl"][0]), 0.5, key=f"blx_{image_signature}")
            bl_y = st.slider("4. Kiri-Bawah (BL) - Y%", 0.0, 100.0, float(initial["bl"][1]), 0.5, key=f"bly_{image_signature}")

            current_pct = {
                "tl": (tl_x, tl_y),
                "tr": (tr_x, tr_y),
                "br": (br_x, br_y),
                "bl": (bl_x, bl_y),
            }
            candidate_pts = _pct_to_pixel_corners(current_pct, w, h)
            is_valid, valid_msg = validate_document_corners(candidate_pts, image_rgb.shape)

            b_col1, b_col2 = st.columns(2)
            with b_col1:
                if st.button("Terapkan 4 Sudut Manual", type="primary", width="stretch", key=f"apply_man_{image_signature}"):
                    if is_valid:
                        manual_store[image_signature] = current_pct
                        st.rerun()
                    else:
                        st.error(valid_msg)
            with b_col2:
                if auto_success and image_signature in manual_store:
                    if st.button("Pakai Deteksi Otomatis", width="stretch", key=f"reset_man_{image_signature}"):
                        manual_store.pop(image_signature, None)
                        st.rerun()

        with c_img:
            preview_overlay = draw_document_detection_overlay(
                image_rgb, candidate_pts, mask=None, show_grid=True
            )
            st.image(preview_overlay, caption="Pratinjau 4 sudut manual (gunakan grid % sebagai panduan)", width="stretch")

    if image_signature in manual_store:
        return _pct_to_pixel_corners(manual_store[image_signature], w, h)
    return None


def _render_condition_summary(
    condition_label: str,
    condition_source_note: str,
    problem_desc: str,
    method_name: str,
    method_detail: str,
) -> None:
    """Menampilkan kartu informasi kondisi citra dan metode preprocessing yang dipilih."""
    st.markdown(
        f"""
        <div class="summary-card">
            <div class="summary-badge">{condition_label} • {condition_source_note}</div>
            <div class="summary-line"><strong>Masalah Citra:</strong> {problem_desc}</div>
            <div class="summary-line"><strong>Metode Preprocessing:</strong> {method_name}</div>
            <div class="summary-sub">{method_detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_perspective_flow(
    pil_rgb: Any,
    rgb_array: np.ndarray,
    metadata: dict[str, Any],
    img_signature: str,
    selected_method: str,
    detection: dict[str, Any],
    source_note: str,
) -> None:
    """Menampilkan alur 5 tahap lengkap untuk kondisi Miring (Perspective / Skew)."""
    auto_corners = detection["corners"]
    auto_success = bool(detection["success"])
    detected_mask = detection["mask"]

    if selected_method == METHOD_BASELINE:
        method_name = "Koreksi Perspektif (Homography) + Grayscale + Otsu Thresholding"
        method_detail = (
            "Mendeteksi 4 sudut kertas dan meluruskan bidang dokumen melalui Perspective Transform, "
            "lalu menjalankan pipeline Baseline (Grayscale + Otsu)."
        )
    else:
        method_name = "Koreksi Perspektif (Homography) + Sharpening + CLAHE + Adaptive Thresholding"
        method_detail = (
            "Mendeteksi 4 sudut kertas (mengacu eksperimen_matlab/findCorners.m), meluruskan & memotong "
            "latar meja dengan Perspective Transform, lalu melanjutkan ke Grayscale, Sharpening, CLAHE, dan Adaptive Thresholding."
        )

    _render_condition_summary(
        condition_label=COND_PERSPECTIVE,
        condition_source_note=source_note,
        problem_desc="Foto kertas catatan miring atau terdapat latar meja di sekitar dokumen.",
        method_name=method_name,
        method_detail=method_detail,
    )

    manual_corners = _render_manual_corner_selector(
        image_rgb=rgb_array,
        image_signature=img_signature,
        auto_corners=auto_corners,
        auto_success=auto_success,
    )
    active_corners = manual_corners if manual_corners is not None else auto_corners
    using_manual = manual_corners is not None

    if active_corners is None:
        st.warning(
            f"Koreksi perspektif otomatis gagal: {detection['reason']} "
            "Silakan tentukan 4 sudut dokumen melalui panel manual di atas lalu klik **Terapkan 4 Sudut Manual**."
        )
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.markdown('<div class="panel-header">1. Gambar Original</div>', unsafe_allow_html=True)
            st.image(pil_rgb, width="stretch")
        with c2:
            st.markdown('<div class="panel-header">2. Hasil Deteksi Area Dokumen (Gagal)</div>', unsafe_allow_html=True)
            overlay_fail = draw_document_detection_overlay(rgb_array, corners=None, mask=detected_mask)
            st.image(overlay_fail, width="stretch")
        return

    try:
        warped_rgb, (warped_w, warped_h) = warp_perspective_document(rgb_array, active_corners)
    except ValueError as warp_err:
        st.error(
            f"Koreksi perspektif tidak dapat diterapkan: {warp_err} "
            "Silakan periksa kembali posisi keempat sudut dokumen."
        )
        return

    detection_overlay = draw_document_detection_overlay(
        rgb_array,
        corners=active_corners,
        mask=None if using_manual else detected_mask,
    )

    if selected_method == METHOD_BASELINE:
        proc_out = run_baseline_pipeline(warped_rgb)
        bin_tag = "Baseline: Grayscale + Otsu"
        file_suffix = "baseline"
    else:
        proc_out = run_proposed_pipeline(warped_rgb)
        bin_tag = "Metode Usulan: Sharpening + CLAHE + Adaptive"
        file_suffix = "metode_usulan"

    gray_image = proc_out["gray"]
    binary_image = proc_out["result"]

    r1_c1, r1_c2, r1_c3 = st.columns(3, gap="medium")
    with r1_c1:
        st.markdown('<div class="panel-header">1. Gambar Original</div>', unsafe_allow_html=True)
        st.image(pil_rgb, width="stretch")
        st.markdown(f'<div class="stage-subnote">Resolusi input: {metadata["dimensions"]}</div>', unsafe_allow_html=True)

    with r1_c2:
        mode_label = "Manual" if using_manual else "Otomatis"
        st.markdown(
            f'<div class="panel-header">2. Hasil Deteksi Area Dokumen ({mode_label})</div>',
            unsafe_allow_html=True,
        )
        st.image(detection_overlay, width="stretch")
        st.markdown('<div class="stage-subnote">4 sudut: 1:TL → 2:TR → 3:BR → 4:BL</div>', unsafe_allow_html=True)

    with r1_c3:
        st.markdown('<div class="panel-header">3. Hasil Perspective Correction</div>', unsafe_allow_html=True)
        st.image(warped_rgb, width="stretch")
        st.markdown(f'<div class="stage-subnote">Dokumen lurus & ter-crop: {warped_w} × {warped_h} px</div>', unsafe_allow_html=True)

    r2_c1, r2_c2 = st.columns(2, gap="medium")
    with r2_c1:
        st.markdown('<div class="panel-header">4. Hasil Grayscale</div>', unsafe_allow_html=True)
        st.image(gray_image, width="stretch")
        st.markdown('<div class="stage-subnote">Konversi keabuan dari hasil perspective correction</div>', unsafe_allow_html=True)

    with r2_c2:
        st.markdown('<div class="panel-header">5. Hasil Binarisasi (Hitam Putih)</div>', unsafe_allow_html=True)
        st.image(binary_image, width="stretch")
        st.markdown(f'<div class="stage-subnote">{bin_tag}</div>', unsafe_allow_html=True)

    st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
    stem = Path(metadata["filename"]).stem or "catatan_kuliah"
    dl_col1, dl_col2 = st.columns(2, gap="medium")
    with dl_col1:
        st.download_button(
            label="Download Hasil Perspective Correction (PNG)",
            data=encode_image_to_png(warped_rgb),
            file_name=f"{stem}_perspective.png",
            mime="image/png",
            width="stretch",
        )
    with dl_col2:
        st.download_button(
            label="Download Hasil Binarisasi (PNG)",
            data=encode_image_to_png(binary_image),
            file_name=f"{stem}_{file_suffix}.png",
            mime="image/png",
            type="primary",
            width="stretch",
        )


def _render_non_perspective_flow(
    pil_rgb: Any,
    rgb_array: np.ndarray,
    metadata: dict[str, Any],
    condition: str,
    selected_method: str,
    source_note: str,
) -> None:
    """Menampilkan perbandingan sebelum dan sesudah untuk kondisi Gelap, Blur, Low Contrast, dan Normal."""
    cond_out = run_condition_preprocessing(rgb_array, condition)

    if selected_method == METHOD_BASELINE:
        base_out = run_baseline_pipeline(rgb_array)
        enhanced_img = base_out["gray"]
        binary_img = base_out["result"]
        method_name = "Baseline: Grayscale + Otsu Thresholding"
        method_detail = (
            "Mengonversi gambar asli ke grayscale lalu langsung melakukan binarisasi global Otsu "
            "tanpa perbaikan khusus sesuai kondisi citra."
        )
        middle_title = "2. Hasil Grayscale (Baseline)"
        middle_note = "Grayscale langsung dari foto original"
        binary_title = "3. Hasil Binarisasi (Baseline Otsu)"
        binary_note = f"Ambang global Otsu T = {base_out['otsu_threshold']:.1f}"
        dl_enhanced_label = "Download Hasil Grayscale (PNG)"
        dl_suffix = "baseline"
    else:
        enhanced_img = cond_out["enhanced"]
        binary_img = cond_out["binary"]
        method_name = cond_out["method_name"]
        method_detail = cond_out["method_detail"]
        middle_title = "2. Hasil Perbaikan Citra (Sesuai Kondisi)"
        middle_note = method_name
        binary_title = "3. Hasil Binarisasi (Siap OCR)"
        binary_note = "Adaptive Gaussian Thresholding dari citra hasil perbaikan"
        dl_enhanced_label = "Download Hasil Perbaikan Citra (PNG)"
        dl_suffix = "perbaikan"

    _render_condition_summary(
        condition_label=condition,
        condition_source_note=source_note,
        problem_desc=cond_out["problem_desc"],
        method_name=method_name,
        method_detail=method_detail,
    )

    if selected_method == METHOD_PROPOSED and cond_out.get("note"):
        st.info(cond_out["note"])

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown('<div class="panel-header">1. Gambar Original</div>', unsafe_allow_html=True)
        st.image(pil_rgb, width="stretch")
        st.markdown(f'<div class="stage-subnote">Resolusi input: {metadata["dimensions"]}</div>', unsafe_allow_html=True)

    with c2:
        st.markdown(f'<div class="panel-header">{middle_title}</div>', unsafe_allow_html=True)
        st.image(enhanced_img, width="stretch")
        st.markdown(f'<div class="stage-subnote">{middle_note}</div>', unsafe_allow_html=True)

    with c3:
        st.markdown(f'<div class="panel-header">{binary_title}</div>', unsafe_allow_html=True)
        st.image(binary_img, width="stretch")
        st.markdown(f'<div class="stage-subnote">{binary_note}</div>', unsafe_allow_html=True)

    st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
    stem = Path(metadata["filename"]).stem or "catatan_kuliah"
    dl_col1, dl_col2 = st.columns(2, gap="medium")
    with dl_col1:
        st.download_button(
            label=dl_enhanced_label,
            data=encode_image_to_png(enhanced_img),
            file_name=f"{stem}_{dl_suffix}_gray.png",
            mime="image/png",
            width="stretch",
        )
    with dl_col2:
        st.download_button(
            label="Download Hasil Binarisasi (PNG)",
            data=encode_image_to_png(binary_img),
            file_name=f"{stem}_{dl_suffix}_biner.png",
            mime="image/png",
            type="primary",
            width="stretch",
        )


def main() -> None:
    """Menjalankan dashboard perbaikan foto catatan kuliah untuk 5 kondisi citra."""
    st.markdown(MINIMAL_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="hero-box">
            <h1 class="hero-title">Perbaikan Foto Catatan Kuliah Sebelum OCR</h1>
            <p class="hero-desc">
                Aplikasi visualisasi Pengolahan Citra Digital yang menyesuaikan metode preprocessing berdasarkan 5 kondisi foto catatan
                (<strong>Miring</strong>, <strong>Gelap</strong>, <strong>Blur</strong>, <strong>Low Contrast</strong>, dan <strong>Normal</strong>)
                untuk membandingkan gambar sebelum dan sesudah perbaikan.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    dataset_images = _find_dataset_images()
    col_input, col_cond, col_method = st.columns([1.4, 1.0, 1.0], gap="medium")

    selected_source_obj: Any = None
    with col_input:
        if dataset_images:
            source_mode = st.radio(
                "Sumber Foto",
                options=["Upload Foto", "Pilih dari Folder Dataset"],
                horizontal=True,
            )
        else:
            source_mode = "Upload Foto"

        if source_mode == "Upload Foto":
            selected_source_obj = st.file_uploader(
                "Upload foto catatan kuliah (JPG, JPEG, PNG)",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=False,
            )
        else:
            options_map = {str(p.relative_to(Path(__file__).resolve().parent)): p for p in dataset_images}
            chosen_rel = st.selectbox(
                "Pilih foto dokumen dari folder dataset",
                options=list(options_map.keys()),
            )
            if chosen_rel:
                selected_source_obj = _LocalImageFile(options_map[chosen_rel])

    with col_cond:
        condition_choice = st.selectbox(
            "Kondisi Citra",
            options=[AUTO_CONDITION_OPTION, *ALL_CONDITIONS],
            index=0,
            help="Pilih Deteksi Otomatis atau tentukan kondisi citra secara manual.",
        )

    with col_method:
        selected_method = st.radio(
            "Metode Preprocessing",
            options=[METHOD_PROPOSED, METHOD_BASELINE],
            index=0,
        )

    if selected_source_obj is None:
        st.markdown(
            """
            <div class="empty-notice">
                Belum ada foto yang diunggah. Silakan unggah foto catatan kuliah (JPG, JPEG, atau PNG) untuk melihat hasil perbaikan.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    try:
        pil_rgb, rgb_array, metadata = load_and_validate_image(selected_source_obj)
    except ValueError as err:
        st.error(str(err))
        return

    img_signature = f"{metadata['filename']}:{metadata['size_bytes']}"

    # Jalankan deteksi area dokumen saat diperlukan (otomatis atau kondisi miring dipilih)
    detection: dict[str, Any] | None = None
    if condition_choice in (AUTO_CONDITION_OPTION, COND_PERSPECTIVE):
        detection = find_document_corners(rgb_array)

    if condition_choice == AUTO_CONDITION_OPTION:
        cond_info = detect_image_condition(
            rgb_array,
            filename=metadata["filename"],
            perspective_detection=detection,
        )
        active_condition = cond_info["condition"]
        source_note = cond_info["reason"]
    else:
        active_condition = condition_choice
        source_note = "Dipilih manual oleh pengguna."

    if active_condition == COND_PERSPECTIVE:
        if detection is None:
            detection = find_document_corners(rgb_array)
        _render_perspective_flow(
            pil_rgb=pil_rgb,
            rgb_array=rgb_array,
            metadata=metadata,
            img_signature=img_signature,
            selected_method=selected_method,
            detection=detection,
            source_note=source_note,
        )
    else:
        _render_non_perspective_flow(
            pil_rgb=pil_rgb,
            rgb_array=rgb_array,
            metadata=metadata,
            condition=active_condition,
            selected_method=selected_method,
            source_note=source_note,
        )


if __name__ == "__main__":
    main()
