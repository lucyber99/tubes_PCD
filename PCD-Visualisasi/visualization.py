"""Modul visualisasi histogram dan perbandingan citra berbasis Matplotlib."""

from __future__ import annotations

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from preprocessing import to_grayscale


NAVY_BG = "#0F172A"
CARD_BG = "#111C33"
GRID_COLOR = "#1E293B"
TEXT_COLOR = "#E2E8F0"
MUTED_TEXT = "#94A3B8"
BLUE_ACCENT = "#3B82F6"
CYAN_ACCENT = "#38BDF8"
EMERALD_ACCENT = "#22D3EE"
AMBER_ACCENT = "#F59E0B"


def _style_axis(ax: plt.Axes) -> None:
    """Menerapkan gaya visual dark-navy konsisten pada sumbu Matplotlib."""
    ax.set_facecolor(CARD_BG)
    ax.tick_params(colors=MUTED_TEXT, labelsize=8.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#334155")
    ax.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.8)


def _compute_histogram_percent(gray_image: np.ndarray) -> np.ndarray:
    """Menghitung histogram intensitas 0-255 dalam persen terhadap total piksel."""
    hist = cv2.calcHist([gray_image], [0], None, [256], [0, 256]).flatten()
    total = float(gray_image.size) if gray_image.size > 0 else 1.0
    return (hist / total) * 100.0


def _draw_histogram_on_axis(
    ax: plt.Axes,
    image_array: np.ndarray,
    title: str,
    color: str,
    is_binary: bool = False,
    vline: float | None = None,
    vline_label: str | None = None,
) -> None:
    """Menggambar histogram intensitas pada satu sumbu Matplotlib."""
    gray = to_grayscale(image_array)
    hist_pct = _compute_histogram_percent(gray)
    bins = np.arange(256)

    _style_axis(ax)
    if is_binary:
        # Untuk citra biner (0 dan 255), gunakan bar lebar agar dua puncak terlihat jelas.
        black_pct = float(hist_pct[0])
        white_pct = float(hist_pct[255])
        ax.bar(
            [0, 255],
            [black_pct, white_pct],
            width=26,
            color=[BLUE_ACCENT, color],
            edgecolor="#E2E8F0",
            linewidth=0.6,
            alpha=0.92,
        )
        ax.set_xlim(-22, 277)
        ax.set_xticks([0, 128, 255])
        ax.text(0, black_pct + 2.0, f"{black_pct:.1f}%", ha="center", va="bottom", color=TEXT_COLOR, fontsize=8)
        ax.text(255, white_pct + 2.0, f"{white_pct:.1f}%", ha="center", va="bottom", color=TEXT_COLOR, fontsize=8)
        ax.set_ylim(0, max(black_pct, white_pct, 10.0) * 1.18)
    else:
        ax.plot(bins, hist_pct, color=color, linewidth=1.6)
        ax.fill_between(bins, hist_pct, color=color, alpha=0.22)
        ax.set_xlim(0, 255)
        ax.set_xticks([0, 64, 128, 192, 255])
        ax.set_ylim(0, max(float(hist_pct.max()), 0.5) * 1.15)

    if vline is not None:
        ax.axvline(vline, color=AMBER_ACCENT, linestyle="--", linewidth=1.3, label=vline_label)
        if vline_label:
            ax.legend(
                loc="upper left",
                frameon=True,
                facecolor=NAVY_BG,
                edgecolor="#334155",
                labelcolor=TEXT_COLOR,
                fontsize=7.5,
            )

    ax.set_title(title, color=TEXT_COLOR, fontsize=10, fontweight="bold", pad=10)
    ax.set_xlabel("Intensitas Piksel (0 - 255)", color=MUTED_TEXT, fontsize=8.5)
    ax.set_ylabel("Proporsi Piksel (%)", color=MUTED_TEXT, fontsize=8.5)


def plot_single_histogram(
    image_array: np.ndarray,
    title: str,
    color: str = CYAN_ACCENT,
    is_binary: bool = False,
    vline: float | None = None,
    vline_label: str | None = None,
) -> Figure:
    """Membuat figure histogram tunggal."""
    fig, ax = plt.subplots(figsize=(6.4, 3.3), dpi=130)
    fig.patch.set_facecolor(NAVY_BG)
    _draw_histogram_on_axis(
        ax,
        image_array=image_array,
        title=title,
        color=color,
        is_binary=is_binary,
        vline=vline,
        vline_label=vline_label,
    )
    fig.tight_layout(pad=1.2)
    return fig


def plot_three_histograms(
    original_gray: np.ndarray,
    baseline_result: np.ndarray,
    proposed_result: np.ndarray,
    otsu_threshold: float | None = None,
) -> Figure:
    """Membuat 3 subplot histogram berdampingan: Asli, Baseline, dan Metode Usulan."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.7), dpi=130)
    fig.patch.set_facecolor(NAVY_BG)

    _draw_histogram_on_axis(
        axes[0],
        original_gray,
        title="Histogram Gambar Asli (Grayscale)",
        color=CYAN_ACCENT,
        is_binary=False,
        vline=otsu_threshold,
        vline_label=f"Otsu T={otsu_threshold:.0f}" if otsu_threshold is not None else None,
    )
    _draw_histogram_on_axis(
        axes[1],
        baseline_result,
        title="Histogram Hasil Baseline",
        color=AMBER_ACCENT,
        is_binary=True,
    )
    _draw_histogram_on_axis(
        axes[2],
        proposed_result,
        title="Histogram Hasil Metode Usulan",
        color=EMERALD_ACCENT,
        is_binary=True,
    )

    fig.tight_layout(pad=1.4)
    return fig


def plot_contrast_comparison_histogram(
    original_gray: np.ndarray,
    clahe_image: np.ndarray,
) -> Figure:
    """Membandingkan distribusi intensitas sebelum dan sesudah Sharpening + CLAHE."""
    fig, ax = plt.subplots(figsize=(9.5, 3.4), dpi=130)
    fig.patch.set_facecolor(NAVY_BG)
    _style_axis(ax)

    bins = np.arange(256)
    orig_hist = _compute_histogram_percent(original_gray)
    clahe_hist = _compute_histogram_percent(clahe_image)

    ax.plot(bins, orig_hist, color=MUTED_TEXT, linewidth=1.5, label="Grayscale Asli")
    ax.fill_between(bins, orig_hist, color=MUTED_TEXT, alpha=0.14)

    ax.plot(bins, clahe_hist, color=CYAN_ACCENT, linewidth=1.8, label="Setelah Sharpening + CLAHE")
    ax.fill_between(bins, clahe_hist, color=CYAN_ACCENT, alpha=0.22)

    ax.set_xlim(0, 255)
    ax.set_xticks([0, 64, 128, 192, 255])
    ax.set_ylim(0, max(float(orig_hist.max()), float(clahe_hist.max()), 0.5) * 1.18)
    ax.set_title(
        "Perubahan Distribusi Intensitas Lokal Sebelum Thresholding (Asli vs Sharpening + CLAHE)",
        color=TEXT_COLOR,
        fontsize=10,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Intensitas Piksel (0 - 255)", color=MUTED_TEXT, fontsize=8.5)
    ax.set_ylabel("Proporsi Piksel (%)", color=MUTED_TEXT, fontsize=8.5)
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor=NAVY_BG,
        edgecolor="#334155",
        labelcolor=TEXT_COLOR,
        fontsize=8.5,
    )
    fig.tight_layout(pad=1.2)
    return fig


def plot_before_after_overview(
    original_rgb: np.ndarray,
    baseline_result: np.ndarray,
    proposed_result: np.ndarray,
) -> Figure:
    """Membuat panel visualisasi perbandingan gambar sebelum dan sesudah preprocessing."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), dpi=130)
    fig.patch.set_facecolor(NAVY_BG)

    panels = [
        (original_rgb, "Gambar Asli (Input)", None),
        (baseline_result, "Baseline (Grayscale + Otsu)", "gray"),
        (proposed_result, "Metode Usulan (Sharp + CLAHE + Adaptive)", "gray"),
    ]

    for ax, (img, title, cmap) in zip(axes, panels):
        ax.set_facecolor(CARD_BG)
        if cmap:
            ax.imshow(img, cmap=cmap, vmin=0, vmax=255)
        else:
            ax.imshow(img)
        ax.set_aspect("equal")
        ax.set_title(title, color=TEXT_COLOR, fontsize=9.8, fontweight="bold", pad=9)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#334155")
            spine.set_linewidth(1.0)

    fig.tight_layout(pad=1.3)
    return fig
