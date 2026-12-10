"""Eksperimen lanjutan preprocessing dokumen + evaluasi CER/WER.

Struktur folder (jalankan dari folder ini):
  data/          40 foto bernoise, mis. HW004_GELAP.jpg
  gt/           10 foto normal,  mis. HW004_NORMAL.jpg
  gt_txt/       teks ground truth, mis. HW004.txt
  hasil/basic/  (opsional) output filter basic, nama file sama dengan aslinya
"""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import jiwer
import easyocr
from skimage.restoration import wiener

TUNING_DOCS = 3          # dokumen pertama untuk memilih metode, sisanya untuk uji
MAX_SIDE = 2000
OUT = Path("hasil")
EXT = {".jpg", ".jpeg", ".png"}


# ---------- koreksi perspektif ----------
def order_points(p):
    s, d = p.sum(axis=1), np.diff(p, axis=1).ravel()
    return np.float32([p[s.argmin()], p[d.argmin()], p[s.argmax()], p[d.argmax()]])


def warp(img):
    scale = 800 / max(img.shape[:2])
    small = cv2.resize(img, None, fx=scale, fy=scale)
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edge = cv2.Canny(g, 30, 100)
    edge = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(edge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
        quad = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(quad) == 4 and cv2.contourArea(quad) > 0.25 * g.size:
            tl, tr, br, bl = pts = order_points(quad.reshape(4, 2) / scale)
            w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
            h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
            dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
            M = cv2.getPerspectiveTransform(pts, dst)
            return cv2.warpPerspective(img, M, (w, h)), True
    return img, False


# ---------- perbaikan (input grayscale uint8) ----------
def bgdiv(g):
    bg = cv2.medianBlur(cv2.dilate(g, np.ones((7, 7), np.uint8)), 31)
    return cv2.divide(g, bg, scale=255)


def gamma(g):
    return (((g / 255.0) ** 0.6) * 255).astype(np.uint8)


def clahe(g):
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)


def stretch(g):
    lo, hi = np.percentile(g, (2, 98))
    return np.clip((g - lo) * 255.0 / max(hi - lo, 1), 0, 255).astype(np.uint8)


def unsharp(g):
    return cv2.addWeighted(g, 1.8, cv2.GaussianBlur(g, (0, 0), 3), -0.8, 0)


def deblur(g):
    k = cv2.getGaussianKernel(9, 1.5)
    out = wiener(g / 255.0, k @ k.T, balance=0.05)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


# ---------- binerisasi ----------
def otsu(g):
    return cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def adaptive(g):
    return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 31, 15)


def sauvola(g):
    return cv2.ximgproc.niBlackThreshold(
        g, 255, cv2.THRESH_BINARY, 31, 0.2,
        binarizationMethod=cv2.ximgproc.BINARIZATION_SAUVOLA)


def same(g):
    return g


METHODS = {
    "warp_saja": (same, same),
    "bgdiv": (bgdiv, same),
    "gamma": (gamma, same),
    "clahe": (clahe, same),
    "stretch": (stretch, same),
    "unsharp": (unsharp, same),
    "wiener": (deblur, same),
    "bgdiv_otsu": (bgdiv, otsu),
    "bgdiv_adaptive": (bgdiv, adaptive),
    "bgdiv_sauvola": (bgdiv, sauvola),
}


# ---------- utilitas ----------
def load(path):
    img = cv2.imread(str(path))
    s = min(1.0, MAX_SIDE / max(img.shape[:2]))
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def clean(text):
    return " ".join(text.lower().split())


def main():
    files = sorted(p for d in ("../data_testing", "../gt/HW005.txt") for p in Path(d).glob("*")
                   if p.suffix.lower() in EXT)
    if not files:
        raise SystemExit("Tidak ada foto di data_testing/ atau gt/")
    reader = easyocr.Reader(["id", "en"])
    docs = sorted({p.stem.split("_")[0] for p in files})
    rows = []

    for i, path in enumerate(files, 1):
        doc, cond = path.stem.split("_", 1)
        ref = clean(Path("gt_txt", f"{doc}.txt").read_text(encoding="utf-8"))
        original = load(path)
        warped, found = warp(original)
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

        images = {"mentah": original}
        basic = [p for p in (OUT / "basic").glob(path.stem + ".*")
                 if p.suffix.lower() in EXT]
        if basic:
            images["basic"] = cv2.imread(str(basic[0]))
        for name, (enhance, binarize) in METHODS.items():
            out = binarize(enhance(gray))
            (OUT / name).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(OUT / name / f"{path.stem}.png"), out)
            images[name] = out

        for name, img in images.items():
            hyp = clean(" ".join(reader.readtext(img, detail=0, paragraph=True)))
            rows.append(dict(doc=doc, kondisi=cond.upper(), metode=name,
                             sudut_ketemu=found,
                             set="tuning" if doc in docs[:TUNING_DOCS] else "uji",
                             CER=jiwer.cer(ref, hyp), WER=jiwer.wer(ref, hyp),
                             teks_ocr=hyp))
        pd.DataFrame(rows).to_csv("hasil_detail.csv", index=False)
        print(f"[{i}/{len(files)}] {path.name} sudut={'ya' if found else 'TIDAK'}")

    df = pd.DataFrame(rows)
    for metric in ("CER", "WER"):
        print(f"\nRata-rata {metric} (semua dokumen)")
        print(df.pivot_table(index="kondisi", columns="metode", values=metric)
                .T.round(3).to_string())

    # pilih metode terbaik di data tuning, laporkan di data uji
    adv = df[(df.set == "tuning") & df.metode.isin(list(METHODS))]
    best = adv.groupby(["kondisi", "metode"]).CER.mean().groupby("kondisi").idxmin()
    test = df[df.set == "uji"]
    summary = []
    for cond, (_, method) in best.items():
        row = {"kondisi": cond, "metode_terpilih": method}
        for label, name in (("mentah", "mentah"), ("basic", "basic"), ("lanjutan", method)):
            sel = test[(test.kondisi == cond) & (test.metode == name)]
            row[f"CER_{label}"] = sel.CER.mean()
            row[f"WER_{label}"] = sel.WER.mean()
        summary.append(row)
    summary = pd.DataFrame(summary).round(3)
    summary.to_csv("ringkasan.csv", index=False)
    print("\nPerbandingan di dokumen uji\n", summary.to_string(index=False))


if __name__ == "__main__":
    main()
