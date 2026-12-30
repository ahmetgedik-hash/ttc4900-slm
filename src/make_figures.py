# -*- coding: utf-8 -*-
"""Makale şekilleri (vektör PDF + 300 dpi PNG).

  Şekil 1: Değerlendirme akışı (results/figures/fig1_akis.pdf/.png)
  Şekil 2: Model boyutu ile makro F1 ilişkisi (results/figures/fig2_sacilim.pdf/.png)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from config import FIGURES, TABLES

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "axes.titlesize": 11,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    }
)


def kutu(ax, x, y, w, h, metin, kalin=False):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        linewidth=1.4 if kalin else 1.0,
        edgecolor="black",
        facecolor="white",
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, metin, ha="center", va="center", fontsize=9.2, linespacing=1.35)


def ok(ax, x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, linewidth=1.1, color="black")
    )


def sekil1():
    fig, ax = plt.subplots(figsize=(10.2, 5.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    kutu(ax, 0.02, 0.78, 0.30, 0.15, "Veri: TTC4900\n4.900 ham → 4.538 temiz haber · 7 kategori")
    kutu(ax, 0.39, 0.78, 0.30, 0.15, "Ön işleme ve tabakalı ayrım\n3.267 eğitim · 363 doğrulama · 908 test")
    kutu(ax, 0.05, 0.45, 0.40, 0.15, "BERTurk — ince ayar\nSınıflandırma başlığı · 5 tohum")
    kutu(ax, 0.53, 0.45, 0.40, 0.15, "Üç küçük üretken model — istem\nbfloat16 · sıfır ve üç örnekli · sıcaklık 0")
    kutu(ax, 0.20, 0.23, 0.30, 0.12, "Ortak test kümesi\nN = 908 (aynı örnekler)")
    kutu(
        ax,
        0.20,
        0.02,
        0.60,
        0.14,
        "Değerlendirme ve analiz\nMakro F1 · kesinlik · duyarlılık · süre · tepe bellek\nMcNemar · önyükleme GA · Holm · hata türleri",
        kalin=True,
    )

    ok(ax, 0.32, 0.855, 0.39, 0.855)
    ax.text(0.355, 0.885, "seed = 42", ha="center", fontsize=8)
    # B -> iki kol
    ok(ax, 0.54, 0.78, 0.30, 0.62)
    ok(ax, 0.54, 0.78, 0.70, 0.62)
    ok(ax, 0.25, 0.45, 0.33, 0.35)
    ok(ax, 0.73, 0.45, 0.39, 0.35)
    ok(ax, 0.35, 0.23, 0.35, 0.16)
    fig.savefig(FIGURES / "fig1_akis.pdf")
    fig.savefig(FIGURES / "fig1_akis.png", dpi=300)
    plt.close(fig)


def sekil2():
    t5 = pd.read_csv(TABLES / "table5_efficiency.csv")
    t4 = pd.read_csv(TABLES / "table4_performance.csv")
    kisa = {
        "BERTurk (ince ayar)": ("BERTurk\n(ince ayar)", "o", 0.11),
        "Qwen2.5-1.5B-Instruct": ("Qwen2.5-1.5B", "s", 1.5),
        "Qwen2.5-3B-Instruct": ("Qwen2.5-3B", "^", 3.0),
        "Llama-3.2-3B-Instruct": ("Llama-3.2-3B", "D", 3.0),
    }
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    for i, r in t5.iterrows():
        ad, isaret, x = kisa[r["model"]]
        ss = t4.loc[t4["model"] == r["model"], "f1_sd"].iloc[0]
        yeg = 0.0 if pd.isna(ss) else float(ss)
        ax.errorbar(
            x,
            r["f1_macro"],
            yerr=yeg if yeg > 0 else None,
            fmt=isaret,
            markersize=7,
            capsize=3,
            linewidth=1.1,
            color="black",
            markerfacecolor="white" if r["model"] == "Qwen2.5-3B-Instruct" else "black",
        )
        ofset = {
            "BERTurk (ince ayar)": ((8, 7), "left"),
            "Qwen2.5-1.5B-Instruct": ((0, 10), "center"),
            "Qwen2.5-3B-Instruct": ((-8, 8), "right"),
            "Llama-3.2-3B-Instruct": ((8, -14), "left"),
        }[r["model"]]
        ax.annotate(
            ad,
            (x, r["f1_macro"]),
            xytext=ofset[0],
            textcoords="offset points",
            fontsize=8.5,
            ha=ofset[1],
        )
    ax.set_xscale("log")
    ax.set_xticks([0.11, 0.5, 1.5, 3.0])
    ax.set_xticklabels(["0,11", "0,5", "1,5", "3"])
    ax.minorticks_off()
    ax.set_xlabel("Parametre sayısı (milyar)")
    ax.set_ylabel("Makro F1")
    ax.set_xlim(0.08, 5.5)
    ymin = max(0.0, (t5["f1_macro"].min() - 0.08))
    ymax = min(1.0, (t5["f1_macro"].max() + 0.08))
    ax.set_ylim(ymin, ymax)
    ax.grid(axis="y", linestyle=":", linewidth=0.6, color="0.6")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(FIGURES / "fig2_sacilim.pdf")
    fig.savefig(FIGURES / "fig2_sacilim.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    sekil1()
    sekil2()
    print("Şekiller yazıldı:", FIGURES)
