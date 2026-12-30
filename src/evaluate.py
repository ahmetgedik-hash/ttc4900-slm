# -*- coding: utf-8 -*-
"""Makale tablolarının ve istatistiksel karşılaştırmaların hesaplanması.

Girdiler:
  results/tables/runs_berturk.csv, results/tables/runs_llm.csv
  results/predictions/*.csv
Çıktılar:
  results/tables/table4_performance.csv
  results/tables/table5_efficiency.csv
  results/tables/table_stats_pairwise.csv      (McNemar, önyükleme GA, Holm)
  results/tables/sensitivity_prompt.csv        (sıfır örnekli / üç örnekli)
  results/tables/per_class_metrics.csv
  results/tables/confusion_{model}.csv
  results/tables/table6_error_types.csv, table6_by_model.csv
  results/tables/eval_summary.json
"""
import itertools
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from config import (
    ALPHA,
    BOOT_SEED,
    LABELS,
    N_BOOT,
    PREDICTIONS,
    TABLES,
)

GOSTERIM = {
    "berturk": "BERTurk (ince ayar)",
    "qwen1.5b": "Qwen2.5-1.5B-Instruct",
    "qwen3b": "Qwen2.5-3B-Instruct",
    "llama3b": "Llama-3.2-3B-Instruct",
}
SIra = ["berturk", "qwen1.5b", "qwen3b", "llama3b"]


def oku(ad):
    return pd.read_csv(PREDICTIONS / f"{ad}.csv")


def makro_f1(y, p):
    return f1_score(y, p, labels=LABELS, average="macro", zero_division=0)


def holm(p_degerler):
    """Holm adım adım düzeltme; sıra korunur."""
    m = len(p_degerler)
    sira = np.argsort(p_degerler)
    duzeltilmis = np.empty(m)
    onceki = 0.0
    for konum, idx in enumerate(sira):
        deger = (m - konum) * p_degerler[idx]
        deger = max(deger, onceki)
        duzeltilmis[idx] = min(1.0, deger)
        onceki = deger
    return duzeltilmis


def mcnemar(a_dogru, b_dogru):
    b = int(np.sum((a_dogru == 1) & (b_dogru == 0)))
    c = int(np.sum((a_dogru == 0) & (b_dogru == 1)))
    if b + c == 0:
        return b, c, 1.0
    p = binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue
    return b, c, float(p)


def bootstrap_delta(y, a, b, rng):
    fark = []
    n = len(y)
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        fark.append(makro_f1(y.iloc[idx], a.iloc[idx]) - makro_f1(y.iloc[idx], b.iloc[idx]))
    return float(np.percentile(fark, 2.5)), float(np.percentile(fark, 97.5))


def main():
    fb = pd.read_csv(TABLES / "runs_berturk.csv")
    fl = pd.read_csv(TABLES / "runs_llm.csv")

    # ------------------------------------------------------------------ #
    # Tablo 4: başarım (BERTurk: 5 tohum ortalama ± SS; üretken: 3 örnekli)
    # ------------------------------------------------------------------ #
    satirlar = []
    b = fb[fb["condition"] == "fine-tune"]
    satirlar.append(
        {
            "model": GOSTERIM["berturk"],
            "precision_macro": b["precision_macro"].mean(),
            "precision_sd": b["precision_macro"].std(ddof=1),
            "recall_macro": b["recall_macro"].mean(),
            "recall_sd": b["recall_macro"].std(ddof=1),
            "f1_macro": b["f1_macro"].mean(),
            "f1_sd": b["f1_macro"].std(ddof=1),
            "accuracy": b["accuracy"].mean(),
            "accuracy_sd": b["accuracy"].std(ddof=1),
            "ms_per_example": b["ms_per_example"].mean(),
            "ms_sd": b["ms_per_example"].std(ddof=1),
            "tekrar": len(b),
        }
    )
    for anahtar in SIra[1:]:
        r = fl[(fl["model_key"] == f"{anahtar}_three")].iloc[0]
        satirlar.append(
            {
                "model": GOSTERIM[anahtar],
                "precision_macro": r["precision_macro"],
                "precision_sd": np.nan,
                "recall_macro": r["recall_macro"],
                "recall_sd": np.nan,
                "f1_macro": r["f1_macro"],
                "f1_sd": np.nan,
                "accuracy": r["accuracy"],
                "accuracy_sd": np.nan,
                "ms_per_example": r["ms_per_example"],
                "ms_sd": np.nan,
                "tekrar": 1,
            }
        )
    t4 = pd.DataFrame(satirlar)
    t4.to_csv(TABLES / "table4_performance.csv", index=False)

    # ------------------------------------------------------------------ #
    # Tablo 5: maliyet
    # ------------------------------------------------------------------ #
    satirlar = []
    for anahtar, ad in GOSTERIM.items():
        if anahtar == "berturk":
            n_param = b["n_params"].iloc[0]
            f1 = b["f1_macro"].mean()
            ms = b["ms_per_example"].mean()
            tepe = b["gpu_peak_gb"].mean()
            ram = b["ram_peak_gb"].mean()
        else:
            r = fl[(fl["model_key"] == f"{anahtar}_three")].iloc[0]
            n_param = r["n_params"]
            f1 = r["f1_macro"]
            ms = r["ms_per_example"]
            tepe = r["gpu_peak_gb"]
            ram = r["ram_peak_gb"]
        satirlar.append(
            {
                "model": ad,
                "params_billion": n_param / 1e9,
                "f1_macro": f1,
                "ms_per_example": ms,
                "gpu_peak_gb": tepe,
                "ram_peak_gb": ram,
            }
        )
    t5 = pd.DataFrame(satirlar)
    t5.to_csv(TABLES / "table5_efficiency.csv", index=False)

    # ------------------------------------------------------------------ #
    # AS1: altı ikili karşılaştırma
    # ------------------------------------------------------------------ #
    kayitlar = {"berturk": oku("berturk_seed42")}
    for anahtar in SIra[1:]:
        kayitlar[anahtar] = oku(f"{anahtar}_three")
    y = kayitlar["berturk"]["y_true"]

    rng = np.random.default_rng(BOOT_SEED)
    satirlar = []
    for a, c in itertools.combinations(SIra, 2):
        ka, kc = kayitlar[a], kayitlar[c]
        assert (ka["y_true"].values == kc["y_true"].values).all()
        b_say, c_say, p = mcnemar(ka["correct"].values, kc["correct"].values)
        duzelt = b_say == 0 or c_say == 0
        or_deger = (b_say + 0.5) / (c_say + 0.5) if duzelt else b_say / c_say
        f1a, f1c = makro_f1(y, ka["y_pred"]), makro_f1(y, kc["y_pred"])
        ga_alt, ga_ust = bootstrap_delta(y, ka["y_pred"], kc["y_pred"], rng)
        satirlar.append(
            {
                "model_a": GOSTERIM[a],
                "model_b": GOSTERIM[c],
                "b_a_dogru_b_yanlis": b_say,
                "c_a_yanlis_b_dogru": c_say,
                "p_mcnemar": p,
                "odds_ratio": or_deger,
                "or_duzeltmeli": duzelt,
                "f1_a": f1a,
                "f1_b": f1c,
                "delta_f1": f1a - f1c,
                "ga_alt": ga_alt,
                "ga_ust": ga_ust,
            }
        )
    stats = pd.DataFrame(satirlar)
    stats["p_holm"] = holm(stats["p_mcnemar"].values)
    stats["anlamli_holm"] = stats["p_holm"] < ALPHA
    stats.to_csv(TABLES / "table_stats_pairwise.csv", index=False)

    # ------------------------------------------------------------------ #
    # Duyarlılık: sıfır örnekli / üç örnekli
    # ------------------------------------------------------------------ #
    satirlar = []
    for anahtar in SIra[1:]:
        for kosul in ("zero", "three"):
            r = fl[fl["model_key"] == f"{anahtar}_{kosul}"]
            if len(r) == 0:
                continue
            r = r.iloc[0]
            satirlar.append(
                {
                    "model": GOSTERIM[anahtar],
                    "condition": kosul,
                    "f1_macro": r["f1_macro"],
                    "accuracy": r["accuracy"],
                    "precision_macro": r["precision_macro"],
                    "recall_macro": r["recall_macro"],
                    "ms_per_example": r["ms_per_example"],
                    "gpu_peak_gb": r["gpu_peak_gb"],
                    "parse_errors": int(r["parse_errors"]),
                }
            )
    pd.DataFrame(satirlar).to_csv(TABLES / "sensitivity_prompt.csv", index=False)

    # ------------------------------------------------------------------ #
    # Sınıf bazlı ölçütler ve karışıklık matrisleri (tüm koşullar)
    # ------------------------------------------------------------------ #
    satirlar = []
    for ad, kayit in kayitlar.items():
        P, R, F, D = precision_recall_fscore_support(
            kayit["y_true"], kayit["y_pred"], labels=LABELS, zero_division=0
        )
        for i, etiket in enumerate(LABELS):
            satirlar.append(
                {
                    "model": GOSTERIM[ad],
                    "label": etiket,
                    "precision": P[i],
                    "recall": R[i],
                    "f1": F[i],
                    "support": int(D[i]),
                }
            )
        ad_kisa = {"berturk": "berturk_seed42", "qwen1.5b": "qwen1.5b_three", "qwen3b": "qwen3b_three", "llama3b": "llama3b_three"}[ad]
        cm = confusion_matrix(kayit["y_true"], kayit["y_pred"], labels=LABELS)
        pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(TABLES / f"confusion_{ad_kisa}.csv")
    pd.DataFrame(satirlar).to_csv(TABLES / "per_class_metrics.csv", index=False)

    ozet = {
        "n_test": int(len(y)),
        "sinyal_esik_alpha": ALPHA,
        "n_boot": N_BOOT,
        "berturk_tohum": 42,
    }
    json.dump(ozet, open(TABLES / "eval_summary.json", "w"), ensure_ascii=False, indent=1)

    print(t4.to_string(index=False))
    print(t5.to_string(index=False))
    print(stats.to_string(index=False))
    print(pd.DataFrame(satirlar).head(10).to_string(index=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
