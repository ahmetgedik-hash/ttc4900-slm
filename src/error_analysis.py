# -*- coding: utf-8 -*-
"""AS3: istem tabanlı modellerin hata türleri (kural tabanlı betimsel sınıflandırma).

Havuz: üç üretken modelin üç örnekli istemdeki tüm yanlış tahminleri.
Hata türleri sırayla ve tek bir sınıfa atanır:
  1. Çözümlenemeyen çıktı: yanıtta geçerli bir kategori adı yok ya da birden çok ad var.
  2. Sık karışan kategori çifti: (gerçek, tahmin) çifti havuzdaki en sık üç çiftten biri.
  3. Kısa metin: test kümesindeki metin uzunluğu medyanının altında kalan haberler.
  4. Diğer: kalan hatalar.
Çıktı: results/tables/table6_error_types.csv, table6_by_model.csv
"""
import sys
from collections import Counter

import pandas as pd

from config import DATA_PROC, LABELS, PREDICTIONS, TABLES
from config import LABEL_TR

MODELLER = {
    "qwen1.5b": "Qwen2.5-1.5B-Instruct",
    "qwen3b": "Qwen2.5-3B-Instruct",
    "llama3b": "Llama-3.2-3B-Instruct",
}


def tr(etiket):
    return LABEL_TR.get(etiket, etiket)


def tur_ata(kayit, cm, medyan):
    if kayit.y_pred == "__parse_error__":
        return "cozumlenemeyen"
    if (kayit.y_true, kayit.y_pred) in cm:
        return "sik_cift"
    if kayit.karakter < medyan:
        return "kisa_metin"
    return "diger"


def main():
    test = pd.read_csv(DATA_PROC / "dataset.csv").query("split == 'test'")
    medyan = float(test["text"].str.len().median())
    uzunluk = dict(zip(test["id"], test["text"].str.len()))

    havuZ = []
    for anahtar, ad in MODELLER.items():
        p = pd.read_csv(PREDICTIONS / f"{anahtar}_three.csv")
        p["model"] = ad
        p["karakter"] = p["id"].map(uzunluk)
        havuZ.append(p[p["correct"] == 0])
    hata = pd.concat(havuZ, ignore_index=True)

    cift_sayim = Counter(
        (r.y_true, r.y_pred) for r in hata.itertuples() if r.y_pred != "__parse_error__"
    )
    en_sik = [c for c, _ in cift_sayim.most_common(3)]
    cm = set(en_sik)

    hata["tur"] = [tur_ata(r, cm, medyan) for r in hata.itertuples()]

    adlar = {
        "cozumlenemeyen": "Çözümlenemeyen çıktı",
        "sik_cift": "Sık karışan kategori çifti",
        "kisa_metin": "Kısa metin",
        "diger": "Diğer",
    }
    cift_metni = "; ".join(f"{tr(a)}→{tr(b)} ({cift_sayim[(a, b)]})" for a, b in en_sik)
    tanimlar = {
        "cozumlenemeyen": "Yanıtta tek bir geçerli kategori adı bulunmayan çıktılar",
        "sik_cift": "Havuzda en sık karışan üç çift: " + cift_metni,
        "kisa_metin": f"Test metin uzunluğu medyanının ({int(medyan):,} karakter) altındaki haberler".replace(",", "."),
        "diger": "Yukarıdaki üç türe girmeyen hatalar",
    }

    satirlar = []
    for tur in ["cozumlenemeyen", "sik_cift", "kisa_metin", "diger"]:
        alt = hata[hata["tur"] == tur]
        satirlar.append(
            {
                "tur": adlar[tur],
                "tanim": tanimlar[tur],
                "ornek_sayisi": int(len(alt)),
                "oran_yuzde": round(100.0 * len(alt) / len(hata), 1),
                "ornek_id": int(alt["id"].iloc[0]) if len(alt) else "-",
                "ornek_gercek": tr(alt["y_true"].iloc[0]) if len(alt) else "-",
                "ornek_tahmin": (
                    tr(alt["y_pred"].iloc[0]) if len(alt) and alt["y_pred"].iloc[0] != "__parse_error__" else "-"
                ),
            }
        )
    tablo6 = pd.DataFrame(satirlar)
    tablo6.to_csv(TABLES / "table6_error_types.csv", index=False)

    # Model başına dağılım (Ek için)
    by_model = hata.pivot_table(index="tur", columns="model", values="id", aggfunc="count").fillna(0).astype(int)
    by_model.to_csv(TABLES / "table6_by_model.csv")

    # Karışıklık çiftleri listesi
    ciftler = pd.DataFrame(
        [{"gercek": tr(a), "tahmin": tr(b), "sayi": n} for (a, b), n in cift_sayim.most_common(10)]
    )
    ciftler.to_csv(TABLES / "confusion_pairs_pooled.csv", index=False)

    print("Havuzdaki hata sayısı:", len(hata), "| medyan uzunluk:", medyan)
    print("En sık çiftler:", cift_metni)
    print(tablo6.to_string(index=False))
    print(by_model.to_string())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
