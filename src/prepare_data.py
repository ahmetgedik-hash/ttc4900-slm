# -*- coding: utf-8 -*-
"""Veri temizleme, ayrım ve betimleyici tablolar.

Adımlar:
  1. Ham veriyi oku (4.900 kayıt).
  2. Metni normalize et: Unicode NFKC, boşlukları sadeleştir, kırp.
  3. Boş / çok kısa metinleri çıkar.
  4. Birebir aynı metni (normalize hâliyle) tekilleştir; aynı metnin çelişen
     etiketle tekrarını ayrıca raporla ve çıkar.
  5. Tabakalı ayrım: %80 eğitim+doğrulama, %20 test (seed = 42).
  6. Eğitim+doğrulamanın %10'u doğrulama (BERTurk için, seed = 42).
  7. data/processed/dataset.csv, splits.csv ve results/tables/*.csv yaz.
"""
import re
import unicodedata

import pandas as pd
import polars as pl
from sklearn.model_selection import train_test_split

from config import (
    LABELS,
    MIN_CHARS,
    RAW_FILE,
    SPLIT_SEED,
    TABLES,
    TEST_SIZE,
    VAL_SIZE_OF_TRAIN,
    DATA_PROC,
)

# polars ile okunur; to_pandas() pyarrow gerektirdiği için sözlüğe çevrilir.
ham_pl = pl.read_parquet(RAW_FILE)
if set(ham_pl.columns) != {"category", "text"}:
    raise SystemExit("Beklenmeyen sütunlar: %s" % list(ham_pl.columns))
raw = pd.DataFrame(ham_pl.to_dict(as_series=False))

df = pd.DataFrame(
    {
        "id": range(len(raw)),
        "text": raw["text"].astype(str),
        "label": raw["category"].astype(int).map(dict(enumerate(LABELS))),
    }
)

adimlar = []


def kaydet(ad, aciklama, kalan):
    adimlar.append({"adim": ad, "aciklama": aciklama, "kalan_kayit": int(kalan)})
    print(f"{ad}: {aciklama} -> {kalan}")


kaydet("1_ham", "Ham veri seti", len(df))

bosluk = re.compile(r"\s+")


def normalize(metin):
    m = unicodedata.normalize("NFKC", metin)
    m = m.replace("\u00a0", " ").replace("\u200b", "")
    return bosluk.sub(" ", m).strip()


df["text_ham"] = df["text"]
df["text"] = df["text"].map(normalize)
degisen = int((df["text"] != df["text_ham"]).sum())
kaydet("2_normalizasyon", f"NFKC + boşluk sadeleştirme (değişen {degisen} kayıt)", len(df))

kisa = df["text"].str.len() < MIN_CHARS
kaydet("3_kisa_metin", f"{MIN_CHARS} karakterden kısa metinler çıkarıldı", len(df) - int(kisa.sum()))
df = df[~kisa].copy()

# Aynı metnin farklı etiketle tekrarı (çelişki)
grup = df.groupby("text")["label"].nunique()
celiskili_metin = set(grup[grup > 1].index)
celiskili = df["text"].isin(celiskili_metin)
n_celiskili_grup = len(celiskili_metin)
df = df[~celiskili].copy()

# Birebir yinelenen metin + etiket
once = len(df)
df = df.drop_duplicates(subset=["text", "label"], keep="first").copy()
kaydet(
    "4_tekillesme",
    f"Yinelenen metin+etiket çıkarıldı ({once - len(df)}); çelişen etiketli {n_celiskili_grup} metin grubu çıkarıldı",
    len(df),
)
df = df.reset_index(drop=True)

# Tabakalı ayrım: önce test, sonra eğitim+doğrulamadan doğrulama
egitim_dogrulama, test = train_test_split(
    df, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=df["label"]
)
egitim, dogrulama = train_test_split(
    egitim_dogrulama,
    test_size=VAL_SIZE_OF_TRAIN,
    random_state=SPLIT_SEED,
    stratify=egitim_dogrulama["label"],
)
egitim["split"] = "train"
dogrulama["split"] = "val"
test["split"] = "test"
tam = pd.concat([egitim, dogrulama, test]).sort_values("id").reset_index(drop=True)
kaydet(
    "5_ayrim",
    f"Tabakalı ayrım (seed={SPLIT_SEED}): eğitim {len(egitim)}, doğrulama {len(dogrulama)}, test {len(test)}",
    len(tam),
)

# Metin uzunluğu (kelime ve karakter)
tam["kelime"] = tam["text"].str.split().str.len()
tam["karakter"] = tam["text"].str.len()

# Çıktılar
tam[["id", "text", "label", "split"]].to_csv(DATA_PROC / "dataset.csv", index=False)
tam[["id", "label", "split"]].to_csv(DATA_PROC / "splits.csv", index=False)
pd.DataFrame(adimlar).to_csv(TABLES / "prep_steps.csv", index=False)

# Sınıf dağılımı
dist = (
    tam.pivot_table(index="label", columns="split", values="id", aggfunc="count")
    .reindex(LABELS)
    .fillna(0)
    .astype(int)
)
dist["toplam"] = dist.sum(axis=1)
dist.to_csv(TABLES / "class_distribution.csv")

# Uzunluk istatistikleri
uz = tam.groupby("split")[["kelime", "karakter"]].describe().T
uz.to_csv(TABLES / "text_length_stats.csv")

# Veri seti tanıtım tablosu (makale Tablo 2)
en_uzun = int(tam["karakter"].max())
medyan = int(tam["karakter"].median())
sinif_ozet = ", ".join(f"{etiket} {int(satir['toplam'])}" for etiket, satir in dist.iterrows())
tablo2 = pd.DataFrame(
    [
        ("Kayıt sayısı (temizlenmiş)", f"{len(tam)} (ham {len(raw)}; çıkarılan {len(raw) - len(tam)})"),
        ("Değişken sayısı", "2 (metin, kategori)"),
        ("Sınıflar", "; ".join(LABELS)),
        ("Sınıf dağılımı", sinif_ozet),
        ("Eğitim / doğrulama / test", f"{len(egitim)} / {len(dogrulama)} / {len(test)}"),
        ("Metin uzunluğu (karakter)", f"medyan {medyan}; en uzun {en_uzun}"),
    ],
    columns=["ozellik", "deger"],
)
tablo2.to_csv(TABLES / "table2_dataset.csv", index=False)

print(dist)
print(tablo2.to_string(index=False))
