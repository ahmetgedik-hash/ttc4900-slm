# -*- coding: utf-8 -*-
"""İstem şablonları ve çıktı çözümleme.

İki koşul vardır:
  zero  : sıfır örnekli istem (yalnızca kategori listesi ve hedef metin)
  three : üç örnekli istem (eğitim kümesinden üç sabit örnek)

Koşullar ve örnek seçimi sonuçlar görülmeden sabitlenmiştir.
"""
import re
import unicodedata

import pandas as pd

from config import (
    GEN_MAX_LEN,
    LABELS,
    SHOT_CLASSES,
    SHOT_LEN_RANGE,
    SHOT_MAX_LEN,
    TABLES,
    DATA_PROC,
)

SISTEM = (
    "Sen Türkçe haber metinlerini sınıflandıran bir yardımcısın. "
    "Bir haber metnini yalnızca şu yedi kategoriden birine atarsın: "
    + ", ".join(LABELS)
    + ". Yanıt olarak yalnızca kategori adını yazarsın; başka bir şey yazmazsın."
)

KATEGORI_SATIRI = "Kategoriler: " + ", ".join(LABELS) + "."


def _kirp(tokenizer, metin, max_len):
    ids = tokenizer(metin, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
    return tokenizer.decode(ids, skip_special_tokens=True)


def ornekleri_sec():
    """Üç örnekli istem için eğitim kümesinden sabit üç örnek seçer."""
    veri = pd.read_csv(DATA_PROC / "dataset.csv")
    egitim = veri[veri["split"] == "train"]
    secilen = []
    for sinif in SHOT_CLASSES:
        aday = egitim[
            (egitim["label"] == sinif)
            & (egitim["text"].str.len() >= SHOT_LEN_RANGE[0])
            & (egitim["text"].str.len() <= SHOT_LEN_RANGE[1])
        ].sort_values("id")
        if aday.empty:
            aday = egitim[egitim["label"] == sinif].sort_values("id")
        satir = aday.iloc[0]
        secilen.append({"id": int(satir["id"]), "label": satir["label"], "text": satir["text"]})
    pd.DataFrame(secilen).to_csv(TABLES / "fewshot_examples.csv", index=False)
    return secilen


def istem_kur(tokenizer, kosul, metin, ornekler):
    """Sohbet şablonu uygulanmış istem metnini döndürür."""
    hedef = _kirp(tokenizer, metin, GEN_MAX_LEN)
    if kosul == "zero":
        kullanici = (
            f"{KATEGORI_SATIRI}\n\n"
            f"Haber metni:\n{hedef}\n\n"
            "Bu haberin kategorisi nedir? Yalnızca kategori adını yaz."
        )
    elif kosul == "three":
        parcalar = ["Aşağıda üç örnek verilmiştir.\n"]
        for o in ornekler:
            parcalar.append(
                f"Haber: {_kirp(tokenizer, o['text'], SHOT_MAX_LEN)}\nKategori: {o['label']}\n"
            )
        parcalar.append(
            "Şimdi aşağıdaki haberi sınıflandır.\n\n"
            f"Haber: {hedef}\nKategori:"
        )
        kullanici = "\n".join(parcalar)
    else:
        raise ValueError("Bilinmeyen istem koşulu: %s" % kosul)
    mesajlar = [{"role": "system", "content": SISTEM}, {"role": "user", "content": kullanici}]
    return tokenizer.apply_chat_template(mesajlar, tokenize=False, add_generation_prompt=True)


_TR = str.maketrans("çğıöşüâîû", "cgiosuaiu")


def _sade(metin):
    m = unicodedata.normalize("NFKC", metin).lower().translate(_TR)
    return m


def yanit_coz(yanit):
    """Model yanıtından kategori adını çıkarır.

    Yanıtta tam olarak bir geçerli kategori adı varsa onu döndürür; hiç yoksa
    ya da birden fazla kategori adı geçiyorsa '__parse_error__' döndürür.
    """
    m = _sade(yanit)
    bulunan = []
    for etiket in LABELS:
        if re.search(r"(?<![a-z])" + etiket + r"(?![a-z])", m):
            bulunan.append(etiket)
    if len(bulunan) == 1:
        return bulunan[0]
    return "__parse_error__"
