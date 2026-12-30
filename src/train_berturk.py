# -*- coding: utf-8 -*-
"""BERTurk ince ayarı (tek tohum) ve test kümesi tahminleri.

Protokol (önceden sabit):
  - Model: dbmdz/bert-base-turkish-cased, sınıflandırma başlığıyla ince ayar
  - En fazla 256 belirteç, toplu iş 32, 3 dönem, öğrenme oranı 2e-5,
    ağırlık azaltma 0,01, doğrusal ısınmalı planlayıcı (ısınma %10)
  - Doğrulama kümesinde makro F1'i en yüksek dönemin ağırlıkları seçilir
  - Test kümesi yalnızca son değerlendirmede kullanılır

Kullanım:
  python src/train_berturk.py --seed 42
Çıktılar:
  results/predictions/berturk_seed{tohum}.csv
  results/tables/runs_berturk.csv   (tohum başına bir satır)
"""
import os

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import argparse
import copy
import random
import sys
import time

import numpy as np
import pandas as pd
import psutil
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from config import (
    BERT_BATCH,
    BERT_EPOCHS,
    BERT_LR,
    BERT_MAX_LEN,
    BERT_REPO,
    BERT_WEIGHT_DECAY,
    DATA_PROC,
    LABELS,
    PREDICTIONS,
    TABLES,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
L2I = {l: i for i, l in enumerate(LABELS)}


class Haberler(Dataset):
    """Kodlanmış örnekleri ve etiketi döndürür."""

    def __init__(self, kodlamalar, etiketler):
        self.kodlamalar = kodlamalar
        self.etiketler = [L2I[e] for e in etiketler]

    def __len__(self):
        return len(self.etiketler)

    def __getitem__(self, i):
        ornek = {k: v[i] for k, v in self.kodlamalar.items()}
        ornek["labels"] = torch.tensor(self.etiketler[i], dtype=torch.long)
        return ornek


def tohum_ayarla(tohum):
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)
    torch.cuda.manual_seed_all(tohum)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def tahmin(model, yukleyici):
    model.eval()
    ciktilar = []
    with torch.inference_mode():
        for girdi in yukleyici:
            girdi = {k: v.to(DEVICE) for k, v in girdi.items() if k != "labels"}
            ciktilar.append(model(**girdi).logits.argmax(dim=-1).cpu())
    return torch.cat(ciktilar).numpy()


def tokenize_et(tokenizer, metinler):
    return tokenizer(
        list(metinler), truncation=True, max_length=BERT_MAX_LEN, padding="max_length", return_tensors="pt"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    tohum = args.seed

    veri = pd.read_csv(DATA_PROC / "dataset.csv")
    egitim = veri[veri["split"] == "train"].reset_index(drop=True)
    dogrulama = veri[veri["split"] == "val"].reset_index(drop=True)
    test = veri[veri["split"] == "test"].reset_index(drop=True)
    print("eğitim/doğrulama/test:", len(egitim), len(dogrulama), len(test))

    tohum_ayarla(tohum)
    tokenizer = AutoTokenizer.from_pretrained(BERT_REPO)
    enc = {
        "train": tokenize_et(tokenizer, egitim["text"]),
        "val": tokenize_et(tokenizer, dogrulama["text"]),
        "test": tokenize_et(tokenizer, test["text"]),
    }
    yukleyici = {
        "train": DataLoader(Haberler(enc["train"], egitim["label"]), batch_size=BERT_BATCH, shuffle=True),
        "val": DataLoader(Haberler(enc["val"], dogrulama["label"]), batch_size=64, shuffle=False),
        "test": DataLoader(Haberler(enc["test"], test["label"]), batch_size=64, shuffle=False),
    }

    model = AutoModelForSequenceClassification.from_pretrained(BERT_REPO, num_labels=len(LABELS)).to(DEVICE)
    parametre = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=BERT_LR, weight_decay=BERT_WEIGHT_DECAY)
    toplam_adim = BERT_EPOCHS * len(yukleyici["train"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * toplam_adim), num_training_steps=toplam_adim
    )

    en_iyi_f1, en_iyi_durum, en_iyi_donem = -1.0, None, -1
    baslangic = time.perf_counter()
    for donem in range(1, BERT_EPOCHS + 1):
        model.train()
        for parti in yukleyici["train"]:
            girdi = {k: v.to(DEVICE) for k, v in parti.items()}
            optimizer.zero_grad(set_to_none=True)
            kayip = model(**girdi).loss
            kayip.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        dog_tahmin = tahmin(model, yukleyici["val"])
        val_f1 = float(f1_score(dogrulama["label"].map(L2I), dog_tahmin, average="macro"))
        print(f"  tohum {tohum} dönem {donem}: doğrulama makro F1 = {val_f1:.4f}", flush=True)
        if val_f1 > en_iyi_f1:
            en_iyi_f1, en_iyi_durum, en_iyi_donem = val_f1, copy.deepcopy(model.state_dict()), donem
    egitim_suresi = time.perf_counter() - baslangic
    model.load_state_dict(en_iyi_durum)
    model.eval()

    # Test çıkarımı: üç geçişin en hızlısı; tepe GPU belleği bu sırada ölçülür
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sureler, tahminler = [], None
    for _ in range(3):
        t0 = time.perf_counter()
        tahminler = tahmin(model, yukleyici["test"])
        sureler.append(time.perf_counter() - t0)
    gpu_tepe = torch.cuda.max_memory_allocated() / 1e9
    ram_tepe = psutil.Process().memory_info().peak_wset / 1e9
    ms_ornek = min(sureler) / len(test) * 1000.0

    y_pred = [LABELS[i] for i in tahminler]
    y_true = test["label"].tolist()
    pd.DataFrame(
        {
            "id": test["id"],
            "y_true": y_true,
            "y_pred": y_pred,
            "y_raw": y_pred,
            "correct": [int(a == b) for a, b in zip(y_true, y_pred)],
        }
    ).to_csv(PREDICTIONS / f"berturk_seed{tohum}.csv", index=False)

    satir = {
        "model": "BERTurk",
        "model_key": f"berturk_seed{tohum}",
        "seed": tohum,
        "condition": "fine-tune",
        "best_epoch": en_iyi_donem,
        "val_macro_f1": en_iyi_f1,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "ms_per_example": float(ms_ornek),
        "gpu_peak_gb": float(gpu_tepe),
        "ram_peak_gb": float(ram_tepe),
        "load_seconds": 0.0,
        "train_seconds": float(egitim_suresi),
        "n_params": int(parametre),
        "parse_errors": 0,
    }
    yol = TABLES / "runs_berturk.csv"
    eski = pd.read_csv(yol) if yol.exists() else pd.DataFrame()
    if len(eski):
        eski = eski[eski["seed"] != tohum]
    pd.concat([eski, pd.DataFrame([satir])], ignore_index=True).sort_values("seed").to_csv(yol, index=False)
    print(
        f"tohum {tohum}: test makro F1={satir['f1_macro']:.4f} doğruluk={satir['accuracy']:.4f} "
        f"eğitim={satir['train_seconds']:.0f}s ms/örnek={ms_ornek:.3f} GPU={gpu_tepe:.2f}GB RAM={ram_tepe:.2f}GB",
        flush=True,
    )


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
