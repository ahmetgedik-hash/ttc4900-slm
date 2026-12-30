# -*- coding: utf-8 -*-
"""Küçük üretken modellerin istem tabanlı sınıflandırması (tek model, tek süreç).

Koşullar: zero (sıfır örnekli) ve three (üç örnekli). Sıcaklık 0 (açgözlü
çözümleme), en fazla 10 yeni belirteç. Modeller bfloat16 yüklenir. 2 milyar
parametrenin üstündeki modeller (3B) 6 GB VRAM'e tam sığmadığı için katmanların
bir kısmı CPU'ya taşınır (device_map="auto", GPU sınırı 4 GiB). Nicelleştirme
kullanılmaz.

Kullanım:
  python src/run_llm.py --model qwen1.5b
  python src/run_llm.py --model qwen3b --conditions three
Çıktılar:
  results/predictions/{model}_{kosul}.csv
  results/tables/runs_llm.csv
"""
import os

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import argparse
import sys
import time

import pandas as pd
import psutil
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import (
    DATA_PROC,
    GEN_CONDITIONS,
    GEN_MAX_NEW_TOKENS,
    GEN_MODELS,
    LABELS,
    PREDICTIONS,
    TABLES,
)
from prompts import istem_kur, ornekleri_sec, yanit_coz


def yukle(repo, parametre_milyar):
    tok = AutoTokenizer.from_pretrained(repo)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    if parametre_milyar <= 2.0:
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map={"": 0})
    else:
        # 6 GB VRAM: ağırlıkların tamamı sığmadığı için kısmi CPU taşıması
        model = AutoModelForCausalLM.from_pretrained(
            repo,
            dtype=torch.bfloat16,
            device_map="auto",
            max_memory={0: "4GiB", "cpu": "10GiB"},
        )
    model.eval()
    return tok, model


def uret(model, tok, istemler, batch):
    """İstem listesini toplu işlerle yanıtlar; yanıt metinlerini döndürür."""
    ciktilar = []
    with torch.inference_mode():
        for i in range(0, len(istemler), batch):
            parca = istemler[i : i + batch]
            girdi = tok(parca, return_tensors="pt", padding=True, truncation=False).to("cuda")
            uretim = model.generate(
                **girdi,
                max_new_tokens=GEN_MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            yeni = uretim[:, girdi["input_ids"].shape[1] :]
            ciktilar.extend(tok.batch_decode(yeni, skip_special_tokens=True))
    return ciktilar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(GEN_MODELS.keys()))
    ap.add_argument("--conditions", nargs="+", default=GEN_CONDITIONS)
    args = ap.parse_args()

    anahtar = args.model
    repo, ad, parametre_milyar = GEN_MODELS[anahtar]
    test = pd.read_csv(DATA_PROC / "dataset.csv").query("split == 'test'").reset_index(drop=True)
    ornekler = ornekleri_sec()

    t_yukle = time.perf_counter()
    tok, model = yukle(repo, parametre_milyar)
    yukleme_sn = time.perf_counter() - t_yukle
    parametre = sum(p.numel() for p in model.parameters())
    batch = 8 if parametre_milyar <= 2.0 else 4
    print(f"{ad}: yüklendi ({yukleme_sn:.1f} s), parametre={parametre}, toplu iş={batch}", flush=True)

    satirlar = []
    for kosul in args.conditions:
        istemler = [istem_kur(tok, kosul, t, ornekler) for t in test["text"]]
        torch.manual_seed(0)
        # Isınma: küçük bir parti; süre ve bellek ölçümü sonrasında başlar
        _ = uret(model, tok, istemler[:2], batch=2)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        baslangic = time.perf_counter()
        yanitlar = uret(model, tok, istemler, batch=batch)
        torch.cuda.synchronize()
        sure = time.perf_counter() - baslangic
        gpu_tepe = torch.cuda.max_memory_allocated() / 1e9
        ram_tepe = psutil.Process().memory_info().peak_wset / 1e9
        ms_ornek = sure / len(test) * 1000.0

        y_pred = [yanit_coz(y) for y in yanitlar]
        y_true = test["label"].tolist()
        pd.DataFrame(
            {
                "id": test["id"],
                "y_true": y_true,
                "y_pred": y_pred,
                "y_raw": [y.strip().replace("\n", " ")[:120] for y in yanitlar],
                "correct": [int(a == b) for a, b in zip(y_true, y_pred)],
            }
        ).to_csv(PREDICTIONS / f"{anahtar}_{kosul}.csv", index=False)

        satir = {
            "model": ad,
            "model_key": f"{anahtar}_{kosul}",
            "seed": 0,
            "condition": kosul,
            "best_epoch": 0,
            "val_macro_f1": float("nan"),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_macro": float(precision_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
            "ms_per_example": float(ms_ornek),
            "gpu_peak_gb": float(gpu_tepe),
            "ram_peak_gb": float(ram_tepe),
            "load_seconds": float(yukleme_sn),
            "train_seconds": 0.0,
            "n_params": int(parametre),
            "parse_errors": int(sum(p == "__parse_error__" for p in y_pred)),
        }
        satirlar.append(satir)
        print(
            f"  {ad} [{kosul}]: makro F1={satir['f1_macro']:.4f} doğruluk={satir['accuracy']:.4f} "
            f"ms/örnek={ms_ornek:.1f} GPU={gpu_tepe:.2f}GB RAM={ram_tepe:.2f}GB çözülemeyen={satir['parse_errors']}",
            flush=True,
        )

    yol = TABLES / "runs_llm.csv"
    eski = pd.read_csv(yol) if yol.exists() else pd.DataFrame()
    if len(eski):
        eski = eski[~eski["model_key"].isin([s["model_key"] for s in satirlar])]
    pd.concat([eski, pd.DataFrame(satirlar)], ignore_index=True).sort_values("model_key").to_csv(yol, index=False)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
