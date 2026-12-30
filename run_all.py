# -*- coding: utf-8 -*-
"""Tüm sonuçları sırayla üretir.

Kullanım:
    python run_all.py

Adımlar: veri indirme/doğrulama -> veri hazırlama -> BERTurk (5 tohum, her
tohum ayrı süreçte) -> üretken modeller (her model ve koşul ayrı süreçte) ->
değerlendirme ve istatistikler -> hata analizi -> şekiller.
Donanım: NVIDIA RTX 3050 6 GB; 3B modeller kısmi CPU taşımasıyla çalışır.
"""
import subprocess
import sys
import time
from pathlib import Path

from src.config import BERT_SEEDS, GEN_MODELS

SRC = Path(__file__).resolve().parent / "src"


def calistir(betik, *args):
    komut = [sys.executable, str(SRC / betik), *args]
    print("\n" + "=" * 70)
    print("ÇALIŞTIR:", " ".join(Path(c).name for c in komut[1:]))
    print("=" * 70, flush=True)
    t0 = time.perf_counter()
    sonuc = subprocess.run(komut)
    if sonuc.returncode != 0:
        raise SystemExit(f"{betik} başarısız (çıkış kodu {sonuc.returncode})")
    print(f"tamamlandı ({time.perf_counter() - t0:.1f} s)", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    baslangic = time.perf_counter()
    calistir("download_data.py")
    calistir("prepare_data.py")
    for tohum in BERT_SEEDS:
        calistir("train_berturk.py", "--seed", str(tohum))
    for anahtar in GEN_MODELS:
        calistir("run_llm.py", "--model", anahtar)
    calistir("evaluate.py")
    calistir("error_analysis.py")
    calistir("make_figures.py")
    print(f"\nTüm adımlar tamamlandı: {time.perf_counter() - baslangic:.1f} s")
