# -*- coding: utf-8 -*-
"""Ortak yollar ve sabitler.

Tüm betikler bu dosyadaki sabitleri kullanır; böylece veri ayrımı, tohumlar ve
model listesi tek yerde tanımlıdır.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
PREDICTIONS = RESULTS / "predictions"
LOGS = RESULTS / "logs"

for _p in (DATA_RAW, DATA_PROC, TABLES, FIGURES, PREDICTIONS, LOGS):
    _p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Veri
# --------------------------------------------------------------------------- #
DATASET_REPO = "savasy/ttc4900"
DATASET_REVISION = "236e17b0c497ceb5437c175cb1ffaae201bfb287"
DATASET_FILE = "ttc4900/train-00000-of-00001.parquet"
DATASET_URL = (
    "https://huggingface.co/datasets/savasy/ttc4900/resolve/"
    f"{DATASET_REVISION}/{DATASET_FILE}"
)
RAW_FILE = DATA_RAW / "ttc4900_train.parquet"
RAW_SHA256 = "a58925b89509467ff8b0b12a75c02d72db2405bda1a5195721a671db95330ded"

# Sınıf adları veri setindeki yazımıyla (Türkçe karakter yok).
LABELS = ["siyaset", "dunya", "ekonomi", "kultur", "saglik", "spor", "teknoloji"]
LABEL_TR = {
    "dunya": "dünya",
    "kultur": "kültür",
    "saglik": "sağlık",
}

SPLIT_SEED = 42
TEST_SIZE = 0.20          # %20 test
VAL_SIZE_OF_TRAIN = 0.10  # eğitim kümesinin %10'u doğrulama
MIN_CHARS = 20            # bundan kısa metinler boş/bozuk sayılır

# --------------------------------------------------------------------------- #
# Modeller
# --------------------------------------------------------------------------- #
BERT_REPO = "dbmdz/bert-base-turkish-cased"
BERT_SEEDS = [42, 123, 2025, 7, 99]
BERT_MAX_LEN = 256
BERT_BATCH = 16
BERT_EPOCHS = 3
BERT_LR = 2e-5
BERT_WEIGHT_DECAY = 0.01

# Üretken modeller: anahtar -> (HF deposu, yazıdaki ad, parametre (milyar))
GEN_MODELS = {
    "qwen1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B-Instruct", 1.5),
    "qwen3b": ("Qwen/Qwen2.5-3B-Instruct", "Qwen2.5-3B-Instruct", 3.0),
    "llama3b": ("unsloth/Llama-3.2-3B-Instruct", "Llama-3.2-3B-Instruct", 3.0),
}
# Not: Llama-3.2-3B-Instruct, Meta'nın kapılı (gated) deposu yerine aynı
# ağırlıkların kapısız aynasından (unsloth) indirilir; lisans aynıdır
# (Llama 3.2 Community License).
GEN_MAX_LEN = 256        # hedef metnin en fazla belirteç sayısı
SHOT_MAX_LEN = 96        # az örnekli istemde her örneğin en fazla belirteç sayısı
GEN_MAX_NEW_TOKENS = 10
GEN_CONDITIONS = ["zero", "three"]
# Üç örnekli istemde kullanılan sınıflar ve seçim kuralı
SHOT_CLASSES = ["siyaset", "spor", "saglik"]
SHOT_LEN_RANGE = (250, 700)

# --------------------------------------------------------------------------- #
# İstatistik
# --------------------------------------------------------------------------- #
N_BOOT = 1000
BOOT_SEED = 42
ALPHA = 0.05
