# Küçük Dil Modelleri ve BERTurk ile Türkçe Haber Sınıflandırması — Kod ve Sonuç Deposu

Bu depo, "Açık Ağırlıklı Küçük Dil Modellerinin Türkçe Haber Metinlerinde Kategori Sınıflandırma Başarımının Karşılaştırmalı Değerlendirilmesi" başlıklı final makalesinin kodlarını, yapılandırmasını ve sonuç dosyalarını içerir. Çalışma, TTC4900 veri setinde ince ayarlı BERTurk ile üç açık ağırlıklı üretken modeli (Qwen2.5-1.5B-Instruct, Qwen2.5-3B-Instruct, Llama-3.2-3B-Instruct) aynı test kümesinde (N = 908) karşılaştırır.

- Sürüm: `v1.0-final` (Git etiketi)
- Lisans: kod MIT (`LICENSE`); veri TTC4900 — kaynak platformda lisans "unknown", ham veri bu depoda yoktur
- Donanım: NVIDIA GeForce RTX 3050 6 GB Laptop GPU, 16 GB RAM, Windows 11
- Ortam: Python 3.12.10, PyTorch 2.9.1 (CUDA 13.0), Transformers 5.27.1

## Veri seti ve lisans

TTC4900 veri seti (Yıldırım, 2014; Hugging Face `savasy/ttc4900`, revizyon `236e17b`) platformda lisansı belirtilmediği ("unknown") için depoya ve teslim paketine **konmamıştır**. Veri, indirme betiğiyle çekilir ve SHA-256 değeri doğrulanır. Ayrıntılar: `DOWNLOAD.md`.

```bash
python src/download_data.py     # data/raw/ttc4900_train.parquet indirir ve doğrular
python src/prepare_data.py      # temizler, böler: data/processed/dataset.csv, splits.csv
```

## Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt   # sürümler sabitlidir (CUDA 13.0 tekeri)
```

Notlar:
- Model ağırlıkları (~16 GB) ilk çalıştırmada Hugging Face önbelleğine indirilir.
- `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` betiklerce ayarlanır (geçersiz yerel belirtecin 401 hatası vermesini önler).
- Bu makinede `USE_HUB_KERNELS=NO` ortam değişkeni gerekmiştir; `transformers` isteğe bağlı çekirdek paketlerini indirmeye çalışırsa aynı değişkeni ayarlayın.
- 3B modeller 6 GB video belleğine sığmadığından `run_llm.py` bu modellerde GPU sınırını 4 GiB, CPU sınırını 10 GiB yapan kısmi taşıma kullanır. Nicelleştirme (bitsandbytes) bu Windows makinesinde uygulama denetimi ilkesiyle engellendiği için kullanılmamıştır.

## Tüm sonuçları üretme

```bash
python run_all.py
```

Sıra: veri indirme/doğrulama → veri hazırlama → BERTurk ince ayarı (5 tohum: 42, 123, 2025, 7, 99) → üretken modeller (3 model × 2 istem koşulu) → değerlendirme ve istatistikler → hata analizi → şekiller. Bu makinede toplam süre yaklaşık 99 dakikadır (BERTurk 40 dk, üretken modeller 58 dk, değerlendirme ve şekiller 1 dk; ayrıntı `results/tables/timing_summary.json`).

Tek adım çalıştırma:

```bash
python src/train_berturk.py --seed 42
python src/run_llm.py --model qwen1.5b        # qwen1.5b | qwen3b | llama3b
python src/evaluate.py
python src/error_analysis.py
python src/make_figures.py
```

Her adım `results/tables/`, `results/predictions/`, `results/figures/` ve `results/logs/` klasörlerine yazar.

## Makaledeki çıktılar ve betikler

| Makalede | Betik | Dosya |
| --- | --- | --- |
| Tablo 1 (ilgili çalışmalar) | metin (derleme) | — |
| Tablo 2 (veri seti) | `src/prepare_data.py` | `results/tables/table2_dataset.csv`, `class_distribution.csv`, `text_length_stats.csv` |
| Tablo 3 (modeller) | `src/config.py`, `src/evaluate.py` | `results/tables/runs_berturk.csv`, `runs_llm.csv` |
| Tablo 4 (başarım) | `src/evaluate.py` | `results/tables/table4_performance.csv` |
| Tablo 5 (maliyet) | `src/evaluate.py` | `results/tables/table5_efficiency.csv` |
| Tablo 6 (hata türleri) | `src/error_analysis.py` | `results/tables/table6_error_types.csv`, `table6_by_model.csv`, `confusion_pairs_pooled.csv` |
| Tablo 7 (istatistik) | `src/evaluate.py` | `results/tables/table_stats_pairwise.csv` |
| Tablo A1 (hiperparametre) | `src/config.py` | sabitler (metin) |
| Tablo B1 (arama stratejisi) | metin (derleme) | — |
| Tablo B2 (veri hazırlama) | `src/prepare_data.py` | `results/tables/prep_steps.csv` |
| Tablo B3 (istem duyarlılığı) | `src/evaluate.py` | `results/tables/sensitivity_prompt.csv` |
| Tablo B4 (sınıf bazlı F1) | `src/evaluate.py` | `results/tables/per_class_metrics.csv` |
| Tablo B5 (araştırma sorusu eşleşmesi) | metin (derleme) | — |
| Şekil 1 (akış) | `src/make_figures.py` | `results/figures/fig1_akis.pdf`, `.png` |
| Şekil 2 (F1–süre saçılımı) | `src/make_figures.py` | `results/figures/fig2_sacilim.pdf`, `.png` |

Tahmin dosyaları (`results/predictions/*.csv`) örnek kimliği, gerçek etiket, tahmin ve doğruluk sütunlarını içerir; ham metin içermez.

## Yöntemsel özet

- **Veri hazırlama:** Unicode NFKC ve boşluk sadeleştirmesi; 20 karakterden kısa metin yok; birebir yinelenen 360 kayıt ve çelişen etiketli 1 metin grubu (2 kayıt) çıkarıldı; 4.900 → 4.538 kayıt.
- **Bölme:** Tabakalı, seed 42: eğitim 3.267 / doğrulama 363 / test 908. Test kümesi hiçbir seçimde kullanılmadı.
- **BERTurk:** En fazla 256 belirteç, toplu iş 16, 3 dönem, öğrenme oranı 2e-5, ağırlık azaltma 0,01, ısınma %10; en iyi dönem doğrulama makro F1'ine göre; 5 tohum.
- **Üretken modeller:** Sıcaklık 0, en fazla 10 yeni belirteç, hedef 256 belirteç; sıfır ve üç örnekli istem (örnekler eğitim kümesinden sabit: siyaset, spor, sağlık; 250–700 karakter). Yanıtta tek geçerli etiket yoksa `__parse_error__` (yanlış sayılır). Birincil koşul üç örnekli istem, sıfır örnekli istem duyarlılık analizi.
- **İstatistik:** McNemar iki yönlü tam binom, OR = b/c (b veya c sıfırsa Haldane–Anscombe +0,5), 1.000 önyükleme ile makro F1 farkı %95 GA (seed 42), altı çift için Holm düzeltmesi.

## Makaleden sapmalar

Makalede açıkça belirtilen sapmalar şunlardır:
- Veri temizliği yapılmış, test kümesi 908 kayıt olmuştur (vize planındaki 980 değil).
- 3B modeller 6 GB GPU'ya sığmadığı için kısmi CPU taşıması kullanılmış; nicelleştirme uygulanmamıştır.
- Llama-3.2-3B-Instruct ağırlıkları Meta'nın kapılı deposu yerine aynı ağırlıkların kapısız aynasından (`unsloth/Llama-3.2-3B-Instruct`) indirilmiştir.
- BERTurk ince ayarında hiperparametre araması yapılmamıştır (değerler önceden sabit).
- Üretken modeller sıcaklık 0'da belirlenimli olduğu için tek kez çalıştırılmıştır.

## Doğrulama

Teslim paketi ayrı bir klasöre çıkarıldıktan sonra bu kopyada `src/evaluate.py` ve `src/make_figures.py` çalıştırılmıştır; tablolar (`table4_performance.csv`, `table5_efficiency.csv`, `table_stats_pairwise.csv`, `per_class_metrics.csv`, `sensitivity_prompt.csv`, `eval_summary.json`) ve şekiller ZIP'teki özgün dosyalarla aynı üretilmiştir. `src/error_analysis.py` işlenmiş veriye (`data/processed/dataset.csv`) ihtiyaç duyar; bu dosya pakette yoktur, önce `python src/download_data.py` ve `python src/prepare_data.py` çalıştırılmalıdır.

Bağımsız bir kişi tarafından temiz bir ortamda çalıştırma testi **yapılmamıştır** (bkz. Ek C, madde 13).

## Depo yapısı

```
README.md, LICENSE, requirements.txt, DOWNLOAD.md, run_all.py
data/raw, data/processed        (pakette yok; betikle üretilir)
src/config.py, download_data.py, prepare_data.py, prompts.py,
    train_berturk.py, run_llm.py, evaluate.py, error_analysis.py, make_figures.py
results/tables, predictions, figures, logs
```
