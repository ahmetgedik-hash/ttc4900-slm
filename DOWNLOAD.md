# Veri seti ve model indirme

## TTC4900 (veri seti)

- Kaynak: Hugging Face, `savasy/ttc4900`
  (https://huggingface.co/datasets/savasy/ttc4900)
- Sürüm: depo revizyonu `236e17b0c497ceb5437c175cb1ffaae201bfb287`
  (dosya bu revizyona sabitlendi)
- Dosya: `ttc4900/train-00000-of-00001.parquet`
- Boyut: 5.511.518 bayt
- SHA-256: `a58925b89509467ff8b0b12a75c02d72db2405bda1a5195721a671db95330ded`
- Lisans: Veri kartında ve Hugging Face üst verisinde **"unknown"** olarak
  işaretlidir. Kaynak çalışma Yıldırım (2014) içindeki derlemeye dayanır.
  Lisans belirsiz olduğu için ham veri bu depoya ve teslim paketine
  **konmamıştır**; yeniden dağıtım izni yoktur. Veri yalnızca aşağıdaki
  komutla indirilir ve betik indirdiği dosyanın sağlama toplamını doğrular.

İndirme:

```bash
python src/download_data.py
```

Betik dosyayı `data/raw/ttc4900_train.parquet` konumuna indirir ve SHA-256
değerini yukarıdaki değerle karşılaştırır. Farklıysa dosyayı siler ve hata
verir. Alternatif olarak dosya tarayıcıyla şu adresten indirilebilir:

https://huggingface.co/datasets/savasy/ttc4900/resolve/236e17b0c497ceb5437c175cb1ffaae201bfb287/ttc4900/train-00000-of-00001.parquet

## Model ağırlıkları

Model ağırlıkları depoya eklenmez; Hugging Face önbelleğinden ilk çalıştırmada
indirilir (yaklaşık 16 GB):

| Model | Depo | Lisans |
| --- | --- | --- |
| BERTurk (`bert-base-turkish-cased`) | `dbmdz/bert-base-turkish-cased` | MIT |
| Qwen2.5-1.5B-Instruct | `Qwen/Qwen2.5-1.5B-Instruct` | Apache-2.0 |
| Qwen2.5-3B-Instruct | `Qwen/Qwen2.5-3B-Instruct` | Apache-2.0 |
| Llama-3.2-3B-Instruct | `unsloth/Llama-3.2-3B-Instruct` | Llama 3.2 Community License |

Not: Meta'nın `meta-llama/Llama-3.2-3B-Instruct` deposu erişim onayı (gated)
ister. Bu çalışmada aynı resmî ağırlıkların kapısız aynası
`unsloth/Llama-3.2-3B-Instruct` kullanılmıştır; ağırlıklar ve lisans
değişmez. Yükleme sırasında `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` ayarlanır;
geçersiz bir yerel belirteç 401 hatası üretmesin diye betikler bunu kendisi
yapar.

## İndirme tarihi

Veri seti ve modeller bu çalışma için 29 Aralık 2026'da indirilmiştir.
