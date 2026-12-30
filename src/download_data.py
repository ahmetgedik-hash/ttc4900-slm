# -*- coding: utf-8 -*-
"""TTC4900 veri setini indirir ve sağlama toplamını doğrular.

Veri setinin lisansı platformda "unknown" olarak işaretlidir. Bu nedenle ham
veri pakete eklenmez; bu betik ve DOWNLOAD.md indirme adımlarını belgeler.
"""
import hashlib
import sys
import urllib.request

from config import DATASET_URL, RAW_FILE, RAW_SHA256


def sha256(yol):
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for parca in iter(lambda: f.read(1 << 20), b""):
            h.update(parca)
    return h.hexdigest()


def indir(zorla=False):
    if RAW_FILE.exists():
        ozet = sha256(RAW_FILE)
        if ozet == RAW_SHA256:
            print("Veri seti zaten var ve sağlama toplamı doğru:", RAW_FILE)
            return
        if not zorla:
            raise SystemExit(
                "Var olan dosyanın sağlama toplamı beklenenden farklı: %s\n"
                "--force ile yeniden indirin." % ozet
            )
    print("İndiriliyor:", DATASET_URL)
    RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
    gecici = RAW_FILE.with_suffix(".part")
    urllib.request.urlretrieve(DATASET_URL, gecici)
    ozet = sha256(gecici)
    if ozet != RAW_SHA256:
        gecici.unlink(missing_ok=True)
        raise SystemExit("Sağlama toplamı uyuşmadı: %s" % ozet)
    gecici.replace(RAW_FILE)
    print("İndirildi ve doğrulandı:", RAW_FILE)


if __name__ == "__main__":
    indir(zorla="--force" in sys.argv)
