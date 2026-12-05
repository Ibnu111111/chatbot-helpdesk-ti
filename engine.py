"""Modul inti AI chatbot helpdesk TI dasar.

Alur pemrosesan satu pesan:
    1. Validasi input (kosong, tanpa huruf, terlalu panjang).
    2. Pencocokan pesan dengan tiap intent oleh salah satu dari dua metode:
         - "tfidf"     : praproses (huruf kecil, hapus tanda baca, normalisasi singkatan,
                         stopword, stemming Sastrawi) -> TF-IDF n-gram karakter (3-5).
                         Semua contoh kalimat satu intent digabung menjadi SATU dokumen intent.
         - "embedding" : praproses ringan (huruf kecil, hapus tanda baca, normalisasi
                         singkatan) -> embedding kalimat dari model terlatih (MiniLM
                         multibahasa). Skor intent = cosine ke rata-rata embedding contoh
                         kalimat ("rata") atau ke contoh kalimat terdekat ("maks").
    3. Keputusan (sama untuk kedua metode) berdasarkan dua parameter:
         - skor tertinggi < ambang_skor        -> FALLBACK
         - selisih skor ke-1 dan ke-2 < selisih -> AMBIGU (bot bertanya balik)
         - selain itu                           -> INTENT terpilih
"""
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Status hasil keputusan
INTENT, AMBIGU, FALLBACK, TIDAK_VALID = "intent", "ambigu", "fallback", "tidak_valid"

# Metode pencocokan
TFIDF, EMBEDDING = "tfidf", "embedding"
METODE = (TFIDF, EMBEDDING)
NAMA_METODE = {TFIDF: "TF-IDF n-gram karakter", EMBEDDING: "Embedding MiniLM multibahasa"}
VARIAN_EMBEDDING = ("rata", "maks")
MODEL_EMBEDDING = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

PANJANG_MAKS = 300

STOPWORDS = {
    "saya", "kok", "ya", "yang", "di", "ke", "dari", "dan", "itu", "ini",
    "untuk", "pada", "dengan", "sekali", "banget", "nya", "dong", "sih",
    "deh", "kah",
}

# Normalisasi singkatan/slang yang umum agar tidak dianggap kata asing.
KAMUS_NORMALISASI = {
    "tdk": "tidak", "gak": "tidak", "ga": "tidak", "gk": "tidak",
    "nggak": "tidak", "enggak": "tidak", "engga": "tidak",
    "yg": "yang", "dgn": "dengan", "krn": "karena", "utk": "untuk",
    "sy": "saya", "blm": "belum", "udh": "sudah", "udah": "sudah",
    "bgt": "banget",
}


class GalatEmbedding(RuntimeError):
    """Metode embedding tidak dapat dipakai (paket atau model tidak tersedia)."""


@dataclass
class Praproses:
    """Jejak tiap tahap praproses, ditampilkan di panel penjelasan."""
    asli: str
    huruf_kecil: str
    token: list
    tanpa_stopword: list
    hasil_stem: list
    ringan: bool = False            # True: hanya normalisasi (metode embedding)


@dataclass
class Hasil:
    """Hasil satu kali pemrosesan pesan."""
    status: str
    pesan: str = ""                 # pesan kesalahan (khusus TIDAK_VALID)
    intent_id: Optional[str] = None
    kandidat: list = field(default_factory=list)   # dua intent teratas (AMBIGU)
    peringkat: list = field(default_factory=list)  # [(intent_id, skor), ...]
    praproses: Optional[Praproses] = None
    alasan: str = ""                # penjelasan keputusan, untuk transparansi


def judul(intent_id: str) -> str:
    """Nama intent yang enak dibaca: 'wifi_tidak_terhubung' -> 'Wifi tidak terhubung'."""
    return intent_id.replace("_", " ").capitalize()


def pengaturan_metode(data: dict, metode: str) -> dict:
    """Parameter keputusan untuk satu metode. TF-IDF memakai bagian 'pengaturan' (format awal)."""
    if metode == TFIDF:
        return dict(data["pengaturan"])
    if metode == EMBEDDING:
        return dict(data["pengaturan_embedding"])
    raise ValueError(f"Metode tidak dikenal: {metode!r}. Pilihan: {METODE}")


def _normalisasi_slang(teks: str) -> tuple:
    kecil = teks.lower()
    bersih = re.sub(r"[^a-z0-9\s]", " ", kecil)
    return kecil, [KAMUS_NORMALISASI.get(t, t) for t in bersih.split()]


# ======================================================================
# Pencocok 1: TF-IDF n-gram karakter
# ======================================================================
class PencocokTfidf:
    nama = TFIDF

    def __init__(self, data, stemmer=None):
        if stemmer is None:
            from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
            stemmer = StemmerFactory().create_stemmer()
        self.stemmer = stemmer
        self.data = data
        self._latih()

    def praproses(self, teks: str) -> Praproses:
        kecil, token = _normalisasi_slang(teks)
        tanpa = [t for t in token if t not in STOPWORDS]
        stem = [self.stemmer.stem(t) for t in tanpa]
        return Praproses(teks, kecil, token, tanpa, stem)

    def _latih(self):
        dokumen = []
        for intent in self.data["intents"]:
            kalimat = [" ".join(self.praproses(p).hasil_stem) for p in intent["patterns"]]
            dokumen.append(" ".join(kalimat))  # satu dokumen per intent
        self.vektorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
        )
        self.matriks = self.vektorizer.fit_transform(dokumen)

    def skor(self, teks: str):
        pra = self.praproses(teks)
        vektor = self.vektorizer.transform([" ".join(pra.hasil_stem)])
        return cosine_similarity(vektor, self.matriks)[0], pra


# ======================================================================
# Pencocok 2: embedding kalimat dari model terlatih
# ======================================================================
def muat_encoder(nama_model: str = MODEL_EMBEDDING):
    """Memuat model embedding. Paket berat hanya diimpor di sini (impor malas)."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise GalatEmbedding(
            "Paket sentence-transformers belum terpasang. "
            "Jalankan: pip install -r requirements-embedding.txt") from e
    try:
        return SentenceTransformer(nama_model)
    except Exception as e:  # unduhan gagal, tidak ada koneksi, dsb.
        raise GalatEmbedding(
            f"Model '{nama_model}' tidak dapat dimuat. Unduhan pertama butuh koneksi internet "
            f"(sekitar 470 MB). Rincian: {e}") from e


def _normalisasi_baris(m: np.ndarray) -> np.ndarray:
    m = np.atleast_2d(np.asarray(m, dtype=np.float64))
    norma = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norma == 0, 1.0, norma)


class PencocokEmbedding:
    nama = EMBEDDING

    def __init__(self, data, encoder=None, varian="rata", nama_model=MODEL_EMBEDDING,
                 path_cache=None):
        if varian not in VARIAN_EMBEDDING:
            raise ValueError(f"Varian embedding tidak dikenal: {varian!r}. Pilihan: {VARIAN_EMBEDDING}")
        self.data, self.varian, self.nama_model = data, varian, nama_model
        self.encoder = encoder if encoder is not None else muat_encoder(nama_model)
        kalimat, idx = [], []
        for k, intent in enumerate(data["intents"]):
            for p in intent["patterns"]:
                kalimat.append(" ".join(_normalisasi_slang(p)[1]))
                idx.append(k)
        self.idx = np.array(idx)
        self.n_intent = len(data["intents"])
        self.E = self._embed_dengan_cache(kalimat, path_cache)
        self.pusat = _normalisasi_baris(
            np.vstack([self.E[self.idx == k].mean(axis=0) for k in range(self.n_intent)]))

    # ---- encoding + cache ----
    def _encode(self, daftar):
        return _normalisasi_baris(self.encoder.encode(daftar, show_progress_bar=False))

    def _embed_dengan_cache(self, kalimat, path_cache):
        # Kunci cache memuat nama model, jenis encoder, dan isi kalimat. Perubahan salah satunya
        # membuat cache lama ditolak (mis. encoder tiruan pada pengujian tidak mencemari cache asli).
        jenis = f"{type(self.encoder).__module__}.{type(self.encoder).__qualname__}"
        kunci = hashlib.sha256(
            (self.nama_model + "\n" + jenis + "\n" + "\n".join(kalimat)).encode("utf-8")).hexdigest()
        if path_cache:
            try:
                z = np.load(path_cache, allow_pickle=False)
                if str(z["kunci"]) == kunci:
                    return z["E"]
            except Exception:
                pass  # cache tidak ada atau rusak: hitung ulang
        E = self._encode(kalimat)
        if path_cache:
            try:
                np.savez(path_cache, kunci=np.array(kunci), E=E)
            except OSError:
                pass  # folder tidak bisa ditulis: lanjut tanpa cache
        return E

    # ---- pencocokan ----
    def praproses(self, teks: str) -> Praproses:
        kecil, token = _normalisasi_slang(teks)
        return Praproses(teks, kecil, token, token, token, ringan=True)

    def skor(self, teks: str):
        pra = self.praproses(teks)
        v = self._encode([" ".join(pra.token)])[0]
        if self.varian == "rata":
            skor = self.pusat @ v
        else:  # "maks": contoh kalimat terdekat per intent
            sim = self.E @ v
            skor = np.array([sim[self.idx == k].max() for k in range(self.n_intent)])
        return skor, pra


# ======================================================================
# Mesin: validasi + pencocokan + keputusan
# ======================================================================
class MesinHelpdesk:
    def __init__(self, path_intents, stemmer=None, metode=TFIDF, encoder=None,
                 varian=None, path_cache=None):
        data = json.loads(Path(path_intents).read_text(encoding="utf-8"))
        self.data = data
        self.intents = {i["id"]: i for i in data["intents"]}
        self.ids = [i["id"] for i in data["intents"]]
        self.fallback_teks = data["fallback"]
        self.klarifikasi_teks = data["klarifikasi"]
        self.metode = metode
        cfg = pengaturan_metode(data, metode)
        self.pengaturan_awal = cfg
        self.ambang = cfg["ambang_skor"]
        self.selisih = cfg["selisih_ambigu"]
        if metode == TFIDF:
            # Inisialisasi stemmer cukup lambat, jadi bisa disuntikkan dari luar (cache).
            self.pencocok = PencocokTfidf(data, stemmer)
        else:
            self.pencocok = PencocokEmbedding(
                data, encoder=encoder, varian=varian or cfg.get("varian", "rata"),
                nama_model=cfg.get("model", MODEL_EMBEDDING), path_cache=path_cache)

    @property
    def nama_metode(self) -> str:
        return NAMA_METODE[self.metode]

    def praproses(self, teks: str) -> Praproses:
        return self.pencocok.praproses(teks)

    # ---------- Validasi input ----------
    @staticmethod
    def validasi(teks: str) -> Optional[str]:
        if teks is None or not teks.strip():
            return "Pesan tidak boleh kosong. Ketik masalah yang Anda alami."
        if len(teks) > PANJANG_MAKS:
            return f"Pesan terlalu panjang ({len(teks)} karakter). Maksimal {PANJANG_MAKS} karakter."
        if not re.search(r"[A-Za-z]{2,}", teks):
            return "Pesan harus berisi kata (huruf), bukan hanya angka atau simbol."
        return None

    # ---------- Prediksi ----------
    def prediksi(self, teks: str) -> Hasil:
        galat = self.validasi(teks)
        if galat:
            return Hasil(status=TIDAK_VALID, pesan=galat)

        skor, pra = self.pencocok.skor(teks)
        peringkat = sorted(zip(self.ids, map(float, skor)), key=lambda x: -x[1])
        (id1, s1), (id2, s2) = peringkat[0], peringkat[1]
        selisih = s1 - s2

        if s1 < self.ambang:
            status, alasan, intent_id, kandidat = FALLBACK, (
                f"Skor tertinggi {s1:.3f} < ambang {self.ambang:.2f}, "
                "jadi pesan dianggap tidak dikenali."), None, []
        elif selisih < self.selisih:
            status, alasan, intent_id, kandidat = AMBIGU, (
                f"Skor tertinggi {s1:.3f} >= ambang {self.ambang:.2f}, tetapi selisih dengan "
                f"peringkat 2 ({s2:.3f}) hanya {selisih:.3f} < {self.selisih:.2f}, "
                "jadi bot meminta klarifikasi."), None, [id1, id2]
        else:
            status, alasan, intent_id, kandidat = INTENT, (
                f"Skor tertinggi {s1:.3f} >= ambang {self.ambang:.2f} dan selisih dengan "
                f"peringkat 2 ({s2:.3f}) = {selisih:.3f} >= {self.selisih:.2f}, "
                f"jadi intent '{id1}' dipilih."), id1, []
        return Hasil(status, "", intent_id, kandidat, peringkat, pra, alasan)
