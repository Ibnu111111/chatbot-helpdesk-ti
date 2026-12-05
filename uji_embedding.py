"""Uji alur (plumbing) metode embedding TANPA mengunduh model.

Memakai encoder tiruan deterministik (kantong n-gram karakter yang di-hash), sehingga
berjalan tanpa PyTorch dan tanpa internet. Berkas ini hanya membuktikan bahwa kode benar:
cache, varian "rata" dan "maks", aturan keputusan, penyetelan ambang, dan pergantian metode
di antarmuka. Berkas ini TIDAK mengukur kualitas model MiniLM yang sebenarnya; ukuran itu
berasal dari 'python evaluate.py' dengan model asli.

Jalankan:  python uji_embedding.py
"""
import json
import shutil
import tempfile
import zlib
from pathlib import Path

import numpy as np

import engine
import tune_embedding
from engine import EMBEDDING, TFIDF, MesinHelpdesk, PencocokEmbedding

BASE = Path(__file__).parent


class EncoderTiruan:
    """Meniru SentenceTransformer.encode: daftar kalimat -> matriks (n, dimensi)."""
    dim = 512

    def __init__(self):
        self.panggilan = 0

    def encode(self, daftar, **kw):
        self.panggilan += 1
        out = np.zeros((len(daftar), self.dim))
        for i, teks in enumerate(daftar):
            t = f" {teks} "
            for n in (3, 4):
                for k in range(len(t) - n + 1):
                    out[i, zlib.crc32(t[k:k + n].encode()) % self.dim] += 1.0
        return out


def uji_cache_dan_varian():
    data = json.loads((BASE / "intents.json").read_text(encoding="utf-8"))
    tmp = Path(tempfile.mkdtemp())
    try:
        cache = tmp / "cache.npz"
        enc = EncoderTiruan()
        a = PencocokEmbedding(data, encoder=enc, path_cache=cache)
        n1 = enc.panggilan
        assert cache.exists(), "cache tidak ditulis"
        b = PencocokEmbedding(data, encoder=enc, path_cache=cache)
        assert enc.panggilan == n1, "cache tidak dipakai pada pemuatan kedua"
        assert np.allclose(a.E, b.E)
        # cache dari kalimat berbeda harus ditolak (kunci berubah)
        data2 = json.loads(json.dumps(data))
        data2["intents"][0]["patterns"][0] += " tambahan"
        PencocokEmbedding(data2, encoder=enc, path_cache=cache)
        assert enc.panggilan > n1, "cache usang tidak ditolak"
        # kedua varian memberi skor satu per intent, dalam rentang cosine
        for varian in ("rata", "maks"):
            p = PencocokEmbedding(data, encoder=enc, varian=varian)
            skor, pra = p.skor("wifi tidak bisa connect")
            assert skor.shape == (len(data["intents"]),)
            assert np.all(skor <= 1.0 + 1e-9) and np.all(skor >= -1.0 - 1e-9)
            assert pra.ringan and pra.token == ["wifi", "tidak", "bisa", "connect"]
        # contoh kalimat yang persis sama dengan pattern -> varian "maks" bernilai 1
        p = PencocokEmbedding(data, encoder=enc, varian="maks")
        skor, _ = p.skor(data["intents"][0]["patterns"][0])
        assert abs(skor[0] - 1.0) < 1e-9
        # normalisasi slang berlaku
        _, pra = p.skor("wifi gak bisa nyambung")
        assert pra.token[1] == "tidak"
    finally:
        shutil.rmtree(tmp)
    print("cache dan varian: ok")


def uji_mesin():
    enc = EncoderTiruan()
    m = MesinHelpdesk(BASE / "intents.json", metode=EMBEDDING, encoder=enc)
    assert m.metode == EMBEDDING and m.pencocok.varian in ("rata", "maks")
    m.ambang, m.selisih = 0.0, 0.0
    h = m.prediksi("printer tidak mau mencetak")
    assert h.status == "intent" and h.praproses.ringan and len(h.peringkat) == len(m.ids)
    m.ambang = 1.01                                  # tidak mungkin tercapai -> fallback
    assert m.prediksi("printer tidak mau mencetak").status == "fallback"
    m.ambang, m.selisih = 0.0, 2.0                   # selisih tak mungkin -> ambigu
    h = m.prediksi("printer tidak mau mencetak")
    assert h.status == "ambigu" and len(h.kandidat) == 2
    assert m.prediksi("").status == "tidak_valid"    # validasi sama seperti TF-IDF
    t = MesinHelpdesk(BASE / "intents.json", metode=TFIDF)
    assert t.metode == TFIDF and t.praproses("hp gak bisa konek").hasil_stem
    try:
        MesinHelpdesk(BASE / "intents.json", metode="bert")
        raise AssertionError("metode tidak dikenal harus ditolak")
    except ValueError:
        pass
    print("mesin dan keputusan: ok")


def uji_penyetelan():
    tmp = Path(tempfile.mkdtemp())
    try:
        salinan = tmp / "intents.json"
        isi_awal = (BASE / "intents.json").read_bytes()
        shutil.copy(BASE / "intents.json", salinan)
        keluar = []
        hasil, pilih = tune_embedding.jalankan(
            EncoderTiruan(), tulis=True, path_intents=salinan, cetak=keluar.append)
        assert pilih in ("rata", "maks")
        data = json.loads(salinan.read_text(encoding="utf-8"))
        cfg = data["pengaturan_embedding"]
        assert cfg["disetel"] is True and cfg["varian"] == pilih
        assert cfg["ambang_skor"] == hasil[pilih]["ambang_skor"]
        # kalimat uji ('tests') tidak boleh berubah oleh penyetelan
        asli = json.loads((BASE / "intents.json").read_text(encoding="utf-8"))
        assert [i["tests"] for i in data["intents"]] == [i["tests"] for i in asli["intents"]]
        # berkas asli tidak tersentuh (benar baik sebelum maupun sesudah disetel sungguhan)
        assert (BASE / "intents.json").read_bytes() == isi_awal
    finally:
        shutil.rmtree(tmp)
    print("penyetelan ambang: ok")


def uji_antarmuka_ganti_metode():
    from streamlit.testing.v1 import AppTest
    enc = EncoderTiruan()
    asli = engine.muat_encoder
    engine.muat_encoder = lambda nama=None: enc      # app memuat encoder lewat engine
    try:
        at = AppTest.from_file(str(BASE / "app.py"), default_timeout=120)
        at.run()
        assert not at.exception, at.exception
        assert at.session_state["metode"] == TFIDF
        ambang_tfidf = at.session_state["ambang"]
        at.sidebar.radio(key="metode").set_value(EMBEDDING)
        at.run()
        assert not at.exception, at.exception
        assert at.session_state["metode"] == EMBEDDING
        cfg = json.loads((BASE / "intents.json").read_text(encoding="utf-8"))["pengaturan_embedding"]
        assert abs(at.session_state["ambang"] - cfg["ambang_skor"]) < 1e-9
        assert at.session_state["ambang"] != ambang_tfidf or cfg["ambang_skor"] == ambang_tfidf
        at.text_input(key="input_teks").set_value("printer tidak mau print")
        [b for b in at.button if "Kirim" in b.label][0].click()
        at.run()
        assert not at.exception, at.exception
        assert at.session_state["terakhir"].praproses.ringan
        # kembali ke TF-IDF
        at.sidebar.radio(key="metode").set_value(TFIDF)
        at.run()
        assert not at.exception and at.session_state["metode"] == TFIDF
        assert at.session_state["ambang"] == ambang_tfidf
    finally:
        engine.muat_encoder = asli
    print("antarmuka ganti metode: ok")


def uji_antarmuka_model_tidak_ada():
    """Jika paket/model tidak tersedia, aplikasi kembali ke TF-IDF dengan peringatan."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    st.cache_resource.clear()                        # buang mesin embedding tiruan dari uji sebelumnya
    asli = engine.muat_encoder

    def gagal(nama=None):
        raise engine.GalatEmbedding("Paket sentence-transformers belum terpasang.")
    engine.muat_encoder = gagal
    try:
        at = AppTest.from_file(str(BASE / "app.py"), default_timeout=120)
        at.run()
        at.sidebar.radio(key="metode").set_value(EMBEDDING)
        at.run()
        assert not at.exception, at.exception
        assert at.session_state["metode"] == TFIDF, "harus kembali ke TF-IDF"
        assert any("tidak tersedia" in w.value for w in at.sidebar.warning)
    finally:
        engine.muat_encoder = asli
    print("model tidak ada -> kembali ke TF-IDF: ok")


if __name__ == "__main__":
    cache_asli = (BASE / ".cache_embedding.npz")
    ada_sebelumnya = cache_asli.exists()
    uji_cache_dan_varian()
    uji_mesin()
    uji_penyetelan()
    uji_antarmuka_ganti_metode()
    uji_antarmuka_model_tidak_ada()
    if not ada_sebelumnya and cache_asli.exists():
        cache_asli.unlink()                          # cache dari encoder tiruan tidak disimpan
    print("semua uji alur embedding lulus (encoder tiruan, bukan model asli)")
