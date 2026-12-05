"""Antarmuka Streamlit chatbot helpdesk TI dasar.

Jalankan:  streamlit run app.py
Logika AI ada di engine.py, yang ini cuma buat mengatur tampilan dan alur dialog.
"""
from pathlib import Path

import pandas as pd
import streamlit as st
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

import evaluate
from engine import (AMBIGU, EMBEDDING, FALLBACK, INTENT, METODE, NAMA_METODE, TFIDF, TIDAK_VALID,
                    GalatEmbedding, MesinHelpdesk, judul)

BASE = Path(__file__).parent
st.set_page_config(page_title="Helpdesk TI Dasar", layout="wide")


@st.cache_resource
def muat_stemmer():
    return StemmerFactory().create_stemmer()


@st.cache_resource
def muat_mesin(metode):
    # Stemmer, model TF-IDF, dan model embedding dibangun sekali saja, lalu dipakai ulang.
    if metode == TFIDF:
        return MesinHelpdesk(BASE / "intents.json", stemmer=muat_stemmer(), metode=TFIDF)
    return MesinHelpdesk(BASE / "intents.json", metode=EMBEDDING,
                         path_cache=BASE / ".cache_embedding.npz")


# ---------------- State percakapan ----------------
S = st.session_state
S.setdefault("metode", TFIDF)
S.setdefault("galat_metode", "")

# Metode embedding butuh paket dan model tambahan. Jika tidak tersedia, kembali ke TF-IDF.
try:
    with st.spinner("Memuat metode pencocokan (embedding: unduhan pertama bisa lama)..."):
        mesin = muat_mesin(S.metode)
except GalatEmbedding as e:
    S.galat_metode, S.metode = str(e), TFIDF
    mesin = muat_mesin(TFIDF)
S.setdefault("pesan", [])            # riwayat: [{"role": "user"|"bot", "teks": str}]
S.setdefault("dialog", {"intent": None, "langkah": 0})
S.setdefault("klarifikasi", [])      # dua intent kandidat saat pesan ambigu
S.setdefault("terakhir", None)       # Hasil prediksi terakhir (untuk panel proses AI)
S.setdefault("metode_terakhir", S.metode)
S.setdefault("ambang", float(mesin.pengaturan_awal["ambang_skor"]))
S.setdefault("selisih", float(mesin.pengaturan_awal["selisih_ambigu"]))
if S.metode != S.metode_terakhir:
    # Skala skor tiap metode berbeda, jadi parameter kembali ke nilai awal metode yang dipilih.
    S.ambang = float(mesin.pengaturan_awal["ambang_skor"])
    S.selisih = float(mesin.pengaturan_awal["selisih_ambigu"])
    S.metode_terakhir = S.metode
    S.dialog, S.klarifikasi, S.terakhir = {"intent": None, "langkah": 0}, [], None


def bot(teks):
    S.pesan.append({"role": "bot", "teks": teks})


def tampilkan_langkah():
    d = S.dialog
    daftar = mesin.intents[d["intent"]]["langkah"]
    bot(f"**Langkah {d['langkah'] + 1} dari {len(daftar)}.** {daftar[d['langkah']]}")


def mulai_dialog(intent_id):
    intent = mesin.intents[intent_id]
    S.klarifikasi = []
    if intent.get("respons"):                       # intent meta (sapaan, terima kasih)
        S.dialog = {"intent": None, "langkah": 0}
        bot(intent["respons"])
    else:
        S.dialog = {"intent": intent_id, "langkah": 0}
        bot(f"Sepertinya masalah Anda: **{judul(intent_id)}**. Coba langkah berikut:")
        tampilkan_langkah()


def kirim_pesan():
    teks = S.get("input_teks", "")
    mesin.ambang, mesin.selisih = S.ambang, S.selisih
    S.pesan.append({"role": "user", "teks": teks.strip() or "(kosong)"})
    hasil = mesin.prediksi(teks)
    S.terakhir = hasil
    aktif = S.dialog["intent"]                      # dialog yang sedang berjalan (jika ada)
    if hasil.status == INTENT and aktif and hasil.intent_id == aktif:
        # Pesan lanjutan pada masalah yang sama (mis. "di komputer lain juga tidak terbaca")
        # dianggap jawaban "belum teratasi": lanjut ke langkah berikutnya, bukan mengulang.
        maju_langkah("Baik, kita lanjut ke langkah berikutnya.")
        return
    S.klarifikasi, S.dialog = [], {"intent": None, "langkah": 0}
    if hasil.status == TIDAK_VALID:
        bot(f"⚠️ {hasil.pesan}")
    elif hasil.status == FALLBACK:
        bot(mesin.fallback_teks)
    elif hasil.status == AMBIGU:
        S.klarifikasi = hasil.kandidat
        opsi = " atau ".join(f"**{judul(i)}**" for i in hasil.kandidat)
        bot(mesin.klarifikasi_teks.format(opsi=opsi))
    else:
        mulai_dialog(hasil.intent_id)


def pilih_klarifikasi(intent_id):
    S.pesan.append({"role": "user", "teks": judul(intent_id)})
    mulai_dialog(intent_id)


def maju_langkah(pengantar=None):
    """Maju ke langkah berikutnya, atau eskalasi jika semua langkah sudah dicoba."""
    d = S.dialog
    daftar = mesin.intents[d["intent"]]["langkah"]
    if pengantar:
        bot(pengantar)
    if d["langkah"] + 1 < len(daftar):
        d["langkah"] += 1
        tampilkan_langkah()
    else:
        bot(f"Semua langkah sudah dicoba. {mesin.intents[d['intent']]['eskalasi']}")
        S.dialog = {"intent": None, "langkah": 0}


def langkah_berikut():
    S.pesan.append({"role": "user", "teks": "Belum teratasi"})
    maju_langkah()


def teratasi():
    S.pesan.append({"role": "user", "teks": "Sudah teratasi"})
    bot("Syukurlah, masalah teratasi! Jika ada kendala lain, silakan tanyakan lagi.")
    S.dialog = {"intent": None, "langkah": 0}


def mulai_ulang():
    S.pesan, S.klarifikasi, S.terakhir = [], [], None
    S.dialog = {"intent": None, "langkah": 0}


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Pengaturan model")
    st.radio("Metode pencocokan", METODE, key="metode", format_func=NAMA_METODE.get,
             help="TF-IDF: ringan dan tanpa unduhan. Embedding: model MiniLM terlatih, "
                  "butuh paket tambahan dan unduhan model saat pertama kali.")
    if S.galat_metode:
        st.warning(f"Metode embedding tidak tersedia, memakai TF-IDF. {S.galat_metode}")
        S.galat_metode = ""
    st.slider("Ambang skor (fallback)", 0.05, 0.90, key="ambang", step=0.01,
              help="Skor tertinggi di bawah nilai ini dianggap tidak dikenali.")
    st.slider("Selisih ambigu", 0.00, 0.20, key="selisih", step=0.01,
              help="Jika selisih skor peringkat 1 dan 2 lebih kecil, bot meminta klarifikasi.")
    st.button("Mulai ulang percakapan", on_click=mulai_ulang, width="stretch")
    # st.caption("Ubah parameter, lalu coba pesan yang sama untuk melihat pengaruhnya.")

tab_beranda, tab_konsultasi, tab_evaluasi = st.tabs(["Beranda", "Konsultasi", "Evaluasi"])

# ---------------- Tab Beranda ----------------
with tab_beranda:
    st.title("Chatbot Helpdesk TI Dasar")
    st.markdown(
        "Asisten ini menuntun Anda memecahkan masalah TI sehari-hari **langkah demi langkah**.\n\n"
        "**Cara menggunakan**\n"
        "1. Buka tab **Konsultasi** dan ketik masalah Anda, misalnya *printer tidak mau mencetak*.\n"
        "2. Bot mengenali jenis masalah, lalu memberi satu langkah perbaikan pada satu waktu.\n"
        "3. Jawab **Sudah teratasi** atau **Belum teratasi** untuk lanjut ke langkah berikutnya.\n"
        "4. Panel **Proses AI** di sebelah kanan menunjukkan bagaimana bot mengambil keputusan.\n"
        "5. Buka tab **Evaluasi** untuk menjalankan pengujian secara mandiri.")
    st.subheader("Masalah yang dapat dikenali")
    for kelompok in sorted({i["kelompok"] for i in mesin.data["intents"] if i["kelompok"] != "meta"}):
        nama = ", ".join(judul(i["id"]) for i in mesin.data["intents"] if i["kelompok"] == kelompok)
        st.markdown(f"- **{kelompok.capitalize()}**: {nama}")
    if mesin.metode == TFIDF:
        st.info("Metode aktif: TF-IDF n-gram karakter + cosine similarity per intent, dengan "
                "fallback untuk pesan tidak dikenali dan klarifikasi untuk pesan ambigu.")
    else:
        st.info("Metode aktif: embedding kalimat (MiniLM multibahasa) + cosine similarity per "
                f"intent (varian {mesin.pencocok.varian}), dengan fallback dan klarifikasi yang sama.")

# ---------------- Tab Konsultasi ----------------
with tab_konsultasi:
    kiri, kanan = st.columns([1, 1], gap="large")
    with kiri:
        if not S.pesan:
            st.caption("Belum ada percakapan. Ketik masalah Anda di bawah.")
        for p in S.pesan:
            with st.chat_message("user" if p["role"] == "user" else "assistant"):
                st.markdown(p["teks"])
        if S.klarifikasi:
            kolom = st.columns(len(S.klarifikasi))
            for k, i in zip(kolom, S.klarifikasi):
                k.button(judul(i), key=f"kl_{i}", on_click=pilih_klarifikasi, args=(i,),
                         width="stretch")
        elif S.dialog["intent"]:
            a, b = st.columns(2)
            a.button(" Sudah teratasi", on_click=teratasi, width="stretch")
            b.button(" Belum, lanjut", on_click=langkah_berikut, width="stretch")
        with st.form("form_pesan", clear_on_submit=True):
            st.text_input("Ceritakan masalah Anda", key="input_teks", max_chars=400,
                          placeholder="contoh: wifi tidak bisa connect")
            st.form_submit_button("Kirim", on_click=kirim_pesan)

    with kanan:
        st.subheader("Proses AI")
        h = S.terakhir
        if h is None:
            st.caption("Kirim pesan untuk melihat tahapan pemrosesan.")
        elif h.status == TIDAK_VALID:
            st.error(f"Validasi input gagal: {h.pesan}")
        else:
            pra = h.praproses
            st.markdown(f"**1. Praproses** ({NAMA_METODE[mesin.metode]})")
            if pra.ringan:
                st.code(
                    f"asli       : {pra.asli}\n"
                    f"normalisasi: {pra.token}", language=None, wrap_lines=True)
            else:
                st.code(
                    f"asli       : {pra.asli}\n"
                    f"token      : {pra.token}\n"
                    f"stopword   : {pra.tanpa_stopword}\n"
                    f"stemming   : {pra.hasil_stem}", language=None, wrap_lines=True)
            st.markdown("**2. Skor kemiripan (cosine) per intent**")
            tabel = pd.DataFrame(h.peringkat[:5], columns=["Intent", "Skor"])
            st.dataframe(tabel, hide_index=True, width="stretch",
                         column_config={"Skor": st.column_config.ProgressColumn(
                             "Skor", min_value=0.0, max_value=1.0, format="%.2f")})
            st.markdown("**3. Keputusan**")
            st.write(h.alasan)

# ---------------- Tab Evaluasi ----------------
with tab_evaluasi:
    st.subheader("Pengujian otomatis")
    st.caption("Memakai kalimat uji dan skenario di intents.json dan skenario_uji.json. "
               "Metode dan parameter mengikuti pengaturan di sidebar.")
    if st.button("Jalankan pengujian"):
        mesin.ambang, mesin.selisih = S.ambang, S.selisih
        metrik, baris = evaluate.uji_intent(mesin)
        skenario = evaluate.uji_skenario(mesin)
        n = metrik["jumlah"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Top-1 benar", f"{metrik['top1']}/{n} ({metrik['top1'] / n:.0%})")
        c2.metric("Top-2 memuat intent benar", f"{metrik['top2']}/{n} ({metrik['top2'] / n:.0%})")
        c3.metric("Benar dan yakin", f"{metrik['ketat']}/{n} ({metrik['ketat'] / n:.0%})")
        st.markdown("**Skenario uji**")
        st.dataframe(pd.DataFrame([{
            "ID": s["id"], "Jenis": s["jenis"], "Input": s["input"].strip() or "(kosong)",
            "Diharapkan": s["harapan"], "Aktual": s["aktual"], "Skor": s["skor"],
            "Sesuai": "ya" if s["sesuai"] else "TIDAK"} for s in skenario]),
            hide_index=True, width="stretch")
        st.markdown("**Kalimat uji per intent**")
        st.dataframe(pd.DataFrame([{
            "Input": b["input"], "Harapan": b["harapan"], "Aktual": b["aktual"],
            "Top-1": "ya" if b["top1"] else "tidak"} for b in baris]),
            hide_index=True, width="stretch")
