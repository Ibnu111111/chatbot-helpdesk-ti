# Chatbot Helpdesk TI
Chatbot rule/similarity-based yang mengenali masalah TI sehari-hari (Wi-Fi, laptop, printer, akun, virus, dst.) lalu menuntun pengguna **langkah demi langkah**. Tanpa API AI eksternal: seluruh proses pengenalan intent dijalankan oleh kode di `engine.py`.

## Menjalankan

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py             # antarmuka web
python evaluate.py               # pengujian di terminal -> hasil_uji.md
python uji_antarmuka.py          # pengujian otomatis alur antarmuka
```

## Struktur berkas

| Berkas | Fungsi |
|---|---|
| `engine.py` | Modul inti AI: validasi, praproses, TF-IDF, cosine similarity, keputusan |
| `app.py` | Antarmuka Streamlit (Beranda, Konsultasi, Evaluasi) dan alur dialog |
| `intents.json` | Basis pengetahuan: 10 intent inti + 2 meta, contoh kalimat, kalimat uji, langkah troubleshooting |
| `skenario_uji.json` | 11 skenario uji untuk tabel BAB IV |
| `evaluate.py` | Menjalankan pengujian (TF-IDF, dan embedding jika tersedia), menulis `hasil_uji.md`, `hasil_uji_embedding.md`, `hasil_perbandingan.md` |
| `tune_embedding.py` | Menyetel ambang metode embedding pada set validasi (bukan pada kalimat uji) |
| `uji_embedding.py` | Uji alur metode embedding dengan encoder tiruan (tanpa model, tanpa internet) |
| `requirements-embedding.txt` | Paket tambahan untuk metode embedding |
| `uji_antarmuka.py` | Pengujian otomatis alur dialog dan validasi (Streamlit AppTest) |

## Cara kerja AI

1. **Validasi input**: kosong, tanpa huruf, atau lebih dari 300 karakter ditolak.
2. **Praproses**: huruf kecil, hapus tanda baca, normalisasi singkatan (tdk, gak, yg), hapus stopword, stemming Sastrawi.
3. **Representasi**: TF-IDF n-gram karakter (3-5). Semua contoh kalimat satu intent digabung menjadi satu dokumen intent.
4. **Pencocokan**: cosine similarity pesan terhadap tiap dokumen intent.
5. **Keputusan**:
   - skor tertinggi < `ambang_skor` -> **fallback**
   - selisih skor ke-1 dan ke-2 < `selisih_ambigu` -> **klarifikasi** (bot bertanya balik)
   - selain itu -> intent terpilih, dialog multi-langkah dimulai

Parameter awal: `ambang_skor = 0.22`, `selisih_ambigu = 0.05` (bisa diubah di sidebar).

## Metode embedding (opsional)

Selain TF-IDF, tersedia metode pembanding berbasis embedding kalimat (`paraphrase-multilingual-MiniLM-L12-v2`). Aturan fallback, klarifikasi, dan dialog tetap sama. Metode dipilih di sidebar aplikasi. Tanpa paket tambahan, aplikasi tetap berjalan dengan TF-IDF.

```bash
pip install -r requirements-embedding.txt   # butuh PyTorch; unduhan model sekitar 470 MB saat pertama kali
python tune_embedding.py --tulis            # setel varian dan ambang pada set validasi, simpan ke intents.json
python evaluate.py                          # bandingkan dua metode pada kalimat uji
python uji_embedding.py                     # uji alur dengan encoder tiruan (tanpa model)
```

Di Windows, jika `pip` menarik PyTorch yang sangat besar, pasang versi CPU dulu:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`, lalu jalankan perintah di atas.

Ambang embedding disetel pada `validasi` dan `validasi_luar_topik` di `intents.json`; kalimat `tests` tidak dipakai untuk menyetel. Hasil metode embedding hanya valid jika berasal dari `evaluate.py` dengan model asli, bukan dari `uji_embedding.py`.

## Hasil pengujian

Kalimat uji (34) dan skenario (11) yang sama dijalankan pada kedua metode. Rincian: `hasil_uji.md`, `hasil_uji_embedding.md`, `hasil_perbandingan.md`.

| Ukuran | TF-IDF (metode awal) | Embedding MiniLM |
|---|---|---|
| Top-1 benar | 29/34 | 32/34 |
| Top-2 memuat intent benar | 34/34 | 32/34 |
| Benar dan yakin | 25/34 | 30/34 |
| Skenario sesuai | 11/11 | 9/11 |
| Di luar topik masuk fallback | 5/5 | 5/5 |

Embedding lebih baik pada kalimat uji (selisih lima kalimat dari 34, belum cukup untuk menyimpulkan satu metode selalu lebih baik), tetapi gagal pada dua skenario masukan samar ("lemot", "internet bermasalah") karena set validasinya tidak memuat kalimat samar sehingga selisih ambigu terpilih 0,01. Karena itu TF-IDF tetap menjadi metode awal dan embedding menjadi pilihan di sidebar.

Keterbatasan: kata yang tidak pernah muncul pada contoh kalimat (mis. "pc", "pelan") tidak dikenali; intent yang berdekatan (internet lambat vs terhubung tanpa internet) sering memicu klarifikasi.

## Pernyataan penggunaan AI generatif
Asisten AI generatif digunakan untuk kerangka kode, diskusi terkait dengan ruang lingkup program, dan membantu dalam sekenario pengujian.

•	membantu membuat skema pengujian;
•	membantu menyesuaikan draf basis pengetahuan (intents.json), yaitu contoh kalimat, kalimat uji, kalimat set validasi, dan langkah troubleshooting;
•	menyusun kerangka kode metode pembanding embedding (tune_embedding.py, uji_embedding.py).