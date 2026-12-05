"""Menyetel metode embedding pada SET VALIDASI (bukan pada kalimat uji).

Yang disetel: varian ("rata" atau "maks"), ambang_skor, dan selisih_ambigu.
Data penyetelan: 'validasi' tiap intent + 'validasi_luar_topik' di intents.json.
Kalimat uji ('tests') tidak disentuh, supaya evaluasi akhir di evaluate.py tidak bias.

Jalankan:
    python tune_embedding.py            # hanya menampilkan hasil
    python tune_embedding.py --tulis    # juga menulis pengaturan terbaik ke intents.json

Butuh paket pada requirements-embedding.txt dan koneksi internet saat pertama kali
(unduh model sekitar 470 MB).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from engine import (EMBEDDING, MODEL_EMBEDDING, VARIAN_EMBEDDING, GalatEmbedding,
                    MesinHelpdesk, PencocokEmbedding, muat_encoder)

BASE = Path(__file__).parent
PATH_INTENTS = BASE / "intents.json"
PATH_CACHE = BASE / ".cache_embedding.npz"

GRID_AMBANG = np.round(np.arange(0.20, 0.801, 0.01), 2)
GRID_SELISIH = np.round(np.arange(0.00, 0.101, 0.01), 2)


def keputusan(skor, ambang, selisih):
    """Aturan yang sama dengan MesinHelpdesk.prediksi, untuk satu vektor skor.
    Mengembalikan indeks intent terpilih, atau 'fallback' / 'ambigu'."""
    urut = np.argsort(-skor)
    s1, s2 = skor[urut[0]], skor[urut[1]]
    if s1 < ambang:
        return "fallback"
    if s1 - s2 < selisih:
        return "ambigu"
    return int(urut[0])


def kumpulkan_skor(pencocok, data):
    """Skor semua kalimat validasi: (matriks skor, indeks intent benar) dan skor luar topik."""
    ids = [i["id"] for i in data["intents"]]
    dalam, benar = [], []
    for k, intent in enumerate(data["intents"]):
        for kalimat in intent["validasi"]:
            dalam.append(pencocok.skor(kalimat)[0])
            benar.append(k)
    luar = [pencocok.skor(q)[0] for q in data["validasi_luar_topik"]]
    return np.array(dalam), np.array(benar), np.array(luar), ids


def evaluasi_grid(dalam, benar, luar):
    """Cari (ambang, selisih) terbaik. Ukuran: jumlah keputusan tepat pada kalimat validasi,
    yaitu intent benar dan yakin untuk kalimat dalam topik, plus fallback untuk luar topik.
    Jika banyak kombinasi sama baiknya, dipilih nilai median agar tidak berada di tepi."""
    total = len(dalam) + len(luar)
    skor_grid = {}
    for a in GRID_AMBANG:
        for s in GRID_SELISIH:
            tepat = sum(keputusan(v, a, s) == b for v, b in zip(dalam, benar))
            tepat += sum(keputusan(v, a, s) == "fallback" for v in luar)
            skor_grid[(float(a), float(s))] = tepat
    terbaik = max(skor_grid.values())
    kombinasi = sorted(k for k, v in skor_grid.items() if v == terbaik)
    a_med = sorted({k[0] for k in kombinasi})[len({k[0] for k in kombinasi}) // 2]
    s_pilih = sorted(k[1] for k in kombinasi if k[0] == a_med)
    s_med = s_pilih[len(s_pilih) // 2]
    return {"ambang_skor": a_med, "selisih_ambigu": s_med, "tepat": terbaik, "total": total,
            "jumlah_kombinasi_terbaik": len(kombinasi)}


def ringkas(dalam, benar, luar, ambang, selisih):
    """Ukuran pada set validasi dengan parameter tertentu."""
    top1 = int(sum(np.argmax(v) == b for v, b in zip(dalam, benar)))
    ketat = int(sum(keputusan(v, ambang, selisih) == b for v, b in zip(dalam, benar)))
    fb = int(sum(keputusan(v, ambang, selisih) == "fallback" for v in luar))
    return {"top1": top1, "ketat": ketat, "fallback_luar": fb,
            "n_dalam": len(dalam), "n_luar": len(luar)}


def jalankan(encoder, nama_model=MODEL_EMBEDDING, tulis=False, path_intents=PATH_INTENTS,
             path_cache=None, cetak=print):
    data = json.loads(Path(path_intents).read_text(encoding="utf-8"))
    hasil = {}
    for varian in VARIAN_EMBEDDING:
        pencocok = PencocokEmbedding(data, encoder=encoder, varian=varian,
                                     nama_model=nama_model, path_cache=path_cache)
        dalam, benar, luar, _ = kumpulkan_skor(pencocok, data)
        terbaik = evaluasi_grid(dalam, benar, luar)
        ukuran = ringkas(dalam, benar, luar, terbaik["ambang_skor"], terbaik["selisih_ambigu"])
        hasil[varian] = {**terbaik, **ukuran}
        # skor mentah membantu menjelaskan pilihan ambang di laporan
        top = np.sort(dalam, axis=1)[:, ::-1]
        hasil[varian]["skor_top1_dalam_min"] = float(top[:, 0].min())
        hasil[varian]["skor_top1_dalam_median"] = float(np.median(top[:, 0]))
        hasil[varian]["skor_top1_luar_maks"] = float(luar.max())

    cetak(f"Set validasi: {hasil['rata']['n_dalam']} kalimat dalam topik, "
          f"{hasil['rata']['n_luar']} kalimat luar topik")
    cetak(f"{'varian':8s} {'ambang':>7s} {'selisih':>8s} {'tepat':>9s} {'top1':>7s} "
          f"{'yakin':>7s} {'fb luar':>8s} {'luar maks':>10s} {'dalam min':>10s}")
    for v, h in hasil.items():
        cetak(f"{v:8s} {h['ambang_skor']:7.2f} {h['selisih_ambigu']:8.2f} "
              f"{h['tepat']:>4d}/{h['total']:<4d} {h['top1']:>3d}/{h['n_dalam']:<3d} "
              f"{h['ketat']:>3d}/{h['n_dalam']:<3d} {h['fallback_luar']:>4d}/{h['n_luar']:<3d} "
              f"{h['skor_top1_luar_maks']:10.2f} {h['skor_top1_dalam_min']:10.2f}")

    # Pilih varian: ukuran tepat tertinggi; jika sama, pilih "rata" (lebih sederhana).
    pilih = max(VARIAN_EMBEDDING, key=lambda v: (hasil[v]["tepat"], v == "rata"))
    h = hasil[pilih]
    cetak(f"\nDipilih: varian '{pilih}', ambang_skor={h['ambang_skor']:.2f}, "
          f"selisih_ambigu={h['selisih_ambigu']:.2f} "
          f"({h['jumlah_kombinasi_terbaik']} kombinasi sama baiknya, diambil median)")

    if tulis:
        data["pengaturan_embedding"].update({
            "model": nama_model, "varian": pilih,
            "ambang_skor": h["ambang_skor"], "selisih_ambigu": h["selisih_ambigu"],
            "disetel": True,
            "catatan": ("Disetel dengan tune_embedding.py pada set validasi "
                        f"({h['n_dalam']} kalimat dalam topik dan {h['n_luar']} luar topik), "
                        "bukan pada kalimat uji.")})
        Path(path_intents).write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        cetak("Tersimpan ke intents.json (pengaturan_embedding).")
    else:
        cetak("Belum ditulis. Tambahkan --tulis untuk menyimpan ke intents.json.")

    # Pastikan replika aturan di sini sama dengan mesin sesungguhnya.
    mesin = MesinHelpdesk(path_intents, metode=EMBEDDING,
                          encoder=encoder, varian=pilih, path_cache=path_cache)
    mesin.ambang, mesin.selisih = h["ambang_skor"], h["selisih_ambigu"]
    cocok = sum(mesin.prediksi(k).intent_id == i["id"] and mesin.prediksi(k).status == "intent"
                for i in data["intents"] for k in i["validasi"])
    assert cocok == h["ketat"], f"replika aturan berbeda dari mesin: {cocok} vs {h['ketat']}"
    return hasil, pilih


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--tulis", action="store_true", help="simpan hasil ke intents.json")
    args = ap.parse_args()
    try:
        encoder = muat_encoder(MODEL_EMBEDDING)
    except GalatEmbedding as e:
        raise SystemExit(f"Gagal: {e}")
    jalankan(encoder, tulis=args.tulis, path_cache=PATH_CACHE)


if __name__ == "__main__":
    main()
