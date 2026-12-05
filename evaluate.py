"""Evaluasi chatbot: kalimat uji per intent + skenario uji untuk laporan.

Jalankan:  python evaluate.py                    # TF-IDF, dan embedding jika tersedia
           python evaluate.py --metode tfidf     # hanya TF-IDF
Keluaran:  ringkasan di terminal; hasil_uji.md (TF-IDF), hasil_uji_embedding.md (embedding),
           dan hasil_perbandingan.md (dua metode berdampingan) untuk BAB IV.
"""
import argparse
import json
from pathlib import Path

from engine import (AMBIGU, EMBEDDING, FALLBACK, INTENT, TFIDF, TIDAK_VALID, GalatEmbedding,
                    MesinHelpdesk, NAMA_METODE)

BASE = Path(__file__).parent


def label(hasil) -> str:
    """Ubah hasil keputusan menjadi label singkat."""
    if hasil.status == INTENT:
        return hasil.intent_id
    if hasil.status == AMBIGU:
        return "AMBIGU(" + " / ".join(hasil.kandidat) + ")"
    return hasil.status.upper()


def uji_intent(mesin: MesinHelpdesk):
    """Uji kalimat 'tests' tiap intent (tidak dipakai sebagai pattern)."""
    baris = []
    for intent in mesin.data["intents"]:
        for kalimat in intent["tests"]:
            h = mesin.prediksi(kalimat)
            top = [i for i, _ in h.peringkat[:2]]
            baris.append({
                "input": kalimat, "harapan": intent["id"], "aktual": label(h),
                "top1": top[0] == intent["id"], "top2": intent["id"] in top,
                "ketat": h.status == INTENT and h.intent_id == intent["id"],
            })
    n = len(baris)
    metrik = {k: sum(b[k] for b in baris) for k in ("top1", "top2", "ketat")}
    metrik["jumlah"] = n
    return metrik, baris


def cocok(hasil, harapan: str) -> bool:
    """Bandingkan hasil dengan harapan skenario ('intent:x', 'ambigu', 'a|b', ...)."""
    for opsi in harapan.split("|"):
        if opsi.startswith("intent:"):
            if hasil.status == INTENT and hasil.intent_id == opsi.split(":", 1)[1]:
                return True
        elif hasil.status == opsi:
            return True
    return False


def uji_skenario(mesin: MesinHelpdesk):
    skenario = json.loads((BASE / "skenario_uji.json").read_text(encoding="utf-8"))
    baris = []
    for s in skenario:
        h = mesin.prediksi(s["input"])
        baris.append({**s, "aktual": label(h), "sesuai": cocok(h, s["harapan"]),
                      "skor": round(h.peringkat[0][1], 2) if h.peringkat else None})
    return baris


def uji_khusus(mesin: MesinHelpdesk):
    k = mesin.data["uji_khusus"]
    ambigu = [(q, label(mesin.prediksi(q))) for q in k["ambigu"]]
    luar = [(q, label(mesin.prediksi(q))) for q in k["di_luar_topik"]]
    return ambigu, luar


def uji_validasi(mesin: MesinHelpdesk):
    """Ukuran pada set validasi (kalimat 'validasi' per intent + 'validasi_luar_topik').
    Untuk metode embedding, set ini dipakai menyetel ambang. Untuk TF-IDF (ambangnya
    disetel memakai kalimat uji), set ini memberi gambaran pada data yang belum dilihat."""
    n = top1 = ketat = 0
    for intent in mesin.data["intents"]:
        for kalimat in intent.get("validasi", []):
            h = mesin.prediksi(kalimat)
            n += 1
            top1 += h.peringkat[0][0] == intent["id"]
            ketat += h.status == INTENT and h.intent_id == intent["id"]
    luar = mesin.data.get("validasi_luar_topik", [])
    fb = sum(mesin.prediksi(q).status == FALLBACK for q in luar)
    return {"jumlah": n, "top1": top1, "ketat": ketat, "luar_jumlah": len(luar), "luar_fallback": fb}


def jalankan_metode(mesin: MesinHelpdesk) -> dict:
    metrik, baris = uji_intent(mesin)
    skenario = uji_skenario(mesin)
    ambigu, luar = uji_khusus(mesin)
    return {"metrik": metrik, "baris": baris, "skenario": skenario, "ambigu": ambigu,
            "luar": luar, "validasi": uji_validasi(mesin)}


def tulis_laporan(mesin: MesinHelpdesk, hasil: dict, path: Path):
    metrik, baris, skenario = hasil["metrik"], hasil["baris"], hasil["skenario"]
    ambigu, luar = hasil["ambigu"], hasil["luar"]
    n = metrik["jumlah"]
    md = ["# Hasil pengujian\n",
          f"Metode: {mesin.nama_metode}" + (f" (varian {mesin.pencocok.varian})" if mesin.metode == EMBEDDING else ""),
          f"Parameter: ambang_skor={mesin.ambang}, selisih_ambigu={mesin.selisih}\n",
          "## A. Kalimat uji per intent\n",
          f"- Top-1 benar: {metrik['top1']}/{n} ({metrik['top1']/n:.0%})",
          f"- Top-2 memuat intent benar: {metrik['top2']}/{n} ({metrik['top2']/n:.0%})",
          f"- Benar dan yakin (tanpa fallback/ambigu): {metrik['ketat']}/{n} ({metrik['ketat']/n:.0%})\n",
          "| Input | Harapan | Aktual | Top-1 |", "|---|---|---|---|"]
    md += [f"| {b['input']} | {b['harapan']} | {b['aktual']} | {'ya' if b['top1'] else 'tidak'} |" for b in baris]
    md += ["\n## B. Skenario uji (untuk BAB IV)\n",
           "| ID | Jenis | Input | Hasil diharapkan | Hasil aktual | Skor | Sesuai |", "|---|---|---|---|---|---|---|"]
    md += [f"| {s['id']} | {s['jenis']} | {s['input'].strip() or '(kosong)'} | {s['harapan'].replace('|', ' atau ')} | {s['aktual']} | {s['skor']} | {'ya' if s['sesuai'] else 'TIDAK'} |" for s in skenario]
    md += ["\n## C. Pertanyaan ambigu\n", "| Input | Aktual |", "|---|---|"]
    md += [f"| {q} | {a} |" for q, a in ambigu]
    md += ["\n## D. Di luar topik (harus FALLBACK)\n", "| Input | Aktual |", "|---|---|"]
    md += [f"| {q} | {a} |" for q, a in luar]
    path.write_text("\n".join(md) + "\n", encoding="utf-8")


def cetak_ringkasan(nama: str, hasil: dict, nama_berkas: str):
    metrik, skenario, luar, v = hasil["metrik"], hasil["skenario"], hasil["luar"], hasil["validasi"]
    n = metrik["jumlah"]
    print(f"[{nama}]")
    print(f"Top-1 {metrik['top1']}/{n} | Top-2 {metrik['top2']}/{n} | ketat {metrik['ketat']}/{n}")
    print(f"Skenario sesuai: {sum(s['sesuai'] for s in skenario)}/{len(skenario)}")
    for s in skenario:
        if not s["sesuai"]:
            print("  TIDAK SESUAI:", s["id"], repr(s["input"]), "->", s["aktual"], "harapan", s["harapan"])
    print("Di luar topik -> FALLBACK:", sum(a == "FALLBACK" for _, a in luar), "/", len(luar))
    print(f"Set validasi: top-1 {v['top1']}/{v['jumlah']} | ketat {v['ketat']}/{v['jumlah']} | "
          f"luar topik fallback {v['luar_fallback']}/{v['luar_jumlah']}")
    print(f"Tersimpan: {nama_berkas}")


def tulis_perbandingan(hasil_per_metode: dict, mesin_per_metode: dict, path: Path):
    """Tabel dua metode berdampingan: ukuran ringkas dan hasil per kalimat uji."""
    metode = list(hasil_per_metode)
    judul_kol = " | ".join(NAMA_METODE[m] for m in metode)
    md = ["# Perbandingan metode\n",
          "Kalimat uji (34) tidak dipakai untuk menyetel parameter metode embedding. "
          "Ambang TF-IDF disetel lebih dulu dengan melihat kalimat uji (lihat keterbatasan di laporan).\n",
          "| Parameter | " + judul_kol + " |", "|---|" + "---|" * len(metode)]
    md += ["| ambang_skor, selisih_ambigu | " + " | ".join(
        f"{mesin_per_metode[m].ambang}, {mesin_per_metode[m].selisih}" for m in metode) + " |"]
    md += ["\n| Ukuran | " + judul_kol + " |", "|---|" + "---|" * len(metode)]

    def baris_ukuran(nama, f):
        return f"| {nama} | " + " | ".join(f(hasil_per_metode[m]) for m in metode) + " |"
    md += [
        baris_ukuran("Kalimat uji: Top-1 benar", lambda h: f"{h['metrik']['top1']}/{h['metrik']['jumlah']}"),
        baris_ukuran("Kalimat uji: Top-2 memuat intent benar", lambda h: f"{h['metrik']['top2']}/{h['metrik']['jumlah']}"),
        baris_ukuran("Kalimat uji: benar dan yakin", lambda h: f"{h['metrik']['ketat']}/{h['metrik']['jumlah']}"),
        baris_ukuran("Skenario uji sesuai", lambda h: f"{sum(s['sesuai'] for s in h['skenario'])}/{len(h['skenario'])}"),
        baris_ukuran("Di luar topik masuk fallback", lambda h: f"{sum(a == 'FALLBACK' for _, a in h['luar'])}/{len(h['luar'])}"),
        baris_ukuran("Set validasi: benar dan yakin", lambda h: f"{h['validasi']['ketat']}/{h['validasi']['jumlah']}"),
        baris_ukuran("Set validasi: luar topik fallback", lambda h: f"{h['validasi']['luar_fallback']}/{h['validasi']['luar_jumlah']}"),
    ]
    md += ["\n## Hasil per kalimat uji\n", "| No | Kalimat uji | Harapan | " + judul_kol + " |",
           "|---|---|---|" + "---|" * len(metode)]
    awal = hasil_per_metode[metode[0]]["baris"]
    for k, b in enumerate(awal, 1):
        sel = []
        for m in metode:
            r = hasil_per_metode[m]["baris"][k - 1]
            sel.append(r["aktual"] + ("" if r["ketat"] else " (X)"))
        md.append(f"| {k} | {b['input']} | {b['harapan']} | " + " | ".join(sel) + " |")
    md.append("\n(X) = bukan hasil benar dan yakin.")
    path.write_text("\n".join(md) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metode", choices=["semua", TFIDF, EMBEDDING], default="semua")
    args = ap.parse_args()
    berkas = {TFIDF: "hasil_uji.md", EMBEDDING: "hasil_uji_embedding.md"}
    pilihan = [TFIDF, EMBEDDING] if args.metode == "semua" else [args.metode]

    mesin_per_metode, hasil_per_metode = {}, {}
    for m in pilihan:
        try:
            mesin = MesinHelpdesk(BASE / "intents.json", metode=m,
                                  path_cache=BASE / ".cache_embedding.npz")
        except GalatEmbedding as e:
            if args.metode == "semua":
                print(f"[{NAMA_METODE[m]}] dilewati: {e}\n")
                continue
            raise SystemExit(f"Gagal: {e}")
        if m == EMBEDDING and not mesin.pengaturan_awal.get("disetel"):
            print("PERINGATAN: ambang metode embedding belum disetel. Jalankan "
                  "'python tune_embedding.py --tulis' dulu agar hasilnya adil.\n")
        hasil = jalankan_metode(mesin)
        tulis_laporan(mesin, hasil, BASE / berkas[m])
        cetak_ringkasan(NAMA_METODE[m], hasil, berkas[m])
        print()
        mesin_per_metode[m], hasil_per_metode[m] = mesin, hasil

    if len(hasil_per_metode) == 2:
        tulis_perbandingan(hasil_per_metode, mesin_per_metode, BASE / "hasil_perbandingan.md")
        print("Tersimpan: hasil_perbandingan.md")


if __name__ == "__main__":
    main()
