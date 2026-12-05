"""Pengujian otomatis alur antarmuka (Streamlit AppTest). Jalankan: python uji_antarmuka.py"""
from pathlib import Path
from streamlit.testing.v1 import AppTest

at = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=120)
at.run()
assert not at.exception, at.exception

def btn(label):
    for b in at.button:
        if label in b.label:
            return b
    raise AssertionError(f"tombol {label!r} tidak ada; ada: {[b.label for b in at.button]}")

def kirim(teks):
    at.text_input(key="input_teks").set_value(teks)
    btn("Kirim").click()
    at.run()
    assert not at.exception, at.exception

def pesan_bot_terakhir():
    return at.session_state["pesan"][-1]["teks"]

# 1. alur multi-langkah
kirim("wifi saya gak bisa nyambung")
print("1:", pesan_bot_terakhir()[:80])
assert "Langkah 1 dari 4" in pesan_bot_terakhir()
for n in (2, 3, 4):
    btn("Belum").click(); at.run(); assert not at.exception, at.exception
    assert f"Langkah {n} dari 4" in pesan_bot_terakhir(), pesan_bot_terakhir()
btn("Belum").click(); at.run()
print("eskalasi:", pesan_bot_terakhir())
assert "Semua langkah" in pesan_bot_terakhir()

# 2. teratasi
kirim("printer tidak mau print")
btn("Sudah teratasi").click(); at.run()
assert "teratasi" in pesan_bot_terakhir().lower()
print("2 ok")

# 2b. pesan lanjutan pada masalah yang sama -> langkah berikutnya, bukan mengulang
at.session_state["pesan"] = []
kirim("flashdisk gw ngga mau ngebaca")
assert "Langkah 1 dari 4" in pesan_bot_terakhir()
kirim("di komputer lain juga ngga kebaca")
print("2b:", at.session_state["pesan"][-2]["teks"], "|", pesan_bot_terakhir()[:40])
assert "Langkah 2 dari 4" in pesan_bot_terakhir(), pesan_bot_terakhir()
assert at.session_state["dialog"]["langkah"] == 1
# pesan tentang masalah lain di tengah dialog -> dialog baru, bukan lanjutan
kirim("printer tidak mau print")
assert "Langkah 1 dari 4" in pesan_bot_terakhir()
assert at.session_state["dialog"]["intent"] == "printer_tidak_mencetak"
print("2b ok")

# 3. ambigu -> klarifikasi -> pilih
kirim("internet bermasalah")
print("3:", pesan_bot_terakhir())
assert at.session_state["klarifikasi"], "klarifikasi kosong"
btn("Internet lambat").click() if any("Internet lambat" in b.label for b in at.button) else btn(at.button[0].label).click()
at.run(); assert not at.exception, at.exception
print("3 setelah pilih:", pesan_bot_terakhir()[:70])

# 4. fallback dan validasi
kirim("resep nasi goreng enak")
assert "belum memahami" in pesan_bot_terakhir()
kirim("   ")
print("4 validasi:", pesan_bot_terakhir())
assert "tidak boleh kosong" in pesan_bot_terakhir()
kirim("12345 !!!")
assert "huruf" in pesan_bot_terakhir()
kirim("a" * 301)
assert "terlalu panjang" in pesan_bot_terakhir()

# 5. meta + mulai ulang
kirim("halo")
assert "asisten helpdesk" in pesan_bot_terakhir()
btn("Mulai ulang").click(); at.run()
assert at.session_state["pesan"] == []
print("semua alur UI lulus; tab:", [t.label for t in at.tabs])
