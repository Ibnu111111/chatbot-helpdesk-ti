# Hasil pengujian

Metode: TF-IDF n-gram karakter
Parameter: ambang_skor=0.22, selisih_ambigu=0.05

## A. Kalimat uji per intent

- Top-1 benar: 29/34 (85%)
- Top-2 memuat intent benar: 34/34 (100%)
- Benar dan yakin (tanpa fallback/ambigu): 25/34 (74%)

| Input | Harapan | Aktual | Top-1 |
|---|---|---|---|
| wifi gagal tersambung terus | wifi_tidak_terhubung | wifi_tidak_terhubung | ya |
| kenapa laptop gak bisa konek ke hotspot | wifi_tidak_terhubung | AMBIGU(laptop_tidak_menyala / wifi_tidak_terhubung) | tidak |
| jaringan wifi tidak terdeteksi di perangkat saya | wifi_tidak_terhubung | AMBIGU(wifi_tidak_terhubung / flashdisk_tidak_terbaca) | ya |
| internetnya pelan banget dari tadi | internet_lambat | AMBIGU(internet_lambat / terhubung_tanpa_internet) | ya |
| loading halaman web lama banget | internet_lambat | internet_lambat | ya |
| speed koneksi rendah tidak sesuai paket | internet_lambat | AMBIGU(terhubung_tanpa_internet / internet_lambat) | tidak |
| wifi ke-connect tapi internet nggak jalan | terhubung_tanpa_internet | terhubung_tanpa_internet | ya |
| no internet secured muncul di laptop | terhubung_tanpa_internet | AMBIGU(terhubung_tanpa_internet / internet_lambat) | ya |
| terhubung wifi namun halaman tidak mau terbuka | terhubung_tanpa_internet | wifi_tidak_terhubung | tidak |
| pc saya pelan banget | laptop_lambat | FALLBACK | tidak |
| laptop ngelag terus belakangan ini | laptop_lambat | laptop_lambat | ya |
| booting windows lama sekali | laptop_lambat | laptop_lambat | ya |
| laptop gak mau hidup | laptop_tidak_menyala | laptop_tidak_menyala | ya |
| komputer tidak bisa dinyalakan sama sekali | laptop_tidak_menyala | laptop_tidak_menyala | ya |
| pencet power tapi laptop diam saja | laptop_tidak_menyala | laptop_tidak_menyala | ya |
| printer error nggak bisa cetak dokumen | printer_tidak_mencetak | printer_tidak_mencetak | ya |
| printer status offline padahal menyala | printer_tidak_mencetak | printer_tidak_mencetak | ya |
| file sudah di-print tapi kertas tidak keluar | printer_tidak_mencetak | printer_tidak_mencetak | ya |
| lupa sandi login | lupa_password | lupa_password | ya |
| gimana reset password akun kampus | lupa_password | lupa_password | ya |
| akun terkunci karena salah password berkali-kali | lupa_password | lupa_password | ya |
| word hang pas dibuka | aplikasi_tidak_merespon | FALLBACK | tidak |
| program ngefreeze dan tidak bisa di-close | aplikasi_tidak_merespon | aplikasi_tidak_merespon | ya |
| aplikasinya sering force close | aplikasi_tidak_merespon | aplikasi_tidak_merespon | ya |
| flash drive tidak terdeteksi laptop | flashdisk_tidak_terbaca | flashdisk_tidak_terbaca | ya |
| hdd external gak muncul | flashdisk_tidak_terbaca | flashdisk_tidak_terbaca | ya |
| flashdisk minta diformat padahal ada data | flashdisk_tidak_terbaca | flashdisk_tidak_terbaca | ya |
| komputer saya terinfeksi virus | virus_malware | virus_malware | ya |
| pop up iklan muncul sendiri terus | virus_malware | virus_malware | ya |
| curiga ada malware di pc | virus_malware | virus_malware | ya |
| selamat sore | sapaan | sapaan | ya |
| hallo | sapaan | FALLBACK | ya |
| makasih banyak ya | terima_kasih | terima_kasih | ya |
| terima kasih atas bantuannya | terima_kasih | terima_kasih | ya |

## B. Skenario uji (untuk BAB IV)

| ID | Jenis | Input | Hasil diharapkan | Hasil aktual | Skor | Sesuai |
|---|---|---|---|---|---|---|
| S1 | slang | wifi saya gak bisa nyambung | intent:wifi_tidak_terhubung | wifi_tidak_terhubung | 0.54 | ya |
| S2 | normal | printer saya offline terus, tidak mau print | intent:printer_tidak_mencetak | printer_tidak_mencetak | 0.7 | ya |
| S3 | normal | lupa password email kantor | intent:lupa_password | lupa_password | 0.48 | ya |
| S4 | normal | laptop kena virus, banyak iklan muncul sendiri | intent:virus_malware | virus_malware | 0.46 | ya |
| S5 | singkatan | flashdisk tdk kebaca di laptop | intent:flashdisk_tidak_terbaca | flashdisk_tidak_terbaca | 0.65 | ya |
| S6 | meta | halo | intent:sapaan | sapaan | 0.39 | ya |
| S7 | ambigu | lemot | ambigu atau fallback | FALLBACK | 0.18 | ya |
| S8 | ambigu | internet bermasalah | ambigu | AMBIGU(internet_lambat / terhubung_tanpa_internet) | 0.35 | ya |
| S9 | di luar topik | resep nasi goreng enak | fallback | FALLBACK | 0.09 | ya |
| S10 | validasi | (kosong) | tidak_valid | TIDAK_VALID | None | ya |
| S11 | validasi | 12345 !!! | tidak_valid | TIDAK_VALID | None | ya |

## C. Pertanyaan ambigu

| Input | Aktual |
|---|---|
| lemot | FALLBACK |
| tidak bisa dibuka | AMBIGU(aplikasi_tidak_merespon / terhubung_tanpa_internet) |
| komputer bermasalah | FALLBACK |
| internet bermasalah | AMBIGU(internet_lambat / terhubung_tanpa_internet) |
| password salah | lupa_password |

## D. Di luar topik (harus FALLBACK)

| Input | Aktual |
|---|---|
| bagaimana cuaca besok | FALLBACK |
| resep nasi goreng enak | FALLBACK |
| siapa presiden pertama indonesia | FALLBACK |
| harga saham hari ini | FALLBACK |
| rekomendasi film terbaru | FALLBACK |
