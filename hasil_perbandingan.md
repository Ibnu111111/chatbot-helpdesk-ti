# Perbandingan metode

Kalimat uji (34) tidak dipakai untuk menyetel parameter metode embedding. Ambang TF-IDF disetel lebih dulu dengan melihat kalimat uji (lihat keterbatasan di laporan).

| Parameter | TF-IDF n-gram karakter | Embedding MiniLM multibahasa |
|---|---|---|
| ambang_skor, selisih_ambigu | 0.22, 0.05 | 0.6, 0.01 |

| Ukuran | TF-IDF n-gram karakter | Embedding MiniLM multibahasa |
|---|---|---|
| Kalimat uji: Top-1 benar | 29/34 | 32/34 |
| Kalimat uji: Top-2 memuat intent benar | 34/34 | 32/34 |
| Kalimat uji: benar dan yakin | 25/34 | 30/34 |
| Skenario uji sesuai | 11/11 | 9/11 |
| Di luar topik masuk fallback | 5/5 | 5/5 |
| Set validasi: benar dan yakin | 28/34 | 34/34 |
| Set validasi: luar topik fallback | 8/10 | 10/10 |

## Hasil per kalimat uji

| No | Kalimat uji | Harapan | TF-IDF n-gram karakter | Embedding MiniLM multibahasa |
|---|---|---|---|---|
| 1 | wifi gagal tersambung terus | wifi_tidak_terhubung | wifi_tidak_terhubung | wifi_tidak_terhubung |
| 2 | kenapa laptop gak bisa konek ke hotspot | wifi_tidak_terhubung | AMBIGU(laptop_tidak_menyala / wifi_tidak_terhubung) (X) | laptop_tidak_menyala (X) |
| 3 | jaringan wifi tidak terdeteksi di perangkat saya | wifi_tidak_terhubung | AMBIGU(wifi_tidak_terhubung / flashdisk_tidak_terbaca) (X) | wifi_tidak_terhubung |
| 4 | internetnya pelan banget dari tadi | internet_lambat | AMBIGU(internet_lambat / terhubung_tanpa_internet) (X) | internet_lambat |
| 5 | loading halaman web lama banget | internet_lambat | internet_lambat | internet_lambat |
| 6 | speed koneksi rendah tidak sesuai paket | internet_lambat | AMBIGU(terhubung_tanpa_internet / internet_lambat) (X) | FALLBACK (X) |
| 7 | wifi ke-connect tapi internet nggak jalan | terhubung_tanpa_internet | terhubung_tanpa_internet | terhubung_tanpa_internet |
| 8 | no internet secured muncul di laptop | terhubung_tanpa_internet | AMBIGU(terhubung_tanpa_internet / internet_lambat) (X) | wifi_tidak_terhubung (X) |
| 9 | terhubung wifi namun halaman tidak mau terbuka | terhubung_tanpa_internet | wifi_tidak_terhubung (X) | terhubung_tanpa_internet |
| 10 | pc saya pelan banget | laptop_lambat | FALLBACK (X) | laptop_lambat |
| 11 | laptop ngelag terus belakangan ini | laptop_lambat | laptop_lambat | laptop_lambat |
| 12 | booting windows lama sekali | laptop_lambat | laptop_lambat | laptop_lambat |
| 13 | laptop gak mau hidup | laptop_tidak_menyala | laptop_tidak_menyala | laptop_tidak_menyala |
| 14 | komputer tidak bisa dinyalakan sama sekali | laptop_tidak_menyala | laptop_tidak_menyala | laptop_tidak_menyala |
| 15 | pencet power tapi laptop diam saja | laptop_tidak_menyala | laptop_tidak_menyala | laptop_tidak_menyala |
| 16 | printer error nggak bisa cetak dokumen | printer_tidak_mencetak | printer_tidak_mencetak | printer_tidak_mencetak |
| 17 | printer status offline padahal menyala | printer_tidak_mencetak | printer_tidak_mencetak | printer_tidak_mencetak |
| 18 | file sudah di-print tapi kertas tidak keluar | printer_tidak_mencetak | printer_tidak_mencetak | printer_tidak_mencetak |
| 19 | lupa sandi login | lupa_password | lupa_password | lupa_password |
| 20 | gimana reset password akun kampus | lupa_password | lupa_password | lupa_password |
| 21 | akun terkunci karena salah password berkali-kali | lupa_password | lupa_password | lupa_password |
| 22 | word hang pas dibuka | aplikasi_tidak_merespon | FALLBACK (X) | FALLBACK (X) |
| 23 | program ngefreeze dan tidak bisa di-close | aplikasi_tidak_merespon | aplikasi_tidak_merespon | aplikasi_tidak_merespon |
| 24 | aplikasinya sering force close | aplikasi_tidak_merespon | aplikasi_tidak_merespon | aplikasi_tidak_merespon |
| 25 | flash drive tidak terdeteksi laptop | flashdisk_tidak_terbaca | flashdisk_tidak_terbaca | flashdisk_tidak_terbaca |
| 26 | hdd external gak muncul | flashdisk_tidak_terbaca | flashdisk_tidak_terbaca | flashdisk_tidak_terbaca |
| 27 | flashdisk minta diformat padahal ada data | flashdisk_tidak_terbaca | flashdisk_tidak_terbaca | flashdisk_tidak_terbaca |
| 28 | komputer saya terinfeksi virus | virus_malware | virus_malware | virus_malware |
| 29 | pop up iklan muncul sendiri terus | virus_malware | virus_malware | virus_malware |
| 30 | curiga ada malware di pc | virus_malware | virus_malware | virus_malware |
| 31 | selamat sore | sapaan | sapaan | sapaan |
| 32 | hallo | sapaan | FALLBACK (X) | sapaan |
| 33 | makasih banyak ya | terima_kasih | terima_kasih | terima_kasih |
| 34 | terima kasih atas bantuannya | terima_kasih | terima_kasih | terima_kasih |

(X) = bukan hasil benar dan yakin.
