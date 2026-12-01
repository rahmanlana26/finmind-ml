# Laporan Validasi Dataset IDR

Dokumen ini dihasilkan otomatis oleh `scripts/validate_idr_dataset.py`; jangan disunting manual.

| Keterangan | Nilai |
| --- | --- |
| Dataset | `data/raw/expenses_idr_synthetic.csv` |
| Hasil | **LULUS** (16/16 pemeriksaan lulus) |

## 1. Hasil Pemeriksaan

| No | Pemeriksaan | Status | Keterangan |
| ---: | --- | --- | --- |
| 1 | Kolom wajib tersedia | LULUS | 4 kolom wajib lengkap |
| 2 | Tidak ada kolom tak dikenal | LULUS | date, student, category, amount |
| 3 | Urutan kolom sesuai kontrak | LULUS | date, student, category, amount |
| 4 | Tidak ada nilai kosong | LULUS | seluruh kolom terisi |
| 5 | Nama mahasiswa tidak kosong | LULUS | seluruh baris memiliki nama mahasiswa |
| 6 | Kategori tidak kosong | LULUS | seluruh baris memiliki kategori |
| 7 | Tanggal berformat YYYY-MM-DD | LULUS | seluruh 29,888 tanggal berformat YYYY-MM-DD |
| 8 | Tanggal ada pada kalender | LULUS | 29,888 tanggal valid |
| 9 | Nominal terbaca sebagai angka | LULUS | 29,888 nominal berupa angka |
| 10 | Tidak ada nominal negatif | LULUS | nominal minimum 3,000.00 |
| 11 | Tidak ada nominal nol | LULUS | seluruh nominal lebih dari nol |
| 12 | Nominal maksimal dua angka desimal | LULUS | seluruh nominal berupa rupiah utuh |
| 13 | Tidak ada kategori tak dikenal | LULUS | 7 kategori dikenali |
| 14 | Tujuh kategori resmi terwakili | LULUS | seluruh 7 kategori memiliki transaksi |
| 15 | Penulisan kategori konsisten (peka huruf besar-kecil) | LULUS | seluruh kategori ditulis sesuai daftar resmi |
| 16 | Dataset diterima praproses | LULUS | 29,888 baris lolos validate_transactions tanpa dibuang |

## 2. Ringkasan Dataset

| Keterangan | Nilai |
| --- | --- |
| Jumlah transaksi | 29,888 |
| Jumlah mahasiswa | 30 |
| Periode | 2025-01-01 s.d. 2025-12-31 (365 hari) |
| Hari aktif per mahasiswa | 365 s.d. 365 hari |
| Cakupan mahasiswa-hari | 272.95% (29,888 transaksi atas 10,950 sel) |
| Baris duplikat persis | 495 |

## 3. Statistik Nominal

Satuan: Rupiah (IDR).

| Statistik | Nilai |
| --- | ---: |
| Jumlah transaksi | 29,888 |
| Rata-rata | 24,270.21 |
| Simpangan baku | 30,226.13 |
| Minimum | 3,000.00 |
| Kuartil 1 | 14,000.00 |
| Median | 19,000.00 |
| Kuartil 3 | 24,000.00 |
| Maksimum | 424,000.00 |
| Total | 725,388,000.00 |

## 4. Transaksi per Bulan

| Bulan | Transaksi |
| --- | ---: |
| 2025-01 | 2,519 |
| 2025-02 | 2,315 |
| 2025-03 | 2,524 |
| 2025-04 | 2,463 |
| 2025-05 | 2,558 |
| 2025-06 | 2,459 |
| 2025-07 | 2,535 |
| 2025-08 | 2,511 |
| 2025-09 | 2,488 |
| 2025-10 | 2,559 |
| 2025-11 | 2,425 |
| 2025-12 | 2,532 |

## 5. Statistik per Kategori

Kolom **Outlier IQR** menghitung baris di luar pagar `[Q1 - 1.5 x IQR, Q3 + 1.5 x IQR]` kategori tersebut.

| Kategori | Transaksi | Porsi | Total | Rata-rata | Median | Std | Min | Q1 | Q3 | Maks | Outlier IQR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Food | 21,736 | 72.72% | 400,382,000.00 | 18,420.22 | 19,000.00 | 6,401.35 | 3,000.00 | 14,000.00 | 23,000.00 | 43,000.00 | 34 |
| Transport | 5,061 | 16.93% | 79,103,000.00 | 15,629.92 | 16,000.00 | 5,239.71 | 5,000.00 | 12,000.00 | 19,000.00 | 35,000.00 | 29 |
| Clothing | 232 | 0.78% | 30,665,000.00 | 132,176.72 | 131,500.00 | 50,899.86 | 20,000.00 | 97,750.00 | 169,250.00 | 277,000.00 | 1 |
| Utilities | 360 | 1.20% | 84,404,000.00 | 234,455.56 | 236,000.00 | 77,436.28 | 70,000.00 | 178,000.00 | 293,000.00 | 424,000.00 | 0 |
| Entertainment | 1,320 | 4.42% | 79,628,000.00 | 60,324.24 | 59,000.00 | 21,937.04 | 10,000.00 | 45,000.00 | 75,000.00 | 132,000.00 | 3 |
| Medical | 208 | 0.70% | 18,870,000.00 | 90,721.15 | 88,000.00 | 36,233.40 | 10,000.00 | 70,750.00 | 113,000.00 | 193,000.00 | 2 |
| Stationery | 971 | 3.25% | 32,336,000.00 | 33,301.75 | 34,000.00 | 13,526.40 | 5,000.00 | 24,000.00 | 42,000.00 | 77,000.00 | 4 |

## 6. Catatan

- **Duplikat persis dilaporkan, tidak dihapus.** Dua transaksi Food pada hari yang sama dengan kategori dan nominal sama adalah kejadian wajar; praproses menjumlahkannya saat agregasi harian.
- **Outlier IQR dilaporkan, tidak menggagalkan pemeriksaan.** Pengeluaran *lumpy* seperti biaya medis dan utilitas bulanan memang wajar menjadi outlier.
- **Dataset ini sintetis.** Seluruh distribusi di atas adalah asumsi generator `scripts/generate_finmind_idr_dataset.py`, bukan deskripsi pengeluaran mahasiswa Indonesia.
- Pemeriksaan terakhir menjalankan `finmind_ml.preprocessing.validate_transactions` atas tabel mentah, sehingga dataset dinyatakan layak hanya bila benar-benar diterima pipeline.
