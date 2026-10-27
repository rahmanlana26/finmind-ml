# Ringkasan Eksperimen K-Means — Fitur Pengeluaran Bulanan

- **Tanggal eksekusi:** 2026-10-19 05:44:44
- **Input:** `data/processed/expenses_monthly_features.csv`
- **Hash SHA-256 input:** `542b5ec36bd0728ce4119ba43a1365122dceee7f345a026d1f28a9a17369f236`
- **Dimensi:** 30 baris × 7 fitur (5 mahasiswa × 6 bulan)
- **Tidak ada model atau scaler yang disimpan pada tahap ini.**

## Konfigurasi

- Algoritma: K-Means (`lloyd`), `n_init=10`, `random_state=42`
- Nilai `k` yang diuji: [2, 3, 4, 5]; fokus keputusan: [2, 3]
- Representasi: (1) nominal asli tanpa scaling, (2) nominal + `StandardScaler`
- Aturan ukuran: cluster terkecil ≥ 5% data
- Aturan struktur: Silhouette ≥ 0,25; stabilitas: ARI ≥ 0,90
- Aturan dominasi: η² ≤ 0,50 dan ambang tunggal ≤ 90% label

## Hasil evaluasi seluruh percobaan

| representation | n_clusters | inertia | silhouette | davies_bouldin | min_cluster_share_pct | cluster_sizes |
|---|---|---|---|---|---|---|
| nominal | 2 | 1,642,063.6 | 0.4206 | 0.8234 | 43.3 | 13 / 17 |
| nominal | 3 | 1,139,945.6 | 0.3076 | 0.9332 | 23.3 | 15 / 8 / 7 |
| nominal | 4 | 850,601.5 | 0.2930 | 0.9446 | 13.3 | 13 / 5 / 4 / 8 |
| nominal | 5 | 731,478.0 | 0.2503 | 1.1469 | 13.3 | 4 / 7 / 6 / 8 / 5 |
| scaled | 2 | 172.4 | 0.1584 | 1.9915 | 36.7 | 11 / 19 |
| scaled | 3 | 148.1 | 0.1529 | 1.6665 | 13.3 | 9 / 17 / 4 |
| scaled | 4 | 126.8 | 0.1465 | 1.5526 | 20.0 | 8 / 6 / 9 / 7 |
| scaled | 5 | 118.5 | 0.1339 | 1.5764 | 10.0 | 7 / 3 / 8 / 5 / 7 |

## Kandidat terpilih menurut aturan

- Representasi: **nominal** (Nominal asli (tanpa scaling))
- `k`: **2**
- Silhouette: **0.4206**
- Davies–Bouldin: **0.8234**
- Ukuran cluster: 13 / 17
- Status: **Kandidat metrik saja**
- Alasan: η² Food 0.666; satu ambang mereproduksi 100.0% label

Kandidat ini adalah pembanding satu fitur, bukan segmentasi tujuh kategori.

## Profil cluster (median nominal)

| cluster | n | Food | Transport | Stationery | Entertainment | Utilities | Medical | Clothing | total_median |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 13 | 1,318.70 | 311.06 | 192.50 | 222.23 | 117.55 | 106.66 | 189.36 | 2,483.53 |
| 1 | 17 | 866.64 | 335.76 | 158.86 | 194.53 | 153.57 | 125.54 | 203.53 | 2,040.12 |

## Komposisi pengeluaran per cluster (%)

| cluster | n | Food | Transport | Stationery | Entertainment | Utilities | Medical | Clothing |
|---|---|---|---|---|---|---|---|---|
| 0 | 13 | 53.15 | 12.74 | 7.16 | 9.63 | 5.13 | 4.63 | 7.56 |
| 1 | 17 | 40.92 | 16.42 | 8.70 | 10.41 | 7.59 | 5.72 | 10.25 |

## Dominasi fitur

| representation | n_clusters | fitur_dominan | eta2 | cohens_d | ambang | kesesuaian_pct | baris_berbeda |
|---|---|---|---|---|---|---|---|
| nominal | 2 | Food | 0.666 | 2.75 | 1,034.44 | 100.0 | 0 |
| nominal | 3 | Food | 0.824 | 5.23 | 822.90 | 76.7 | 7 |
| scaled | 2 | Clothing | 0.618 | 2.55 | 132.85 | 93.3 | 2 |
| scaled | 3 | Food | 0.458 | 2.73 | 1,242.33 | 66.7 | 10 |

- `Food` menyumbang **82.9%** varians tujuh kategori pada data nominal.
- Nominal k=2: satu ambang `Food` > 1.034,44 mereproduksi **100%** label.
- Scaled k=2: satu ambang `Clothing` > 132,85 mereproduksi **93,3%** label.
- Scaled k=3 lolos uji dominasi, tetapi ARI minimum 0,127 sehingga tidak stabil.

## Stabilitas

| representation | n_clusters | ari_min | ari_mean | silhouette_min | silhouette_max | ukuran_unik |
|---|---|---|---|---|---|---|
| nominal | 2 | 1.0000 | 1.0000 | 0.4206 | 0.4206 | 2 |
| nominal | 3 | 0.7943 | 0.9589 | 0.3076 | 0.3163 | 5 |
| scaled | 2 | 0.7412 | 0.8183 | 0.1545 | 0.1603 | 4 |
| scaled | 3 | 0.1265 | 0.3602 | 0.1228 | 0.1512 | 5 |

- ARI minimum: nominal k=2 = 1,000; nominal k=3 = 0,794; scaled k=2 = 0,741; scaled k=3 = 0,127.
- Nomor cluster dapat bertukar antar-seed; identitas cluster harus mengikuti profil.

## Struktur label terhadap mahasiswa dan bulan

| representation | n_clusters | purity_mahasiswa_pct | purity_min_pct | ARI_vs_student | ARI_vs_month |
|---|---|---|---|---|---|
| nominal | 2 | 70.0 | 50.0 | 0.0660 | -0.0513 |
| nominal | 3 | 50.0 | 33.3 | -0.0290 | 0.0555 |
| scaled | 2 | 63.3 | 50.0 | -0.0445 | -0.0463 |
| scaled | 3 | 63.3 | 50.0 | -0.0072 | -0.0376 |

- Purity mahasiswa nominal k=2: **70,0%**; ARI vs mahasiswa 0,066; ARI vs bulan −0,051.
- Label tidak mengikuti bulan dan tidak sepenuhnya mengikuti mahasiswa.

## Keputusan

1. **Nominal k=2 dicatat sebagai kandidat metrik saja**, bukan model dan bukan segmentasi multi-kategori.
2. **Nominal k=3 ditolak**: ARI minimum 0,794 dan η² Food 0,824.
3. **Scaled k=2 ditolak**: Silhouette 0,1584; dominasi berpindah ke Clothing.
4. **Scaled k=3 ditolak**: Silhouette 0,1529 dan ARI minimum 0,127.
5. **Tidak ada konfigurasi yang layak difinalisasi.** Pipeline terbukti berjalan, tetapi data belum mendukung segmentasi multi-kategori.

## Keterbatasan

- 30 baris berasal dari 5 mahasiswa × 6 bulan, bukan 30 mahasiswa independen; Silhouette cenderung terlalu optimistis.
- Sumber, lisensi, mata uang, dan satuan nominal dataset belum terverifikasi. Nilai tidak boleh disebut Rupiah atau diklaim sebagai pengeluaran nyata.
- Tujuh kategori asli dipertahankan. `Clothing` + `Utilities` menyumbang 15.30% total nominal dan belum dipetakan ke kategori FinMind.
- Hasil ini tidak setara dengan model FinMind sembilan kategori.
- `Food` mendominasi 82.9% varians, sehingga clustering nominal praktis menjadi aturan satu fitur.
- Tidak ada data uji eksternal; seluruh evaluasi bersifat internal.
- PCA hanya untuk visualisasi, bukan dasar penilaian kualitas cluster.

## Langkah berikutnya

- Verifikasi sumber, lisensi, mata uang, dan satuan dataset sebelum menaikkan status hasil.
- Putuskan pemetaan `Clothing` dan `Utilities` berdasarkan definisi transaksi.
- Uji representasi alternatif: komposisi persen per baris, rasio terhadap total non-`Food`, atau deviasi terhadap rata-rata tiap mahasiswa.
- Tambah jumlah mahasiswa dan periode sebelum mengklaim generalisasi.
- Simpan model dan scaler hanya setelah konfigurasi lolos seluruh aturan dan reproduksinya diuji.
