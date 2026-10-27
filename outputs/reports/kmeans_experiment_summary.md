# Ringkasan Eksperimen K-Means — FinMind

- **Tanggal eksekusi:** 2026-10-19 04:08:27
- **Input:** `data/processed/student_spending_features.csv`
- **Hash SHA-256 input:** `c77641ef3fe80a7dd96bc9c73bd36d6be0748d415bded74581a3bcddf994bc3c`
- **Dimensi:** 1000 baris × 9 fitur
- **Tidak ada model atau scaler yang disimpan pada tahap ini** (0 berkas `.joblib` berisi; placeholder 0 byte tidak disentuh).

## Konfigurasi

- Algoritma: K-Means (`lloyd`), `n_init=10`, `random_state=42`
- Nilai `k` yang diuji: [2, 3, 4, 5, 6, 7, 8]
- Representasi: (1) nominal + `StandardScaler`, (2) komposisi persen per baris
- Aturan ukuran: cluster terkecil ≥ 5% data

## Hasil evaluasi seluruh percobaan

| representation | n_clusters | inertia | silhouette | davies_bouldin | min_cluster_share_pct | cluster_sizes |
|---|---|---|---|---|---|---|
| composition | 2 | 89,572.6 | 0.2642 | 1.4177 | 45.4 | 546 / 454 |
| composition | 3 | 79,560.7 | 0.1619 | 1.8466 | 27.8 | 326 / 396 / 278 |
| composition | 4 | 72,556.9 | 0.1595 | 1.7511 | 20.1 | 285 / 201 / 226 / 288 |
| composition | 5 | 67,862.4 | 0.1478 | 1.8065 | 14.6 | 146 / 211 / 265 / 184 / 194 |
| composition | 6 | 63,587.1 | 0.1416 | 1.8203 | 13.7 | 176 / 174 / 137 / 166 / 182 / 165 |
| composition | 7 | 60,540.6 | 0.1387 | 1.7275 | 11.3 | 113 / 161 / 143 / 159 / 154 / 125 / 145 |
| composition | 8 | 58,034.8 | 0.1367 | 1.7391 | 8.9 | 140 / 132 / 121 / 150 / 101 / 149 / 118 / 89 |
| nominal_scaled | 2 | 8,211.9 | 0.0862 | 3.1825 | 48.4 | 484 / 516 |
| nominal_scaled | 3 | 7,705.4 | 0.0789 | 2.8201 | 31.7 | 343 / 317 / 340 |
| nominal_scaled | 4 | 7,299.5 | 0.0798 | 2.5447 | 23.6 | 236 / 249 / 265 / 250 |
| nominal_scaled | 5 | 6,969.4 | 0.0819 | 2.4072 | 16.9 | 221 / 169 / 209 / 192 / 209 |
| nominal_scaled | 6 | 6,712.4 | 0.0801 | 2.3130 | 15.3 | 153 / 158 / 173 / 169 / 170 / 177 |
| nominal_scaled | 7 | 6,455.8 | 0.0838 | 2.1636 | 12.9 | 137 / 139 / 143 / 129 / 151 / 145 / 156 |
| nominal_scaled | 8 | 6,252.7 | 0.0853 | 2.0839 | 11.2 | 120 / 150 / 114 / 131 / 117 / 133 / 112 / 123 |

## Konfigurasi terpilih

- Representasi: **composition** (Komposisi (%))
- `k`: **2**
- Silhouette: **0.2642** (lemah)
- Davies–Bouldin: **1.4177**
- Inertia: 89572.6
- Ukuran cluster: 546 / 454

Status: **kandidat baseline, belum model final.** Silhouette 0,2642 berada
di batas bawah struktur lemah, dan pemisahannya didominasi housing.

## Profil cluster (komposisi % dan total nominal)

| n | housing | food | transportation | books_supplies | entertainment | personal_care | technology | health_wellness | miscellaneous | total_nominal |
|---|---|---|---|---|---|---|---|---|---|---|
| 546 | 43.97 | 12.29 | 6.62 | 8.72 | 4.54 | 3.24 | 9.05 | 5.91 | 5.66 | 1,850.8 |
| 454 | 32.07 | 16.24 | 7.47 | 10.93 | 5.02 | 3.63 | 11.01 | 7.01 | 6.60 | 1,728.1 |

## Diagnostik dominasi fitur

- η² housing pada komposisi k=2: **0.556**
- η² food pada nominal k=2: **0.647**
- Cohen's d housing (komposisi k=2): **2.25**
- Cohen's d food (nominal k=2): **2.70**
- Potongan tunggal housing share pada 38.32% mereproduksi **97.0%** label komposisi k=2 (30 baris berbeda).
- Potongan tunggal food pada 253 mereproduksi **88.8%** label nominal k=2.

η² teratas (nominal asli):

| kategori | eta2_nominal_k2 | eta2_composition_k2 |
|---|---|---|
| housing | 0.029 | 0.556 |
| food | 0.647 | 0.088 |
| books_supplies | 0.050 | 0.035 |
| technology | 0.012 | 0.023 |
| health_wellness | 0.006 | 0.012 |

## Stabilitas

- ARI minimum terhadap solusi terpilih: **0.9880** (seed 0–12345)
- Rentang inertia: 89,572.3 – 89,572.5
- Nomor cluster dapat bertukar antar-seed; identitas cluster harus mengikuti profil,
  bukan nomor dari model.

## Keputusan

1. **Komposisi k=2 diterima sebagai kandidat baseline**, bukan model final.
2. **Nominal k=2 ditolak** (Silhouette 0,0862; cluster tumpang tindih).
3. **Komposisi k=3 ditolak** meskipun sesuai kebutuhan tiga kategori: Silhouette
   0,1619 lebih rendah daripada k=2, dan DB 1,8466 lebih buruk daripada k=2
   maupun k=4.
4. **k ≥ 4 ditolak** karena Silhouette terus menurun dan interpretasi makin rumit.
5. **Belum ada konfigurasi yang layak dianggap model final.**

## Keterbatasan

- Silhouette 0,2642 termasuk struktur lemah; batas antar-cluster tidak tegas.
- Pemisahan komposisi k=2 didominasi housing (η² 0,556) dan 97% dapat
  direproduksi dengan satu ambang housing share. Clustering sembilan dimensi
  hampir tidak menambah informasi dibanding aturan satu fitur.
- Pada representasi nominal, dominasi berpindah ke food (η² 0,647), bukan hilang.
- Periode dan satuan nominal belum terverifikasi; nilai tidak dapat disebut
  bulanan atau Rupiah.
- Dataset tidak memuat informasi konteks (kota, sumber dana, jumlah tanggungan),
  sehingga perbedaan housing tidak dapat dijelaskan penyebabnya.
- Tidak ada data uji eksternal; seluruh evaluasi bersifat internal.

## Langkah berikutnya

- Verifikasi definisi dan satuan dataset sebelum menaikkan status kandidat.
- Uji representasi alternatif: rasio terhadap total non-housing, atau pemisahan
  housing dari fitur lain, untuk melihat apakah pola non-housing muncul.
- Gunakan kolom demografis hanya untuk **mendeskripsikan** cluster, bukan sebagai
  fitur clustering.
- Simpan model dan scaler final hanya setelah konfigurasi ditetapkan dan
  reproduksinya diuji.
