# Keputusan Finalisasi Model K-Means FinMind

| Atribut | Keterangan |
|---|---|
| Tahap | Langkah 6 — Validasi akhir dan keputusan kelayakan model |
| Tanggal keputusan | 2026-10-19 |
| Status | **DITUNDA — belum layak difinalisasi untuk penggunaan produksi** |
| Artefak model | Tidak ada. `models/clustering/kmeans.joblib` dan `models/clustering/scaler.joblib` masih berupa placeholder 0 byte dari scaffolding awal |
| Dokumen acuan | SKPL FinMind (FR-02 dan FR-06), `outputs/reports/kmeans_experiment_summary.md`, `outputs/metrics/kmeans_comparison.csv` |
| Input eksperimen | `data/processed/student_spending_features.csv` (1.000 × 9, SHA-256 `c77641ef3fe80a7dd96bc9c73bd36d6be0748d415bded74581a3bcddf994bc3c`) |

## 1. Keputusan

Model K-Means **tidak difinalisasi** pada tahap ini. Tidak ada `kmeans.joblib`,
`scaler.joblib`, atau label cluster yang dipakai sebagai dasar rekomendasi,
prediksi, maupun integrasi API.

Konfigurasi **komposisi `k=2`** tetap dicatat sebagai **baseline pembanding**,
bukan model produksi. Penundaan ini bukan karena eksperimen gagal, melainkan
karena tiga syarat finalisasi belum terpenuhi:

1. definisi data dan fitur belum terverifikasi;
2. kualitas pemisahan cluster belum memadai untuk segmentasi perilaku;
3. input dari aplikasi FinMind belum berbentuk sama dengan input model.

Menunda finalisasi lebih dapat dipertanggungjawabkan daripada menyimpan model
yang belum terbukti menemukan pola pengeluaran yang beragam.

## 2. Ringkasan eksperimen

Langkah 5 menjalankan 14 konfigurasi: dua representasi fitur (nominal +
`StandardScaler`, dan komposisi persen per baris) untuk `k = 2–8`, dengan
`n_init=10` dan `random_state=42`.

| Konfigurasi | Silhouette | Davies–Bouldin | Ukuran cluster | Status |
|---|---|---|---|---|
| Komposisi `k=2` | **0,2642** | **1,4177** | 546 / 454 | Baseline pembanding |
| Komposisi `k=3` | 0,1619 | 1,8466 | 326 / 396 / 278 | Ditolak |
| Komposisi `k=4` | 0,1595 | 1,7511 | 285 / 201 / 226 / 288 | Ditolak |
| Nominal `k=2` | 0,0862 | 3,1825 | 484 / 516 | Ditolak |
| Nominal `k=8` | 0,0853 | 2,0839 | 120 / 150 / 114 / 131 / 117 / 133 / 112 / 123 | Ditolak |

Temuan pendukung:

- Tidak ada elbow yang jelas pada kedua representasi.
- Komposisi `k=2` stabil: ARI 0,988–0,992 terhadap solusi terpilih pada seed
  0–12.345.
- Pemisahan komposisi `k=2` didominasi `housing` (η² 0,556; Cohen's d 2,25).
  Satu ambang pada porsi housing (38,32%) mereproduksi **97,0%** label
  (30 dari 1.000 baris berbeda).
- Total pengeluaran kedua cluster hanya berbeda sekitar 7,1% (1.850,8 vs
  1.728,1), sedangkan porsi housing berbeda 11,9 poin persentase.
- Standardisasi tidak menghilangkan dominasi, hanya memindahkannya ke `food`
  (η² 0,647; Cohen's d 2,70).
- Komposisi `k=3` ditolak meskipun jumlah tiga cluster terdengar sesuai dengan
  kebutuhan analisis: Silhouette turun ke 0,1619 (lebih rendah daripada `k=2`)
  dan Davies–Bouldin naik ke 1,8466 (lebih buruk daripada `k=2` maupun `k=4`).

Angka lengkap ada di `outputs/metrics/kmeans_comparison.csv` dan
`outputs/reports/kmeans_experiment_summary.md`.

## 3. Tiga pertanyaan finalisasi

| Pertanyaan | Temuan | Status |
|---|---|---|
| Apakah data dan fitur mempunyai definisi yang jelas serta sesuai tujuan FinMind? | Periode, satuan, mata uang, sumber, dan lisensi dataset tidak terverifikasi. Sembilan fitur berasal dari dataset, bukan dari kategori transaksi aplikasi. Aturan agregasi belum ada. | **Belum** |
| Apakah konfigurasi terpilih menghasilkan cluster yang cukup berkualitas, stabil, dan dapat diinterpretasikan? | Stabil (ARI ≥ 0,988), tetapi Silhouette 0,2642 tergolong lemah dan 97,0% label dapat direproduksi oleh satu ambang housing. `k=3` lebih buruk. | **Belum** |
| Jika model disimpan, apakah seluruh komponen dapat digunakan ulang secara konsisten? | Belum relevan. Tidak ada artefak yang disimpan, dan input aplikasi belum dapat menghasilkan vektor 9 fitur yang sama. | **Belum dapat diuji** |

Karena pertanyaan pertama dan kedua belum terjawab dengan memadai, keputusan
yang benar adalah menunda finalisasi. Ini bukan kegagalan Langkah 5: eksperimen
justru berhasil menunjukkan keterbatasan data yang harus diselesaikan lebih
dahulu.

## 4. Kesesuaian data dengan SKPL

SKPL menetapkan dua kebutuhan yang relevan:

> **FR-02 Pencatatan Pengeluaran:** sistem mencatat pengeluaran secara manual
> berdasarkan nominal, tanggal, keterangan, dan kategori transaksi.

> **FR-06 Analisis Pola Pengeluaran:** sistem menganalisis dan mengelompokkan
> pola pengeluaran menggunakan algoritma K-Means berdasarkan data transaksi
> yang tersedia.

Tujuan algoritmanya sudah sesuai: K-Means dipakai untuk mengelompokkan pola
pengeluaran, bukan untuk memprediksi kecukupan uang 15 hari. Yang belum sesuai
adalah **bentuk data masukannya**. Model saat ini menerima satu baris berisi
sembilan total kategori, sedangkan aplikasi menghasilkan baris transaksi
individual.

| Aspek | Data training saat ini | Data transaksi FinMind |
|---|---|---|
| Unit baris | Satu mahasiswa (tanpa ID) | Satu transaksi |
| Waktu | Tidak ada kolom tanggal | Tanggal per transaksi |
| Nilai | Total per kategori, periode tidak diketahui | Nominal per transaksi |
| Kategori | Sembilan kolom tetap | Satu kategori per transaksi |
| Pemasukan | Tidak disertakan | Ada (pemasukan/pengeluaran) |
| Mata uang | Tidak dicantumkan | Rupiah pada contoh kebutuhan; belum ditetapkan sebagai aturan penyimpanan |
| Identitas pengguna | Tidak ada | Diperlukan `user_id` untuk agregasi |
| Kesiapan masuk K-Means | Siap (9 fitur) | Belum (harus diagregasi lebih dahulu) |

Konsekuensinya:

- Satu transaksi tidak dapat langsung menjadi satu baris input model.
- Diperlukan proses agregasi transaksi per pengguna dan per periode sebelum
  data aplikasi dapat dipakai.
- `student_spending.csv` tidak dapat memvalidasi logika agregasi karena tidak
  memiliki tanggal maupun `user_id`.
- `my_expenses.csv` hanya dapat dipakai sebagai **test case** parsing dan
  agregasi: satu sumber, 277 baris, memakai INR, dan bukan populasi mahasiswa.
- Menggabungkan CSV transaksi dengan dataset mahasiswa secara langsung tidak
  dibenarkan karena unit observasi, periode, dan mata uangnya berbeda.

## 5. Kontrak fitur yang diusulkan (belum disetujui)

> **Status:** usulan untuk dibahas tim. Bagian ini belum menjadi keputusan final
> dan belum diimplementasikan di `src/`, `scripts/`, atau `api/`.

**Butir data (grain):** satu baris = satu pengguna × satu bulan kalender.

**Periode agregasi:** bulan kalender penuh, tanggal 1 sampai akhir bulan, zona
waktu Asia/Jakarta. Periode 30 hari bergulir tidak dipilih untuk versi pertama
karena menyulitkan perbandingan dengan evaluasi keuangan bulanan (FR-09).

**Aturan agregasi:**

1. Hanya transaksi bertipe pengeluaran yang dihitung.
2. Refund, transfer antar-dompet, dan transaksi gagal dikeluarkan.
3. Nominal dikonversi ke satu mata uang sebelum dijumlahkan.
4. Total pengeluaran harus > 0. Jika tidak, baris tidak dikirim ke model.
5. Minimal 10 transaksi pengeluaran per bulan (usulan operasional). Di bawah
   ambang itu, aplikasi menampilkan "data belum cukup", bukan memaksa cluster.
6. Bulan berjalan yang belum selesai ditandai `is_partial_month` dan tidak
   dibandingkan langsung dengan bulan penuh.

**Pemetaan fitur:**

| Kolom model | Definisi | Sumber kategori transaksi (usulan) |
|---|---|---|
| `housing` | Total biaya tempat tinggal | Perumahan, kos, sewa, utilitas tempat tinggal |
| `food` | Total biaya makan dan minum | Makanan, minuman, belanja bahan makanan |
| `transportation` | Total biaya transportasi | Transportasi, bahan bakar, tarif angkutan |
| `books_supplies` | Total biaya bahan belajar | Pendidikan, buku, alat tulis, fotokopi |
| `entertainment` | Total biaya hiburan | Hiburan, langganan, rekreasi |
| `personal_care` | Total biaya perawatan diri | Perawatan diri, kebersihan, kosmetik |
| `technology` | Total biaya teknologi | Perangkat, pulsa, data, perangkat lunak |
| `health_wellness` | Total biaya kesehatan | Kesehatan, obat, konsultasi, olahraga |
| `miscellaneous` | Pengeluaran lain yang tidak terpetakan | Lainnya |

**Turunan komposisi:**

```text
komposisi_i = (pengeluaran_i / total_pengeluaran) × 100
```

Sembilan nilai komposisi harus berjumlah 100. Urutan kolom di atas harus
disimpan bersama model karena K-Means bergantung pada urutan fitur.

**Kolom yang tidak dipakai:** `monthly_income`, `financial_aid`, `tuition`,
demografi, dan `Unnamed: 0`. `tuition` sengaja dikeluarkan dari sembilan fitur
pada Langkah 4; jika aplikasi mencatat uang kuliah sebagai pengeluaran, tim harus
memutuskan apakah masuk `books_supplies` atau kategori tersendiri. Keputusan itu
mengubah komposisi dan harus diambil sebelum model dilatih ulang.

## 6. Verifikasi sumber dan kualitas data

| Pemeriksaan | Temuan | Implikasi |
|---|---|---|
| Dimensi dan kualitas teknis | 1.000 × 18; sembilan fitur tanpa nilai kosong, negatif, atau duplikat | Bersih secara teknis, tetapi bukan bukti kualitas atau keterwakilan |
| Rentang nilai kategori | Semua bilangan bulat dengan batas bulat dan sempit: `housing` 401–1.000, `food` 100–400, `transportation` 50–200, `entertainment` 20–150, `personal_care` 20–100 | Indikasi kuat nilai dibangkitkan secara acak, bukan dicatat dari transaksi nyata |
| Sebaran atribut demografis | Gender 356/323/321; metode bayar 350/340/310; tahun kuliah 254/253/247/246; jurusan 228/204/192/192/184 | Hampir seragam; pola khas data contoh/sintetis |
| Konsistensi periode | `tuition` 3.003–6.000 vs `monthly_income` 501–1.500; rasio 4,4–4,5 kali; tidak ada baris dengan `tuition` < `monthly_income` | `tuition` tidak mungkin berada pada periode bulanan yang sama dengan pendapatan |
| Konsistensi total | 986 dari 1.000 baris memiliki total pengeluaran > `monthly_income`; 705 dari 1.000 memiliki `monthly_income + financial_aid` < total pengeluaran | Periode tidak konsisten atau asumsi pembangkitan tidak realistis |
| Struktur antar-kategori | Korelasi absolut antar-kategori ≤ 0,08; PC1 pada data terstandardisasi hanya menjelaskan sekitar 12% varians | Tidak ada struktur multivariat kuat yang mendukung adanya cluster alami |
| Dominasi satu kategori | `housing` menyumbang 38,77% dari rata-rata total kategori | Konsisten dengan dominasi housing pada hasil clustering |
| Metadata | Tidak ada tanggal, `user_id`, mata uang, sumber, atau lisensi; tidak ada dokumentasi sumber di `data/raw/` | Asal-usul dan izin penggunaan tidak dapat diverifikasi |

**Kesimpulan verifikasi:** status dataset adalah **tidak terverifikasi**, dengan
indikasi kuat berupa data contoh/sintetis. Dataset ini tidak dapat diklaim
sebagai pengeluaran bulanan, tidak dapat diklaim dalam Rupiah, dan tidak dapat
dianggap mewakili populasi mahasiswa. Karena itu Silhouette 0,2642 tidak boleh
dibaca sebagai bukti bahwa model menemukan segmen mahasiswa yang nyata.

## 7. Mengapa skor tertinggi belum cukup

Silhouette 0,2642 memang konfigurasi terbaik di antara 14 percobaan, tetapi:

- nilainya berada di batas bawah kategori struktur lemah, bukan pemisahan yang
  tegas;
- metrik ini hanya mengukur kohesi dan jarak internal pada data yang sama,
  tanpa data uji eksternal;
- 97,0% labelnya dapat direproduksi oleh satu ambang porsi housing, sehingga
  clustering sembilan dimensi hampir tidak menambah informasi dibanding aturan
  satu fitur;
- pemisahan pada representasi nominal hanya berpindah ke `food`, bukan menjadi
  lebih beragam;
- jumlah cluster yang lebih sesuai dengan kebutuhan analisis (`k=3`) justru
  menghasilkan skor lebih buruk;
- tidak ada dasar untuk menamai cluster sebagai "hemat", "sedang", atau
  "boros", karena perbedaan total pengeluaran hanya sekitar 7,1% dan penyebab
  perbedaan housing tidak dijelaskan oleh data.

Selain itu, K-Means adalah algoritma clustering. Model ini tidak boleh dipakai
untuk memprediksi kecukupan uang 15 hari; kebutuhan tersebut diatur terpisah
dalam SKPL dan membutuhkan model serta target yang berbeda.

## 8. Yang tidak boleh dilakukan sekarang

1. Menyimpan model dengan status produksi hanya karena eksperimen sudah selesai.
2. Menetapkan label cluster sebagai "hemat", "sedang", atau "boros" tanpa bukti
   yang memadai.
3. Menganggap Silhouette tertinggi otomatis membuat model layak digunakan.
4. Memakai model ini untuk memprediksi kecukupan uang 15 hari.
5. Membuat API atau menghubungkan model ke Flutter sebelum definisi input dan
   kelayakan model ditetapkan.
6. Mengulang seluruh eksperimen pada dataset yang sama tanpa alasan baru, atau
   membuat banyak file yang isinya sama.
7. Memuat `models/clustering/kmeans.joblib` atau `scaler.joblib` yang masih
   berukuran 0 byte; keduanya bukan artefak yang valid.
8. Menggabungkan `my_expenses.csv` dengan `student_spending.csv`, atau
   memperlakukan `my_expenses.csv` sebagai representasi populasi mahasiswa.
9. Mengklaim nominal dataset sebagai pengeluaran bulanan dalam Rupiah.

## 9. Tindak lanjut sebelum integrasi

| Prioritas | Tindakan | Keluaran | Kriteria selesai |
|---|---|---|---|
| P1 | Verifikasi sumber, lisensi, periode, satuan, dan mata uang dataset | Catatan provenance di `outputs/reports/` | Sumber dan lisensi tertulis; periode serta satuan jelas; status nyata/sintetis dipastikan |
| P1 | Tetapkan kategori pengeluaran final FinMind dan setujui kontrak fitur §5 | Kontrak data yang disetujui tim | Pemetaan kategori disetujui; contoh perhitungan dari satu bulan transaksi cocok dengan aturan |
| P2 | Bangun fitur dari data transaksi, bukan dari ringkasan kategori | Dataset fitur baru beserta hash | Satu baris = satu pengguna × satu bulan; sembilan kolom; total > 0 |
| P2 | Uji representasi alternatif: housing dipisah, atau rasio terhadap total non-housing | Tabel metrik pembanding | Hasil dibandingkan dengan baseline komposisi `k=2` pada data yang sama |
| P3 | Evaluasi ulang kualitas, stabilitas, dan interpretasi | Laporan eksperimen baru | Memenuhi kriteria §10 |
| P3 | Simpan model, scaler, dan metadata hanya jika lolos | Tiga artefak di `models/clustering/` + uji reproduksi | Model dimuat ulang menghasilkan label identik (ARI 1,0) |

Jika sumber dataset tidak dapat diverifikasi dan tujuan utamanya adalah memahami
transaksi pengguna FinMind, pertimbangkan mencari dataset transaksi lain dengan
definisi kategori, tanggal, nominal, dan periode yang jelas. Dataset sekarang
tidak perlu langsung dibuang; simpan hasil eksperimen sebagai baseline
pembanding.

## 10. Kriteria finalisasi (usulan, harus disepakati)

Model baru boleh disimpan sebagai artefak final hanya jika seluruh butir berikut
terpenuhi:

1. Definisi data terverifikasi: sumber, lisensi, periode, satuan, dan mata uang.
2. Kontrak fitur §5 disetujui dan diimplementasikan; input aplikasi menghasilkan
   vektor sembilan fitur dengan urutan yang sama.
3. Silhouette ≥ 0,30 dan Davies–Bouldin < 1,5 pada data evaluasi yang sama.
4. Tidak ada satu fitur dengan η² > 0,50; label tidak dapat direproduksi lebih
   dari 90% oleh satu ambang fitur.
5. ARI ≥ 0,90 antar-seed dan cluster terkecil ≥ 5% dari data.
6. Profil cluster dapat dijelaskan oleh minimal dua fitur yang berbeda.
7. Ada uji reproduksi: model dan scaler dimuat ulang menghasilkan label identik.

Angka pada butir 3–5 adalah usulan ambang, bukan standar baku. Nilainya harus
disepakati tim sebelum digunakan agar tidak menjadi target yang dipaksakan.

## 11. Checklist Langkah 6

| Kriteria | Status | Bukti |
|---|---|---|
| Keputusan tertulis tentang status model | Selesai | §1 |
| Alasan teknis yang mendukung keputusan | Selesai | §2, §6, §7 |
| Perbedaan struktur data training dan aplikasi terdokumentasi | Selesai | §4 |
| Definisi fitur dan periode agregasi diusulkan | Selesai (usulan) | §5 |
| Daftar masalah sebelum integrasi | Selesai | §9 |
| Tidak menyimpan model/scaler sebagai artefak final | Selesai | `models/clustering/*.joblib` masih 0 byte |
| Artefak eksperimen dipertahankan | Selesai | Notebook, metrik, empat gambar, ringkasan |
| Sumber dan lisensi dataset terverifikasi | **Belum** | §6 |
| Periode agregasi dan kategori final disetujui | **Belum** | §5 |
| Eksperimen ulang pada data transaksi | **Belum** | §9 |
| Model final tersimpan dan reproducible | **Belum (sengaja)** | §10 |

## 12. Artefak dan cara memeriksa

| Path | Isi |
|---|---|
| `notebooks/03_clustering/01_kmeans_experiments.ipynb` | 48 sel, 0 error, 14 percobaan, empat gambar tertanam |
| `outputs/metrics/kmeans_comparison.csv` | 14 baris metrik per konfigurasi |
| `outputs/figures/elbow_curve.png` | Kurva inertia terhadap `k` |
| `outputs/figures/silhouette_comparison.png` | Perbandingan Silhouette kedua representasi |
| `outputs/figures/cluster_profiles.png` | Profil kategori per cluster |
| `outputs/figures/cluster_pca_projection.png` | Proyeksi PCA dua dimensi |
| `outputs/reports/kmeans_experiment_summary.md` | Ringkasan hasil eksperimen |
| `data/processed/student_spending_features.csv` | 1.000 × 9 fitur nominal |
| `models/clustering/kmeans.joblib`, `scaler.joblib` | Placeholder 0 byte; **bukan artefak** |

**Reproduksi eksperimen:**

1. Aktifkan virtual environment proyek.
2. Jalankan `notebooks/02_preprocessing/01_prepare_clustering_data.ipynb` dari
   awal sampai akhir.
3. Jalankan `notebooks/03_clustering/01_kmeans_experiments.ipynb` dari awal
   sampai akhir.
4. Bandingkan `outputs/metrics/kmeans_comparison.csv`; komposisi `k=2` harus
   menghasilkan Silhouette 0,2642 dan ukuran cluster 546/454.

Lingkungan yang dipakai saat keputusan ini dibuat: Python 3.14.6, NumPy 2.5.4,
pandas 3.0.6, scikit-learn 1.9.1, joblib 1.6.0, Matplotlib 3.11.2.

## 13. Kesimpulan

Langkah 6 selesai sebagai **keputusan**, bukan sebagai penyerahan model. Status
model K-Means FinMind adalah **ditunda**: belum layak difinalisasi untuk
produksi, tetapi tetap terdokumentasi sebagai baseline eksperimen.

Keputusan ini dapat ditinjau ulang jika sumber dan definisi dataset sudah
terverifikasi, kontrak fitur transaksi sudah disetujui, dan evaluasi ulang pada
data yang sesuai memenuhi kriteria §10. Sampai saat itu, tidak ada
`kmeans.joblib` atau `scaler.joblib` yang boleh dipakai oleh API maupun aplikasi
Flutter.

## Riwayat revisi

| Tanggal | Perubahan | Dasar |
|---|---|---|
| 2026-10-19 | Versi awal; status ditunda | Hasil Langkah 5 dan verifikasi ulang dataset |
