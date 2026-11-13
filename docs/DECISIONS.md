# Catatan Keputusan — FinMind ML

Dokumen ini mencatat keputusan yang **sudah diambil** beserta alasannya, agar
tidak ditanyakan ulang dan agar perubahan arah nanti dapat dibandingkan dengan
dasar yang dipakai hari ini.

Format tiap butir: **Konteks → Keputusan → Konsekuensi**. Keputusan yang masih
terbuka ditandai jelas di bagian akhir dan tidak boleh diperlakukan sebagai
sudah final.

Nomor D mengikuti urutan pembahasan pada serah terima forecasting; nomor T
mengacu ke tabel status pada `docs/HANDOVER.md` §6.

---

## D0 — Sumber, satuan, dan izin data

**Konteks.** Seluruh keluaran pipeline menyebut angka sebagai **"nominal"**, bukan
Rupiah. Dataset berisi 1.816 transaksi, 5 mahasiswa, 6 bulan, dengan nama
samaran. Sumber, lisensi, satuan, dan mata uang belum pernah diverifikasi.
Eksperimen clustering sudah menaruh verifikasi ini sebagai langkah lanjut nomor
satu.

**Keputusan.** Angka pada proyek ini diperlakukan sebagai **nominal data
akademik**, bukan Rupiah, sampai sumber dan satuannya diverifikasi. Setiap
dokumen, laporan, dan antarmuka wajib memakai kata "nominal" dan tidak boleh
menyebut mata uang tertentu.

**Konsekuensi.**

- Tidak ada klaim nilai uang nyata di laporan, slide, atau abstrak.
- Bila kelak sumber terverifikasi sebagai Rupiah, seluruh dokumen perlu
  peninjauan ulang; karena itu kata "nominal" dipakai konsisten sejak sekarang.
- Dataset mentah tetap tidak di-commit (bersifat pribadi).

---

## D1 — T4 validasi walk-forward

**Konteks.** T4 adalah satu-satunya tahap ilmiah yang belum dikerjakan. Data
mencakup 184 hari per mahasiswa dengan 150 baris uji.

**Keputusan.** **Ditunda**, bukan dibatalkan.

**Alasan.**

- Walk-forward yang jujur (purge 7 hari) hanya menghasilkan 2–3 fold, masing-
  masing 30–50 baris. Rentang kepercayaan RMSE pada ukuran itu jauh lebih lebar
  daripada selisih 0,67 nominal yang sedang diperdebatkan, sehingga T4 tidak akan
  mampu membedakan kedua hipotesis.
- Hasilnya dapat melemahkan verdict yang sekarang sudah jujur. Menjalankannya
  tanpa kesiapan menerima kemungkinan itu adalah keputusan yang buruk.
- Tidak ada kebutuhan produk yang menuntut angka tersebut; yang dibutuhkan
  justru kejelasan batas pemakaian, dan itu sudah tersedia.

**Konsekuensi.**

- Klaim generalisasi lintas periode tetap tidak didukung
  (`docs/HANDOVER.md` §7 butir 7).
- Bila nanti dijalankan, kriteria **wajib** ditetapkan sebelum melihat hasil:
  skema expanding window dengan purge 7 hari, minimal 3 fold, metrik RMSE/MAE/
  WAPE per fold, dan ambang: ML kalah di ≥2 dari 3 fold berarti verdict
  dipertahankan. Notebook baru, jangan menimpa notebook 02.

---

## D2 — Basis fitur rekomendasi

**Konteks.** Dua opsi dipertimbangkan: berbasis cluster K-Means, atau berbasis
prediksi forecasting ditambah aturan anggaran.

**Keputusan.** **Berbasis prediksi + aturan anggaran.** Opsi cluster **ditolak**.

**Alasan.** Bukan preferensi, melainkan kesimpulan eksperimen sendiri
(`notebooks/03_clustering/02_expenses_kmeans_experiments.ipynb`):

- Satu ambang `Food > 1.034,44` mereproduksi **100%** label nominal `k=2`.
  Klaster yang terbentuk adalah pembanding satu fitur, bukan segmentasi tujuh
  kategori.
- Setelah `StandardScaler`, Silhouette turun ke 0,1584 (di bawah ambang 0,25) dan
  dominasi berpindah ke `Clothing`. Masalahnya bukan skala, melainkan tidak
  adanya struktur multi-kategori pada 30 baris data.
- Tidak ada konfigurasi berstatus "kandidat layak".
- Notebook tersebut secara eksplisit melarang menyimpan `kmeans.joblib` atau
  `scaler.joblib`, membuat API, atau mengintegrasikan K-Means ke Flutter.
- Artefaknya memang belum ada: `expenses_monthly_features.csv`,
  `kmeans.joblib`, `scaler.joblib`, dan `expenses_cluster_assignments.csv`
  seluruhnya tidak ada di repo.

**Konsekuensi.**

- Workstream menyusut: tanpa produktivisasi clustering, tanpa artefak baru.
- Rekomendasi dibangun langsung di atas `models/expense_forecaster.joblib`.
- Opsi cluster hanya boleh dibuka kembali bila ada data lebih banyak **dan**
  representasi fitur alternatif lolos seluruh aturan notebook 03.

---

## D3 — Bentuk keluaran rekomendasi

**Konteks.** Rekomendasi dapat berbentuk proyeksi, peringatan relatif, alokasi
per kategori, atau saran tindakan.

**Keputusan.** Yang dibuat: **proyeksi 7 hari + toleransi ±205 nominal +
peringatan relatif terhadap laju 28 hari terakhir.** Alokasi per kategori
ditunda; **saran tindakan tidak dibuat**.

**Alasan.**

- Proyeksi dan peringatan relatif dapat dilacak ke satu angka pada artefak.
- Saran tindakan ("kurangi jajan 15%") memerlukan dasar normatif yang tidak ada:
  data hanya memuat 5 mahasiswa selama 6 bulan, sehingga tidak ada acuan berapa
  yang *seharusnya* dikeluarkan. Kalimat semacam itu adalah opini yang dibungkus
  angka.
- Alokasi per kategori memerlukan asumsi bahwa proporsi historis dianggap benar;
  belum ada dasar untuk itu.

**Konsekuensi.**

- Setiap kalimat rekomendasi harus dapat ditelusuri ke satu angka di artefak.
  Kalimat yang tidak bisa, tidak boleh ada.
- Peringatan penyajian (`usage_warning`) dan status kelayakan artefak **wajib**
  ikut pada setiap keluaran, termasuk pada lapisan API nanti.
- Klasifikasi naik/turun ditentukan oleh toleransi artefak, bukan ambang
  karangan: selisih di dalam toleransi dianggap sejalan.

---

## D4 — Waktu pembuatan API dan klien

**Konteks.** FastAPI (`/predict`, `/recommend`) dan klien Flutter belum dibuat.
`requirements.txt` belum memuat `fastapi` maupun `uvicorn`.

**Keputusan.** API dibuat **setelah** `scripts/recommend.py` stabil dan skrip
parity rekomendasi lulus. Flutter menyusul setelah kontrak API tidak berubah
lagi.

**Alasan.** API mengunci kontrak. Bila D3 belum teruji di level skrip, endpoint
rekomendasi akan ditulis ulang berkali-kali.

**Konsekuensi.**

- `fastapi` dan `uvicorn` ditambahkan ke `requirements.txt` **pada langkah API**,
  bukan sebelumnya, agar dependensi forecasting tetap ringan.
- Tidak ada endpoint yang dibuat sebelum parity rekomendasi hijau.

**Status.** Terpenuhi — parity rekomendasi hijau 29/29, lalu API dibangun dan
membekukan kontrak D3 pada **D5**.

---

## D5 — Kontrak API membekukan D3

**Konteks.** D4 menunda API sampai kontrak rekomendasi stabil. Parity rekomendasi
lulus 29/29 dengan selisih `0.000e+00`, dan `outputs/metrics/recommendation_example.json`
sudah stabil byte-identik (sha256 `380f04f8…`). Syarat D4 terpenuhi.

**Keputusan.** Lapisan API (`api/`) **membekukan** bentuk keluaran D3, bukan
merancang bentuk baru:

1. **Bentuk JSON = golden file.** Lima blok puncak (`schema_version`, `model`,
   `input`, `rules`, `recommendations`) dan 22 kunci per entri disalin apa adanya
   dari `recommendation_example.json`. Dokumennya disusun oleh
   `recommendation.build_payload()` — fungsi yang juga dipakai
   `scripts/recommend.py` — sehingga tidak ada dua versi kontrak.
2. **Tanpa logika hitung di lapisan API.** API hanya memanggil `forecasting` dan
   `recommendation`. Tidak ada ambang, pembulatan baru, atau aturan tambahan.
3. **Masukan hybrid.** `student` wajib; `as_of`, `method`, dan `transactions`
   opsional. Tanpa `transactions`, riwayat dibaca dari `data/raw/expenses.csv`;
   dengan `transactions`, riwayat divalidasi oleh `preprocessing.validate_transactions`
   — aturan yang sama dengan jalur CSV.
4. **Riwayat belum cukup = 200, bukan galat.** `status: "INSUFFICIENT_HISTORY"`
   dengan `predicted_total_expense_7d: null`. Ini keadaan normal yang harus bisa
   ditampilkan klien.
5. **API hanya membaca.** Tidak ada pelatihan, tidak ada penulisan ke
   `data/raw/expenses.csv`, tidak ada penulisan artefak.
6. **Perubahan bentuk wajib menaikkan `schema_version`.** Selama versi masih
   `1.0.0`, `api/test_api.py` (35 pemeriksaan) harus tetap hijau.

**Alasan.** Kontrak yang dibekukan membuat klien Flutter dapat dibangun tanpa
menebak bentuk data, dan membuat penyimpangan terdeteksi otomatis: bila API
menambah atau mengubah satu angka, perbandingan dengan golden file gagal.

**Konsekuensi.**

- `fastapi`, `uvicorn`, dan `httpx` masuk `requirements.txt` pada seksi `# API`.
- `api/test_api.py` menjadi verifikasi keempat, dijalankan manual seperti tiga
  lainnya (repo belum punya CI).
- Menerima `transactions` **tidak** berarti Flutter boleh menulis data: v1
  direkomendasikan baca-saja, dan penulisan transaksi tetap bersinggungan dengan
  O1.
- Penolakan masukan memakai pesan modul praproses apa adanya, bukan pesan baru
  dari lapisan HTTP.

---

## Keputusan terbuka

| Kode | Pertanyaan | Status |
| --- | --- | --- |
| O1 | Apakah `data/raw/expenses.csv`, `data/processed/*.csv`, `forecast_model_comparison.csv`, dan `forecast_vs_actual.png` tetap dilacak git? | **terbuka** — pertentangan dokumen sudah dibereskan: `HANDOVER.md` §4 dan `README.md` kini menuliskan keadaan sebenarnya (`git ls-files` menunjukkan semuanya terlacak). Yang tersisa adalah keputusan pemilik repo: biarkan terlacak, atau keluarkan dengan `git rm --cached` — terutama bila dataset mentah bersifat pribadi |
| O2 | Apakah alokasi per kategori (opsi C pada D3) dibuka kembali? | **terbuka** — memerlukan dasar proporsi historis per mahasiswa dan cara pengujiannya |
| O3 | Apakah T4 dijalankan setelah data bertambah? | **terbuka** — bergantung pada ketersediaan data lebih panjang dari 6 bulan |

