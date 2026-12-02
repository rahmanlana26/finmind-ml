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
- **Dicatat kemudian (lihat D6).** Aturan ini tetap berlaku setelah dataset IDR
  sintetis ditambahkan. Label "IDR" pada nama berkas menandai satuan yang
  di*asumsikan* generator, bukan hasil verifikasi; ia tidak membatalkan D0.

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

## D6 — Dataset IDR sintetis sebagai dataset latih

**Konteks.** D0 memutuskan seluruh angka diperlakukan sebagai *nominal* karena
sumber dan satuan dataset lama belum terverifikasi. Dataset lama juga hanya
1.816 transaksi / 5 mahasiswa / 6 bulan — terlalu kecil untuk menopang klaim apa
pun, dan mata uangnya (INR) tidak sesuai konteks pengguna Indonesia. TAHAP 1–3
menambahkan dataset baru `data/raw/expenses_idr_synthetic.csv` beserta generator
deterministik dan gerbang validasinya.

**Keputusan.** Dataset IDR sintetis dipakai sebagai **dataset latih untuk
pengembangan berikutnya**, sementara dataset lama tetap dipertahankan sebagai
pembanding.

Batasnya ditegaskan:

1. **Nominal, bukan Rupiah yang terverifikasi.** D0 tetap berlaku. Kata "IDR"
   pada nama berkas menandai satuan yang *diasumsikan generator*, bukan hasil
   verifikasi sumber nyata.
2. **Sintetis, bukan deskripsi perilaku mahasiswa Indonesia.** Distribusi
   kategori dan nominal adalah asumsi `scripts/generate_finmind_idr_dataset.py`.
   Lolos validasi hanya membuktikan **konsistensi teknis**, bukan
   representativitas.
3. **Kontrak fitur tidak berubah.** Dataset baru menghasilkan `FEATURE_COLUMNS`
   yang sama — 35 kolom, nama dan urutan identik — sehingga
   `PREPROCESSING_VERSION` tetap `1.0.0` dan skema artefak tetap sah.
4. **Model belum tervalidasi pada transaksi nyata.** Seluruh metrik pada
   `HANDOVER.md` §5.3 diukur pada *test set* yang dibangkitkan generator yang
   sama. Angka itu membuktikan model belajar pola dataset sintetis, **bukan**
   bahwa model mampu memprediksi pengeluaran mahasiswa Indonesia sungguhan.
   Klaim semacam itu menuntut data transaksi nyata yang belum tersedia.

**Status artefak.** Artefak di `models/` kini **dilatih ulang** pada dataset IDR
sintetis (`Random Forest Regressor`, test RMSE 108.462,29). Dataset lama tidak
lagi menjadi sumber angka artefak; ia dipertahankan sebagai pembanding dan
sebagai jalur uji API tanpa kiriman klien (D5).

**Konsekuensi.**

- `src/finmind_ml/preprocessing.py` **tidak diubah**. Format CSV baru sudah
  sesuai `RAW_COLUMNS`, `amount_cents` tetap dipakai sebagai representasi sen
  (bukan konversi mata uang), dan ketujuh kategori sudah dikenali — jadi tidak
  ada alasan untuk menyentuh kontrak yang sudah terbukti.
- Bukti kompatibilitas ditegakkan skrip baru
  `scripts/verify_dataset_feature_contract.py` (28 pemeriksaan), bukan oleh
  keyakinan. Skrip itu membandingkan kedua dataset dan mencocokkan 35 fitur
  dengan `feature_columns` pada artefak model.
- Melatih ulang model pada dataset IDR adalah pekerjaan terpisah: ia menuntut
  pemisahan berbasis waktu baru, evaluasi baseline baru, dan verdict kelayakan
  baru. Pekerjaan itu **sudah dilakukan pada TAHAP 4** (lihat D7); sampai
  TAHAP 3 selesai, status `LAYAK_PROTOTIPE_V1_NILAI_TAMBAH_ML_BELUM_TERBUKTI`
  masih menggambarkan model yang dilatih pada dataset lama.
- Karena dataset IDR sintetis bukan data pribadi, ia boleh di-commit. Itu tidak
  mengubah O1 yang menyangkut dataset lama.

---

## D7 — Notebook training membaca CSV mentah, bukan CSV perantara beku

**Konteks.** Notebook `02_train_evaluate_forecaster.ipynb` semula membaca
`data/processed/forecast_training.csv`, yaitu berkas hasil olahan yang dibekukan
dari dataset lama. Konsekuensinya, mengganti dataset menuntut membekukan ulang
berkas perantara lebih dulu, dan bila lupa, notebook tetap melatih data lama
tanpa gejala apa pun. Berkas itu juga masih berisi 885 baris milik 5 mahasiswa
India (`Aarav`, `Priya`, …), sementara dataset IDR memiliki 30 mahasiswa.

**Keputusan.** Notebook memanggil rantai praproses modul langsung dari CSV
mentah:

```text
load_transactions() → aggregate_daily() → build_feature_table()
                    → build_forecast_training()
```

Dataset dipilih lewat `FINMIND_DATASET` (`idr` bawaan, `legacy` untuk perilaku
lama). Notebook **tidak** menyusun 35 fitur sendiri.

**Alasan.**

1. **Satu sumber kebenaran.** Tidak ada CSV perantara yang bisa tertinggal dari
   dataset mentahnya.
2. **Aturan fitur tidak terduplikasi.** Menyusun fitur di notebook berarti
   aturan yang sama hidup di dua tempat dan bisa berbeda diam-diam.
3. **Dataset lama tetap dapat direproduksi** tanpa menyunting notebook.

**Konsekuensi.**

- Angka tetap yang hanya benar untuk dataset lama diganti aturan berbasis data:
  - Warmup: `preprocessing.MIN_HISTORY_DAYS - 1`, bukan `27` yang ditulis tetap.
  - Split: 70% tanggal terawal, bukan tanggal tetap `2024-11-18`.
  - Assert jumlah baris: `n_hari × n_mahasiswa`, bukan `== 750` / `== 150`.
  - Palet warna mahasiswa dibangkitkan dari data, bukan daftar 5 nama. Daftar
    tetap itu menimbulkan `KeyError` begitu jumlah mahasiswa berubah.
- Notebook **menyimpan output eksekusi** (`Run All`). Tanpa output tersimpan,
  `verify_pipeline_parity.py` tidak punya nilai "golden" untuk dibandingkan, dan
  output lama dari dataset sebelumnya tetap terbaca.
- `scripts/verify_pipeline_parity.py` dan `scripts/verify_determinism.py`
  mengikuti `FINMIND_DATASET`, karena keduanya membandingkan modul, notebook,
  dan artefak yang harus merujuk dataset yang sama. Bawaan keduanya tetap
  `legacy` agar perilaku lama tidak berubah tanpa diminta.
- Bawaan `legacy` itu menyimpan jebakan: artefak di `models/` kini dilatih pada
  dataset **IDR**, sehingga menjalankan kedua skrip tanpa variabel lingkungan
  membuat parity gagal `28/29` pada "Prediksi modul = prediksi notebook" (modul
  membaca data lama, artefak menyimpan hasil data IDR). Kegagalan itu terlihat
  seperti cacat pipeline padahal hanya salah dataset. Kedua skrip karena itu
  memanggil `_guard_dataset_matches_artifact()` lebih awal: bila
  `training.dataset_path` pada `models/forecast_metadata.json` tidak sepadan
  dengan dataset terpilih, skrip berhenti dan mencetak nama kedua berkas beserta
  baris perintah yang benar. Bawaan `legacy` **tidak** diubah agar D7 tetap utuh
  untuk dataset lama.

---

## D8 — Split kronologis 70/15/15, purge 7 hari di setiap batas, dan target 7 hari

**Konteks.** Target `target_expense_next_7d` pada baris bertanggal `t` adalah
jumlah pengeluaran `t+1 … t+7`. Bila baris terakhir suatu kelompok diikuti
langsung oleh kelompok berikutnya, sebagian targetnya berasal dari periode
berikutnya. Skor lalu terlihat lebih baik daripada kenyataan. Masalah yang sama
muncul dua kali begitu ada tiga kelompok data (latih, validasi, uji).

**Keputusan.**

1. **Tiga kelompok kronologis 70% / 15% / 15%.** Proporsi dihitung dari jumlah
   tanggal unik setelah warmup, bukan dari nama bulan. `shuffle=True` tidak
   dipakai karena mencampur masa depan ke data latih.
2. **Purge 7 hari di setiap batas** (2 zona), dengan aturan
   `tanggal_terakhir + 7 hari < tanggal_pertama kelompok berikutnya`. Aturan itu
   diperiksa `assert`, bukan diyakini.
3. **Seleksi model memakai validasi.** Konfigurasi dipilih lewat validation RMSE;
   data uji diukur sekali untuk laporan, sehingga angkanya tidak ikut menentukan
   model yang dipilih.
4. **Ringkasan dibekukan** ke `outputs/splits/idr_split_summary.json` (batas
   tanggal, jumlah sampel, identitas dataset + hash, aturan purge,
   `split_version`) agar pembagian dapat diperiksa tanpa menjalankan notebook.

**Hasil pada dataset IDR** (9.930 baris analisis, 331 hari × 30 mahasiswa):

| Kelompok | Rentang tanggal acuan | Hari | Baris |
| --- | --- | ---: | ---: |
| Latih | 2025-01-28 s.d. 2025-09-01 | 217 | 6.510 |
| Purge 1 (dibuang) | 2025-09-02 s.d. 2025-09-08 | 7 | 210 |
| Validasi | 2025-09-09 s.d. 2025-10-28 | 50 | 1.500 |
| Purge 2 (dibuang) | 2025-10-29 s.d. 2025-11-04 | 7 | 210 |
| Uji | 2025-11-05 s.d. 2025-12-24 | 50 | 1.500 |

**Bukti.** Empat pemeriksaan dijalankan pada dataset IDR:

| Pemeriksaan | Hasil |
| --- | --- |
| Target = hitung manual `t+1…t+7` (200 sampel) | 0 selisih |
| `expense_sum_7d` hanya memuat `t-6…t` (50 baris) | 0 pelanggaran |
| Target identik antar-mahasiswa pada tanggal sama | 0,0% tanggal |
| Rasio target / `expense_sum_7d` | 0,997 (mendekati 1) |

**Konsekuensi.**

- Baris yang targetnya tidak dapat dibentuk (7 hari terakhir tiap mahasiswa)
  bernilai kosong dan dibuang `build_forecast_training`. Ini perilaku lama, sama
  pada kedua dataset.
- Nilai fitur kosong pada masa pemanasan tidak diimputasi; notebook membuang
  baris pemanasan **berdasarkan tanggal**, bukan `dropna()` buta.
- Fitur kelompok validasi dan uji dibentuk dari riwayat s.d. tanggal acuan, tidak
  dipotong pada awal kelompoknya. Baris pertama validasi dibuktikan masih memakai
  `expense_sum_7d` dari hari-hari sebelumnya.

---

## D9 — Artefak kandidat: Linear Regression dilatih tanpa menimpa produksi

**Konteks.** Sebelum TAHAP 6, notebook menyimpan hasil pelatihan langsung ke
`models/expense_forecaster.joblib`, yaitu berkas yang dibaca API. Dua akibat
merugikan: (a) setiap eksperimen pelatihan mengubah perilaku layanan tanpa tahap
pemeriksaan; (b) artefak sebelumnya tertimpa sehingga tidak ada pembanding dan
tidak ada jalan kembali. Selain itu, seleksi berbasis `val_rmse` pada dataset IDR
memilih **Random Forest Regressor** (val RMSE 113.795,36), sementara desain
FinMind-ML menetapkan **Linear Regression** sebagai arsitektur model utama.

**Keputusan.** Dua hal dipisahkan dan dicatat:

1. **Pelatihan ulang mengikuti enam aturan baku.** Hanya Training yang dipakai
   `.fit()`; imputer, scaler, dan OneHotEncoder belajar dari Training saja karena
   berada di dalam satu `Pipeline`; Validation dipakai memilih konfigurasi; Testing
   diukur sekali. Keempatnya diperiksa `assert` dan tabel bukti di sel §5, bukan
   diyakini dari bentuk kode.
2. **Artefak kandidat disimpan terpisah, produksi tidak disentuh.**

| Berkas | Peran | Model | Status |
| --- | --- | --- | --- |
| `models/expense_forecaster.joblib` | **Produksi** (dibaca API) | Random Forest Regressor | `LAYAK_PROTOTIPE_V1` |
| `models/expense_forecaster_candidate.joblib` | **Kandidat** (arsitektur utama) | Linear Regression | `KANDIDAT_BELUM_DIPROMOSIKAN` |
| `models/forecast_metadata_candidate.json` | Metadata kandidat | Linear Regression | `BELUM_DIPROMOSIKAN` |
| `outputs/metrics/candidate_vs_production.json` | Perbandingan angka | keduanya | — |

Alasan memilih **Linear Regression** sebagai isi kandidat, bukan Random Forest:

1. **Arsitektur ditetapkan desain, bukan dicari lewat skor.** Mengganti algoritma
   utama hanya karena satu kali pemilihan angka adalah keputusan yang menuntut
   pembahasan tersendiri, bukan efek samping pelatihan.
2. **Kandidat adalah jalur pembanding yang jujur.** Ia memakai target dan fitur
   yang sama (35 fitur, target 7 hari) sehingga selisih performa dapat diatribusikan
   ke algoritma, bukan ke perbedaan data.
3. **Promosi tetap mungkin**, asalkan menjadi keputusan tercatat dengan bukti dari
   `candidate_vs_production.json`, bukan hasil menimpa berkas secara diam-diam.

**Hasil pada dataset IDR** (Training 6.510 baris × 35 fitur):

| Metrik | Linear Regression (kandidat) | Random Forest (produksi) | Baseline Student Mean |
| --- | ---: | ---: | ---: |
| Validation RMSE | 181.446,26 | **113.795,36** | 130.037,55 |
| Test RMSE | 185.757,41 | **108.462,29** | 132.485,55 |
| Test MAE | 162.213,45 | **84.815,43** | 105.789,02 |
| Test WAPE | 35,61% | **18,62%** | 23,22% |

**Bukti.** Kelima pemeriksaan dijalankan notebook dan lulus:

| Pemeriksaan | Hasil |
| --- | --- |
| Tanggal latih ∩ validasi = ∅, latih ∩ uji = ∅, validasi ∩ uji = ∅ | 0 irisan |
| `StandardScaler.mean_` = statistik Training, ≠ statistik Training+Validasi (selisih 7.547,46), ≠ statistik Validasi saja (selisih 40.303,43) | sesuai |
| `OneHotEncoder.categories_` = kategori Training (bulan 9, hari 7) | sesuai |
| Muat ulang kandidat: selisih prediksi terhadap model di memori | 0,00e+00 |
| SHA-256 `expense_forecaster.joblib` sebelum vs sesudah penulisan kandidat | identik (`8f0d6a25…`) |

**Konsekuensi.**

- Kandidat Linear Regression **tidak** mengungguli baseline Student Train Mean pada
  data uji (RMSE 185.757,41 vs 132.485,55), sehingga nilainya **tidak dipromosikan**
  dan `ml_beats_baseline` bernilai `false`. Ini bukan kegagalan proses: seluruh enam
  langkah dijalankan dan hasilnya dilaporkan apa adanya.
- API tetap memakai Random Forest. Perilaku layanan tidak berubah pada TAHAP 6.
- Menjalankan ulang notebook menulis ulang kandidat (berkas deterministik kecuali
  `trained_date`); artefak produksi tetap tidak tersentuh.
- Pertanyaan promosi dicatat sebagai **O4** di bawah, bukan diselesaikan diam-diam.

#### Perbaikan determinisme yang ikut ditemukan

Pemeriksaan `verify_determinism.py --full` gagal 1 dari 14 setelah artefak kandidat
ditambahkan. Penyebabnya bukan pipeline, melainkan tiga hal milik lingkungan:

| Sebab | Gejala | Perbaikan |
| --- | --- | --- |
| `ConvergenceWarning` dari `Lasso`/`ElasticNet` menyisipkan *duality gap* yang bergantung pada sisa iterasi | keluaran sel latihan berbeda antar mesin | `max_iter=50000` agar model benar-benar konvergen, ditambah `warnings.filterwarnings("ignore", category=ConvergenceWarning)` |
| Kernel membilas *buffer* `stdout`/`stderr` secara asinkron | isi teks sama tetapi terbagi 6 vs 7 keluaran `stream`, dan urutan silang dengan `display_data` berubah | `_merge_adjacent_streams` menggabungkan seluruh `stream` per kanal dan menempatkannya sebelum keluaran non-stream |
| Daftar `text` pada keluaran `stream` dipecah pada batas baris yang berbeda | `["A\n","B\n"]` vs `["A","\nB\n"]` | `text` digabung menjadi satu string saat normalisasi |

Perbaikan ini hanya menyentuh `scripts/verify_determinism.py` dan konfigurasi model
kandidat; tidak mengubah artefak produksi maupun hasil prediksi. Bukti terakhir:
**14/14** pada mode `--full` (dua kali berturut-turut) dan **11/11** pada mode cepat.


---

## Keputusan terbuka

| Kode | Pertanyaan | Status |
| --- | --- | --- |
| O1 | Apakah `data/raw/expenses.csv`, `data/processed/*.csv`, `forecast_model_comparison.csv`, dan `forecast_vs_actual.png` tetap dilacak git? | **terbuka** — pertentangan dokumen sudah dibereskan: `HANDOVER.md` §4 dan `README.md` kini menuliskan keadaan sebenarnya (`git ls-files` menunjukkan semuanya terlacak). Yang tersisa adalah keputusan pemilik repo: biarkan terlacak, atau keluarkan dengan `git rm --cached` — terutama bila dataset mentah bersifat pribadi |
| O2 | Apakah alokasi per kategori (opsi C pada D3) dibuka kembali? | **terbuka** — memerlukan dasar proporsi historis per mahasiswa dan cara pengujiannya |
| O3 | Apakah T4 dijalankan setelah data bertambah? | **terbuka** — bergantung pada ketersediaan data lebih panjang dari 6 bulan |
| O4 | Apakah `expense_forecaster_candidate.joblib` (Linear Regression) dipromosikan menjadi artefak produksi? | **terbuka** — kandidat kalah dari baseline Student Train Mean (test RMSE 185.757,41 vs 132.485,55) dan dari artefak produksi Random Forest (108.462,29). Promosi menuntut salah satu: (a) perbaikan fitur/rekayasa fitur untuk model linier, atau (b) keputusan sadar bahwa arsitektur utama diganti. Bukti angka: `outputs/metrics/candidate_vs_production.json` |

