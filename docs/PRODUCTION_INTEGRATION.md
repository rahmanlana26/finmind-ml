# Integrasi produksi FinMind

Backend memanggil POST /recommend dengan transaksi pengeluaran dari PostgreSQL,
nominal Rupiah penuh, identitas student yang terisolasi per akun dan as_of hari
observasi terakhir. NIM yang sudah ada dipertahankan; akun tanpa NIM memakai
finmind:user:<id>. student adalah kunci pengelompokan, bukan fitur prediksi.

Model aktif: models/expense_forecaster.joblib (Random Forest Regressor).
Linear Regression adalah kandidat terpisah; K-Means tetap eksperimen penelitian.
Tidak ada retraining atau perubahan artefak pada penyempurnaan integrasi ini.
Model dilatih dari dataset IDR sintetis; validasi pada transaksi nyata belum
tersedia. Tampilkan peringatan artefak dan rentang toleransi pada UI.

GET /api/ml/predictions/{bulan} di backend hanya membaca snapshot. POST
/api/ml/predict membuat prediksi untuk bulan berjalan. Riwayat minimum adalah
28 hari kalender, bukan 28 transaksi. Histori yang tidak tercatat diasumsikan
tanpa pengeluaran oleh pipeline; kualitas pencatatan memengaruhi prediksi.

Kategori inference menggunakan padanan eksplisit tujuh kategori model. Nama
custom, kosong, atau Lainnya tidak ditebak sebagai Stationery: backend memberi
ML_INVALID_INPUT dengan penjelasan; transaksi tetap tersedia pada analisis
aktual. Kos & Utilitas -> Utilities dan Akademik & Buku -> Stationery adalah
padanan operasional yang harus ditinjau jika definisi dataset/model berubah.

Pola Konsumsi memakai statistik deskriptif backend, tanpa K-Means, centroid,
silhouette, maupun klaim psikologis atas transaksi pengguna.
