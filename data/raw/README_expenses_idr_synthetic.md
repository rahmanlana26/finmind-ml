# Dataset Transaksi Sintetis IDR (`expenses_idr_synthetic.csv`)

Dokumen ini menjelaskan **pembentukan** dataset
`data/raw/expenses_idr_synthetic.csv`: darimana angka-angkanya, asumsi apa yang
dipakai, dan bagaimana cara menghasilkannya kembali.

> **Ringkas.** Dataset ini **sintetis**. Tujuannya menyediakan data yang
> strukturnya benar dan nominalnya berskala Rupiah untuk menguji pipeline
> FinMind-ML — **bukan** untuk menarik kesimpulan tentang pengeluaran mahasiswa
> Indonesia. Seluruh distribusi di bawah adalah **asumsi generator**.

## 1. Mengapa dataset baru

Dataset lama `data/raw/expenses.csv` berasal dari proyek *Student Expense
Tracker* dengan nominal **INR**. Nominal itu tidak dapat dibaca sebagai Rupiah
tanpa konversi, sehingga laporan dan rekomendasi berbahasa Indonesia akan
menampilkan angka yang tidak masuk akal (mis. pengeluaran harian "10,53").

Dataset lama **tidak dihapus**. Keduanya hidup berdampingan:

| Berkas | Asal | Skala nominal | Dipakai untuk |
| --- | --- | --- | --- |
| `data/raw/expenses.csv` | Student Expense Tracker | INR | referensi & pembanding |
| `data/raw/expenses_idr_synthetic.csv` | generator repo ini | IDR | dataset utama pipeline |

## 2. Struktur berkas

Empat kolom, urutan tetap, tanpa kolom tambahan:

| Kolom | Tipe | Keterangan |
| --- | --- | --- |
| `date` | teks | Tanggal transaksi, format `YYYY-MM-DD` |
| `student` | teks | Identitas mahasiswa sintetis, `SYNTH_001` … `SYNTH_030` |
| `category` | teks | Salah satu dari tujuh kategori resmi |
| `amount` | angka | Nominal pengeluaran dalam Rupiah, maksimal dua angka desimal |

Tujuh kategori resmi diambil langsung dari
`finmind_ml.preprocessing.RAW_CATEGORIES`, bukan disalin manual:

```
Food, Transport, Clothing, Utilities, Entertainment, Medical, Stationery
```

Contoh baris:

```csv
date,student,category,amount
2025-01-01,SYNTH_001,Food,23000.00
2025-01-01,SYNTH_001,Transport,14000.00
2025-01-01,SYNTH_002,Food,22000.00
```

## 3. Angka dasar dataset

| Keterangan | Nilai |
| --- | --- |
| Jumlah transaksi | 29.888 |
| Jumlah mahasiswa | 30 |
| Periode | 2025-01-01 s.d. 2025-12-31 (365 hari) |
| Transaksi per mahasiswa-hari | 272,95% dari sel mahasiswa-hari |
| Baris duplikat persis | 495 (dilaporkan, tidak dihapus) |
| Total nominal | 725.388.000 IDR |
| Rentang nominal | 3.000 – 424.000 IDR |
| Porsi transaksi terbesar | Food 72,72%; Transport 16,93% |

Angka di atas tidak diketik manual; dihasilkan oleh
`scripts/validate_idr_dataset.py` dan `scripts/generate_finmind_idr_dataset.py`.
Bila dataset dibangkitkan ulang dengan seed yang sama, angkanya harus sama
persis.

## 4. Bagaimana dataset dibentuk

Generator: `scripts/generate_finmind_idr_dataset.py`. Seluruh keacakan berasal
dari **satu** `random.Random` yang di-seed, sehingga hasilnya deterministik dan
tidak bergantung pada jam dinding atau nomor proses.

### 4.1 Asumsi nominal

Semua nominal adalah **Rupiah utuh**, dibulatkan ke kelipatan 1.000. Pembulatan
ini disengaja: penjumlahan di praproses memakai satuan sen (`int64`) agar tidak
ada sisa floating point seperti `170.17000000000002`, dan rupiah utuh
menghilangkan sumber galat itu sejak awal.

Rentang nominal per kategori:

| Kategori | Minimum | Maksimum | Alasan rentang |
| --- | ---: | ---: | --- |
| Food | 3.000 | 43.000 | pengeluaran harian, berulang |
| Transport | 5.000 | 35.000 | perjalanan harian |
| Stationery | 5.000 | 77.000 | kebutuhan kuliah sesekali |
| Entertainment | 10.000 | 132.000 | rekreasi sesekali |
| Medical | 10.000 | 193.000 | jarang tetapi besar (*lumpy*) |
| Clothing | 20.000 | 277.000 | jarang tetapi besar (*lumpy*) |
| Utilities | 70.000 | 424.000 | tagihan bulanan (*lumpy*) |

Di dalam rentang, nominal tidak diundi seragam: dipakai nilai **terkecil dari
dua undian**, sehingga nilai dekat batas bawah (pengeluaran sehari-hari) lebih
sering muncul tanpa menghilangkan ekor panjang (tagihan besar).

### 4.2 Asumsi sebaran kategori

| Kategori | Peluang dasar per transaksi |
| --- | ---: |
| Food | 72,0% |
| Transport | 17,0% |
| Entertainment | 4,5% |
| Stationery | 3,8% |
| Utilities | 1,2% |
| Clothing | 0,8% |
| Medical | 0,7% |

Dua penyesuaian membuat data tidak terlalu seragam:

1. **Per mahasiswa.** Setiap mahasiswa mendapat pengganda berbeda
   (Food 0,92–1,07; Transport 0,82–1,15; kategori lain 0,70–1,35), sehingga
   porsi Food antar mahasiswa tidak identik.
2. **Per akhir pekan.** Porsi Food dinaikkan 12% dan Transport diturunkan 25%,
   meniru ketiadaan perjalanan ke kampus pada Sabtu–Minggu.

### 4.3 Asumsi jumlah transaksi

| Transaksi per hari | Peluang |
| --- | ---: |
| 1 | 1,6% |
| 2 | 36,0% |
| 3 | 50,5% |
| 4 | 10,5% |
| 5 | 1,4% |

Dirancang agar total mendekati 30.000 transaksi (sekitar 1.000 per mahasiswa per
tahun), dengan 2–3 transaksi per hari sebagai pola paling umum.

## 5. Cara menghasilkan ulang

Dari akar repo, dengan virtual environment aktif:

```bash
# tanpa argumen: menulis ke data/raw/expenses_idr_synthetic.csv
python scripts/generate_finmind_idr_dataset.py

# menimpa berkas yang sudah ada
python scripts/generate_finmind_idr_dataset.py --overwrite

# seed lain -> dataset lain dengan struktur sama
python scripts/generate_finmind_idr_dataset.py --seed 42 --overwrite

# ke lokasi lain, tanpa menyentuh dataset yang dipakai repo
python scripts/generate_finmind_idr_dataset.py --output /tmp/coba.csv
```

Tanpa `--overwrite`, skrip menolak menimpa berkas yang sudah ada (kode keluar
1) agar dataset yang sedang dipakai tidak berubah tanpa sengaja.

Setelah membangkitkan, **selalu** periksa dengan gerbang validasi:

```bash
python scripts/validate_idr_dataset.py
```

## 6. Batas yang perlu diketahui

- **Sintetis, bukan nyata.** Pola musiman seperti awal semester, uang kiriman
  bulanan, atau Ramadan **tidak** dimodelkan. Model yang dilatih pada data ini
  mempelajari pola generator, bukan perilaku mahasiswa.
- **Nominal terlalu "bulat".** Karena semua nominal kelipatan 1.000, hanya ada
  333 nilai berbeda. Data nyata akan jauh lebih bervariasi. Karena itu
  **495 baris duplikat persis** muncul secara wajar dan **tidak** dihapus;
  praproses menjumlahkannya saat agregasi harian.
- **Tidak ada data hilang.** Seluruh 29.888 baris terisi penuh. Dataset asli
  biasanya memerlukan penanganan nilai kosong.
- **Dua angka desimal selalu `.00`.** Dataset ini tidak menguji jalur pecahan
  sen; jalur itu diuji oleh dataset lama `expenses.csv`.
- **Bukan pengganti validasi data asli.** Ketika data nyata tersedia, jalankan
  gerbang yang sama atas data tersebut — skrip validasi tidak terikat pada
  dataset sintetis.

## 7. Berkas terkait

| Berkas | Peran |
| --- | --- |
| `data/raw/expenses_idr_synthetic.csv` | dataset yang dijelaskan dokumen ini |
| `scripts/generate_finmind_idr_dataset.py` | generator deterministik |
| `scripts/validate_idr_dataset.py` | gerbang kualitas sebelum praproses |
| `outputs/reports/dataset_idr_validation_report.md` | laporan validasi terakhir |
| `src/finmind_ml/preprocessing.py` | sumber daftar kategori & aturan validasi |
