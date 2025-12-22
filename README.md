# 📘 Judul Proyek
Prediksi Penerimaan Kupon Promosi oleh Pengemudi Menggunakan Pendekatan Machine Learning dan Deep Learning.


## 👤 Informasi
- **Nama:** Irma Reyta Julia Rahma
- **Repo:** https://github.com/IrmReytaJ/234311016_Irma-Reyta_UASDS2025.git
- **Video:** [...]  

---

# 1. 🎯 Ringkasan Proyek
- Menyelesaikan permasalahan sesuai domain  
- Melakukan data preparation  
- Membangun 3 model: **Baseline (Logistic Regression)**, **Advanced (Random Forest)**, **Deep Learning (MLP)**  
- Melakukan evaluasi dan menentukan model terbaik  

---

# 2. 📄 Problem & Goals
**Problem Statements:**  
- Diperlukan suatu model yang mampu memprediksi apakah seorang pengemudi akan menerima atau menolak kupon (Y) berdasarkan kondisi perjalanan, karakteristik pribadi, dan jenis kupon yang ditawarkan
- Dataset terdiri dari berbagai fitur kategorikal dan numerik seperti waktu, cuaca, tujuan, serta kebiasaan pengguna, sehingga diperlukan pendekatan machine learning yang mampu mengenali pola dari kombinasi fitur tersebut
- Data survei memiliki nilai kosong dan atribut kategorikal, sehingga diperlukan proses preprocessing data agar dapat digunakan secara optimal dalam pemodelan machine learning
- Diperlukan perbandingan antara model baseline, model machine learning lanjutan, dan model deep learning untuk menentukan model dengan performa terbaik dalam memprediksi penerimaan kupon


**Goals:**  
- Mengembangkan model ML yang mampu memprediksi penerimaan kupon oleh pengemudi berdasarkan kondisi perjalanan, karakteristik pengguna, dan jenis kupon yang ditawarkan.
- Membangun dan membandingkan tiga pendekatan pemodelan, yaitu model baseline, model machine learning, dan model deep learning, untuk melihat perbedaan performa dari masing-masing pendekatan.
- Mengevaluasi kinerja setiap model menggunakan metrik evaluasi yang sesuai dengan tugas klasifikasi sehingga hasil prediksi dapat diukur secara objektif.
- Menentukan model dengan performa terbaik yang dapat digunakan sebagai dasar dalam pengambilan keputusan terkait pemberian kupon.
- Menghasilkan proses pemodelan yang terstruktur dan dapat direproduksi melalui dokumentasi kode dan eksperimen yang jelas.
 

---
## 📁 Struktur Folder
```
project/
│
├── data/
│   ├── raw/                         # Data mentah (asli)
│   │   └── in-vehicle-coupon-recommendation.csv
│   │
│   └── processed/                   # Data hasil preprocessing (tidak di-commit)
│       └── coupon_processed.csv
│
├── notebooks/                       # Eksplorasi & eksperimen
│   └── 234311016_UAS_DS_2025.ipynb
│
├── src/                             # Source code utama
│   ├── preprocess_data.py
│   ├── train_logistic_regression.py
│   ├── train_random_forest.py
│   └── train_mlp.py
│
├── models/                          # Model hasil training
│   ├── baseline_logreg.pkl
│   ├── random_forest.pkl
│   └── mlp_model.h5
│
├── images/                          # Grafik & visualisasi
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── training_loss.png
│
├── requirements.txt                 # Dependency
├── .gitignore
└── README.md

```
---

# 3. 📊 Dataset
- **Sumber:** UCI ML Repository (https://archive.ics.uci.edu/dataset/603/in+vehicle+coupon+recommendation)   
- **Jumlah Data:** 12684
- **Tipe:** Tabular

### Fitur Utama
| Nama Fitur               | Deskripsi                                             |
|---------------------------|------------------------------------------------------|
| destination               | Tujuan perjalanan pengemudi                          |
| passenger                 | Jenis penumpang yang ikut dalam perjalanan          |
| weather                   | Kondisi cuaca saat berkendara                        |
| temperature               | Suhu udara                                           |
| time                      | Waktu perjalanan                                     |
| coupon                    | Jenis kupon promosi yang ditawarkan                 |
| expiration                | Masa berlaku kupon yang ditawarkan                   |
| gender                    | Jenis kelamin pengemudi                              |
| age                       | Rentang usia pengemudi                                |
| maritalStatus             | Status pernikahan pengemudi                           |
| has_children              | Menunjukkan apakah pengemudi memiliki anak           |
| education                 | Tingkat pendidikan terakhir pengemudi               |
| occupation                | Pekerjaan pengemudi                                  |
| income                    | Rentang pendapatan pengemudi                         |
| car                       | Jenis atau kondisi kendaraan yang digunakan         |
| Bar                       | Frekuensi kunjungan ke bar                            |
| CoffeeHouse               | Frekuensi kunjungan ke kedai kopi                     |
| CarryAway                 | Frekuensi membeli makanan untuk dibawa pulang         |
| RestaurantLessThan20      | Frekuensi makan di restoran dengan harga < $20       |
| Restaurant20To50          | Frekuensi makan di restoran dengan harga $20–$50     |
| toCoupon_GEQ5min          | Jarak ke lokasi kupon ≥ 5 menit                       |
| toCoupon_GEQ15min         | Jarak ke lokasi kupon ≥ 15 menit                      |
| toCoupon_GEQ25min         | Jarak ke lokasi kupon ≥ 25 menit                      |
| direction_same            | Arah perjalanan sejalan dengan lokasi kupon           |
| direction_opp             | Arah perjalanan berlawanan dengan lokasi kupon       |

---

# 4. 🔧 Data Preparation
- Cleaning (missing/duplicate/outliers)  
- Transformasi (encoding/scaling)  
- Splitting (train/val/test)  

---

# 5. 🤖 Modeling
- **Model 1 – Baseline:** Logistic Regression 
- **Model 2 – Advanced ML:** Random Forest 
- **Model 3 – Deep Learning:** MLP

---

# 6. 🧪 Evaluation
**Metrik:** Accuracy / F1 
### Hasil Singkat
| Model                        | Accuracy  | Precision | Recall   | F1-Score | Catatan Singkat                                           |
|-------------------------------|----------|-----------|---------|----------|----------------------------------------------------------|
| Logistic Regression (Baseline)| 0.6558   | 0.7232    | 0.6373  | 0.6776   | Performa paling rendah, cocok sebagai baseline          |
| Random Forest                 | 0.7383   | 0.7498    | 0.8085  | 0.7781   | Keseimbangan baik antara precision & recall, overall terbaik |
| Deep Learning (MLP)           | 0.7256   | 0.7195    | 0.8463  | 0.7778   | Recall tinggi, bagus untuk mendeteksi kasus positif, precision sedikit lebih rendah |


---

# 7. 🏁 Kesimpulan
- Model terbaik: Random Forest
- Alasan: Memiliki keseimbangan terbaik antara precision (0.7498) dan recall (0.8085), sehingga performa keseluruhan (F1-Score 0.7781) lebih tinggi dibanding model lain.
- Insight penting: Random Forest efektif menangkap pola kompleks dari data, seimbang antara menangkap kasus positif (recall) dan menjaga ketepatan prediksi (precision), sehingga lebih stabil untuk digunakan pada data baru.

---

# 8. 🔮 Future Work
- [x] Tambah data  
- [ ] Tuning model  
- [ ] Coba arsitektur DL lain  
- [ ] Deployment  

---

# 9. 🔁 Reproducibility
Gunakan environment: Gunakan environment berikut untuk memastikan eksperimen dapat direplikasi dengan hasil yang konsisten:

Python Version: 3.12.12

**Main Libraries & Versions:**

pandas ==2.2.2
numpy == 2.0.2
scikit-learn ==1.6.1
matplotlib ==3.10.0
seaborn ==.13.2

**Deep Learning Framework**
Tensorflow ==2.19.0

