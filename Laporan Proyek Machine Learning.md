## INFORMASI PROYEK
**Judul Proyek:**  
Prediksi Penerimaan Kupon Promosi oleh Pengemudi Menggunakan Pendekatan Machine Learning dan Deep Learning

**Nama Mahasiswa:** Irma Reyta Julia Rahma

**NIM:** 234311016

**Program Studi:** Teknologi Rekayasa Perangkat Lunak

**Mata Kuliah:** Data Science 

**Dosen Pengampu:** Gus Nanang Syaifuddiin

**Tahun Akademik:** 2025/5A 

**Link GitHub Repository:** https://github.com/IrmReytaJ/234311016_Irma-Reyta_UASDS2025.git 

**Link Video Pembahasan:** [URL Repository]

---

## 1. LEARNING OUTCOMES
Pada proyek ini, mahasiswa diharapkan dapat:
1. Memahami konteks masalah dan merumuskan problem statement secara jelas
2. Melakukan analisis dan eksplorasi data (EDA) secara komprehensif (**OPSIONAL**)
3. Melakukan data preparation yang sesuai dengan karakteristik dataset
4. Mengembangkan tiga model machine learning yang terdiri dari (**WAJIB**):
   - Model baseline
   - Model machine learning / advanced
   - Model deep learning (**WAJIB**)
5. Menggunakan metrik evaluasi yang relevan dengan jenis tugas ML
6. Melaporkan hasil eksperimen secara ilmiah dan sistematis
7. Mengunggah seluruh kode proyek ke GitHub (**WAJIB**)
8. Menerapkan prinsip software engineering dalam pengembangan proyek

---

## 2. PROJECT OVERVIEW

### 2.1 Latar Belakang
**Isi bagian ini dengan:**
- Mengapa proyek ini penting?
- Permasalahan umum pada domain terkait (misal: kesehatan, pendidikan, keuangan, pertanian, NLP, computer vision, dll.)
- Manfaat proyek untuk pengguna, bisnis, atau penelitian
- Studi literatur atau referensi ilmiah (minimal 1–2 sumber wajib)

**Contoh referensi (berformat APA/IEEE):**
> Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.

**[Jelaskan konteks dan latar belakang proyek]**

Prediksi dan klasifikasi adalah tugas penting dalam analisis data yang sering digunakan untuk membantu pengambilan keputusan secara otomatis di berbagai bidang seperti kesehatan, pendidikan, dan sistem informasi. Dalam pendekatan supervised learning, beberapa model seperti Logistic Regression dan Random Forest sering dipilih karena kemampuan mereka untuk belajar dari data yang memiliki label dan menghubungkan antara fitur masukan dengan kelas yang dituju. Sebagai contoh, penelitian yang membandingkan kedua metode ini dalam klasifikasi penyakit kulit menunjukkan bahwa keduanya efektif dalam memprediksi kategori data klinis. Hasil penelitian ini dinilai berdasarkan metrik seperti akurasi, presisi, dan recall sebagai ukuran kinerja model (Jauhari dkk., 2025).
Logistic Regression adalah metode untuk memprediksi kelas suatu kejadian dengan menghitung probabilitasnya menggunakan fungsi logit. Metode ini bisa digunakan untuk klasifikasi dua kelas atau lebih dengan hasil yang mudah diartikan. Sementara itu, Random Forest adalah algoritma yang membuat banyak pohon keputusan dan menggabungkan hasilnya agar prediksi lebih akurat dan stabil, terutama ketika data memiliki hubungan antar fitur yang tidak linear. Beberapa penelitian menunjukkan bahwa Random Forest sering memberikan hasil yang lebih baik dalam tugas klasifikasi karena mampu menangani fitur yang rumit (Jauhari dkk., 2025).
Selain metode konvensional, pendekatan Deep Learning seperti Multilayer Perceptron (MLP) semakin digunakan untuk tugas klasifikasi. MLP adalah jenis jaringan saraf tiruan berlapis yang bekerja dengan cara meneruskan informasi dari lapisan ke lapisan berikutnya. Jaringan ini mampu belajar representasi data yang tidak linear melalui neuron tersembunyi dan fungsi aktivasi nonlinier. Keunggulan utama MLP terlihat ketika menangani pola yang kompleks, karena model ini bisa mengambil ke dalam pertimbangan interaksi antar fitur yang sulit dipahami oleh model linear biasa (“Multilayer Perceptron,” 2025)
Penelitian-penelitian telah mengevaluasi dan membandingkan bagaimana baiknya setiap model klasifikasi bekerja dalam berbagai situasi. Contohnya, ada penelitian yang membandingkan Logistic Regression, Random Forest, dan metode lain seperti SVM untuk mengklasifikasikan data medis atau sosial. Hasilnya menunjukkan bahwa setiap model memiliki kelebihan dan kekurangan, tergantung pada jenis data yang digunakan (Handayani, 2021)

**referensi**

> Handayani, F. (2021). Komparasi Support Vector Machine, Logistic Regression Dan Artificial Neural Network Dalam Prediksi Penyakit Jantung. Jurnal Edukasi dan Penelitian Informatika (JEPIN), 7(3), 329. https://doi.org/10.26418/jp.v7i3.48053
> Jauhari, S., Dinata, R. K., & Razi, A. (2025). PERBANDINGAN METODE LOGISTIC REGRESSION DAN RANDOM FOREST DALAM KLASIFIKASI PENYAKIT KULIT MULTIKELAS: COMPARISON OF LOGISTIC REGRESSION AND RANDOM FOREST METHODS IN MULTICLASS SKIN DISEASE CLASSIFICATION | Rabit : Jurnal Teknologi dan Sistem Informasi Univrab. 
> Multilayer perceptron. (2025). Dalam Wikipedia. https://en.wikipedia.org/w/index.php?title=Multilayer_perceptron&oldid=1316855641


## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING
### 3.1 Problem Statements
Tuliskan 2–4 pernyataan masalah yang jelas dan spesifik.

**[Tulis problem statements Anda di sini]**

1.	Diperlukan suatu model yang mampu memprediksi apakah seorang pengemudi akan menerima atau menolak kupon (Y) berdasarkan kondisi perjalanan, karakteristik pribadi, dan jenis kupon yang ditawarkan
2.	Dataset terdiri dari berbagai fitur kategorikal dan numerik seperti waktu, cuaca, tujuan, serta kebiasaan pengguna, sehingga diperlukan pendekatan machine learning yang mampu mengenali pola dari kombinasi fitur tersebut
3.	Data survei memiliki nilai kosong dan atribut kategorikal, sehingga diperlukan proses preprocessing data agar dapat digunakan secara optimal dalam pemodelan machine learning
4.	Diperlukan perbandingan antara model baseline, model machine learning lanjutan, dan model deep learning untuk menentukan model dengan performa terbaik dalam memprediksi penerimaan kupon

### 3.2 Goals

Tujuan harus spesifik, terukur, dan selaras dengan problem statement.

**[Tulis goals Anda di sini]**

1.	Mengembangkan model ML yang mampu memprediksi penerimaan kupon oleh pengemudi berdasarkan kondisi perjalanan, karakteristik pengguna, dan jenis kupon yang ditawarkan.
2.	Membangun dan membandingkan tiga pendekatan pemodelan, yaitu model baseline, model machine learning, dan model deep learning, untuk melihat perbedaan performa dari masing-masing pendekatan.
3.	Mengevaluasi kinerja setiap model menggunakan metrik evaluasi yang sesuai dengan tugas klasifikasi sehingga hasil prediksi dapat diukur secara objektif.
4.	Menentukan model dengan performa terbaik yang dapat digunakan sebagai dasar dalam pengambilan keputusan terkait pemberian kupon.
5.	Menghasilkan proses pemodelan yang terstruktur dan dapat direproduksi melalui dokumentasi kode dan eksperimen yang jelas.


### 3.3 Solution Approach

Mahasiswa **WAJIB** menggunakan minimal **tiga model** dengan komposisi sebagai berikut:
#### **Model 1 – Baseline Model**
Model sederhana sebagai pembanding dasar.
**Pilihan model:**
- Linear Regression (untuk regresi)
- Logistic Regression (untuk klasifikasi)
- K-Nearest Neighbors (KNN)
- Decision Tree
- Naive Bayes

**[Jelaskan model baseline yang Anda pilih dan alasannya]**

Model baseline yang digunakan untuk dataset yang terpilih (In-Vehicle Coupon Recommendation.csv) adalah Logistic Regression. Model ini dipilih karena sesuai untuk permasalaha klasifikasi biner, yaitu memprediksi apakah kupon akan diterima atau ditolak pengemudi. Logistic Regression mudah diinterpretasikan, dan mampu memberikan gambaran awal mengenai hubungan antara fitur input dengan variable target. Model ini digunakan sebagai tolok ukur awal untuk menilai apakah model yang lebih kompleks mampu memberikan peningkatan performa yang signifikan.

#### **Model 2 – Advanced / ML Model**
Model machine learning yang lebih kompleks.
**Pilihan model:**
- Random Forest
- Gradient Boosting (XGBoost, LightGBM, CatBoost)
- Support Vector Machine (SVM)
- Ensemble methods
- Clustering (K-Means, DBSCAN) - untuk unsupervised
- PCA / dimensionality reduction (untuk preprocessing)

**[Jelaskan model advanced yang Anda pilih dan alasannya]**

Model ini dipilih karena mampu menangani data tabular yang terdiri dari fitur numerik serta fitur kategorikal yang telah melalui proses encoding. Random Forest bekerja dengan menggabungkan sejumlah pohon keputusan melalui teknik ensemble, sehingga menghasilkan model yang lebih stabil dan tidak mudah mengalami overfitting dibandingkan satu pohon keputusan tunggal. Model ini diharapkan mampu menangkap hubungan non-linier dan pola yang lebih kompleks pada data dibandingkan model baseline. Evaluasi performa model dilakukan menggunakan data uji dengan metrik akurasi, classification report, dan confusion matrix.

#### **Model 3 – Deep Learning Model (WAJIB)**
Model deep learning yang sesuai dengan jenis data.
**Pilihan Implementasi (pilih salah satu sesuai dataset):**
**A. Tabular Data:**
- Multilayer Perceptron (MLP) / Neural Network
- Minimum: 2 hidden layers
- Contoh: prediksi harga, klasifikasi binary/multiclass

**B. Image Data:**
- CNN sederhana (minimum 2 convolutional layers) **ATAU**
- Transfer Learning (ResNet, VGG, MobileNet, EfficientNet) - **recommended**
- Contoh: klasifikasi gambar, object detection

**C. Text Data:**
- LSTM/GRU (minimum 1 layer) **ATAU**
- Embedding + Dense layers **ATAU**
- Pre-trained model (BERT, DistilBERT, Word2Vec)
- Contoh: sentiment analysis, text classification

**D. Time Series:**
- LSTM/GRU untuk sequential prediction
- Contoh: forecasting, anomaly detection

**E. Recommender Systems:**
- Neural Collaborative Filtering (NCF)
- Autoencoder-based Collaborative Filtering
- Deep Matrix Factorization

**Minimum Requirements untuk Deep Learning:**
- ✅ Model harus training minimal 10 epochs
- ✅ Harus ada plot loss dan accuracy/metric per epoch
- ✅ Harus ada hasil prediksi pada test set
- ✅ Training time dicatat (untuk dokumentasi)

**Tidak Diperbolehkan:**
- ❌ Copy-paste kode tanpa pemahaman
- ❌ Model tidak di-train (hanya define arsitektur)
- ❌ Tidak ada evaluasi pada test set

**[Jelaskan model deep learning yang Anda pilih dan alasannya]**

Untuk pendekatan deep learning, digunakan Multilayer Perceptron (MLP) yang merupakan jenis jaringan saraf yang cocok untuk data tabular. Model ini terdiri dari satu lapisan input, dua lapisan tersembunyi (hidden layers), dan satu lapisan output dengan fungsi aktivasi sigmoid untuk menghasilkan prediksi biner. MLP dipilih karena kemampuannya dalam mempelajari representasi fitur yang lebih kompleks melalui proses pembelajaran berlapis. Model deep learning ini dilatih selama minimal 20 epoch menggunakan optimizer Adam dan fungsi loss binary cross-entropy. Kinerja model dievaluasi menggunakan data uji dengan metrik akurasi, classification report, dan confusion matrix.

---

## 4. DATA UNDERSTANDING
### 4.1 Informasi Dataset
**Sumber Dataset:**  

UCI ML Repository (https://archive.ics.uci.edu/dataset/603/in+vehicle+coupon+recommendation)

**Deskripsi Dataset:**

- Jumlah baris (rows): 12684
- Jumlah kolom (columns/features): 25 + 1 (target/Y)
- Tipe data: Tabular
- Ukuran dataset: 2.1 MB
- Format file: CSV

### 4.2 Deskripsi Fitur
Jelaskan setiap fitur/kolom yang ada dalam dataset.
**[Buat tabel deskripsi fitur Anda di sini]**

| Nama Fitur | Tipe Data | Deskripsi | Contoh Nilai |
|-----------|-----------|-----------|--------------|
| destination | Categorical | Tujuan perjalanan pengemudi | Home, Work, No Urgent Place |
| passenger | Categorical | Jenis penumpang yang ikut dalam perjalanan | Alone, Friend(s), Partner, Kid(s) |
| weather | Categorical | Kondisi cuaca saat berkendara | Sunny, Rainy, Snowy |
| temperature | Integer | Suhu udara | 30, 55, 80 |
| time | Categorical | Waktu perjalanan | 7AM, 10AM, 2PM, 6PM |
| coupon | Categorical | Jenis kupon promosi yang ditawarkan | Coffee House, Restaurant, Bar, Carry out & Take away |
| expiration | Categorical | Masa berlaku kupon yang ditawarkan | 2h, 1d |
| gender | Categorical | Jenis kelamin pengemudi | Male, Female |
| age | Integer | Rentang usia pengemudi | '21', '26', '31', '36', '41', '46', '50plus', 'below21' |
| maritalStatus | Categorical | Status pernikahan pengemudi | Single, Married partner, Unmarried partner, Divorced |
| has_children | Binary | Menunjukkan apakah pengemudi memiliki anak | 0 (Tidak), 1 (Ya) |
| education | Categorical | Tingkat pendidikan terakhir pengemudi | High School Graduate, Bachelors degree, Graduate, Some college - no degree, Some High School |
| occupation | Categorical | Pekerjaan pengemudi | Unemployed, Sales & Related, Student, Healthcare Support, Life Physical Social Science, Protective Service |
| income | Categorical | Rentang pendapatan pengemudi | Less than $12500, $12500, $37500, $49999, $62500, $74999 |
| car | Categorical | Jenis atau kondisi kendaraan yang digunakan | NaN, Scooter and motorcycle, crossover, Mazda5 |
| Bar | Categorical | Frekuensi kunjungan ke bar | never, less1, 1~3, 4~8, gt8, NaN |
| CoffeeHouse | Categorical | Frekuensi kunjungan ke kedai kopi | never, less1, 1~3, 4~8, gt8, NaN |
| CarryAway | Categorical | Frekuensi membeli makanan untuk dibawa pulang | never, less1, 1~3, 4~8, gt8, NaN |
| RestaurantLessThan20 | Categorical | Frekuensi makan di restoran dengan harga < $20 | never, less1, 1~3, 4~8, gt8, NaN |
| Restaurant20To50 | Categorical | Frekuensi makan di restoran dengan harga $20–$50 | never, less1, 1~3, 4~8, gt8, NaN |
| toCoupon_GEQ5min | Binary | Jarak ke lokasi kupon ≥ 5 menit | 0 (Tidak), 1 (Ya) |
| toCoupon_GEQ15min | Binary | Jarak ke lokasi kupon ≥ 15 menit | 0 (Tidak), 1 (Ya) |
| toCoupon_GEQ25min | Binary | Jarak ke lokasi kupon ≥ 25 menit | 0 (Tidak), 1 (Ya) |
| direction_same | Binary | Arah perjalanan sejalan dengan lokasi kupon | 0 (Tidak), 1 (Ya) |
| direction_opp | Binary | Arah perjalanan berlawanan dengan lokasi kupon | 0 (Tidak), 1 (Ya) |
| Y | Binary | Label target | 0 (Tidak), 1 (Ya) |

### 4.3 Kondisi Data

Jelaskan kondisi dan permasalahan data:

- **Missing Values:** Ada, 4.05%
- **Duplicate Data:** Ada,74 dari seluruh data.
- **Outliers:** Tidak.
- **Imbalanced Data:** Ada, hanya 1.3% di kolom target (Y) relatif seimbang. Jadi tidak perlu teknik balancing.
- **Noise:** Ada, setelah dilakukan analisis kategori menunjukkan adanya kategori langka pada fitur occupation dan education yang berpotensi menimbulkan noise, sehingga dilakukan penggabungan kategori minor dan penerapan encoding sesuai tipe variabel sebelum pemodelan.
- **Data Quality Issues:** Setelah dilakukan pemeriksaan data,ditemukan data quality issues berupa missing value yang sangat tinggi pada kolom variable car, distribusi kategori yang tidak seimbang pada beberapa fitur kategorikal, serta keberadaan kategori langka pada fitur seperti occupation, education, dan maritalStatus. Selain itu, beberapa fitur kebiasaan menggunakan representasi ordinal non-numerik terdapat pada variabel Bar, CoffeeHouse, CarryAway, Restaurant yang memerlukan proses encoding khusus sebelum pemodelan.

### 4.4 Exploratory Data Analysis (EDA) - (**OPSIONAL**)

**Requirement:** Minimal 3 visualisasi yang bermakna dan insight-nya.
**Contoh jenis visualisasi yang dapat digunakan:**
- Histogram (distribusi data)
- Boxplot (deteksi outliers)
- Heatmap korelasi (hubungan antar fitur)
- Bar plot (distribusi kategori)
- Scatter plot (hubungan 2 variabel)
- Wordcloud (untuk text data)
- Sample images (untuk image data)
- Time series plot (untuk temporal data)
- Confusion matrix heatmap
- Class distribution plot


#### Visualisasi 1: Class Distribution Plot Distribusi target Y (terima vs tidak terima kupon)
[Insert gambar/plot]

**Insight:**  
Distribusi kelas target relatif seimbang dengan proporsi penerimaan kupon (kelas 1) sedikit lebih tinggi dibandingkan kelas tidak menerima (kelas 0), sehingga tidak diperlukan teknik data balancing.

#### Visualisasi 2: Histogram Distribusi Usia

[Insert gambar/plot]

**Insight:**  
Distribusi usia tidak sepenuhnya simetris sehingga imputasi median lebih tepat dibandingkan mean.

#### Visualisasi 3: Bar Plot Jenis Kupon vs Penerimaan

[Insert gambar/plot]

**Insight:**  
Beberapa jenis kupon memiliki tingkat penerimaan yang lebih tinggi dibandingkan jenis lainnya.


---

## 5. DATA PREPARATION

Bagian ini menjelaskan **semua** proses transformasi dan preprocessing data yang dilakukan.
### 5.1 Data Cleaning
**Aktivitas:**
- Handling missing values
- Removing duplicates
- Handling outliers
- Data type conversion
**[Jelaskan langkah-langkah data cleaning yang Anda lakukan]**
```
Missing Values:
- Fitur ‘car’ memiliki missing value sangat tinggi hamper 99% dari total data
- Strategi: Kolom ini dihapus dari dataset
- Alasan: Karena tidak memiliki informasi yang cukup untuk mendukung proses analisis dan pemodelan.
```
```
Duplikat Data:
- Ditemukan beberapa data duplikat dalam dataset yang berjumlah 74
- Strategi: menghapus seluruh data duplikat.
```
```
Data Type Conversion:
- Pada fitur kategorikal seperti Bar, CoffeeHouse, age, dan expiration memiliki urutan alami.
- Strategi: Menggunakan ordinal encoding untuk mengonversi kategori menjadi nilai numerik.
- Alasan: Encoding ordinal mempertahankan hubungan berurutan antar kategori sehingga lebih representatif bagi model.
```


### 5.2 Feature Engineering
**Aktivitas:**

- Feature extraction
- Feature selection

**[Jelaskan feature engineering yang Anda lakukan]**

Feature extraction dilakukan melalui proses encoding data kategorikal, di mana informasi kategori diubah menjadi representasi numerik yang dapat diproses oleh algoritma machine learning dan deep learning. 

Teknik yang digunakan:
One-Hot Encoding untuk fitur kategorikal nominal seperti destination, weather, coupon, dan time
Label Encoding / Ordinal Encoding untuk fitur yang memiliki urutan alami, seperti frekuensi kunjungan (Bar, CoffeeHouse, RestaurantLessThan20, Restaurant20To50)
Proses ini memungkinkan model untuk memahami perbedaan antar kategori tanpa kehilangan informasi penting.

Feature selection dilakukan secara manual dan berbasis pemahaman domain, dengan mempertimbangkan:
Relevansi fitur terhadap keputusan penerimaan kupon
Proporsi missing values yang terlalu besar
Berdasarkan analisis missing values, fitur car dihapus dari dataset karena memiliki jumlah data hilang yang sangat tinggi dan dinilai tidak memberikan kontribusi signifikan terhadap prediksi

### 5.3 Data Transformation

**Untuk Data Tabular:**
- Encoding (Label Encoding, One-Hot Encoding, Ordinal Encoding)
- Scaling (Standardization, Normalization, MinMaxScaler)

**Untuk Data Text:**
- Tokenization
- Lowercasing
- Removing punctuation/stopwords
- Stemming/Lemmatization
- Padding sequences
- Word embedding (Word2Vec, GloVe, fastText)

**Untuk Data Image:**
- Resizing
- Normalization (pixel values 0-1 atau -1 to 1)
- Data augmentation (rotation, flip, zoom, brightness, etc.)
- Color space conversion

**Untuk Time Series:**
- Creating time windows
- Lag features
- Rolling statistics
- Differencing

**[Jelaskan transformasi yang Anda lakukan]**

Encoding data kategorikal, karena algoritma ML tidak dapat memproses data bertipe teks maka perlu dilakukan transformasi ke dalam bentuk numerik. Hal yang dilakukan yaitu menggunakan ordinal encoding untuk data kategorikal yang memiliki urutan agar mempertahankan urutannya dan one-hot encoding untuk data kategorikal yang tidak memiliki urutan agar mencegah bias.

### 5.4 Data Splitting

**Strategi pembagian data:**

```
Menggunakan stratified split untuk mempertahankan distribusi kelas:
- Training: 80% (10.088 samples)
- Test: 20% (2.522 samples)
```

**[Jelaskan strategi splitting Anda dan alasannya]**

Stratified split digunakan untuk menjaga proporsi kelas target tetap konsisten antara data latih dan data uji sehingga evaluasi model menjadi lebih adil dan representatif.

### 5.5 Data Balancing (jika diperlukan)
**Teknik yang digunakan:**
- SMOTE (Synthetic Minority Over-sampling Technique)
- Random Undersampling
- Class weights
- Ensemble sampling

**[Jelaskan jika Anda melakukan data balancing]**

- Proses data balancing tidak diterapkan.

### 5.6 Ringkasan Data Preparation

**Per langkah, jelaskan:**
1. **Apa** yang dilakukan
**[Jelaskan ]**

Data preparation dilakukan dengan beberapa tahapan, dimulai dari data cleaning untuk menangani missing values, menghapus duplikat, menganalisis outlier, dan menyesuaikan tipe data dengan teknik encoding. Selanjutnya membagi data menjadi data latih dan data uji untuk keperluan model.

3. **Mengapa** penting
**[Jelaskan Mengapa ?]**

Karena untuk memastkan kualitas dan konsistensi data, serta mencegah bias yang dapat memengaruhi kinerja dan keakuratan model machine learning.

5. **Bagaimana** implementasinya
**[Jelaskan Bagaimana]**

Implementasi dilakukan dengan mengidentifikasi dan menangani nilai hilang, menghapus baris duplikat, menganalisis outlier menggunakan metode IQR, mengonversi fitur kategorikal ke bentuk numerik, dan membagi dataset menggunakan metode train-test split.

---

## 6. MODELING
### 6.1 Model 1 — Baseline Model
#### 6.1.1 Deskripsi Model

**Nama Model:** Logistic Regression

**Teori Singkat:**  

Logistic Regression adalah model klasifikasi dan algoritma machine learning yang digunakan untuk memprediksi hasil diskrit atau kategoris (seperti ya/tidak). Model ini menggabungkan seluruh fitur input secara linier, kemudian mengubah hasilnya menjadi nilai probabilitas antara 0 dan 1 menggunakan fungsi logistik.

**Alasan Pemilihan:**  

[Mengapa memilih model ini sebagai baseline?]
Logistic Regression dipilih sebagai model baseline karena sederhana, mudah diimplementasikan, dan hasilnya mudah diinterpretasikan.

#### 6.1.2 Hyperparameter
**Parameter yang digunakan:**

```
- C (regularization): 1.0
- solver: 'lbfgs'
- max_iter: 1000
```

#### 6.1.3 Implementasi (Ringkas)

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
# baseline model logistic regression
model_baseline = LogisticRegression(
    C=1.0,
    solver='lbfgs',
    max_iter=1000,
    class_weight='balanced',
    random_state=42
)

# training model
model_baseline.fit(X_train_scaled, y_train)
# prediksi
y_pred_baseline = model_baseline.predict(X_test_scaled)

```

#### 6.1.4 Hasil Awal

**[Tuliskan hasil evaluasi awal, akan dijelaskan detail di Section 7]**

Pada tahap ini, model baseline Logistic Regression menghasilkan akurasi sebesar 65,58% pada data uji, yang menunjukkan bahwa model mampu memberikan performa awal yang cukup baik dalam memprediksi penerimaan kupon oleh pengemudi. Berdasarkan classification report, model menunjukkan kinerja yang relatif lebih baik dalam mengidentifikasi kelas penolakan kupon (kelas 0) dengan nilai recall sebesar 68%, yang berarti sebagian besar pengemudi yang menolak kupon.

---

### 6.2 Model 2 — ML / Advanced Model
#### 6.2.1 Deskripsi Model

**Nama Model:** Random Forest

**Teori Singkat:**  

[Jelaskan bagaimana algoritma ini bekerja]
Random Forest merupakan algoritma ML jenis ensemble learning yang menggabungkan banyak decision tree (pohon keputusan) untuk menghasilkan prediksi yang lebih akurat dan stabil dan tidak bergantung pada satu pola tertentu saja.

**Alasan Pemilihan:**  

[Mengapa memilih model ini?]
Karena Model Random Forest mampu menangani data dengan karakteristik kompleks seperti kombinasi fitur numerik dan kategorikal, serta dapat menangkap hubungan non-linear antara kondisi perjalanan, karakteristik pengguna, dan penerimaan kupon.

**Keunggulan:**

- Mampu menangkap pola non-linear yang tidak dapat ditangani model linear.
- Relatif tahan terhadap overfitting dibanding Decision Tree tunggal.

**Kelemahan:**
- Lebih kompleks dan membutuhkan waktu komputasi lebih besar dibanding baseline model.
- Ukuran model cenderung besar ketika jumlah pohon meningkat.


#### 6.2.2 Hyperparameter

**Parameter yang digunakan:**

```
- n_estimators: 100
- random_state:42
-  n_jobs=-1
```

**Hyperparameter Tuning (jika dilakukan):**
-

#### 6.2.3 Implementasi (Ringkas)

```python
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

# Training model
rf.fit(X_train, y_train)

# Prediksi data uji
y_pred_rf = rf.predict(X_test)
```

#### 6.2.4 Hasil Model

**[Tuliskan hasil evaluasi, akan dijelaskan detail di Section 7]**

Dari hasil pengujian, Model Random Forest menghasilkan akurasi sebesar 73,83% pada data uji, yang menunjukkan peningkatan performa dibandingkan model baseline. Berdasarkan classification report, model ini mampu memberikan kinerja yang lebih seimbang pada kedua kelas. Nilai recall untuk kelas penolakan kupon (kelas 0) sebesar 65%, sedangkan recall untuk kelas penerimaan kupon (kelas 1) mencapai 81%, yang mengindikasikan bahwa Random Forest lebih efektif dalam mengidentifikasi penerimaan kupon. Secara keseluruhan, Random Forest mampu menangkap pola yang lebih kompleks dan memberikan performa prediksi yang lebih baik.

---

### 6.3 Model 3 — Deep Learning Model (WAJIB)

#### 6.3.1 Deskripsi Model

**Nama Model:** MLP

** (Centang) Jenis Deep Learning: **
- [x] Multilayer Perceptron (MLP) - untuk tabular
- [ ] Convolutional Neural Network (CNN) - untuk image
- [ ] Recurrent Neural Network (LSTM/GRU) - untuk sequential/text
- [ ] Transfer Learning - untuk image
- [ ] Transformer-based - untuk NLP
- [ ] Autoencoder - untuk unsupervised
- [ ] Neural Collaborative Filtering - untuk recommender

**Alasan Pemilihan:**  

Model Multilayer Perceptron (MLP) dipilih karena dataset In-Vehicle Coupon Recommendation merupakan data tabular yang terdiri dari fitur numerik dan kategorikal hasil encoding. MLP mampu mempelajari hubungan non-linear antar fitur yang tidak dapat ditangkap secara optimal oleh model linear seperti Logistic Regression.

#### 6.3.2 Arsitektur Model

**Deskripsi Layer:**

[Jelaskan arsitektur secara detail atau buat tabel]

**Contoh:**
```
1. Input Layer: n_features
2. Dense: 32, ReLU
3. Dropout aktivasi 0.3
4. Dense: 16, ReLU
5. Dropout aktivasi 0.3
6. Output Layer: 1, Sigmoid


Total params: 8,549 
Trainable params: 2,849 
Non-trainable params: 0 
Optimizer params: 5,700 
```

#### 6.3.3 Input & Preprocessing Khusus

**Input shape:** n_features (jumlah kolom fitur (X) setelah seluruh preprocessing selesai)  
**Preprocessing khusus untuk DL:**

- Preprocessing yang dilakukan sebelum pelatihan model MLP meliputi:
•	Encoding fitur kategorikal (One-Hot Encoding) untuk mengubah data non-numerik menjadi numerik.
•	Normalisasi / Standardisasi fitur numerik menggunakan StandardScaler, sehingga setiap fitur memiliki skala yang sebanding.

#### 6.3.4 Hyperparameter

**Training Configuration:**

```
- Optimizer: Adam
- Learning rate: 0.005
- Loss function: binary_crossentropy 
- Metrics: accuracy
- Batch size: 32
- Epochs: 50
- Validation split: 0.2 (20% data latih digunakan sebagai data validasi)
- Callbacks: EarlyStopping
```

#### 6.3.5 Implementasi (Ringkas)

**Framework:** TensorFlow/Keras

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam

dl_model = Sequential([
    Dense(32, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    Dropout(0.3),
    Dense(16, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

dl_model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)
# early stopping
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

# training
history = dl_model.fit(
    X_train_scaled, y_train,
    epochs=50,               
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop],   
    verbose=0
)
# prediksi
y_pred_dl = (dl_model.predict(X_test_scaled) > 0.5).astype(int).ravel()
# evaluasi
accuracy_dl = accuracy_score(y_test, y_pred_dl)
print("Akurasi Deep Learning:", accuracy_dl)
print(classification_report(y_test, y_pred_dl))
print(confusion_matrix(y_test, y_pred_dl))

```

#### 6.3.6 Training Process

**Training Time:**  

44 detik, bisa berubah.

**Computational Resource:**  

CPU platform: Google Colab

**Training History Visualization:**

[Insert plot loss dan accuracy/metric per epoch]

**Contoh visualisasi yang WAJIB:**
1. **Training & Validation Loss** per epoch
2. **Training & Validation Accuracy/Metric** per epoch

**Analisis Training:**
- Apakah model mengalami overfitting? Ya
  
  Model Deep Learning menunjukkan overfitting ringan, yang ditandai dengan perbedaan performa antara data training dan validation, baik dari sisi loss maupun accuracy.
  Meskipun demikian, performa pada data testing masih stabil dan tidak mengalami penurunan signifikan, sehingga model masih mampu melakukan generalisasi dengan cukup baik.

- Apakah model sudah converge? Ya
  Karena model telah mencapai konvergensi yang ditunjukkan oleh stabilnya nilai loss dan accuracy pada data training dan validasi artinya model sudah mencapai batas kemampuan belajar dari data yang ada.
  
- Apakah perlu lebih banyak epoch? Tidak
  Karena dapat menyebabkan overfitting.

#### 6.3.7 Model Summary

```
| Layer (Type) | Output Shape | Parameter |
|-------------|--------------|-----------|
| Dense | (None, 32) | 2,304 |
| Dropout | (None, 32) | 0 |
| Dense | (None, 16) | 528 |
| Dropout | (None, 16) | 0 |
| Dense | (None, 1) | 17 |

Parameter model:
Total params: 8,549 
Trainable params: 2,849 
Non-trainable params: 0 
Optimizer params: 5,700 

```

---

## 7. EVALUATION

### 7.1 Metrik Evaluasi

**Pilih metrik yang sesuai dengan jenis tugas:**

#### **Untuk Klasifikasi:**
- **Accuracy**: Proporsi prediksi yang benar
- **Precision**: TP / (TP + FP)
- **Recall**: TP / (TP + FN)
- **F1-Score**: Harmonic mean dari precision dan recall
- **ROC-AUC**: Area under ROC curve
- **Confusion Matrix**: Visualisasi prediksi

#### **Untuk Regresi:**
- **MSE (Mean Squared Error)**: Rata-rata kuadrat error
- **RMSE (Root Mean Squared Error)**: Akar dari MSE
- **MAE (Mean Absolute Error)**: Rata-rata absolute error
- **R² Score**: Koefisien determinasi
- **MAPE (Mean Absolute Percentage Error)**: Error dalam persentase

#### **Untuk NLP (Text Classification):**
- **Accuracy**
- **F1-Score** (terutama untuk imbalanced data)
- **Precision & Recall**
- **Perplexity** (untuk language models)

#### **Untuk Computer Vision:**
- **Accuracy**
- **IoU (Intersection over Union)** - untuk object detection/segmentation
- **Dice Coefficient** - untuk segmentation
- **mAP (mean Average Precision)** - untuk object detection

#### **Untuk Clustering:**
- **Silhouette Score**
- **Davies-Bouldin Index**
- **Calinski-Harabasz Index**

#### **Untuk Recommender System:**
- **RMSE**
- **Precision@K**
- **Recall@K**
- **NDCG (Normalized Discounted Cumulative Gain)**

**[Pilih dan jelaskan metrik yang Anda gunakan]**

#### **Klasifikasi:**
- **Accuracy**: Proporsi prediksi yang benar
- **Precision**: TP / (TP + FP)
- **Recall**: TP / (TP + FN)
- **F1-Score**: Harmonic mean dari precision dan recall
- **ROC-AUC**: Area under ROC curve
- **Confusion Matrix**: Visualisasi prediksi

### 7.2 Hasil Evaluasi Model

#### 7.2.1 Model 1 (Baseline)

**Metrik:**

```
- Accuracy: 0.65
- Precision: 0.72
- Recall: 0.63
- F1-Score: 0.67

```

**Confusion Matrix / Visualization:**  
[Insert gambar jika ada]

#### 7.2.2 Model 2 (Advanced/ML)

**Metrik:**

```
- Accuracy: 0.73
- Precision: 0.74
- Recall: 0.80
- F1-Score: 0.77
```

**Confusion Matrix / Visualization:**  
[Insert gambar jika ada]

**Feature Importance (jika applicable):**  
[Insert plot feature importance untuk tree-based models]

#### 7.2.3 Model 3 (Deep Learning)

**Metrik:**

```
- Accuracy: 0.72
- Precision: 0.72
- Recall: 0.75
- F1-Score: 0.75
```

**Confusion Matrix / Visualization:**  
[Insert gambar jika ada]

**Training History:**  
[Sudah diinsert di Section 6.3.6]

**Test Set Predictions:**  
[Opsional: tampilkan beberapa contoh prediksi]

### 7.3 Perbandingan Ketiga Model

**Tabel Perbandingan:**

| Model | Accuracy | Precision | Recall | F1-Score | Training Time | Inference Time |
|------|----------|-----------|--------|----------|---------------|----------------|
| Baseline (Model 1) | 0.65 | 0.72 | 0.63 | 0.67 | 0.2s | 0.001s |
| Advanced (Model 2) | 0.73 | 0.74 | 0.80 | 0.77 | 1.8s | 0.12s |
| Deep Learning (Model 3) | 0.72 | 0.75 | 0.75 | 0.75 | 44s | 0.33s |

**Visualisasi Perbandingan:**  
[Insert bar chart atau plot perbandingan metrik]

### 7.4 Analisis Hasil

**Interpretasi:**

1. **Model Terbaik:**  
   [Sebutkan model mana yang terbaik dan mengapa]
   Model terbaik berdasarkan hasil evaluasi adalah Random Forest, karena memiliki akurasi dan F1-score lebih tinggi dibandingkan baseline Logistic Regression.
   
2. **Perbandingan dengan Baseline:**  
   [Jelaskan peningkatan performa dari baseline ke model lainnya]
   Random Forest menunjukkan peningkatan terbesar terutama di Recall dan F1-score, sehingga lebih baik dari baseline. Sedangkan, Deep Learning juga meningkat dari baseline, tapi sedikit lebih rendah dari Random Forest di accuracy dan F1-score.

3. **Trade-off:**  
   [Jelaskan trade-off antara performa vs kompleksitas vs waktu training]
   Logistic Regression cepat namun performanya rendah, Random Forest memberikan performa tinggi dengan waktu training sedang, sedangkan Deep Learning menawarkan recall tinggi dengan konsekuensi waktu training yang jauh lebih lama.
   
5. **Error Analysis:**  
   [Jelaskan jenis kesalahan yang sering terjadi, kasus yang sulit diprediksi]
   •	Kesalahan umum: semua model sering salah memprediksi kelas 0 sebagai kelas 1 (False Positive tinggi).
   •	Model baseline (Logistic Regression): FN tinggi → kesulitan memprediksi kelas 1.
   •	Random Forest: lebih seimbang, FN menurun dibanding baseline.
   •	Deep Learning (MLP): akurat untuk kelas 1, tapi FP tinggi pada kelas 0 → kasus sulit diprediksi adalah instance dengan fitur mirip antar kelas.

7. **Overfitting/Underfitting:**  
   [Analisis apakah model mengalami overfitting atau underfitting]
   Berdasarkan perbandingan performa data training dan data testing, model tidak menunjukkan gejala overfitting yang parah. Hanya pada model Deep Learning terdapat overfitting ringan karena performa training cenderung lebih tinggi dibandingkan testing.
   
---

## 8. CONCLUSION

### 8.1 Kesimpulan Utama

**Model Terbaik:**  
[Sebutkan model terbaik berdasarkan evaluasi]
Random Fores

**Alasan:**  
[Jelaskan mengapa model tersebut lebih unggul]
•	Memiliki akurasi (0.7383) dan F1-score (0.7780) tertinggi dibanding baseline (Logistic Regression) dan Deep Learning (MLP).
•	Lebih stabil dan seimbang dalam memprediksi kedua kelas, terlihat dari confusion matrix: False Negative menurun dibanding baseline, False Positive relatif rendah dibanding Deep Learning.

**Pencapaian Goals:**  
[Apakah goals di Section 3.2 tercapai? Jelaskan]
memprediksi penerimaan kupon oleh pengemudi, tiga pendekatan pemodelan (baseline, machine learning, dan deep learning) telah dibangun dan dibandingkan, serta kinerjanya dievaluasi secara objektif menggunakan metrik klasifikasi seperti accuracy, F1-score, confusion matrix, dan ROC-AUC. Dari evaluasi, Random Forest ditetapkan sebagai model terbaik, dan seluruh proses pemodelan disusun secara terstruktur sehingga dapat direproduksi.

### 8.2 Key Insights

**Insight dari Data:**
- Distribusi kelas tidak seimbang kelas penerimaan kupon 1 lebih dominan dibanding kelas 0, sehingga model perlu menangani potensi bias.
-	Kupon seperti Carry out & Take away dan Restaurant(<20) cenderung lebih sering diterima oleh pengemudi.
-	Beberapa fitur kategori misalnya occupation atau education tertentu, sehingga perlu di-encode dengan hati-hati untuk menghindari noise pada model.


**Insight dari Modeling:**
- Random Forest lebih stabil: dibanding baseline dan deep learning, Random Forest memberikan performa terbaik dengan False Negative dan False Positive yang relatif seimbang.
- Deep Learning memiliki overfitting ringan: Meskipun akurasi tinggi untuk kelas 1, model sering salah memprediksi kelas 0 sebagai kelas 1, menunjukkan sensitivitas terhadap dominasi kelas tertentu.


### 8.3 Kontribusi Proyek

**Manfaat praktis:**  
[Jelaskan bagaimana proyek ini dapat digunakan di dunia nyata]
Dengan memprediksi penerimaan kupon berdasarkan kondisi perjalanan dan karakteristik pengguna, layanan bisa memberikan rekomendasi kupon yang relevan secara real-time. hasil prediksi dapat digunakan sebagai alat bantu keputusan dalam strategi promosi, misalnya memilih jenis kupon atau waktu distribusi kupon yang optimal. perusahaan dapat menggunakan model untuk menargetkan pengemudi yang lebih mungkin menerima kupon, sehingga promosi lebih efektif dan biaya pemasaran lebih efisien.

**Pembelajaran yang didapat:**  
[Jelaskan apa yang Anda pelajari dari proyek ini]
Dapat menangani fitur kategorikal, missing value, dan imbalance kelas sangat menentukan performa model. Pemilihan model sesuai tujuan Random Forest lebih stabil dan efisien untuk prediksi ini dibanding Logistic Regression atau Deep Learning dengan data terbatas. Evaluasi model menyeluruh yang meliputi akurasi, F1-score, confusion matrix, dan ROC-AUC sangat membantu dalam memahami kesalahan model dan overfitting/underfitting.

---

## 9. FUTURE WORK (Opsional)

Saran pengembangan untuk proyek selanjutnya:
** Centang Sesuai dengan saran anda **

**Data:**
- [x] Mengumpulkan lebih banyak data
- [x] Menambah variasi data
- [x] Feature engineering lebih lanjut

**Model:**
- [x] Mencoba arsitektur DL yang lebih kompleks
- [x] Hyperparameter tuning lebih ekstensif
- [x] Ensemble methods (combining models)
- [ ] Transfer learning dengan model yang lebih besar

**Deployment:**
- [ ] Membuat API (Flask/FastAPI)
- [ ] Membuat web application (Streamlit/Gradio)
- [ ] Containerization dengan Docker
- [ ] Deploy ke cloud (Heroku, GCP, AWS)

**Optimization:**
- [ ] Model compression (pruning, quantization)
- [ ] Improving inference speed
- [ ] Reducing model size

---

## 10. REPRODUCIBILITY (WAJIB)

### 10.1 GitHub Repository

**Link Repository:** [URL GitHub Anda]

**Repository harus berisi:**
- ✅ Notebook Jupyter/Colab dengan hasil running
- ✅ Script Python (jika ada)
- ✅ requirements.txt atau environment.yml
- ✅ README.md yang informatif
- ✅ Folder structure yang terorganisir
- ✅ .gitignore (jangan upload dataset besar)

### 10.2 Environment & Dependencies

**Python Version:** 3.12.12

**Main Libraries & Versions:**

```
pandas: 2.2.2
numpy: 2.0.2
matplotlib: 3.10.0
seaborn: 0.13.2
scikit-learn: 1.6.1
tensorflow: 2.19.0

# Deep Learning Framework (pilih salah satu)
tensorflow: 2.19.0

```
