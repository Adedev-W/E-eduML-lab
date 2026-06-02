# Klasifikasi Risiko Dropout Siswa pada Sistem E-Education Berbasis Aljabar Linier

**Penyusun:** Ade Saputra  
**Institusi:** Universitas Siber Asia  
**Sumber data:** [Kaggle - Student Dropout Prediction](https://www.kaggle.com/code/mdtanvirulhaque/student-dropout-prediction/input)

## Tujuan

Proyek ini menunjukkan penerapan konsep aljabar linier pada data E-Education melalui notebook eksperimen [`dropout_model_training_demo.ipynb`](notebooks/dropout_model_training_demo.ipynb). Fokus penelitian bukan membangun model AI dengan akurasi tertinggi, melainkan menjelaskan bagaimana data siswa direpresentasikan sebagai matriks dan diproses oleh model linear.

## Studi Kasus

Studi kasus yang digunakan adalah klasifikasi risiko dropout siswa berdasarkan aktivitas belajar. Model memprediksi apakah seorang siswa berpotensi dropout (`Yes`) atau tidak (`No`) dari karakteristik akademik dan pola interaksi pada sistem pembelajaran.

## Dataset

Dataset yang digunakan adalah [`personalized_learning_dataset.csv`](personalized_learning_dataset.csv), yang berisi `10.000` data siswa. Kolom `Student_ID` hanya berfungsi sebagai identitas dan tidak menjadi fitur model.

| Kelompok | Fitur |
| --- | --- |
| Numerik | `Age`, `Time_Spent_on_Videos`, `Quiz_Attempts`, `Quiz_Scores`, `Forum_Participation`, `Assignment_Completion_Rate`, `Final_Exam_Score`, `Feedback_Score` |
| Nominal | `Gender`, `Course_Name`, `Learning_Style` |
| Ordinal | `Education_Level`, `Engagement_Level` |
| Target | `Dropout_Likelihood`: `No = 0`, `Yes = 1` |

Target bersifat tidak seimbang: `8.043` siswa (`80,43%`) termasuk kelas `No`, sedangkan `1.957` siswa (`19,57%`) termasuk kelas `Yes`.

## Keterkaitan dengan Aljabar Linier

Setiap siswa direpresentasikan sebagai sebuah vektor fitur. Seluruh data siswa membentuk matriks fitur $X$, sedangkan label dropout membentuk vektor target $y$. Pada Logistic Regression, prediksi dibangun dari operasi linear:

$$
z = Xw + b
$$

Vektor bobot $w$ menyatakan kontribusi setiap fitur dan $b$ adalah bias. Nilai $z$ kemudian dipetakan menjadi probabilitas dengan fungsi sigmoid. Formulasi ini menjadikan Logistic Regression model utama untuk menjelaskan hubungan langsung antara aljabar linier dan klasifikasi.

## Alur Eksperimen

Eksperimen menggunakan train-test split terstratifikasi `80:20` dengan `random_state=42`. Preprocessing mencakup imputasi nilai kosong, standardisasi fitur numerik, one-hot encoding fitur nominal, dan ordinal encoding fitur berjenjang. Resampling hanya diterapkan pada training set setelah split untuk mencegah data leakage.

Empat strategi penanganan class imbalance dibandingkan secara terpisah:

| Strategi | No Dropout sebelum | Dropout sebelum | No Dropout sesudah | Dropout sesudah |
| --- | ---: | ---: | ---: | ---: |
| `Original` | 6.434 | 1.566 | 6.434 | 1.566 |
| `Class Weight` | 6.434 | 1.566 | 6.434 | 1.566 |
| `SMOTENC 0.5` | 6.434 | 1.566 | 6.434 | 3.217 |
| `SMOTENC 1.0` | 6.434 | 1.566 | 6.434 | 6.434 |

![Distribusi kelas training setelah penerapan strategi](assets/train_class_distribution.png)

## Model yang Digunakan

**Model utama:** Logistic Regression dipilih karena proses prediksinya paling jelas menunjukkan operasi $Xw+b$.

**Model pembanding:** Random Forest, XGBoost sebagai model gradient boosting, dan SVM dengan kernel RBF sebagai model non-linear. Ketiga model ini digunakan sebagai benchmark sekunder, bukan sebagai fokus pembahasan aljabar linier. MLP belum digunakan pada eksperimen saat ini.

## Hasil Evaluasi

Baseline jika seluruh data test diprediksi sebagai kelas mayoritas adalah accuracy `0,8045`. Baseline PR-AUC berdasarkan prevalensi kelas dropout adalah `0,1955`. Karena target tidak seimbang, accuracy perlu dibaca bersama balanced accuracy, precision, recall, F1-score, ROC-AUC, PR-AUC, dan confusion matrix.

### Logistic Regression

Format confusion matrix adalah `[[TN, FP], [FN, TP]]`, dengan kelas positif berupa `Dropout`.

| Strategi | Accuracy | Balanced Acc. | Precision | Recall | F1-score | ROC-AUC | PR-AUC | Confusion Matrix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Original` | 0,8045 | 0,5000 | 0,0000 | 0,0000 | 0,0000 | 0,5042 | 0,1973 | `[[1609, 0], [391, 0]]` |
| `Class Weight` | 0,5230 | 0,5109 | 0,2027 | 0,4910 | 0,2870 | 0,5033 | 0,1971 | `[[854, 755], [199, 192]]` |
| `SMOTENC 0.5` | 0,8045 | 0,5000 | 0,0000 | 0,0000 | 0,0000 | 0,5123 | 0,2026 | `[[1609, 0], [391, 0]]` |
| `SMOTENC 1.0` | 0,4970 | 0,4977 | 0,1940 | 0,4987 | 0,2794 | 0,5096 | 0,2020 | `[[799, 810], [196, 195]]` |

`Class Weight` menghasilkan F1-score dan balanced accuracy Logistic Regression terbaik. `SMOTENC 0.5` menghasilkan PR-AUC Logistic Regression tertinggi, tetapi threshold klasifikasi default masih memprediksi seluruh data test sebagai `No Dropout`. Hal ini menunjukkan bahwa PR-AUC dan confusion matrix harus dibaca bersama.

### Benchmark Model

Tabel berikut menampilkan konfigurasi dengan PR-AUC tertinggi untuk setiap model dari total `16` eksperimen (`4` model x `4` strategi).

| Model | Strategi terbaik | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | `SMOTENC 0.5` | 0,8045 | 0,0000 | 0,0000 | 0,0000 | 0,5123 | 0,2026 |
| Random Forest | `SMOTENC 1.0` | 0,7705 | 0,1852 | 0,0512 | 0,0802 | 0,4931 | 0,1970 |
| XGBoost | `Original` | 0,8050 | 1,0000 | 0,0026 | 0,0051 | 0,4959 | 0,1962 |
| SVM (RBF) | `SMOTENC 1.0` | 0,6170 | 0,2019 | 0,3248 | 0,2490 | 0,5147 | **0,2034** |

Benchmark tertinggi berdasarkan PR-AUC adalah `SVM (RBF)` dengan strategi `SMOTENC 1.0`. Nilainya hanya sedikit di atas baseline prevalensi `0,1955`, sehingga predictive signal pada dataset masih lemah.

<details>
<summary><strong>Lampiran chart metrik eksperimen</strong></summary>

### Perbandingan Metrik Logistic Regression

![Perbandingan metrik Logistic Regression](assets/logistic_metric_comparison.png)

### Confusion Matrix Logistic Regression

![Confusion matrix Logistic Regression](assets/logistic_confusion_matrices.png)

### Kurva ROC Logistic Regression

![Kurva ROC Logistic Regression](assets/logistic_roc_curve.png)

### Kurva Precision-Recall Logistic Regression

![Kurva precision-recall Logistic Regression](assets/logistic_precision_recall_curve.png)

### Heatmap Benchmark

![Heatmap benchmark empat model dan empat strategi](assets/benchmark.png)

### PR-AUC Benchmark

![Perbandingan PR-AUC benchmark](assets/ibenchmark_PR-AUC.png)

</details>

## Kesimpulan

Logistic Regression cukup untuk tujuan demonstrasi aljabar linier, tetapi belum cukup kuat sebagai sistem prediksi risiko dropout yang andal pada dataset ini. Accuracy tinggi pada strategi `Original` terutama berasal dari dominasi kelas `No Dropout`, bukan dari kemampuan mendeteksi siswa berisiko.

`Class Weight` dan `SMOTENC` mengubah sensitivitas model terhadap kelas minoritas, tetapi tidak menciptakan informasi prediktif baru. Model non-linear dapat menjadi pengembangan lanjutan, disertai feature engineering, tuning threshold, dan evaluasi data tambahan.

## Cara Menjalankan Notebook

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install notebook
.venv/bin/jupyter notebook notebooks/dropout_model_training_demo.ipynb
```
