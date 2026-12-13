Klasifikasi Kelayakan Air Sumur Permukiman Kendari dan Rekomendasi Pengolahan Sederhana

Proyek UAS Kecerdasan Buatan (EEA63032), Universitas Halu Oleo. Penulis: Nur Aisyah (NIM E1E125061) · nuraisyahfikar01@gmail.com Dosen: Rizal Adi Saputra, S.T., M.Kom.

Demo aplikasi: [https://air-sumur-kendari-kb.streamlit.app](https://air-sumur-kendari-kb.streamlit.app/)
Repositori: https://github.com/nuraisyahfikar01-oss/uas-kb-air-sumur-kendari
Ringkasan

Sistem skrining awal kelayakan air sumur yang menggabungkan dua komponen:

Machine learning: LightGBM dan Ridge Classifier dibandingkan pada dataset publik kelayakan air (pembagian data latih/uji 80:20, validasi silang 5-lipat, confusion matrix, presisi, recall, F1).
AI klasik: mesin forward chaining + certainty factor (CF) dengan 8 aturan IF–THEN. Mesin ini menerima prediksi model sebagai salah satu fakta, bersama parameter lapangan (pH, kekeruhan, kesadahan, besi, koliform, E. coli), lalu menghasilkan rekomendasi pengolahan sederhana beserta nilai CF.

Aplikasi dibuat dengan Streamlit. Hasil sistem adalah skrining awal dan tidak menggantikan uji laboratorium.

Struktur Folder
Berkas / folder	Isi
app.py	Aplikasi Streamlit (simulasi, evaluasi model, etika dan data)
fc_cf_engine.py	Mesin forward chaining dan certainty factor (8 aturan)
train_model.py	Melatih LightGBM dan Ridge Classifier, menyimpan model dan metrik
artifacts/	Hasil pelatihan: lgbm_model.joblib, ridge_model.joblib, metrics.json
Data/	Dataset latih water_potability.csv (lihat bagian Sumber Data)
requirements.txt	Daftar library
Cara Menjalankan

Di Windows, jika perintah python atau streamlit tidak dikenali, gunakan py dan py -m.

bash
pip install -r requirements.txt
python train_model.py          # membuat folder artifacts/
python -m streamlit run app.py # membuka aplikasi di browser

Versi library yang dipakai saat pelatihan dan pengujian: Python 3.14, scikit-learn==1.10.0, lightgbm==4.7.0, numpy==2.4.4, pandas==3.1.2, joblib==1.6.0, streamlit==1.68.0. Berkas model .joblib dibuat dengan versi ini, sehingga model sebaiknya dilatih ulang (python train_model.py) bila versi scikit-learn berbeda.

train_model.py membaca Data/water_potability.csv. Pastikan berkas itu ada dan penulisan nama foldernya sama persis (di Linux huruf besar dan kecil dibedakan).

Sumber Data
Data	Peran	Sumber
Dataset Water Potability (9 fitur, label potability) dari Hugging Face (kheejay88/water_potability). Lisensi: MIT
Lima sumur bor Kelurahan Wowawanggu, Kendari	Studi kasus (data sekunder, bukan pengukuran sendiri)	Izzah, A. (2018). Pemetaan air sumur bor berdasarkan standar kualitas air minum pada masyarakat Kelurahan Wowawanggu Kecamatan Kadia Kota Kendari. Jurnal Penelitian Pendidikan Geografi, 4(2), 61–76.

Catatan penting tentang data Kendari:

Izzah (2018) hanya mengukur pH, kesadahan, TDS, kekeruhan, besi, seng, E. coli, dan koliform. Lima fitur model lainnya (chloramines, sulfate, conductivity, organic carbon, trihalomethanes) tidak diukur dan diisi nilai tetap yang sama untuk semua sumur.
Nilai TDS pada sumber (8,39–8,52 mg/L) lebih kecil daripada kesadahan sumur yang sama dan berbeda skala dari data latih, sehingga tidak konsisten.
Sumur dilabeli Sumur 1–5 tanpa RT/RW maupun koordinat, sesuai UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi.
Hasil Utama

Hasil dari artifacts/metrics.json:

Model	Data	Akurasi	Presisi	Recall	F1
LightGBM	CV 5-lipat	0,664	0,601	0,415	0,489
LightGBM	Uji	0,665	0,615	0,375	0,466
Ridge Classifier	CV 5-lipat	0,610	0,000	0,000	0,000
Ridge Classifier	Uji	0,610	0,000	0,000	0,000

Confusion matrix data uji ([[TN, FP], [FN, TP]]): LightGBM [[340, 60], [160, 96]], Ridge Classifier [[400, 0], [256, 0]].

Ridge Classifier memprediksi semua sampel sebagai tidak layak. Akurasinya hanya sama dengan proporsi kelas mayoritas, sehingga model ini belum berfungsi (peringatan Precision is ill-defined muncul saat pelatihan). Penyebabnya belum diuji lebih lanjut (misalnya dengan class_weight, penyetelan alpha, atau resampling).

Studi kasus lima sumur bor Kendari

Kelima sumur tidak memenuhi baku mutu (besi 1,306–1,816 mg/L, batas 0,3 mg/L; koliform dan E. coli melebihi nol).

LightGBM memprediksi Sumur 1, 3, dan 4 sebagai layak (tiga dari lima keliru).
Ridge Classifier memprediksi semua sumur tidak layak, tetapi hanya karena model itu memprediksi kelas yang sama untuk semua masukan.
Aturan FC–CF R6 (besi) dan R7 (koliform/E. coli) menyala pada kelima sumur tanpa bergantung pada model. R2 (pH < 6,5) menyala pada Sumur 4.
Karena hanya 5 sumur dan semuanya satu kelas, hasil ini hanya ilustrasi, bukan bukti akurasi.

Masukan untuk mereproduksi studi kasus. Aplikasi tidak menyediakan pilihan sumur tertentu agar dapat dipakai untuk sumur mana pun. Untuk mengulang studi kasus, isi kolom aplikasi dengan nilai berikut (sumber: Izzah, 2018):

Sumur	pH	Hardness	Solids/TDS	Turbidity	Fe	Koliform	E. coli
1	7,0	93,81	8,39	3,2	1,306	55,33	0,79
2	7,0	159,48	8,52	3,7	1,746	65,35	1,37
3	7,0	113,42	8,49	3,4	1,371	49,69	1,09
4	6,0	90,36	8,48	3,3	1,482	42,33	0,98
5	7,0	146,51	8,52	3,9	1,816	96,42	1,28

Lima fitur yang tidak diukur Izzah diisi nilai tetap yang sama untuk semua sumur: Chloramines 7,13; Sulfate 333,07; Conductivity 421,88; Organic carbon 14,22; Trihalomethanes 66,62.

Delapan Aturan FC–CF
ID	Kondisi (IF)	Kesimpulan (THEN)	CF
R1	Prediksi model = tidak layak	Berisiko tidak layak; periksa lanjut	0,75
R2	pH < 6,5	Media penetral pH (kalsit)	0,80
R3	pH > 8,5	Filtrasi karbon aktif	0,70
R4	Kekeruhan > 5 NTU	Pengendapan dan filtrasi pasir	0,85
R5	Kesadahan > 250 mg/L	Pelunak air (resin penukar ion)	0,72
R6	Besi > 0,3 mg/L	Aerasi dan filtrasi pasir mangan	0,88
R7	Koliform > 0 atau E. coli > 0	Perebusan atau disinfeksi	0,92
R8	Prediksi layak dan semua parameter aman	Layak dengan kehati-hatian	0,78

Nilai CF ditetapkan penulis secara heuristik dan belum divalidasi pakar. CF dari beberapa aturan pada topik yang sama digabung dengan CF = CF1 + CF2 × (1 − CF1). Ambang parameter mengikuti Permenkes 492/2010; ambang kesadahan 250 mg/L pada R5 ditetapkan penulis sebagai pemicu pelunakan.

Etika, Privasi, dan SDGs
Bias: dataset latih tidak berasal dari Kendari, kelasnya tidak seimbang, dan tidak memuat parameter mikrobiologi maupun logam berat. Data lapangan hanya 5 sumur dari satu kelurahan.
Privasi: tidak ada data pribadi. Lokasi rinci sumur tidak dicantumkan.
Risiko salah prediksi: pada data uji, 60 dari 400 air tidak layak diprediksi layak oleh LightGBM. Hasil sistem tidak boleh dijadikan satu-satunya dasar untuk meminum air.
SDGs: mendukung SDG 6 (air bersih dan sanitasi layak), target 6.1.
Keterbatasan
Hanya lima sumur bor dari satu kelurahan, dengan data terbit tahun 2018.
Lima dari sembilan fitur model diisi nilai tetap, dan nilai TDS pada sumber tidak konsisten.
Ridge Classifier belum berfungsi dan kinerja LightGBM tergolong sedang.
Nilai CF belum divalidasi pakar, dan mesin aturan belum mengeluarkan label akhir layak atau tidak layak secara eksplisit.
Permenkes 492/2010 telah diganti oleh Permenkes 2/2023, sehingga ambang pada aturan perlu diperbarui.
Pernyataan Penggunaan AI

Lengkapi bagian ini sesuai yang benar-benar Anda lakukan. Panduan mewajibkan tiga hal: alat, bagian yang dibantu, dan cara memeriksa hasilnya.

Alat yang dipakai: Claude (Anthropic), Gemini dan ChatGPT
Bagian yang dibantu: Penelusuran dan pencarian jurnal rujukan, pembuatan diagram arsitektur, pembuatan dan perbaikan kode.
Cara memeriksa hasil:
Menjalankan aplikasi pada lima sumur Kendari dan mencocokkan prediksi serta aturan yang menyala.
Membuka setiap rujukan dan memastikan artikelnya ada dan isinya sesuai.
Membaca dan memahami kode fc_cf_engine.py dan train_model.py sehingga dapat menjelaskan serta mengubahnya.
