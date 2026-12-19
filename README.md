# MNIST dengan RegisterViT

Jalankan dari folder proyek menggunakan uv dan Python 3.12. Instalasi
pertama memerlukan internet. Pilih satu dari dua skrip di bawah.

## Training umum

Perangkat dipilih otomatis. Gunakan --device cpu atau --device dml
untuk memilih secara manual. Batch 8, microbatch 2, hasil di runs/.

~~~powershell
uv run --locked train.py --method all --quick
uv run --locked train.py --method all --epochs 50 --all-steps
uv run --locked train.py --method all --sample --all-steps
uv run --locked compare.py --epoch 50
~~~

## Training CUDA 13.4

Gunakan driver NVIDIA yang mendukung CUDA 13.4. uv membaca dependensi
dari train_cuda134.py dan lockfile tersendiri. Gunakan uv run agar paket
CUDA terpisah dari lingkungan DirectML. Batch 64, microbatch 32, FP32,
AdamW fused, hasil di runs/rtx/. Jika memori kurang gunakan --micro 16.

~~~powershell
uv run --locked train_cuda134.py --method all --smoke
uv run --locked train_cuda134.py --method all --quick
uv run --locked train_cuda134.py --method all --epochs 50
uv run --locked train_cuda134.py --method all --sample
uv run --no-project --with pillow compare.py --out runs/rtx --epoch 50
~~~

--smoke menguji data sintetis. --quick melatih tiga batch MNIST tanpa
menyimpan bobot. --method all menjalankan metode secara bergiliran.
Pilih --method two, one atau ddpm untuk satu eksperimen. Untuk melanjutkan
tambahkan --resume --epochs 50 dengan konfigurasi yang sama. Angka 50
adalah target epoch total. Untuk eksperimen baru gunakan --out yang berbeda.
CUDA menghasilkan 2 sampai 5 langkah secara default. Untuk satu jumlah
langkah gunakan --no-all-steps --steps 3. Tambahkan --digit 7 pada perintah
sampling dan perbandingan untuk satu kelas.

Model memakai 49 patch, 4 register, 1 token waktu dan 1 token kelas. Semua token
berubah di setiap blok. Backbone berukuran 192 dimensi, 8 blok, 6 head.

## Eksperimen

- two (default, opsi C). Input pada t=1 berupa z independen dari epsilon.
  Target boundary adalah a(tb) x0 + b(tb) epsilon. Saat sampling, tambahkan
  b(tb) kali noise baru ke prediksi mean boundary seperti desain awal.
- one. Input awal memakai epsilon yang juga dipakai untuk target boundary dan
  xt. Saat sampling prediksi boundary langsung digunakan tanpa noise tambahan.
  Tahap posterior berikutnya tetap stokastik untuk kedua varian.
- ddpm. Prediksi epsilon saja pada rentang (0, 0.999]. Batas atas menghindari
  pembagian dengan nol saat merekonstruksi x0.

a(t) = cos(pi t/2), b(t) = sin(pi t/2). Untuk two dan one, tb = 0.75,
loss = 0.25 MSE boundary + MSE epsilon. Keduanya dapat diatur lewat --tb
dan --weight. Ketiga sampler menggunakan posterior DDPM pada grid waktu
linear dengan prediksi x0 dibatasi ke [-1,1]. Ini perubahan dari sampler lama.
NFE adalah jumlah evaluasi jaringan per gambar. Untuk NFE K, two dan one
menggunakan 1 evaluasi boundary dan K-1 evaluasi epsilon. DDPM menggunakan K
evaluasi epsilon. Tidak ada evaluasi tambahan untuk guidance.

## Membaca hasil

runs/<metode>/ berisi last.pt, loss.csv, sampel EMA dan lintasan empat
contoh pertama. Untuk satu digit tambahkan --digit 7 pada perintah sample
dan compare. Gunakan seed, microbatch, epoch dan digit yang sama. Tanpa
--digit setiap baris pada satu panel memuat empat contoh kelas 0 sampai 9
secara berurutan. Pada lembar perbandingan, kolom menunjukkan metode dan
baris panel menunjukkan NFE 2 hingga 5.

Bandingkan keterbacaan digit, kesesuaian kelas dan variasi dalam kelas
pada beberapa seed. Total loss tidak sebanding langsung antarobjektif.
Jumlah data dan update sama, tetapi metode boundary memproses dua input
per gambar saat training. Pada two, solusi MSE ideal untuk tahap awal
adalah rata-rata bersyarat kelas. Pada one, komponen noise dapat disalin.
Perbedaan sampling boundary juga memengaruhi hasil perbandingan.

Arsip percobaan sebelumnya dan kode aslinya berada di runs/legacy/.
