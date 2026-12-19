# MNIST dengan ViT-Tiny

Model default memakai 12 blok, 3 head per blok, lebar 192, MLP 768 dan
patch 4 x 4. Urutan 55 token terdiri dari waktu, kelas, 4 register dan
49 patch. Setiap blok menerima token waktu dan kelas asli melalui
concatenation. Setelah self-attention dan MLP, hanya 4 register dan 49 patch
yang diteruskan. Embedding waktu dan kelas dilatih melalui semua blok.
Checkpoint tiny lama dengan condition_gain dikenali sebagai residual
saat dimuat. Mulai training baru untuk menguji injeksi token ini.

## Training

Jalankan dari folder proyek dengan uv, Python 3.12 dan driver CUDA 13.4.
Hasil default berada di runs/tiny/<metode>. Gunakan --device cpu untuk CPU.

~~~powershell
uv run --locked train.py --device cuda --method all --smoke
uv run --locked train.py --device cuda --method all --batch 1028 --micro 32 --epochs 50 --all-steps
uv run --locked train.py --device cuda --method all --sample --all-steps
uv run --locked compare.py --out runs/tiny --epoch 50
~~~

Pilih --method two, one atau ddpm untuk satu model. --quick menjalankan
tiga batch MNIST. Jika memori terbatas, kecilkan --micro. Untuk melanjutkan,
tambahkan --resume pada perintah training dengan target epoch total.
Simpan eksperimen baru di folder terpisah dengan --out.

Checkpoint menyimpan arsitektur. Saat --resume atau --sample, checkpoint
lama tanpa metadata arsitektur dimuat sebagai legacy (8 blok, 6 head).
Untuk menjalankan model lama gunakan --sample --out runs --method two.
Gunakan --arch legacy --out runs/baseline untuk training baru model lama.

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

runs/tiny/<metode>/ berisi last.pt, loss.csv, sampel EMA dan lintasan empat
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
