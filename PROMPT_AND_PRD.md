# AIR65 Python FPV Simulator & Reinforcement Learning

**Dokumen:** Project Brief, Product Requirements Document (PRD), Technical Architecture, Dataset Reference, dan Prompt Implementasi  
**Versi:** 0.2-draft  
**Tanggal riset:** 6 Desember 2026 (revisi validasi konsep: 7 Desember 2026)  
**Platform acuan:** BETAFPV Air65 II — baseline awal Champion  
**Bahasa implementasi proyek:** Python 3  
**Status:** Spesifikasi awal, sudah melalui satu putaran validasi konsep (timing, propulsion mapping, action space, status data); beberapa parameter fisik masih menunggu pengukuran langsung

---

## 0. Ringkasan Eksekutif

Bangun sebuah **simulator engineering FPV whoop berbasis Python** untuk BETAFPV Air65 II. Simulator ini bukan game. Tujuan utamanya adalah menyediakan model dinamika penerbangan yang dapat diuji dan dikalibrasi, sistem kontrol rate/PID bergaya Betaflight yang ditulis ulang dalam Python, visualisasi 3D, sensor virtual, dan environment Reinforcement Learning (RL).

Tujuan jangka panjangnya adalah melatih agent RL untuk menerbangkan drone FPV secara autonomous, mulai dari tugas kontrol dasar hingga navigasi berbasis kamera FPV dan melewati racing gate.

### Keputusan arsitektur utama

1. Seluruh source code aplikasi yang dikembangkan sendiri harus Python.
2. Seluruh modul berada dalam satu root project/folder dan dijalankan sebagai satu aplikasi Python.
3. Tidak boleh ada simulator eksternal atau firmware eksternal yang harus dijalankan: tidak menggunakan Gazebo, AirSim, Isaac Sim, Unity, Unreal, Betaflight SITL, PX4 SITL, atau service simulator lain.
4. Flight controller dibuat sendiri dalam Python dengan perilaku dan parameter yang **terinspirasi Betaflight**. Ini **bukan firmware Betaflight asli** dan tidak boleh dipasarkan atau disebut sebagai implementasi Betaflight yang bit-exact.
5. Physics engine menggunakan custom 6-DOF rigid-body model; data bench thrust resmi BETAFPV menjadi sumber utama untuk model propulsion awal.
6. Panda3D digunakan melalui Python API untuk 3D rendering. Mesh Air65 dapat dibuat secara procedural dengan Python; Blender bukan dependency wajib.
7. Gymnasium + PyTorch + Stable-Baselines3 menjadi pipeline awal RL. PPO adalah algoritma baseline pertama.
8. Training harus bisa berjalan **headless** tanpa renderer agar simulasi dapat dipercepat dan dijalankan paralel.

### Definisi “full Python” dalam dokumen ini

“Full Python” berarti seluruh logika, source code proyek, physics, controller, environment, training, rendering orchestration, sensor, konfigurasi, dan logging ditulis/diakses melalui Python dan dikelola dalam satu project. Dependency boleh dipasang sebagai package Python melalui `pip`.

Beberapa package seperti NumPy, SciPy, PyTorch, dan Panda3D menggunakan native compiled components di belakang Python API. Jika requirement diartikan sebagai **tidak boleh ada satu pun native binary di seluruh dependency**, maka performa deep learning dan real-time 3D rendering yang memadai tidak realistis. Requirement proyek ini adalah **tidak menjalankan aplikasi/executable simulator atau firmware eksternal**, bukan melarang wheel/library native yang terbungkus API Python.

---

# PART A — PROJECT BRIEF

## 1. Latar Belakang

Pengembangan ini berangkat dari kebutuhan membuat simulasi drone FPV yang dapat:

- Merepresentasikan karakteristik fisik drone nyata berdasarkan spesifikasi hardware.
- Menghitung gaya dorong dan torsi motor berdasarkan data pengujian, bukan hanya nilai KV.
- Memodelkan respons motor, propeller, ESC, baterai, dan rigid body.
- Menjalankan flight controller rate-mode/PID bergaya Betaflight di dalam Python.
- Menghasilkan data sensor virtual untuk controller dan agent RL.
- Menampilkan drone dan lingkungan dalam visualisasi 3D.
- Menyediakan interface RL yang reproducible.
- Digunakan untuk penelitian sim-to-real setelah divalidasi terhadap drone fisik.

## 2. Visi Produk

Membuat satu project Python yang dapat memuat profil beberapa konfigurasi FPV, menjalankan simulasi fisik drone, menjalankan flight controller Python, melatih agent RL, dan memvisualisasikan hasil penerbangan tanpa membutuhkan aplikasi simulator eksternal.

## 3. Sasaran Utama

### Sasaran tahap awal

- Air65 II Champion dapat dimodelkan dengan dataset thrust resmi motor BETAFPV.
- Keadaan rigid-body: posisi, kecepatan, orientasi, dan angular velocity dapat dihitung dengan integrasi numerik.
- Empat motor menghasilkan thrust sesuai command dan kurva propulsion yang tersedia.
- Python rate controller mengubah RC-like input menjadi output motor.
- Model sensor virtual menghasilkan gyro dan accelerometer dengan sampling, bias, dan noise yang dapat dikonfigurasi.
- Environment Gymnasium bisa di-reset dan di-step secara deterministik berdasarkan seed.
- Simulator tetap berfungsi ketika rendering 3D dimatikan.

### Sasaran jangka panjang

- Simulasi Champion, Racing, dan Freestyle.
- Model FPV camera dan visual observation.
- PPO/SAC training.
- Racing gate navigation, trajectory following, dan autonomous FPV flight.
- Calibration terhadap Blackbox log, thrust stand, dan pengukuran drone fisik.
- Kajian deployment policy ke hardware dilakukan sebagai fase terpisah setelah validasi dan keselamatan.

## 4. Target Pengguna

- Pengembang flight controller dan UAV.
- Peneliti Reinforcement Learning dan robotics.
- Pengembang model dinamika dan simulasi fisika.
- Penguji respons kontrol FPV.

## 5. Prinsip Desain

1. **Measurement-first:** parameter terukur tidak boleh diganti dengan perkiraan tanpa label.
2. **Source traceability:** setiap parameter harus memiliki status sumber dan provenance.
3. **Physics/control separation:** physics engine tidak boleh mencampurkan perhitungan PID atau reward.
4. **Renderer independence:** physics dan RL berjalan tanpa renderer.
5. **Reproducibility:** konfigurasi, seed, versi dependency, dan data pengujian direkam.
6. **Unit consistency:** seluruh core physics memakai SI units.
7. **Progressive fidelity:** mulai dari static thrust dan rigid body; tambahkan fenomena kompleks setelah model dasar tervalidasi.
8. **No false equivalence:** Python controller bergaya Betaflight tidak boleh diklaim sama persis dengan firmware Betaflight.

---

# PART B — HARDWARE REFERENCE & SOURCE DATA

## 6. Platform Acuan: BETAFPV Air65 II

Air65 II tersedia dalam tiga varian propulsion. Semua memakai wheelbase 65 mm dan Matrix 1S 5IN1 II FC, tetapi motor, propeller, frame, massa, dan karakteristik thrust berbeda.

| Parameter | Champion | Racing | Freestyle |
|---|---:|---:|---:|
| Berat drone yang dicantumkan BETAFPV | 16.6 g | 17.7 g | 17.8 g |
| Wheelbase | 65 mm | 65 mm | 65 mm |
| Motor | 0702 36,000 KV | 0702 30,000 KV | 0702 25,000 KV |
| Propeller bawaan | GF 1207 3-blade | GF 1207 3-blade | GF 1219S 3-blade |
| Frame | Air65 Champion Frame | Air65 II Frame | Air65 II Frame |
| FC | Matrix 1S 5IN1 II | Matrix 1S 5IN1 II | Matrix 1S 5IN1 II |
| RX | Serial ELRS 2.4 GHz onboard | Serial ELRS 2.4 GHz onboard | Serial ELRS 2.4 GHz onboard |
| Camera | C03 | C03 | C03 |
| VTX | 5.8 GHz, 25–400 mW | 5.8 GHz, 25–400 mW | 5.8 GHz, 25–400 mW |
| Battery connector | BT2.0 | BT2.0 | BT2.0 |
| Battery disarankan | LAVA II 1S 280/320 mAh | LAVA II 1S 280/320 mAh | LAVA II 1S 280/320 mAh |

**Sumber utama:** [Air65 II official product page](https://betafpv.com/collections/air-series/products/air65-ii-brushless-whoop-quadcopter)

### Baseline versi pertama

Gunakan **Air65 II Champion** sebagai baseline untuk model propulsion awal karena:

- Propeller bawaan Champion adalah GF1207 3-blade.
- Tabel motor BETAFPV mengukur Champion 0702 menggunakan GF1207 3-blade.
- BETAFPV mencantumkan thrust-to-weight ratio 6.3:1 untuk Champion.
- Kombinasi mass, battery, motor, propeller, frame, dan konfigurasi controller memiliki sumber resmi yang dapat ditelusuri.

Racing dan Freestyle tetap harus didukung oleh schema configuration, tetapi jangan menganggap parameter propulsion Champion berlaku untuk keduanya.

## 7. Data Motor 0702 Brushless Motors (2026)

### 7.1 Spesifikasi pabrikan

| Parameter | Champion | Racing | Freestyle |
|---|---:|---:|---:|
| KV | 36,000 | 30,000 | 25,000 |
| Maximum power yang dicantumkan | 27.53 W | 23.30 W | 15.01 W |
| Maximum current yang dicantumkan | 7.17 A | 6.03 A | 3.86 A |
| Rated voltage | 4.2 V (1S) | 4.2 V (1S) | 4.2 V (1S) |
| Bearing | Dual ball bearing | Brass bushing | Brass bushing |
| Stator lamination/core | 0.10 mm | 0.10 mm | 0.10 mm |
| Shaft diameter | 1.0 mm | 1.0 mm | 1.0 mm |
| Shaft length | 3.4 mm | 3.4 mm | 3.4 mm |
| Wire | 30 AWG, 35 mm | 30 AWG, 35 mm | 30 AWG, 35 mm |
| Connector | JST1.25 3-pin | JST1.25 3-pin | JST1.25 3-pin |
| Mounting | 3 × M1.4, bolt-circle Ø6.6 mm | sama | sama |

Vendor product table menampilkan bobot 1.59 g dan 1.50 g untuk versi motor, tetapi layout tabel tidak sepenuhnya eksplisit untuk ketiga varian. Jangan menetapkan massa motor per varian secara final hanya dari pembacaan layout ini. Gunakan penimbangan komponen fisik atau konfirmasi vendor.

**Sumber:** [BETAFPV 0702 Brushless Motors (2026)](https://betafpv.com/products/0702-brushless-motors-2026)

### 7.2 Data bench resmi — Champion 0702 36,000 KV

Propeller uji yang tertera pada grafik: **GF 1207 3-blade**. Satuan thrust pada grafik adalah gram-force (gf).

| Bench throttle | Voltage (V) | Current (A) | Thrust (gf) | Efficiency (gf/W) | Input power (W) | RPM |
|---:|---:|---:|---:|---:|---:|---:|
| 20% | 3.92 | 0.74 | 2.0 | 0.69 | 2.90 | 5,602 |
| 30% | 3.92 | 1.15 | 6.4 | 1.42 | 4.51 | 25,866 |
| 40% | 3.91 | 1.93 | 11.0 | 1.46 | 7.54 | 33,792 |
| 50% | 3.90 | 2.75 | 15.7 | 1.46 | 10.72 | 40,248 |
| 60% | 3.89 | 3.48 | 20.6 | 1.52 | 13.53 | 45,775 |
| 70% | 3.88 | 4.24 | 25.5 | 1.55 | 16.43 | 51,074 |
| 80% | 3.87 | 5.13 | 30.5 | 1.54 | 19.83 | 55,825 |
| 90% | 3.85 | 6.03 | 34.8 | 1.50 | 23.21 | 59,947 |
| 100% | 3.84 | 7.17 | 39.3 | 1.43 | 27.53 | 63,597 |

### 7.3 Data bench resmi — Racing 0702 30,000 KV

Propeller uji: **GF 1207 3-blade**; ini cocok dengan propeller bawaan Racing.

| Bench throttle | Voltage (V) | Current (A) | Thrust (gf) | Efficiency (gf/W) | Input power (W) | RPM |
|---:|---:|---:|---:|---:|---:|---:|
| 20% | 3.93 | 0.42 | 1.8 | 1.09 | 1.65 | 14,757 |
| 30% | 3.92 | 1.01 | 5.1 | 1.28 | 3.97 | 23,541 |
| 40% | 3.91 | 1.71 | 9.3 | 1.39 | 6.69 | 31,298 |
| 50% | 3.90 | 2.39 | 13.5 | 1.45 | 9.32 | 37,570 |
| 60% | 3.89 | 3.01 | 17.9 | 1.53 | 11.70 | 43,046 |
| 70% | 3.89 | 3.62 | 22.0 | 1.56 | 14.07 | 47,557 |
| 80% | 3.88 | 4.35 | 26.8 | 1.59 | 16.85 | 52,514 |
| 90% | 3.88 | 5.07 | 31.3 | 1.60 | 19.60 | 56,887 |
| 100% | 3.86 | 6.03 | 35.7 | 1.54 | 23.23 | 60,394 |

### 7.4 Data bench resmi — Freestyle 0702 25,000 KV

**PENTING:** grafik bench motor menguji Freestyle 0702 menggunakan **GF 1207 3-blade**, sedangkan Air65 II Freestyle menggunakan **GF 1219S 3-blade**. Tabel ini adalah data motor dengan propeller uji GF1207, bukan kurva final motor + propeller bawaan Freestyle.

| Bench throttle | Voltage (V) | Current (A) | Thrust (gf) | Efficiency (gf/W) | Input power (W) | RPM |
|---:|---:|---:|---:|---:|---:|---:|
| 20% | 3.93 | 0.21 | 1.1 | 1.36 | 0.81 | 12,534 |
| 30% | 3.93 | 0.57 | 3.5 | 1.57 | 2.23 | 20,705 |
| 40% | 3.92 | 0.97 | 6.5 | 1.70 | 3.82 | 27,855 |
| 50% | 3.92 | 1.43 | 10.4 | 1.86 | 5.58 | 33,787 |
| 60% | 3.91 | 1.84 | 14.3 | 1.98 | 7.21 | 38,905 |
| 70% | 3.91 | 2.24 | 17.7 | 2.02 | 8.76 | 43,233 |
| 80% | 3.90 | 2.68 | 21.4 | 2.05 | 10.45 | 47,380 |
| 90% | 3.89 | 3.19 | 25.2 | 2.03 | 12.40 | 51,113 |
| 100% | 3.88 | 3.86 | 28.8 | 1.92 | 15.01 | 54,755 |

**Sumber data mentah ketiga tabel:** [gambar Load Performance resmi BETAFPV](https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827). Grafik juga menampilkan outline drawing motor dan catatan “the above data represents the test samples only”.

### 7.5 Interpretasi wajib untuk dataset motor

- Angka `bench_throttle_pct` adalah throttle pada test stand pabrikan. Angka itu **bukan** pemetaan yang sudah divalidasi ke RC throttle, DShot command, ESC duty cycle, atau normalized motor output simulator.
- Tegangan pada tabel adalah tegangan terukur saat pengujian berbeban, sekitar 3.84–3.93 V. Jangan menganggap pengujian dilakukan pada tegangan konstan 4.20 V.
- Thrust pada tabel adalah static thrust satu motor pada test stand. Jangan menganggap total thrust empat motor yang dipasang pada frame identik dengan empat kali static thrust individual dalam semua kondisi.
- Gunakan lookup table sebagai representasi primer data bench. Persamaan pendekatan hanya untuk interpolasi/dynamics yang membutuhkan model kontinu.
- Jangan extrapolate di luar domain data tanpa menambahkan status `estimated` dan menguji sensitivitas hasil.
- Data Freestyle dengan GF1207 tidak boleh digunakan untuk mengklaim karakteristik GF1219S.

### 7.6 Estimasi koefisien thrust awal dari data bench

Dengan model pendekatan:

`T = kT * omega^2`

Konversi:

- `T_N = thrust_gf * 0.00980665`
- `omega_rad_s = RPM * 2*pi/60`

Linear least-squares melalui origin pada titik bench 30–100% menghasilkan perkiraan berikut:

| Motor / propeller uji | kT hasil fitting | Status |
|---|---:|---|
| Champion 36K + GF1207 | 8.7043e-9 N/(rad/s)^2 | Derived from vendor bench table |
| Racing 30K + GF1207 | 8.6825e-9 N/(rad/s)^2 | Derived from vendor bench table |
| Freestyle 25K + GF1207 | 8.5098e-9 N/(rad/s)^2 | Derived; propeller tidak sama dengan stock Freestyle |

Koefisien ini adalah **fit statik awal**, bukan konstanta resmi vendor dan bukan model lengkap yang valid untuk semua tegangan, suhu, inflow, atau kondisi pemasangan. Simpan juga data mentah; jangan menggantinya hanya dengan nilai `kT`.

### 7.7 Cross-check thrust-to-weight ratio Champion

BETAFPV mengiklankan Champion TWR 6.3:1. Menggunakan angka berikut:

- Air65 II Champion weight yang dicantumkan: 16.6 g.
- LAVA II 1S 320 mAh battery weight: 8.2 g.
- Static bench thrust Champion satu motor pada 100%: 39.3 gf.
- Empat motor: `4 × 39.3 = 157.2 gf`.
- Perkiraan mass dengan baterai 320 mAh: `16.6 + 8.2 = 24.8 g`.
- Perkiraan TWR: `157.2 / 24.8 = 6.3387:1`.

Hasil aritmetika ini konsisten dengan klaim vendor 6.3:1. Ini adalah **cross-check berbasis data komponen**, bukan pengukuran terpasang pada quadcopter. Konfirmasi aircraft mass dan AUW dengan timbangan sebelum menjadikan 24.8 g sebagai nilai final.

---

## 8. Propeller dan Frame

### 8.1 Propeller bawaan per versi

| Versi | Propeller bawaan | Blade | Catatan data |
|---|---|---:|---|
| Champion | Gemfan GF1207 3-blade | 3 | Dipakai pada bench chart Champion |
| Racing | Gemfan GF1207 3-blade | 3 | Dipakai pada bench chart Racing |
| Freestyle | Gemfan GF1219S 3-blade | 3 | Bench chart motor memakai GF1207, bukan GF1219S |

Jangan menyimpulkan thrust coefficient dari kode `1207` atau `1219S` saja. Diperlukan data propeller atau test stand yang sesuai. Diameter/pitch/geometry resmi yang belum terkonfirmasi harus ditandai belum diketahui, bukan ditebak berdasarkan nama produk.

### 8.2 Air65 Champion Frame

| Parameter | Nilai |
|---|---:|
| Material | PP |
| Frame mass | 2.20 g |
| Wheelbase | 65 mm |
| Maximum dimensions | 82.6 × 82.6 × 13.2 mm |
| Motor mounting | 3-M1.4, bolt circle Ø6.6 mm |
| FC mounting holes | 25.5 × 25.5 mm |
| Battery slot | 11.4 × 6.2 mm |
| Duct diameter | 33 mm |
| Duct height | 3.8 mm |
| Motor screw | M1.4 × 2 mm; gunakan panjang yang ditentukan vendor |

Sumber: [Air65 Champion Frame](https://betafpv.com/products/air65-champion-brushless-whoop-frame)

### 8.3 Air65 II Frame (Racing/Freestyle)

| Parameter | Nilai |
|---|---:|
| Material | PP |
| Frame mass | 2.65 g |
| Wheelbase | 65 mm |
| Maximum dimensions | 82.6 × 82.6 × 15.1 mm |
| Motor mounting | 3-M1.4, bolt circle Ø6.6 mm |
| FC mounting holes | 25.5 × 25.5 mm |
| Battery slot | 11.4 × 6.2 mm |
| Duct diameter | 33 mm |
| Duct height | 3.8 mm |
| Motor screw | M1.4 × 3 mm |

Sumber: [Air65 II Frame](https://betafpv.com/products/air65-ii-brushless-whoop-frame)

BETAFPV mengklaim perubahan geometri Air65 II Frame dapat menaikkan thrust sebesar 5% dibanding frame Air65 generasi sebelumnya. Jangan menerapkan “+5%” secara otomatis pada thrust chart motor yang sudah diuji dengan konfigurasi tertentu. Validasi dulu apakah pembanding, propeller, dan setup pengujian sama.

---

## 9. Battery Reference

Baseline battery: **BETAFPV LAVA II 1S 320 mAh 95C**.

| Parameter | Nilai vendor |
|---|---:|
| Chemistry | LiHV |
| Cell count | 1S |
| Capacity | 320 mAh |
| Weight | 8.2 g |
| Dimensions | 64 × 10 × 6 mm |
| Energy | 1.22 Wh |
| Maximum voltage | 4.35 V |
| Storage voltage | 3.85 V |
| C-rating | 95C |
| Connector | BT2.0 |

Sumber: [BETAFPV LAVA II 1S Battery](https://betafpv.com/collections/batteries/products/lava-ii-1s-battery)

### Batas pemodelan battery

Informasi vendor di atas belum cukup untuk membangun model baterai akurat. Hal-hal yang masih dibutuhkan:

- Open-circuit voltage vs state of charge.
- Internal resistance vs state of charge dan suhu.
- Dynamic voltage sag / polarization response.
- Capacity behavior under high discharge rate.
- Temperature behavior.
- Low-voltage cutoff / voltage-warning behavior yang dipakai pada konfigurasi target.

95C × 0.320 Ah = 30.4 A adalah hasil aritmetika nominal rating C. **Jangan memperlakukan angka itu sebagai arus kontinu terukur atau batas current yang pasti aman.** Perlu verifikasi spesifikasi baterai dan pengujian.

Implementasi awal boleh menggunakan model Thevenin sederhana, tetapi parameter resistansi dan kurva OCV harus diberi status `estimated` sampai diukur.

---

## 10. Flight Controller / ESC Reference

Air65 II memakai Matrix 1S 5IN1 II.

| Parameter | Informasi pabrikan |
|---|---|
| MCU | STM32G473CEU6 (vendor page menulis STM32G473C EU6) |
| Gyro variants | ICM42688P, ICM42622, BMI270, LSM6DSK320X |
| Blackbox memory | 16 MB |
| Onboard sensors | Voltage dan current sensing |
| BEC | 5 V, max 3 A |
| UART | UART1, UART2 (VTX), UART3 (RX), UART4 |
| ESC input | 1S only |
| ESC rating | 12 A continuous, 18 A peak (detail interpretasi per-channel/per-board perlu konfirmasi) |
| ESC firmware | Bluejay BB51, build listed by BETAFPV: A_X_5_96KHz_V0.19.hex |
| Digital motor protocol | DShot300 / DShot600 |
| RX | Serial ELRS 2.4 GHz |
| VTX | 5.8 GHz, up to 400 mW |
| FC weight | 4.1 ± 0.1 g solder-free; 3.76 g solder-required pada listing FC |
| FC mounting | 26 mm × 26 mm pada listing FC; frame mounting holes 25.5 mm × 25.5 mm |

Sumber: [Matrix 1S 5IN1 II product page](https://betafpv.com/collections/brushless-flight-controller/products/matrix-1s-5in1-ii-brushless-flight-controller)

### Gyro revision wajib dicatat

Jangan hard-code satu karakteristik IMU untuk semua Air65 II. BETAFPV menyatakan ada beberapa varian gyro karena ketersediaan chip. Firmware/config yang cocok dapat bergantung pada gyro revision. Unit nyata harus diperiksa sebelum membandingkan data log atau karakteristik sensor.

Sumber: [BETAFPV Air65 II CLI and Firmware](https://support.betafpv.com/hc/en-us/articles/54654422544409-CLI-and-Firmware-for-Air65-II)

---

## 11. Betaflight Configuration sebagai Referensi Kontrol

Project **tidak akan menjalankan Betaflight firmware atau SITL**. CLI dump dari BETAFPV hanya menjadi sumber untuk mengacu pada parameter/filter/rates yang dipakai pada produk. Implementasi Python wajib diberi label `betaflight-inspired` dan mencatat bagian mana yang benar-benar direplikasi serta bagian mana yang merupakan simplifikasi.

### 11.1 Champion CLI reference

File resmi: [Air65 II Champion CLI — 2026.6.0, May 15 2026](https://support.betafpv.com/hc/article_attachments/58300183112217)

Parameter yang tampak pada file tersebut:

| Parameter | Nilai |
|---|---:|
| Firmware/header | Betaflight STM32G47X (G473) 2026.6.0-alpha, 15 May 2026 |
| Board name | BETAFPVG473_V2 |
| Profile name | GF 1207 |
| Gyro LPF2 static | 550 Hz |
| Dynamic notch count | 1 |
| Dynamic notch Q | 400 |
| Dynamic notch min/max | 120 / 400 Hz |
| DShot bidirectional | ON |
| Motor protocol | DSHOT300 |
| Motor poles | 12 |
| Board yaw alignment | -135° |
| Simplified gyro filter multiplier | 110 |
| Roll P/I/D/F | 33 / 57 / 21 / 40 |
| Pitch P/I/D/F | 35 / 59 / 23 / 42 |
| Yaw P/I/F | 33 / 57 / 40 |
| Anti-gravity gain | 60 |
| Throttle boost | 0 |
| Throttle mid / expo / hover | 28 / 35 / 22 |
| Roll / pitch / yaw super rate | 58 / 58 / 50 |
| TPA rate / breakpoint | 60 / 1180 |
| Dynamic idle min RPM | 30 |

Angka PID ini adalah nilai CLI firmware. Jangan menganggapnya sebagai gain SI langsung atau menyalin angka tanpa memahami scaling, loop time, filter, derivative, feedforward, dan motor output semantics yang dipakai Betaflight.

#### 11.1.1 Catatan tambahan: `pid_process_denom` dan loop rate (belum terkonfirmasi penuh)

Sebuah CLI diff pihak ketiga untuk Air65 II Champion (diposting ulang di forum intofpv, header firmware "Betaflight / STM32G47X (SG47) 4.5.3" — versi ini sedikit berbeda dari "2026.6.0-alpha" pada tabel di atas, kemungkinan revisi CLI yang berbeda) mencantumkan:

- `gyro_lpf1_static_hz = 0`
- `gyro_lpf2_static_hz = 550` (konsisten dengan tabel di atas)
- `gyro_lpf1_dyn_min_hz = 0`, `gyro_lpf1_dyn_max_hz = 550`
- `pid_process_denom = 2`

Dump tersebut **tidak** mencantumkan `looptime` atau `gyro_use_32khz`, sehingga gyro sample rate aktual tidak bisa dipastikan langsung dari situ. Dengan asumsi default Betaflight modern untuk ICM42688P (gyro ODR 8 kHz ketika `gyro_use_32khz` tidak diaktifkan), `pid_process_denom = 2` memberi estimasi PID loop **≈ 4 kHz**, dipakai sebagai nilai `derived+assumed` di Section 22.

**Batasan provenance:** sumber ini adalah mirror CLI diff dari forum komunitas (intofpv), bukan file resmi BETAFPV yang ditautkan di Section 11.1. Status data: `community_sourced, unverified_against_official_file`. Harus dikonfirmasi ulang terhadap file CLI resmi (link di atas) dan terhadap gyro revision aktual unit yang dipakai, sebelum diklaim sebagai nilai final.

### 11.2 Racing CLI reference

[Air65 II Racing CLI — 2026.6.0, May 20 2026](https://support.betafpv.com/hc/article_attachments/58300189265433)

### 11.3 Freestyle CLI reference

[Air65 II Freestyle CLI — 2026.6.0, May 15 2026](https://support.betafpv.com/hc/article_attachments/58300171193113)

### 11.4 Firmware compatibility warning

Halaman support menyebut bahwa beberapa varian gyro memerlukan firmware BETAFPV yang sesuai; pada sebagian chip, Betaflight official firmware belum kompatibel. Informasi ini penting sebagai bukti adanya perbedaan revision hardware, tetapi tidak mengubah arsitektur project ini karena project tidak menjalankan firmware tersebut.

---

# PART C — SYSTEM REQUIREMENTS

## 12. Functional Requirements

| ID | Requirement | Priority |
|---|---|---|
| FR-001 | Memuat profil vehicle dari YAML yang tervalidasi | MUST |
| FR-002 | Mendukung Air65 II Champion sebagai baseline | MUST |
| FR-003 | Menyediakan schema Racing dan Freestyle | MUST |
| FR-004 | Menggunakan SI unit di physics core | MUST |
| FR-005 | Memiliki static thrust lookup dari data bench | MUST |
| FR-006 | Menghitung translasi 3D dan rotasi 3D (6-DOF) | MUST |
| FR-007 | Memodelkan empat motor secara independen | MUST |
| FR-008 | Memiliki battery voltage/current/SOC model | SHOULD |
| FR-009 | Memiliki Python rate controller dan motor mixer | MUST |
| FR-010 | Memiliki virtual IMU dengan configurable noise/bias | MUST |
| FR-011 | Memiliki Gymnasium `reset()` dan `step()` | MUST |
| FR-012 | Memiliki deterministic seeding | MUST |
| FR-013 | Memiliki headless mode | MUST |
| FR-014 | Memiliki Panda3D visualization mode | SHOULD |
| FR-015 | Memiliki virtual FPV camera output | SHOULD |
| FR-016 | Menyimpan telemetry dan episode metrics | MUST |
| FR-017 | Mendukung PPO training baseline | MUST |
| FR-018 | Mendukung evaluasi policy tanpa training | MUST |
| FR-019 | Menyediakan provenance untuk parameter | MUST |
| FR-020 | Tidak membutuhkan external firmware/simulator process | MUST |

## 13. Non-Functional Requirements

- Reproducible run: konfigurasi dan random seed tersimpan.
- Clear separation of concerns: physics, controller, sensors, environment, visualization, RL.
- Unit tests untuk matematika inti.
- Type hints pada public API.
- Structured logging, bukan print tersebar.
- Parameter tidak diketahui tidak boleh diisi angka fiktif.
- Semua hasil training menyimpan snapshot konfigurasi.
- Renderer tidak boleh mengubah state fisika.
- RL environment harus lolos Gymnasium/SB3 environment checker sebelum training.
- Physics state harus dapat direkam dan diputar ulang.

## 14. Out of Scope untuk Versi Pertama

- Menjalankan Betaflight asli, Betaflight SITL, Bluejay, atau ELRS firmware.
- Bit-exact Betaflight emulation.
- Simulasi RF/ELRS packet-level.
- Simulasi sinyal video analog 5.8 GHz/VTX dan interferensi RF.
- Computational fluid dynamics (CFD) penuh.
- Propeller blade-resolved airflow / wake simulation.
- Accurate duct aerodynamics tanpa pengukuran atau CFD.
- Hardware-in-the-loop.
- Automatic deployment model ke FC STM32G473.
- Klaim bahwa policy RL aman diterbangkan pada drone fisik.

---

# PART D — TECHNICAL ARCHITECTURE

## 15. High-Level Architecture

```text
                   ┌──────────────────────────────┐
                   │ Reinforcement Learning Agent │
                   │ PyTorch + PPO (baseline)     │
                   └──────────────┬───────────────┘
                                  │ action
                                  ▼
                   ┌──────────────────────────────┐
                   │ Gymnasium Environment        │
                   │ observation / reward / done  │
                   └──────────────┬───────────────┘
                                  │ RC-like command
                                  ▼
                   ┌──────────────────────────────┐
                   │ Python Flight Controller    │
                   │ RC map → rates → PID → mixer│
                   └──────────────┬───────────────┘
                                  │ motor command[4]
                                  ▼
                   ┌──────────────────────────────┐
                   │ Propulsion Model            │
                   │ ESC approximation + motors  │
                   │ lookup / RPM / thrust       │
                   └──────────────┬───────────────┘
                                  │ force / torque
                                  ▼
                   ┌──────────────────────────────┐
                   │ 6-DOF Rigid Body Physics     │
                   │ position / velocity / quat  │
                   └──────────────┬───────────────┘
                                  │ physical state
                                  ▼
                   ┌──────────────────────────────┐
                   │ Sensor Simulation           │
                   │ IMU / camera / noise / bias │
                   └──────────────┬───────────────┘
                                  │ observations
                                  └───────────────► RL Environment

      Parallel consumer of physical state:
      Panda3D renderer + camera + HUD + recorder
```

## 16. Runtime Rules

- `main.py` owns application startup/shutdown and dependency wiring.
- `SimulationCore` is authoritative for physical state and simulation time.
- `FlightController` consumes sensor readings and RC commands, then outputs four motor commands.
- `PhysicsEngine` consumes motor/propulsion forces and updates rigid-body state.
- `SensorSuite` samples the physical state and produces imperfect observations.
- `Renderer` reads a snapshot of state; it must never write back to physics.
- `Air65GymEnv` orchestrates reset/step/reward and can run with renderer disabled.
- Training must be able to instantiate separate environment instances without sharing mutable simulator state.

## 17. Physics Model

### 17.1 State vector

At minimum:

- World position: `p_W = [x, y, z]` m.
- World velocity: `v_W = [vx, vy, vz]` m/s.
- Attitude: quaternion `q_WB = [w, x, y, z]`.
- Body angular velocity: `omega_B = [p, q, r]` rad/s.
- Battery state: SOC, terminal voltage, current, temperature proxy.
- Motor states: RPM and/or normalized rotor speed for each of four motors.

### 17.2 Rigid body dynamics

Implement a rigid-body model in SI units. With a clearly defined body frame and world frame:

- Translational acceleration is generated by transformed body forces plus gravity and environment forces.
- Rotational dynamics use the inertia tensor and cross-product term.
- Quaternion integration must be normalized and numerically stable.
- Use explicit motor positions and rotation directions from a motor layout configuration, not hard-coded mixer assumptions hidden in equations.

A representative equation form is:

`m * dv_W/dt = R_WB * F_B + m * g_W + F_environment`

`J * domega_B/dt = tau_B - omega_B × (J * omega_B)`

The sign convention must be unit-tested. The body/world axes and motor spin directions must be documented centrally.

### 17.3 Coordinate convention

Recommended internal convention:

- World: right-handed ENU (East, North, Up), Z up.
- Body: right-handed FLU (Forward, Left, Up).
- Attitude quaternion order in code and serialized logs: `[w, x, y, z]`.
- Angular rates: rad/s internally.
- Angles: rad internally; degrees only at user interface/log presentation.
- Panda3D view uses Z-up; align transform convention explicitly.

If later importing sensor/firmware conventions, conversions must occur at interfaces and must be tested. Never mix NED/ENU or FRD/FLU silently.

### 17.4 Propulsion model hierarchy

**Level 1 — data-driven static table (first implementation)**

- Interpolate `bench_throttle_pct → RPM, thrust, current, voltage` within measured data.
- Keep bench throttle as a separate input domain.
- Add explicit adapter from internal motor command to bench throttle only after calibration.
- Do not extrapolate beyond measured range silently.
- **Interim Phase 1 mapping (validated decision):** before real DShot/RPM calibration data exists, the adapter from normalized mixer output `motor_command ∈ [0, 1]` to `bench_throttle_pct ∈ [0, 100]` is a simple linear mapping (`bench_throttle_pct = motor_command * 100`). This mapping must carry status `estimated` in config/provenance, must be isolated behind a single adapter function (not inlined into the lookup call), and must be replaced once real DShot-command-to-RPM/thrust logging is available (see Section 39, "ESC command-to-motor mapping").

**Level 2 — RPM-driven model**

`T = kT * omega^2` for static approximations, with `kT` stored as derived and data-linked. Add separate `kQ` only after measurement or clearly bounded model estimation.

**Level 3 — dynamic motor/ESC model**

- Command-to-RPM response with measured rise/fall dynamics.
- Motor rotor inertia and ESC response delay.
- Battery voltage dependence.
- Current and power draw.
- Temperature/thermal proxy if adequate data becomes available.

### 17.5 Propeller / airflow limitations

The initial model is a static-thrust approximation. It does not fully model:

- Propeller torque reaction.
- Ground effect.
- Duct/guard aerodynamic interaction.
- Rotor-to-rotor interference.
- Translational inflow and propwash.
- Blade flapping / propeller deformation.
- Airframe drag and aerodynamic moments.

These should be added only as explicit submodels, with source, parameter uncertainty, and validation tests.

### 17.6 Inertia and center of gravity

Vendor data does not provide an adequate complete Air65 II center-of-gravity and inertia tensor dataset. Do not fill these with invented precise values.

Initial options:

1. Estimate component-wise mass distribution from measured component locations and masses.
2. Import manufacturer CAD/verified geometry if available and permitted.
3. Measure CG using balance points.
4. Measure principal moments with a bifilar/trifilar pendulum or appropriate test rig.

A rough provisional inertia estimate may be used to test the software pipeline, but must be flagged `estimated` and excluded from claims of physical accuracy.

**Validated decision:** development is not blocked on measuring CG/inertia first. Phases M2–M6 proceed with a component-wise `estimated` placeholder (option 1 above), clearly flagged in config/provenance and excluded from any physical-accuracy claim, and it is replaced once a real measurement (balance point + pendulum test, option 3/4) is available — see Section 39.

## 18. Controller Model

### 18.1 Control mode for RL baseline

Implement **pilot-level control** first:

`RL agent → roll/pitch/yaw/throttle channels → rate setpoint mapping → rate PID → motor mixer → propulsion`

This corresponds to an ACRO/rate-mode concept. It allows the agent to act like a pilot while the Python controller handles low-level angular-rate control.

### 18.2 Controller modules

- RC input normalization and channel limits.
- Rate profile mapping (Betaflight-style rate curves; versioned/configurable).
- Gyro filtering.
- P/I/D terms and anti-windup.
- Feedforward term as a separate, testable component.
- Derivative filtering.
- Throttle compensation/TPA or simplified equivalents only if requirements justify them.
- Motor mixer for quad-X geometry.
- Output saturation and desaturation.

### 18.3 Fidelity statement

This controller is **not Betaflight source compiled or executed in Python**. It is a Python controller inspired by public Betaflight documentation and BETAFPV CLI settings. The implementation should document:

- Which control features are implemented.
- Which Betaflight semantics are approximated.
- Which settings are version-specific.
- Which numeric values were copied from the official CLI and which were retuned for this Python model.

Published P/I/D/F values must not be copied as direct SI gains. They require an implementation-specific scaling/validation process.

## 19. Sensor Simulation

### Initial sensors

- Gyroscope: body angular velocity + configurable bias, white noise, scale error, quantization, sample rate, and latency.
- Accelerometer: specific force at sensor location, gravity treatment according to chosen convention, bias, noise, scale error, and latency.
- Optional attitude estimator: quaternion/Euler derived from simulated IMU. For a more realistic pipeline, implement a complementary filter or estimator rather than expose perfect simulator attitude to the controller.
- Camera: Panda3D offscreen render or scene camera capture; frame rate, field of view, resolution, exposure/noise options.

### Observation separation

Maintain two interfaces:

1. `sensor_observation`: what a real FC/agent could plausibly observe.
2. `privileged_state`: simulator ground truth for diagnostics and staged training only.

Do not allow the final vision policy to accidentally use perfect simulator position, gate distance, or attitude unless those are explicitly part of the experiment.

## 20. RL Environment

### 20.1 API

Implement Gymnasium Env API:

- `reset(seed=None, options=None) -> (observation, info)`
- `step(action) -> (observation, reward, terminated, truncated, info)`
- `render()`
- `close()`

### 20.2 Initial action space

Continuous `Box` action with four channels normalized to `[-1, 1]`:

- Roll stick.
- Pitch stick.
- Yaw stick.
- Throttle (map to valid non-negative throttle range; do not blindly use symmetric `[-1,1]` without conversion).

The precise action scaling and RC-to-rate mapping must be documented in config.

**Validated decision — RC-standard convention:** the action-to-command conversion follows the standard RC pulse-width convention (1000–2000 µs, 1500 µs center for roll/pitch/yaw, 1000 µs = zero throttle) rather than an arbitrary linear shift. Concretely:
- Policy output `a ∈ [-1, 1]` for roll/pitch/yaw maps to `1500 + a * 500` µs, then that pulse-width value is converted to the controller's internal normalized rate command at the `rc_input.py` boundary.
- Policy output `a ∈ [-1, 1]` for throttle maps to `1500 + a * 500` µs as well (so the full `[-1,1]` Box stays uniform across channels), then `rc_input.py` converts 1000–2000 µs throttle to the non-negative internal throttle range used by the mixer.
- This keeps the Gymnasium action space uniform (`Box[-1,1]` on all four channels) while making the pilot-realism conversion explicit and testable at one interface, instead of leaving the throttle channel silently asymmetric.

### 20.3 Observation curriculum

**Stage 1 — controller familiarization / attitude and rate tasks**

- Gyro XYZ.
- Accelerometer XYZ.
- Attitude estimate or quaternion, where the task permits it.
- Vertical speed/height only for tasks that explicitly provide this signal.
- Previous action and selected motor/controller telemetry.

**Stage 2 — racing navigation with privileged state**

- Relative gate position/orientation.
- Relative velocity.
- Body orientation and angular velocity.
- This is a development/training scaffold, not proof of camera-only autonomy.

**Stage 3 — visual FPV navigation**

- RGB/grayscale image from virtual FPV camera.
- Optional IMU history/frame stacking.
- No direct gate world position unless it is an intentional auxiliary observation.

### 20.4 Reward components (initial design template)

For gate navigation:

- Positive progress toward/through target gate.
- Positive reward for passing the gate in the correct direction.
- Penalty for collision, crash, leaving permitted arena, or invalid state.
- Penalty for excessive control jerk or unnecessary oscillation.
- Time penalty to encourage efficient completion.

Avoid designing the reward so that the easiest solution is hovering, circling, or exploiting simulator artifacts. Log each reward component independently.

### 20.5 Algorithm plan

- First baseline: PPO with continuous action space.
- Later comparison: SAC.
- Vectorized headless environments for training throughput.
- Train on state observations first; add camera pixels after physics/controller fundamentals pass validation.
- Use deterministic evaluation episodes and report success rate, completion time, collision rate, and action smoothness.

## 21. 3D Visualization

Use Panda3D via Python API.

### Requirements

- Procedural Air65 model: ducts, four motors, props, canopy, FC/battery placeholders, camera and antenna.
- The 3D model is a visualization representation, not the physics collider representation.
- Use simple colliders (capsules/spheres/boxes or custom convex shapes) independently from high-detail mesh.
- Visual transforms read the physics state snapshot.
- Optional FPV camera is attached at measured/estimated camera mount location and angle.
- Render FPS target: 60 FPS for interactive display; physics timestep is independent.
- Renderer can be disabled entirely in headless mode.

No Blender runtime or model-export process is required for v1. A later optional imported asset may be included within the same project folder, but must not become an external simulator dependency.

## 22. Simulation Timing

Separate simulation time from display and RL action frequency.

Initial engineering defaults (configurable and subject to stability/convergence tests):

| Subsystem | Initial target | Status | Notes |
|---|---:|---|---|
| Physics integration | 10,000 Hz (dt = 0.1 ms) | `revised` | Raised from an earlier 1,000 Hz draft: Champion motor reaches ~63,600 RPM (~1,060 rev/s) at 100% bench throttle, so 1,000 Hz risked aliasing against motor/propeller dynamics. Test convergence at 2,000/5,000/10,000/20,000 Hz. |
| Python controller (rate PID/mixer) | 4,000 Hz | `derived+assumed` | Derived from the Champion CLI dump's `pid_process_denom = 2` combined with an **assumed** 8 kHz gyro ODR (ICM42688P default when `gyro_use_32khz` is not set, which it isn't in the dump). This is an assumption chain, not a confirmed value — Air65 II ships with multiple gyro revisions (ICM42688P, ICM42622, BMI270, LSM6DSK320X) that may default to different ODRs. Make this a per-vehicle-profile config field, not a hard-coded constant, and revise once the actual gyro revision/ODR is confirmed per unit. |
| Sensor update | Configurable per sensor | — | Must be independent from renderer |
| RL action update | 50–100 Hz initial experiment | — | Action is held/interpolated across multiple controller steps, which in turn run across multiple physics steps (nested-loop architecture: RL action → N controller steps → M physics steps per controller step). |
| 3D rendering | 60 FPS | — | Read-only snapshot; can be disabled |
| Telemetry | 30–100 Hz | — | Separate from physics rate |

Do not claim the timing matches Betaflight until actual gyro/PID loop timing is established from the target firmware/configuration or logs. The 4,000 Hz controller figure above is a best-effort derivation from the published CLI dump, not a confirmed measurement, and must not be presented as validated against hardware until the gyro ODR is confirmed per gyro revision.

---

# PART E — PROJECT FOLDER STRUCTURE

## 23. Proposed Repository Layout

```text
air65-rl-simulator/
│
├── README.md
├── PROMPT_AND_PRD.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
│
├── configs/
│   ├── app.yaml
│   ├── simulation.yaml
│   ├── controller/
│   │   ├── air65_champion.yaml
│   │   ├── air65_racing.yaml
│   │   └── air65_freestyle.yaml
│   ├── vehicles/
│   │   ├── air65_champion.yaml
│   │   ├── air65_racing.yaml
│   │   └── air65_freestyle.yaml
│   └── rl/
│       ├── ppo_rate_control.yaml
│       └── ppo_gate_navigation.yaml
│
├── src/
│   └── air65sim/
│       ├── __init__.py
│       ├── app.py
│       │
│       ├── core/
│       │   ├── simulator.py
│       │   ├── clock.py
│       │   ├── state.py
│       │   ├── scheduler.py
│       │   └── events.py
│       │
│       ├── physics/
│       │   ├── rigid_body.py
│       │   ├── dynamics_6dof.py
│       │   ├── quaternion.py
│       │   ├── coordinate_frames.py
│       │   ├── motor.py
│       │   ├── propeller.py
│       │   ├── esc.py
│       │   ├── battery.py
│       │   ├── aerodynamics.py
│       │   ├── environment_forces.py
│       │   └── integrator.py
│       │
│       ├── controller/
│       │   ├── rc_input.py
│       │   ├── rates.py
│       │   ├── filters.py
│       │   ├── pid.py
│       │   ├── feedforward.py
│       │   ├── anti_windup.py
│       │   └── motor_mixer.py
│       │
│       ├── sensors/
│       │   ├── imu.py
│       │   ├── gyro.py
│       │   ├── accelerometer.py
│       │   ├── camera.py
│       │   ├── estimator.py
│       │   └── noise.py
│       │
│       ├── world/
│       │   ├── world.py
│       │   ├── gates.py
│       │   ├── obstacles.py
│       │   └── wind.py
│       │
│       ├── visualization/
│       │   ├── renderer.py
│       │   ├── procedural_air65.py
│       │   ├── fpv_camera.py
│       │   ├── scene.py
│       │   └── hud.py
│       │
│       ├── rl/
│       │   ├── env.py
│       │   ├── observation.py
│       │   ├── action.py
│       │   ├── reward.py
│       │   ├── callbacks.py
│       │   ├── train.py
│       │   └── evaluate.py
│       │
│       ├── data/
│       │   ├── provenance.py
│       │   ├── dataset.py
│       │   └── flight_log.py
│       │
│       └── utils/
│           ├── config.py
│           ├── logging.py
│           └── reproducibility.py
│
├── reference_data/
│   ├── README.md
│   ├── motor_bench_0702_2026.csv
│   ├── battery_reference.yaml
│   ├── airframe_reference.yaml
│   ├── controller_reference_champion.yaml
│   └── sources.yaml
│
├── assets/
│   ├── textures/
│   └── generated/
│
├── scripts/
│   ├── validate_motor_table.py
│   ├── plot_motor_curves.py
│   └── run_physics_checks.py
│
├── experiments/
│   ├── configs/
│   ├── checkpoints/
│   ├── evaluations/
│   └── tensorboard/
│
├── logs/
│
└── tests/
    ├── test_coordinates.py
    ├── test_quaternion.py
    ├── test_rigid_body.py
    ├── test_motor_lookup.py
    ├── test_battery.py
    ├── test_controller.py
    ├── test_sensors.py
    ├── test_env_api.py
    └── test_reproducibility.py
```

### Folder responsibilities

| Folder | Tanggung jawab |
|---|---|
| `configs/` | Parameter kendaraan, controller, timing, RL |
| `src/air65sim/core/` | Orkestrasi simulasi dan clock |
| `physics/` | Persamaan gaya, torsi, integrasi 6-DOF |
| `controller/` | Python flight-controller model |
| `sensors/` | Sensor virtual dan estimator |
| `world/` | Environment dan obstacle |
| `visualization/` | Panda3D renderer + procedural model |
| `rl/` | Gymnasium environment, reward, train/evaluate |
| `data/` | Data provenance, logging, serialization |
| `reference_data/` | Dataset bench dan parameter vendor yang ditranskripsi |
| `experiments/` | Checkpoint, model, evaluation dan TensorBoard |
| `tests/` | Test matematika dan regression |

---

# PART F — DATA SCHEMA & CONFIGURATION POLICY

## 24. Data Provenance

Setiap parameter hardware harus menyimpan:

- `value`
- `unit`
- `status`: `measured`, `vendor_spec`, `derived`, `estimated`, `unknown`
- `source_name`
- `source_url`
- `source_date` atau `retrieved_at`
- `notes`
- `uncertainty` bila diketahui

Contoh YAML konseptual:

```yaml
vehicle:
  id: air65_champion
  name: BETAFPV Air65 II Champion
  source_url: https://betafpv.com/collections/air-series/products/air65-ii-brushless-whoop-quadcopter

mass:
  aircraft_g:
    value: 16.6
    unit: g
    status: vendor_spec
    notes: Verify actual mass on scale; clarify battery inclusion.
  battery_g:
    value: 8.2
    unit: g
    status: vendor_spec
    source_url: https://betafpv.com/collections/batteries/products/lava-ii-1s-battery
  auw_g:
    value: 24.8
    unit: g
    status: derived
    notes: Sum of listed aircraft mass + LAVA II 320mAh; confirm by weighing assembled aircraft.

propulsion:
  motor:
    model: BETAFPV 0702 Brushless Motors 2026 Champion
    kv:
      value: 36000
      unit: rpm_per_volt
      status: vendor_spec
  propeller:
    model: Gemfan GF1207 3-blade
    status: vendor_spec
  thrust_dataset:
    path: reference_data/motor_bench_0702_2026.csv
    status: transcribed_vendor_test
```

Do not use schema validation to silently fill unknown physical properties with made-up defaults. Required unknowns should block a high-fidelity simulation profile or trigger an explicit low-fidelity mode.

## 25. Raw Dataset CSV Format

Create `reference_data/motor_bench_0702_2026.csv` from the transcribed official table using this schema:

```csv
motor_variant,kv,bench_propeller,bench_throttle_pct,voltage_v,current_a,thrust_gf,efficiency_gf_per_w,input_power_w,rpm,source_url,source_status
champion,36000,GF1207_3B,20,3.92,0.74,2.0,0.69,2.90,5602,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
...
```

**Correction note (v0.2):** the illustrative row above was inconsistent in the v0.1 draft — it omitted the `efficiency_gf_per_w` value and duplicated the `source_url` field, which did not match either its own 12-column header or the canonical data. It has been corrected here to match the header exactly (12 fields, one `source_url`, `efficiency_gf_per_w = 0.69` for this datapoint).

The PRD tables in Section 7, and the complete 27-row transcription in **Appendix C**, are the canonical source for this dataset — Appendix C is the one to copy verbatim when building the actual CSV file; this section only illustrates the schema. Retain the original source image URL and do not discard the original vendor units.

---

# PART G — VALIDATION & ACCEPTANCE CRITERIA

## 26. Phase 0 — Data Integrity

- [ ] Raw motor data CSV contains all 27 datapoints (9 per variant).
- [ ] Unit conversions are tested: gf → N, RPM → rad/s.
- [ ] CSV rows match official source chart.
- [ ] Every parameter is classified by provenance.
- [ ] The propeller mismatch for Freestyle is explicitly represented in metadata.
- [ ] Unknown values remain unknown.

## 27. Phase 1 — Physics Core

- [ ] Free-fall test produces expected gravitational acceleration in selected world frame.
- [ ] Zero thrust + gravity has expected direction and magnitude.
- [ ] Symmetric equal motor thrust produces expected zero net roll/pitch torque under symmetric geometry.
- [ ] Motor position and spin direction tests verify roll/pitch/yaw torque signs.
- [ ] Quaternion integration preserves unit norm within a defined tolerance.
- [ ] Torque-free rigid body and energy/angle behavior are checked for numerical stability.
- [ ] Time-step convergence is tested at 2,000, 5,000, 10,000, and 20,000 Hz (range raised from an earlier 500/1,000/2,000 Hz draft to bracket the revised 10,000 Hz physics-integration target; see Section 22).

## 28. Phase 2 — Propulsion

- [ ] Lookup returns exact stored values at source datapoints.
- [ ] Interpolation between datapoints is deterministic and bounded.
- [ ] No silent extrapolation beyond tested throttle/RPM range.
- [ ] Static TWR cross-check returns approximately 6.34:1 under the stated 24.8 g assumption.
- [ ] The manufacturer 6.3:1 claim is recorded as a cross-check, not used to tune the model to a desired result.
- [ ] Full 4-motor current estimation is not treated as a validated installed-drone measurement.

## 29. Phase 3 — Controller

- [ ] Rate command is mapped to angular-rate setpoint with units documented.
- [ ] PID output sign matches expected roll/pitch/yaw response.
- [ ] Integrator has anti-windup.
- [ ] Output mixer saturations and motor order are tested.
- [ ] Each filter is configurable and unit-tested.
- [ ] Published CLI values are stored separately from Python tuned values.
- [ ] Controller is explicitly labelled a Python Betaflight-inspired controller.

## 30. Phase 4 — Sensors and Environment

- [ ] Gyro returns body angular-rate with configured bias/noise.
- [ ] Accelerometer returns specific force under documented convention.
- [ ] Noise seeds are reproducible.
- [ ] Sensor sampling rates are independent from rendering FPS.
- [ ] Camera returns frame arrays of documented shape, dtype, and color order.

## 31. Phase 5 — RL Environment

- [ ] Gymnasium `reset()` and `step()` API conforms to current API.
- [ ] Environment passes `check_env` for selected policy interface.
- [ ] Same initial seed and same action sequence reproduce the same trajectory within tolerance.
- [ ] Training mode can run without Panda3D.
- [ ] Episode termination, truncation, collision, and out-of-bounds logic are tested.
- [ ] Reward component telemetry is exposed separately.
- [ ] PPO smoke test can collect rollouts and save a checkpoint.
- [ ] Evaluation uses deterministic seeds and reports aggregate metrics.

## 32. Phase 6 — 3D

- [ ] Drone pose visually tracks physics pose.
- [ ] Renderer does not alter physics state.
- [ ] Motor/prop animation follows RPM state.
- [ ] FPV camera is placed using configurable camera mount transform.
- [ ] Headless and rendered modes produce same physics trajectory for same seed/actions.

## 33. Validation Against Real Hardware

Do not claim “realistic” or “sim-to-real ready” until the following are compared:

- Static thrust vs motor command/RPM/voltage.
- Motor spin-up and spin-down response.
- Total aircraft mass and AUW.
- CG and inertia tensor.
- Hover throttle and hover current.
- Angular rate response to stick commands.
- Blackbox gyro and motor traces.
- Battery voltage sag over representative throttle profiles.

The simulator must support importing real CSV/Blackbox-derived measurements for calibration and regression comparison.

---

# PART H — DEVELOPMENT ROADMAP

## 34. Milestones

### M0 — Requirements and data foundation

Deliverables:

- This PRD.
- Source data register.
- Raw motor CSV.
- Air65 Champion profile with provenance metadata.
- Tests for unit conversions and source-data transcription.

### M1 — Static propulsion model

Deliverables:

- Motor lookup/interpolator.
- RPM/thrust/current/power curves.
- Plots for each motor version.
- Data-validation script.

No 3D and no RL at this milestone.

### M2 — 6-DOF physics core

Deliverables:

- State representation.
- Quaternion operations.
- Force/torque aggregation.
- Fixed-step integrator.
- Quad-X motor geometry.
- Unit tests and timestep convergence tests.

### M3 — Python flight controller

Deliverables:

- RC normalization.
- Betaflight-style rate curve.
- Gyro filter chain.
- Rate PID + feedforward module.
- Quad-X motor mixer.
- Controller reference profiles.

### M4 — Sensor suite and base simulation

Deliverables:

- Gyro/accelerometer models.
- Sensor timing/noise/latency.
- Battery model baseline.
- Complete closed-loop manual simulation.

### M5 — Panda3D visualization

Deliverables:

- Procedural Air65 Champion geometry.
- Propeller animation.
- Camera controls.
- FPV camera.
- Telemetry HUD.

### M6 — Gymnasium and PPO

Deliverables:

- `Air65Env` with deterministic reset/step.
- Hover/attitude/rate task.
- Reward diagnostics.
- PPO baseline and training metrics.

### M7 — FPV gate navigation

Deliverables:

- Racing gate environment.
- Relative gate-state observation curriculum.
- FPV image observation.
- Vision-policy experiment.
- Evaluation metrics and videos/recordings.

### M8 — Calibration / sim-to-real research

Deliverables:

- Import real flight logs.
- Fit unknown parameters with uncertainty tracking.
- Compare simulated vs measured step response and motor traces.
- Domain randomization ranges derived from measurement uncertainty.
- Hardware deployment study as a separate research milestone.

---

# PART I — SOFTWARE STACK & REFERENCES

## 35. Proposed Python Stack

| Package | Role | Usage |
|---|---|---|
| Python 3.11/3.12 | Runtime | Project language |
| NumPy | Array/math | Physics and dataset operations |
| SciPy | Integration/rotation tools | Offline validation and numerical utilities |
| Panda3D | 3D renderer | Rendering through Python API |
| PyTorch | Neural network | RL policy and training |
| Gymnasium | RL environment interface | Custom environment API |
| Stable-Baselines3 | RL algorithms | PPO baseline, SAC comparison |
| PyYAML | Config parsing | YAML profiles |
| Pydantic | Config validation | Typed validated models |
| Pandas | Dataset/log analysis | CSV and flight logs |
| Matplotlib | Plots | Motor curves, diagnostics |
| TensorBoard | Experiment metrics | RL training monitor |
| pytest | Testing | Automated regression/unit tests |
| OpenCV-Python (optional) | Vision processing | Optional image preprocessing |

Do not install PyBullet as a simulator dependency for this project. It can be studied as an external reference, but the project requirement is custom Python 6-DOF physics and Panda3D visualization, without a third-party simulator engine.

### Requirements file starting point

Pin exact versions only after testing on the target OS/Python version. Avoid putting unconstrained latest versions into a reproducible research environment.

```text
numpy
scipy
panda3d
torch
gymnasium
stable-baselines3
PyYAML
pydantic
pandas
matplotlib
tensorboard
pytest
# optional: opencv-python
```

For PyTorch, use the official selector to choose the correct CPU/CUDA wheel for the development machine: [PyTorch Start Locally](https://pytorch.org/get-started/locally/).

## 36. Official Hardware Sources

1. [BETAFPV Air65 II product page](https://betafpv.com/collections/air-series/products/air65-ii-brushless-whoop-quadcopter) — version, weight, motor, propeller, wheelbase, FC, flight time.
2. [BETAFPV 0702 Brushless Motors (2026)](https://betafpv.com/products/0702-brushless-motors-2026) — KV, maximum power/current, dimensions, and official load-performance image.
3. [Official 0702 load-performance chart image](https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827) — raw bench data.
4. [BETAFPV Matrix 1S 5IN1 II FC](https://betafpv.com/collections/brushless-flight-controller/products/matrix-1s-5in1-ii-brushless-flight-controller) — MCU, gyro alternatives, ESC, protocols, onboard devices.
5. [BETAFPV LAVA II 1S Battery](https://betafpv.com/collections/batteries/products/lava-ii-1s-battery) — battery mass, dimensions, capacity, voltage and C-rating.
6. [Air65 Champion Frame](https://betafpv.com/products/air65-champion-brushless-whoop-frame) — Champion frame mass and dimensions.
7. [Air65 II Frame](https://betafpv.com/products/air65-ii-brushless-whoop-frame) — Racing/Freestyle frame mass and dimensions.
8. [Air65 II CLI and Firmware support article](https://support.betafpv.com/hc/en-us/articles/54654422544409-CLI-and-Firmware-for-Air65-II) — revision-specific official firmware and CLI references.
9. [Champion CLI text](https://support.betafpv.com/hc/article_attachments/58300183112217).
10. [Racing CLI text](https://support.betafpv.com/hc/article_attachments/58300189265433).
11. [Freestyle CLI text](https://support.betafpv.com/hc/article_attachments/58300171193113).

## 37. Software / GitHub / Technical References

### Flight controller concepts

- [Betaflight GitHub](https://github.com/betaflight/betaflight) — authoritative source code for understanding rates, PID, filters, mixer, motor output and config semantics. **Reference only; not a runtime dependency and not copied into this Python project.** Betaflight is GPL-3.0; comply with license if any source is reused or adapted.
- [Betaflight PID Tuning Guide](https://betaflight.com/docs/wiki/guides/current/PID-Tuning-Guide) — P/I/D/feedforward concepts.
- [Betaflight PID Tuning Tab](https://betaflight.com/docs/wiki/app/pid-tuning-tab) — rate profiles, feedforward, filtering and settings.

### Drone physics / RL examples

- [RotorPy GitHub](https://github.com/spencerfolk/rotorpy) — Python multirotor simulation with aerodynamic modeling; useful for studying class boundaries, equations, state representation and validation methodology. Do not import its parameters as Air65-specific facts.
- [gym-pybullet-drones GitHub](https://github.com/learnsyslab/gym-pybullet-drones) — useful reference for Gymnasium interfaces, multirotor RL tasks, PPO examples and environment testing. **Do not use PyBullet as this project's simulation backend** because this PRD requires custom 6-DOF physics and no external simulator engine. Check its MIT license before copying any code.
- [Original IROS 2021 paper: Learning to Fly — a Gym Environment with PyBullet Physics](https://arxiv.org/abs/2103.02142) — background on RL environment design and quadrotor control.

### Python libraries / documentation

- [NumPy documentation](https://numpy.org/doc/stable/).
- [SciPy documentation](https://docs.scipy.org/doc/scipy/).
- [SciPy `solve_ivp`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html) — useful for offline ODE cross-checks; runtime fixed-step loop may use a custom integrator.
- [SciPy spatial transforms](https://docs.scipy.org/doc/scipy/reference/spatial.transform.html).
- [Panda3D manual](https://docs.panda3d.org/1.10/python/index) — Python-accessible 3D scene graph and rendering.
- [Gymnasium Env API](https://gymnasium.farama.org/main/api/env/) — reset/step/render lifecycle.
- [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html) — PPO API and continuous action support.
- [Stable-Baselines3 documentation](https://stable-baselines3.readthedocs.io/en/master/).
- [PyTorch installation](https://pytorch.org/get-started/locally/).
- [PyYAML](https://pyyaml.org/).

### Notes on references

- Use references to learn architecture and algorithms, not as proof that their dynamics match Air65.
- Keep source links with the relevant parameters in `reference_data/sources.yaml`.
- Before copying source code, inspect license and attribution obligations.
- The official BETAFPV bench chart outranks an estimate from motor KV alone.

---

# PART J — IMPLEMENTATION PROMPT FOR AI CODING AGENT

## 38. Master Prompt

Copy the prompt below into the coding agent working inside the project repository.

```text
You are the lead Python simulation and robotics engineer for this project.

Read PROMPT_AND_PRD.md completely before making changes. Treat it as the project's source of truth. Build a single-folder, Python-based engineering simulator for the BETAFPV Air65 II FPV whoop, with the long-term goal of training reinforcement-learning policies for autonomous FPV flight.

NON-NEGOTIABLE ARCHITECTURE CONSTRAINTS
1. All project source code and application logic must be Python.
2. The application must run from one project folder as a Python application.
3. Do not require a separate simulator, firmware, daemon, or external service.
4. Do not use Betaflight SITL, Betaflight executable, PX4 SITL, Gazebo, AirSim, Isaac Sim, Unity, Unreal, ROS-based simulator stacks, or PyBullet as the runtime simulation backend.
5. Implement an in-project Python flight controller inspired by Betaflight's ACRO/rate control architecture. Never describe it as the original Betaflight firmware or bit-exact Betaflight emulation.
6. Implement a custom 6-DOF rigid-body model using NumPy/SciPy.
7. Use Panda3D through Python for visualization. The physics core and RL training must run with rendering disabled.
8. Use Gymnasium for the RL interface, PyTorch for policy networks, and Stable-Baselines3 PPO as the first algorithm baseline.
9. Do not invent missing hardware data. Unknown values must be represented as unknown or explicitly estimated with provenance and uncertainty.
10. Preserve raw vendor datasets and source URLs. Do not overwrite source measurements with fitted values.

HARDWARE BASELINE
- Primary first vehicle profile: BETAFPV Air65 II Champion.
- Aircraft listing mass: 16.6 g (verify battery inclusion and confirm physical mass before high-fidelity claims).
- Wheelbase: 65 mm.
- Motor: BETAFPV 0702 Brushless Motors (2026), Champion, 36,000 KV.
- Stock propeller: Gemfan GF1207 3-blade.
- Frame: Air65 Champion Frame, 2.20 g, 65 mm wheelbase, max 82.6 x 82.6 x 13.2 mm, duct diameter 33 mm, duct height 3.8 mm.
- FC/ESC: Matrix 1S 5IN1 II; STM32G473; gyro variant must be configurable; 1S ESC listed 12 A continuous / 18 A peak; DShot300/DShot600 on hardware reference only.
- Battery baseline: LAVA II 1S 320 mAh, 8.2 g, LiHV, max 4.35 V, 1.22 Wh, BT2.0, 95C.
- Racing and Freestyle profiles must be represented separately. Freestyle stock propeller is GF1219S; the available motor bench chart uses GF1207 for Freestyle, so mark that mismatch prominently.

SOURCE-DATA RULES
- Import the full 27-point motor bench dataset from Section 7 into reference_data/motor_bench_0702_2026.csv.
- Keep separate columns for variant, KV, bench propeller, bench throttle, voltage, current, thrust in gf, input power, RPM, source URL, and status.
- Convert units only at the model boundary. Preserve original values.
- Bench throttle is not automatically the same as RC throttle, DShot command, ESC duty, or simulator motor command. For Phase 1, use a linear `motor_command [0,1] → bench_throttle_pct [0,100]` adapter marked `estimated`, isolated in one function, pending real DShot/RPM calibration data (Section 17.4).
- Use lookup/interpolation as the first propulsion model; do not assume a universal quadratic thrust law without validation.
- The fitted kT values in the PRD are derived approximations, not manufacturer constants.
- Never use the Freestyle GF1207 motor curve as the stock Freestyle GF1219S system curve.

ENGINEERING RULES
- Use SI units internally.
- Explicitly document world/body coordinate conventions, quaternion order, motor positions and motor spin directions.
- Do not mix ENU/NED or FLU/FRD without named conversion functions and unit tests.
- Isolate physics, flight controller, sensors, world, renderer, RL, configuration and logging into separate modules.
- Renderer must read state snapshots only; it must not modify simulation state.
- Physics stepping must be independent of rendering FPS and RL action frequency.
- Physics integration target is 10,000 Hz (dt = 0.1 ms); confirm by convergence testing at 2,000/5,000/10,000/20,000 Hz (Section 22, Section 27).
- Python controller loop target is 4,000 Hz, carrying status `derived+assumed` (from CLI `pid_process_denom=2` and an assumed 8 kHz gyro ODR — Section 11.1.1). Make this a per-vehicle config value, not a hard-coded constant, since gyro revision varies by unit.
- RL action is held/interpolated across controller steps, and controller steps run across physics steps (nested-loop orchestration), matching Section 22.
- Add deterministic seeding and reproducible configuration snapshots.
- Use dataclasses or Pydantic models for validated configuration, type hints, docstrings and structured logging.
- Write unit tests before adding complex features. Do not implement placeholder code that silently returns fake physics.
- For any approximation, record why it is used, its range of validity and how it can be replaced by measured data.

DEVELOPMENT ORDER — DO NOT SKIP AHEAD
Phase 0: Create repository skeleton, config schema, source registry and exact raw motor CSV. Add dataset integrity/conversion tests.
Phase 1: Implement motor lookup model, interpolation, plotting, and tests against official bench points.
Phase 2: Implement coordinate frames, quaternion helpers, rigid-body state, thrust/torque aggregation and fixed-step 6-DOF integration. Add physics unit tests and timestep convergence checks.
Phase 3: Implement Python rate controller: RC input normalization, rates mapping, gyro filtering, PID, anti-windup, optional feedforward, and quad-X mixer. Add sign and saturation tests.
Phase 4: Implement virtual gyro/accelerometer and the sensor sampling schedule. Integrate complete headless closed-loop simulation.
Phase 5: Implement Panda3D procedural Air65 visualization and FPV camera. Prove that turning the renderer off does not change the simulated trajectory.
Phase 6: Implement Gymnasium environment and a basic rate/attitude/hover learning task. Run Gymnasium/SB3 checks, PPO smoke training, checkpoint save/load, deterministic evaluation.
Phase 7: Add racing gates and staged observation curriculum: privileged state first, then camera-based observations. Add reward-component logs and domain randomization only from documented uncertainty ranges.
Phase 8: Add hardware calibration data import and sim-to-real comparison tools. Do not claim sim-to-real readiness without measured comparison.

REQUIRED FIRST DELIVERABLE
Before writing the entire simulator, implement Phase 0 only and report:
- files created;
- provenance schema;
- CSV row count and validation summary;
- any ambiguities in source transcription;
- tests executed and their results.
Do not move to later phases until Phase 0 is testable.

QUALITY BAR
The goal is a research-grade, inspectable simulator, not a visual demo. Prefer a smaller physically testable implementation over a feature-rich but unvalidated simulation. The simulator must clearly distinguish measured, vendor-specified, derived, estimated and unknown parameters in code, configs, plots and reports.
```

---

# PART K — OPEN QUESTIONS / MEASUREMENT TODO

## 39. Data Still Required for High-Fidelity Dynamics

The official sources provide an unusually useful motor bench chart, but not every parameter needed for a high-fidelity 6-DOF simulation.

| Missing parameter | Why it matters | Best acquisition method | Current status |
|---|---|---|---|
| Exact assembled AUW per config | Weight and TWR | Precision scale, with/without battery | Open |
| CG location | Rotational response | Balance/fixture measurement | Open |
| Inertia tensor | 6-DOF rotational dynamics | Component mass model + pendulum test | Open |
| Motor rise/fall time | Fast transient response | Step command + optical RPM logging | Open |
| Motor/rotor inertia | Angular dynamics / spin transient | Manufacturer data or bench estimation | Open |
| Prop torque coefficient `kQ` | Yaw torque | Torque stand or calibrated reaction torque setup | Open |
| Freestyle motor + GF1219S thrust curve | Correct stock Freestyle propulsion | Test stand using actual GF1219S | Open |
| Champion/Racing installed quad thrust | Duct/flow interaction | 4-motor/complete-frame thrust test | Open |
| Battery OCV vs SOC | Voltage model | Controlled discharge test | Open |
| Battery internal resistance vs SOC/temp | Voltage sag | Pulse-load test at several SOC/temp | Open |
| ESC command-to-motor mapping | Motor command model | DShot/command and RPM/current logging | Open |
| IMU specific gyro revision | Sensor response/noise | Inspect board / firmware CLI | Unit-dependent |
| IMU noise/bias/latency | Sensor realism | Static and dynamic IMU logging | Open |
| Camera mount pose/tilt | FPV observation realism | Measure camera position and angle (FOV: 160° diagonal per the C03 datasheet) | Open |
| Airframe drag coefficients | Translational dynamics | Flight log/system identification | Open |
| Duct and propwash effects | Whoop-specific aerodynamics | Installed thrust test / CFD / system ID | Open |
| Gyro ODR per gyro revision (ICM42688P/ICM42622/BMI270/LSM6DSK320X) | Determines actual controller/PID loop frequency; v0.2 uses an **assumed** 8 kHz ODR for ICM42688P, giving a derived 4 kHz PID loop from `pid_process_denom=2` | Read CLI `gyro_use_32khz` + ODR config per gyro variant, or log actual sample timing from hardware | Open — current 4 kHz controller-rate figure is `derived+assumed`, not confirmed |
| Firmware looptime / `pid_process_denom` confirmed against the **official** BETAFPV CLI file | v0.2's `pid_process_denom = 2` finding came from a third-party community CLI-diff mirror (intofpv), not the official linked file in Section 11.1, and its firmware header (4.5.3) did not match the version in Section 11.1 (2026.6.0-alpha) | Open and read the official CLI files linked in Section 11.1–11.3 directly | Open |

## 40. Physical Test Data Recording Template

For motor thrust tests, record:

```text
timestamp_s
motor_variant
propeller_variant
bench_command
battery_voltage_v
motor_current_a
motor_rpm
thrust_gf
input_power_w
motor_temperature_c
ambient_temperature_c
notes
```

For complete-aircraft tests, add:

```text
aircraft_configuration
battery_id
all_up_mass_g
motor_1_command ... motor_4_command
motor_1_rpm ... motor_4_rpm
imu_gyro_x ... imu_gyro_z
imu_accel_x ... imu_accel_z
estimated_attitude
blackbox_timestamp
```

Use an appropriate guarded test fixture, keep propellers restrained/clear of people, and follow battery and electrical test safety practices. Do not operate exposed propellers near people or loose objects.

---

# PART L — FINAL PROJECT DEFINITION

## 41. Final Definition

The product is a **single-folder Python FPV engineering simulator and RL research environment** centered on the BETAFPV Air65 II.

The initial baseline is the Air65 II Champion because its stock GF1207 propeller matches the official 0702 Champion bench test. The application contains:

- A provenance-aware Air65 hardware database.
- A data-driven motor/propeller propulsion model.
- A custom 6-DOF physics engine.
- A Python Betaflight-inspired rate flight controller.
- A virtual IMU and later virtual FPV camera.
- Panda3D rendering that can be disabled during training.
- A Gymnasium environment.
- PyTorch/SB3 PPO training and evaluation.
- Dataset validation, telemetry, experiment tracking, and tests.

It does not contain or execute the original Betaflight firmware. It does not require an external simulator. It must not claim physical accuracy beyond what has been measured and validated.

**First coding task:** complete Phase 0 — build the project skeleton, transcribe the 27 motor bench points into CSV, add provenance metadata, and test all unit conversions. Do not start by making the 3D model or training RL.

---

## Appendix A — Important source dates and interpretation

- Air65 II official product page: accessed 6 Dec 2026.
- 0702 Brushless Motors (2026) official product page and load chart: accessed 6 Dec 2026.
- Air65 II CLI/Firmware support page: article shows update date 26 May 2026; accessed 6 Dec 2026.
- LAVA II battery product page: accessed 6 Dec 2026.
- Matrix 1S 5IN1 II FC product page: accessed 6 Dec 2026.
- Software package versions must be resolved and locked when Phase 0 is implemented; this document intentionally does not assert that every package's current latest release will remain compatible.

## Appendix B — Change Log

| Version | Date | Changes |
|---|---|---|
| 0.1-draft | 2026-12-06 | Initial brief, PRD, data transcription, architecture, folder layout, validation plan and coding-agent prompt |
| 0.2-draft | 2026-12-07 | Concept-validation pass: physics integration raised 1,000 → 10,000 Hz (motor RPM aliasing risk); controller loop set to 4,000 Hz `derived+assumed` from CLI `pid_process_denom=2` + assumed 8 kHz gyro ODR (new Section 11.1.1, two new Section 39 open questions on gyro ODR per variant and official-file confirmation); Phase 1 convergence test range updated to 2,000/5,000/10,000/20,000 Hz; action-space throttle mapping specified as RC-standard 1000–2000 µs convention (Section 20.2); Level 1 propulsion mapping given an explicit interim linear `estimated` adapter (Section 17.4); inertia/CG estimated-placeholder decision made explicit and non-blocking (Section 17.6); fixed an internal inconsistency in the Section 25 illustrative CSV row (missing `efficiency_gf_per_w`, duplicated `source_url`) against its own header and Appendix C; Master Prompt (Part J) updated to match all of the above. |


## Appendix C — Complete Raw Motor Bench CSV Transcription

Gunakan blok CSV ini untuk membangun `reference_data/motor_bench_0702_2026.csv`. Seluruh 27 baris adalah nilai yang ditranskripsi dari chart vendor; angka tidak diubah menjadi hasil fitting. `bench_propeller` pada ketiga varian adalah GF1207_3B, termasuk data motor Freestyle.

```csv
motor_variant,kv,bench_propeller,bench_throttle_pct,voltage_v,current_a,thrust_gf,efficiency_gf_per_w,input_power_w,rpm,source_url,source_status
champion,36000,GF1207_3B,20,3.92,0.74,2.0,0.69,2.90,5602,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
champion,36000,GF1207_3B,30,3.92,1.15,6.4,1.42,4.51,25866,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
champion,36000,GF1207_3B,40,3.91,1.93,11.0,1.46,7.54,33792,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
champion,36000,GF1207_3B,50,3.90,2.75,15.7,1.46,10.72,40248,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
champion,36000,GF1207_3B,60,3.89,3.48,20.6,1.52,13.53,45775,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
champion,36000,GF1207_3B,70,3.88,4.24,25.5,1.55,16.43,51074,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
champion,36000,GF1207_3B,80,3.87,5.13,30.5,1.54,19.83,55825,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
champion,36000,GF1207_3B,90,3.85,6.03,34.8,1.50,23.21,59947,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
champion,36000,GF1207_3B,100,3.84,7.17,39.3,1.43,27.53,63597,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
racing,30000,GF1207_3B,20,3.93,0.42,1.8,1.09,1.65,14757,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
racing,30000,GF1207_3B,30,3.92,1.01,5.1,1.28,3.97,23541,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
racing,30000,GF1207_3B,40,3.91,1.71,9.3,1.39,6.69,31298,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
racing,30000,GF1207_3B,50,3.90,2.39,13.5,1.45,9.32,37570,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
racing,30000,GF1207_3B,60,3.89,3.01,17.9,1.53,11.70,43046,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
racing,30000,GF1207_3B,70,3.89,3.62,22.0,1.56,14.07,47557,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
racing,30000,GF1207_3B,80,3.88,4.35,26.8,1.59,16.85,52514,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
racing,30000,GF1207_3B,90,3.88,5.07,31.3,1.60,19.60,56887,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
racing,30000,GF1207_3B,100,3.86,6.03,35.7,1.54,23.23,60394,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
freestyle,25000,GF1207_3B,20,3.93,0.21,1.1,1.36,0.81,12534,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
freestyle,25000,GF1207_3B,30,3.93,0.57,3.5,1.57,2.23,20705,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
freestyle,25000,GF1207_3B,40,3.92,0.97,6.5,1.70,3.82,27855,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
freestyle,25000,GF1207_3B,50,3.92,1.43,10.4,1.86,5.58,33787,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
freestyle,25000,GF1207_3B,60,3.91,1.84,14.3,1.98,7.21,38905,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
freestyle,25000,GF1207_3B,70,3.91,2.24,17.7,2.02,8.76,43233,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
freestyle,25000,GF1207_3B,80,3.90,2.68,21.4,2.05,10.45,47380,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
freestyle,25000,GF1207_3B,90,3.89,3.19,25.2,2.03,12.40,51113,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
freestyle,25000,GF1207_3B,100,3.88,3.86,28.8,1.92,15.01,54755,https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827,vendor_test_sample
```

Raw CSV provenance: [BETAFPV 0702 load-performance chart](https://cdn.shopify.com/s/files/1/1778/6615/files/0702_Brushless_Motors_2026_load_performance.jpg?v=1769068827).
