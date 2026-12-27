# AIR65 — Addendum: Virtual FPV Ecosystem, MAVLink-Driven RL, Video & RC Links

**Dokumen:** Addendum teknis untuk `AIR65_RL_SIMULATOR_PROMPT_PRD_v0.2.md`  
**Versi:** 0.3-draft  
**Tanggal revisi:** 7 Desember 2026  
**Platform acuan:** BETAFPV Air65 II — baseline Air65 II Champion  
**Implementasi:** Satu project Python 3  
**Status:** Architecture update berdasarkan diskusi alur FPV fisik → laptop, seluruhnya direpresentasikan di dalam simulasi.

> **Tujuan addendum:** memperluas simulator dari model drone + RL menjadi **Virtual FPV Ecosystem**. Ekosistem virtual harus meniru pemisahan jalur video FPV, MAVLink telemetry, dan RC/ELRS yang nantinya ada pada sistem nyata. Seluruh perangkat, link, dan aplikasi utama tetap disimulasikan dalam satu project Python. Tidak ada drone fisik, firmware Betaflight eksternal, ELRS hardware, capture card, atau simulator eksternal yang diperlukan untuk menjalankan project.

---

## 0. Ringkasan keputusan

### 0.1 Scope yang ditetapkan

1. Project tetap **100% simulation-only**. Tidak ada koneksi ke Air65 fisik dalam scope addendum ini.
2. Seluruh source code aplikasi berada dalam satu repository/root folder dan dijalankan melalui Python.
3. Tidak menjalankan Betaflight asli, Betaflight SITL, ELRS firmware, Gazebo, AirSim, Isaac Sim, Unity, Unreal, atau service simulator eksternal.
4. Flight controller merupakan implementasi Python yang **terinspirasi arsitektur dan parameter Betaflight**, bukan firmware Betaflight asli dan bukan emulasi bit-exact.
5. Air65 Physics Engine menghitung kondisi fisik sebenarnya (*ground truth*).
6. Virtual IMU dan estimator menghasilkan informasi yang tersedia bagi Python Flight Controller.
7. Flight Controller menerbitkan MAVLink telemetry dari **estimated state / FC data**, bukan dari ground-truth physics secara langsung.
8. **RL Agent menerima feedback state melalui MAVLink Receiver/Parser**, bukan membaca object internal Flight Controller atau Physics Engine.
9. Untuk tugas FPV visual, RL Agent juga menerima frame dari Virtual FPV Video Receiver. Jalur video terpisah dari MAVLink.
10. RL Agent mengirim action melalui Virtual RC Transmitter → Virtual RC/ELRS Link → Flight Controller. RL tidak menulis motor output secara langsung pada baseline.
11. Ground truth boleh digunakan oleh reward/evaluator selama training, tetapi tidak boleh bocor ke observation policy pada mode sim-to-real.
12. Ground Control Station (GCS), FPV Viewer, dashboard, telemetry parser, dan RL adapter dikembangkan sebagai modul Python dalam project yang sama.
13. MAVLink `ATTITUDE` ditetapkan **20 Hz sebagai target desain simulator**. Nilai ini merupakan keputusan desain simulator, bukan klaim bahwa setiap versi Betaflight atau setiap Air65 fisik pasti mengeluarkan `ATTITUDE` 20 Hz.
14. Jalur MAVLink internal tetap aktif ketika RL membutuhkan telemetry, termasuk pada headless training. Mirror telemetry ke aplikasi GCS eksternal bersifat opsional.

### 0.2 Arti “full Python / satu folder project”

“Full Python” berarti semua source code dan orkestrasi sistem yang dikembangkan untuk simulator ini berada di satu project dan diakses melalui Python API. Dependency seperti NumPy, SciPy, PyTorch, Panda3D, Gymnasium, dan `pymavlink` boleh dipasang sebagai Python packages. Beberapa dependency memiliki native components di balik Python API; hal tersebut tidak dianggap sebagai aplikasi simulator/firmware eksternal.

GCS utama merupakan aplikasi internal Python. Output MAVLink melalui UDP localhost dapat disediakan sebagai **opsi kompatibilitas** untuk menghubungkan QGroundControl atau Mission Planner, tetapi aplikasi tersebut tidak wajib untuk menjalankan simulator maupun training RL.

### 0.3 Batas klaim realisme

Arsitektur ini meniru **batas antarmuka dan aliran data** dari sistem FPV nyata. Virtual ELRS Link dan Virtual Video Link pada versi awal adalah model perilaku link (rate, delay, jitter, packet/frame loss, failsafe), bukan simulator RF, waveform 5.8 GHz, atau implementasi protokol ExpressLRS bit-exact. Kesetaraan dengan hardware nyata harus dibuktikan melalui pengukuran ketika hardware tersedia.

---

# PART A — SISTEM YANG DITIRU

## 1. Sistem fisik acuan dan padanan virtual

| Elemen sistem fisik | Modul virtual dalam project | Fungsi |
|---|---|---|
| BETAFPV Air65 II | `VirtualAir65` | Kendaraan dan konfigurasi hardware |
| Motor 0702 + propeller | Motor/propeller physics models | RPM, thrust, current, reaction torque model |
| Matrix 1S 5IN1 II FC | Python Flight Controller | Estimator, rates, PID, mixer, arming state |
| C03 FPV camera | Virtual FPV Camera | Render dari perspektif kamera drone |
| 5.8 GHz VTX/video link | Virtual Video Link | Delay, jitter, frame loss, degradasi visual |
| USB video receiver/capture device | Virtual Video Receiver | Menerima frame untuk FPV Viewer dan visual RL |
| ELRS transmitter (mis. Ranger Micro) | Virtual RC Transmitter | Menghasilkan channel command |
| ELRS receiver di Air65 | Virtual RC/ELRS Receiver | Meneruskan channel ke Flight Controller |
| MAVLink telemetry | MAVLink Publisher + Virtual MAVLink Link | Mengirim data FC ke laptop |
| Laptop | Python Virtual Laptop | Host GCS, FPV Viewer, RL agent dan logger |
| QGroundControl / Mission Planner | Python GCS internal; optional UDP mirror | Monitoring telemetry |

## 2. Tiga jalur komunikasi utama

Ketiga jalur ini harus dipisahkan. Masing-masing memiliki data, timing, dan model gangguan sendiri.

### 2.1 Jalur video FPV — Drone ke laptop

```text
Virtual FPV Camera
    → Virtual Video Transmitter
    → Virtual Video Link
    → Virtual Video Receiver
    → FPV Viewer / RL Visual Observation
```

Fungsi:

- Menghasilkan frame sesuai pose dan orientasi kamera pada Air65.
- Meniru field of view, resolusi, frame rate, exposure, dan karakteristik gambar kamera.
- Memodelkan latency, jitter, frame drop, dan kualitas gambar.
- Menyediakan frame hasil penerimaan, bukan frame renderer mentah, kepada RL visual policy.

Untuk V1, degradasi analog FPV dapat didekati pada domain gambar (noise/static, brightness fluctuation, color distortion, scanline atau dropout). Ini **bukan** simulasi fisik transmisi RF 5.8 GHz.

### 2.2 Jalur MAVLink telemetry — Drone ke laptop

```text
Virtual IMU
    → FC State Estimator
    → Python Flight Controller
    → MAVLink Telemetry Publisher
    → MAVLink Encoder
    → Virtual MAVLink Link
    → MAVLink Receiver / Parser di laptop
       ├── RL Observation Adapter
       └── Ground Control Station
```

Prinsip:

- RL menerima pesan hasil serialisasi dan parsing MAVLink, bukan referensi object internal FC.
- GCS dan RL dapat menjadi consumer dari pesan telemetry yang sama.
- MAVLink bridge tidak boleh mengubah physics, controller, atau action RL.
- MAVLink hanya menjadi jalur telemetry outbound pada baseline addendum ini. Command dari GCS melalui MAVLink tidak termasuk scope V1.
- Posisi/kecepatan ground-truth tidak boleh dikirim sebagai telemetry seolah-olah berasal dari FC Air65 jika sensor/perangkat nyata tidak menyediakan informasi tersebut.

### 2.3 Jalur RC / ELRS — Laptop ke drone

```text
RL Agent atau Manual Input
    → Virtual RC Transmitter
    → Virtual RC/ELRS Link
    → Virtual RC Receiver
    → RC Channel Mapping
    → Python Flight Controller
    → Rate Controller / PID / Mixer
    → Motor Physics
```

Prinsip:

- Agent bertindak seperti pilot yang memberikan roll, pitch, yaw, dan throttle.
- Action RL tidak boleh langsung menulis thrust atau RPM motor pada baseline pilot-level control.
- RC link memiliki update rate, latency, jitter, packet loss, timeout, dan failsafe yang dapat dikonfigurasi.
- Virtual ELRS V1 meniru perilaku link pada level channel/control transport. Jangan menyebutnya implementasi protokol ExpressLRS yang bit-exact sebelum framing, packet format, timing, dan link behavior benar-benar direplikasi.

---

## 3. Arsitektur end-to-end

```mermaid
flowchart TB
    subgraph VEHICLE["VIRTUAL FPV DRONE — AIR65"]
        CAM["Virtual FPV Camera"]
        VTX["Virtual Video Transmitter"]
        FC["Python Flight Controller"]
        PHY["Air65 Physics Engine"]
        IMU["Virtual IMU"]
        EST["FC State Estimator"]
        PHY --> CAM
        CAM --> VTX
        PHY --> IMU
        IMU --> EST
        EST --> FC
        FC --> PHY
    end

    subgraph LINKS["VIRTUAL COMMUNICATION LINKS"]
        VIDEO["Virtual Video Link"]
        MAV["Virtual MAVLink Link"]
        RC["Virtual RC / ELRS Link"]
    end

    subgraph LAPTOP["VIRTUAL LAPTOP — PYTHON"]
        VRX["Virtual Video Receiver"]
        VIEW["FPV Video Viewer"]
        MRX["MAVLink Receiver / Parser"]
        OBS["RL Observation Adapter"]
        RL["Reinforcement Learning Agent"]
        TX["Virtual RC Transmitter"]
        GCS["Ground Control Station"]
        REWARD["Reward / Evaluator"]
    end

    VTX --> VIDEO --> VRX --> VIEW
    VRX --> OBS
    FC -->|"estimated FC data"| MAV
    MAV --> MRX
    MRX --> OBS
    MRX --> GCS
    OBS --> RL
    RL --> TX --> RC --> FC
    PHY -->|"ground truth: training/evaluation only"| REWARD
    REWARD --> RL
```

### 3.1 Dua feedback loop dengan tujuan berbeda

**Flight-control loop:**

```text
Physics → Virtual IMU → Estimator → Rate PID → Mixer → Motor → Physics
```

Loop ini berjalan cepat dan bertanggung jawab atas stabilisasi tingkat rendah.

**Pilot/RL loop:**

```text
MAVLink + FPV Video → Observation Adapter → RL Agent
    → Virtual RC Transmitter → RC Link → Flight Controller
```

Loop ini berjalan lebih lambat dan bertanggung jawab atas keputusan pilot-level seperti arah roll/pitch, yaw rate, dan throttle.

MAVLink bukan jalur untuk menggantikan PID loop. MAVLink adalah antarmuka feedback yang dilihat laptop/agent, sedangkan PID loop berjalan di dalam virtual FC.

---

# PART B — MAVLINK TELEMETRY DAN RL OBSERVATION

## 4. Prinsip utama: RL menerima feedback dari MAVLink

Keputusan yang ditetapkan:

> **RL Agent tidak boleh membaca state internal Python Flight Controller atau Physics Engine secara langsung untuk membentuk observation sim-to-real. RL menerima state melalui MAVLink Receiver/Parser, sama seperti laptop pada sistem nyata.**

Implementasi harus benar-benar melewati siklus:

1. FC memilih data telemetry dari estimator, RC state, dan battery model.
2. Publisher membuat MAVLink message.
3. Encoder menghasilkan byte frame MAVLink.
4. Virtual MAVLink Link menerapkan transport model.
5. Receiver di sisi laptop menerima byte frame.
6. Parser memvalidasi dan mendekode pesan.
7. Observation Adapter mengubah pesan yang diterima menjadi input policy.

Jangan membuat shortcut seperti `rl_agent.observation = flight_controller.attitude` karena hal itu melewati keterbatasan telemetry dan membuat eksperimen sim-to-real tidak valid.

### 4.1 Pemisahan data

| Jenis data | Asal | Consumer | Boleh masuk policy? |
|---|---|---|---|
| Estimated attitude | FC estimator | MAVLink Publisher → RL/GCS | Ya, melalui MAVLink |
| Estimated angular rates | FC estimator | MAVLink Publisher → RL/GCS | Ya, melalui MAVLink |
| Battery voltage/current | Battery monitor/model yang diekspos FC | MAVLink → RL/GCS | Opsional, melalui MAVLink |
| RC channel feedback | RC receiver/FC input state | MAVLink → GCS/RL | Opsional, jika message tersedia |
| FPV frame | Virtual camera → video link → receiver | FPV Viewer/RL | Ya, melalui video receiver |
| Ground-truth position | Physics Engine | Reward/evaluator/logger | **Tidak** pada sim-to-real policy observation |
| Ground-truth velocity | Physics Engine | Reward/evaluator/logger | **Tidak** pada sim-to-real policy observation |
| True quaternion/attitude physics | Physics Engine | Evaluator/logger | **Tidak**; policy menggunakan estimator output dari MAVLink |
| Motor RPM/thrust internal | Propulsion model | Debug dashboard/logger | Tidak, kecuali tersedia dan benar-benar dikirim pada sistem target |

Ground truth dapat dipakai menghitung reward, collision, progress terhadap gate, dan metrik evaluasi saat training. Ground truth tidak boleh masuk tensor observation policy pada mode sim-to-real.

### 4.2 Observation mode

Project menyediakan minimal tiga mode agar setiap eksperimen mempunyai klaim yang jelas.

| Mode | Observation policy | Kegunaan |
|---|---|---|
| `telemetry_only` | Data MAVLink yang dipilih, terutama ATTITUDE | Baseline kontrol berdasarkan telemetry |
| `telemetry_plus_video` | MAVLink ATTITUDE/status + frame FPV hasil Virtual Video Receiver | Target visual FPV navigation |
| `privileged_development` | Ground truth/relative target state yang eksplisit | Debugging dan curriculum awal; **bukan** bukti sim-to-real |

`telemetry_only` dan `telemetry_plus_video` harus menggunakan adapter yang sama untuk simulasi dan deployment. Saat hardware fisik tersedia, transport virtual diganti transport hardware; format policy observation sebisa mungkin tidak berubah.

---

## 5. MAVLink messages dan rate

### 5.1 Baseline telemetry schedule simulator

`ATTITUDE` ditetapkan 20 Hz karena policy laptop membutuhkan feedback yang lebih sering dibanding default telemetry lambat yang tercantum pada beberapa dokumentasi Betaflight.

| Message | Message ID (MAVLink common) | Rate target simulator | Sumber data | Status |
|---|---:|---:|---|---|
| `HEARTBEAT` | 0 | 1 Hz | FC arming state, vehicle/autopilot identity | Design choice; monitoring |
| `ATTITUDE` | 30 | **20 Hz** | FC estimated attitude + estimated angular rates | **Keputusan desain utama** |
| `SYS_STATUS` | 1 | 2 Hz | Battery/FC sensor status yang tersedia | Design choice awal |
| `VFR_HUD` | 74 | 2 Hz, optional | Hanya dari estimator/sensor yang benar-benar tersedia | Optional; jangan mengarang altitude/airspeed |
| `BATTERY_STATUS` | 147 | 1 Hz | Battery model/monitor | Status parameter dapat `estimated` |
| `RC_CHANNELS_RAW` | 35 | 20 Hz, optional | RC input channels pada FC | Design choice; bukan motor output |

Rate tabel ini adalah **rate yang ditargetkan oleh simulator Python**, bukan jaminan rate default firmware Betaflight. Setiap rate harus configurable di YAML dan dicatat dalam run metadata.

### 5.2 ATTITUDE 20 Hz

Konfigurasi target:

```yaml
mavlink:
  enabled: true
  attitude_rate_hz: 20
```

Pada 20 Hz:

```text
message interval = 1 / 20 s = 0.05 s = 50 ms
```

Field MAVLink `ATTITUDE`:

| Field | Arti | Unit |
|---|---|---|
| `time_boot_ms` | Waktu sejak simulasi/FC start | ms |
| `roll` | Sudut roll | rad |
| `pitch` | Sudut pitch | rad |
| `yaw` | Sudut yaw | rad |
| `rollspeed` | Estimated angular rate roll | rad/s |
| `pitchspeed` | Estimated angular rate pitch | rad/s |
| `yawspeed` | Estimated angular rate yaw | rad/s |

Ketentuan implementasi:

- Internal physics tetap memakai quaternion; konversi Euler dilakukan hanya pada boundary MAVLink.
- Angular rate internal memakai rad/s; jangan mengirim derajat/s ke field yang didefinisikan rad/s.
- `ATTITUDE` harus berasal dari **FC state estimator**, bukan menyalin ground-truth quaternion dari Physics Engine.
- Scheduler mengikuti simulation time, bukan wall-clock time, agar replay dan deterministic test konsisten.
- Receiver mencatat timestamp pesan, timestamp penerimaan, sequence/drop count bila tersedia, serta umur data (*sample age*).
- Jika telemetry hilang atau stale, observation adapter harus menandai data tidak valid/stale; jangan diam-diam mengulang data lama sebagai data baru.

**Catatan terhadap hardware nyata:** 20 Hz adalah target simulator. Untuk migrasi ke Betaflight pada Air65 fisik, kemampuan mengatur dan mempertahankan `ATTITUDE` 20 Hz wajib diuji pada versi firmware, konfigurasi UART/telemetry, dan jalur link yang benar-benar dipakai. Jangan menyimpulkan keberhasilan hardware hanya dari simulator.

### 5.3 Message yang tidak boleh dipalsukan

- Air65 whoop tidak mempunyai GPS bawaan pada konfigurasi acuan ini. Jangan mengirim koordinat GPS palsu atau mengaku memiliki GPS fix.
- Jangan menerbitkan `GLOBAL_POSITION_INT` seolah-olah posisi GPS berasal dari Air65.
- `LOCAL_POSITION_NED` atau posisi lokal hasil Physics Engine boleh digunakan sebagai **simulator-only debug extension** jika dibutuhkan GCS internal, tetapi harus diberi label `SIMULATED/GROUND_TRUTH` dan tidak boleh masuk sim-to-real policy observation.
- `RC_CHANNELS_RAW` melaporkan input RC channel; pesan ini bukan output empat motor.
- Jangan mengasumsikan `SERVO_OUTPUT_RAW` dari Betaflight berisi RPM atau thrust motor Air65. Motor output internal disediakan melalui diagnostic API/logger project, kecuali suatu format telemetry native telah diverifikasi.
- `VFR_HUD` hanya boleh berisi nilai yang benar-benar didefinisikan oleh estimator/sensor virtual yang disimulasikan. Jangan mengisi altitude/airspeed dengan angka ground truth tanpa menandainya sebagai simulator extension.

### 5.4 Identitas HEARTBEAT

Simulator harus mengidentifikasi dirinya secara jujur dan tidak berpura-pura menjadi ArduPilot, PX4, atau Betaflight asli.

Baseline yang disarankan:

- `MAV_TYPE_QUADROTOR`
- `MAV_AUTOPILOT_GENERIC`
- system/component ID configurable.
- Nama/metadata aplikasi di GCS internal: `AIR65 Python Simulator`.

Kompatibilitas tampilan dengan external GCS boleh diuji, tetapi identitas tidak boleh dipalsukan hanya agar GCS menampilkan UI tertentu.

### 5.5 MAVLink protocol version dan codec

- Baseline implementasi: MAVLink 2.
- Gunakan `pymavlink` sebagai Python package untuk encoding/decoding dan dialect common.
- Catat versi dependency dan dialect yang digunakan dalam run metadata.
- Jika kompatibilitas dengan perangkat/GCS yang hanya mendukung MAVLink 1 diperlukan, buat pengaturan eksplisit dan test terpisah.

### 5.6 MAVLink transport

Transport default internal:

```text
MAVLink bytes → VirtualMAVLinkLink → MAVLinkReceiver
```

Transport model dapat mensimulasikan:

- latency;
- jitter;
- packet loss;
- packet reordering (opsional);
- bandwidth limit;
- receiver timeout;
- stale-message rejection.

Contoh konfigurasi awal:

```yaml
mavlink:
  enabled: true
  protocol_version: 2
  dialect: common
  system_id: 1
  component_id: 1
  rates_hz:
    heartbeat: 1
    attitude: 20
    sys_status: 2
    vfr_hud: 2
    battery_status: 1
    rc_channels_raw: 20
  transport:
    mode: in_process_virtual_link
    latency_ms: 0.0
    jitter_ms: 0.0
    packet_loss_probability: 0.0
    max_queue_size: 256
  external_udp_mirror:
    enabled: false
    host: 127.0.0.1
    port: 14550
```

Nilai latency/jitter/loss nol adalah baseline ideal untuk unit test, bukan klaim kondisi link nyata. Buat profile gangguan terpisah untuk eksperimen robustness dan kalibrasikan dengan pengukuran hardware jika tersedia.

**Penting untuk headless RL:** jika observation policy menggunakan MAVLink, `MAVLink Publisher → Virtual Link → Receiver → Parser` harus tetap aktif saat training headless. Yang boleh dimatikan adalah GCS GUI dan external UDP mirror, bukan jalur telemetry internal yang menjadi bagian observation.

---

# PART C — VIRTUAL VIDEO DAN FPV VIEWER

## 6. Virtual FPV Camera

Virtual camera dipasang pada transform kamera Air65 yang dapat dikonfigurasi.

Parameter minimal:

- camera mount position relatif terhadap body;
- camera mount orientation / uptilt;
- horizontal/vertical FOV;
- resolution;
- capture frame rate;
- exposure/brightness;
- lens distortion (opsional);
- noise/blur (opsional).

Panda3D dapat menjadi renderer dan sumber offscreen camera image. Camera capture tidak boleh membaca ground-truth untuk diberikan sebagai angka ke RL; kamera hanya menghasilkan pixel berdasarkan scene dan pose kamera.

## 7. Virtual Video Link

Video link berada di antara camera capture dan laptop viewer. Modul ini harus dapat menerapkan:

- frame latency;
- frame jitter;
- frame drop;
- bandwidth/throughput cap;
- resolution atau frame-rate degradation;
- analog-like image interference/noise sebagai model visual pendekatan.

Baseline awal yang dapat dikonfigurasi:

```yaml
video:
  enabled: true
  capture_rate_hz: 60
  output_resolution: [640, 480]
  link:
    latency_ms: 0.0
    jitter_ms: 0.0
    frame_drop_probability: 0.0
    max_queue_frames: 2
    drop_old_frames: true
  analog_effects:
    enabled: false
    noise_level: 0.0
    brightness_variation: 0.0
    interference_level: 0.0
```

Angka di atas adalah konfigurasi baseline software, bukan spesifikasi resmi C03/VTX atau hasil pengukuran analog link.

### 7.1 Frame queue policy

Untuk kontrol real-time, frame terbaru lebih berguna daripada backlog frame lama. Jika queue penuh, default policy adalah membuang frame tertua (`drop_old_frames: true`). Simpan capture timestamp dan receive timestamp agar RL dapat mengetahui umur frame.

### 7.2 Video observation untuk RL

RL visual policy harus menerima frame **setelah melewati Virtual Video Link dan Virtual Video Receiver**. Jangan memasukkan frame Panda3D mentah langsung ke agent pada mode sim-to-real, karena itu akan menghilangkan pengaruh latency/drop yang nantinya ada pada sistem nyata.

---

# PART D — VIRTUAL RC / ELRS CONTROL LINK

## 8. Virtual RC Transmitter

Virtual transmitter menerima action policy atau input manual dari keyboard/joystick.

Baseline action channel:

- Roll
- Pitch
- Yaw
- Throttle

Konversi channel mengikuti batas RC yang eksplisit (misalnya 1000–2000 µs dengan titik tengah 1500 µs untuk roll/pitch/yaw). Throttle harus dipetakan ke rentang non-negatif yang ditentukan controller. Jangan mengirim normalized action langsung ke motor mixer.

## 9. Virtual RC / ELRS Link

Virtual link membawa channel commands dari laptop ke FC. Model minimal:

- packet/update rate;
- end-to-end latency;
- jitter;
- packet loss;
- channel resolution/quantization;
- packet timeout;
- failsafe action;
- reconnect behavior.

Contoh konfigurasi:

```yaml
rc_link:
  protocol_model: elrs_like_channel_link
  update_rate_hz: 100
  latency_ms: 0.0
  jitter_ms: 0.0
  packet_loss_probability: 0.0
  channel_resolution_bits: 11
  failsafe:
    timeout_ms: 100
    action: configured_fc_failsafe
```

`100 Hz` pada contoh adalah pilihan eksperimen simulator yang configurable, bukan klaim packet rate wajib/aktual semua konfigurasi ExpressLRS. Uji profil 50/100/250 Hz bila diperlukan, dan gunakan pengukuran target fisik saat tersedia.

### 9.1 RC action update vs RC link update

Pisahkan tiga frekuensi:

- RL policy action rate;
- virtual transmitter update rate;
- RC/ELRS link packet rate.

Baseline eksperimen pertama dapat menggunakan policy 20 Hz dan link 100 Hz. Transmitter mempertahankan nilai channel terbaru (*zero-order hold*) dan mengirimkannya pada packet tick berikutnya. Nilai final wajib configurable.

### 9.2 Failsafe

Jika RC packet timeout, Virtual RC Receiver harus menerapkan failsafe yang dikonfigurasi pada FC. Jangan mengasumsikan drone otomatis melakukan position hold; Air65 tanpa positioning aid tidak memiliki dasar untuk klaim tersebut. Simpan event failsafe ke flight log dan GCS.

---

# PART E — RL OBSERVATION, ACTION, DAN REWARD

## 10. RL Observation Adapter

File utama: `rl/observation_adapter.py`.

Adapter hanya boleh mengambil:

1. MAVLink messages yang benar-benar diterima dan berhasil diparse oleh `MAVLinkReceiver`.
2. Frame yang benar-benar diterima oleh `VirtualVideoReceiver`.
3. History/action context yang memang dimiliki policy (misalnya previous action), bukan state internal simulator.

Contoh konseptual telemetry-only observation:

```python
observation = {
    "attitude": [roll, pitch, yaw],
    "angular_rate": [rollspeed, pitchspeed, yawspeed],
    "telemetry_age_ms": attitude_age_ms,
    "telemetry_valid": attitude_is_valid,
}
```

Contoh konseptual telemetry + video:

```python
observation = {
    "attitude": [roll, pitch, yaw],
    "angular_rate": [rollspeed, pitchspeed, yawspeed],
    "telemetry_age_ms": attitude_age_ms,
    "telemetry_valid": attitude_is_valid,
    "fpv_frame": latest_received_frame,
    "video_age_ms": frame_age_ms,
    "video_valid": frame_is_valid,
}
```

Gunakan timestamp untuk sinkronisasi. Policy harus mampu menghadapi frame/telemetry dengan sample age berbeda, missing packet, dan stale data. Tambahkan masking/validity flags atau mekanisme handling yang eksplisit.

## 11. RL Action Adapter

Action path wajib:

```text
Policy action → Action Adapter → RC channel values
    → Virtual RC Transmitter → Virtual RC Link → FC RC input
```

Baseline:

- `Box(-1, +1, shape=(4,))` dapat dipakai untuk roll/pitch/yaw/throttle jika konversi channel dijelaskan dengan tepat.
- Roll/pitch/yaw: `1500 + action * 500` µs untuk action `[-1, +1]`.
- Throttle: map secara eksplisit ke rentang throttle non-negatif. Hindari asumsi bahwa throttle memiliki titik tengah yang sama secara fisik dengan stick axis; bila memakai Box seragam, lakukan adapter yang jelas dan unit-tested.
- RC command melewati Virtual RC Link; jangan bypass link menuju FC.

## 12. Reward dan privileged ground truth

Reward calculator boleh membaca Physics Ground Truth untuk menghitung:

- progress menuju gate;
- posisi/kecepatan relatif terhadap target;
- gate crossing success;
- collision/crash;
- out-of-bounds;
- trajectory deviation;
- smoothness/jerk dan penggunaan kontrol.

Tetapi Ground Truth harus dipisahkan dari policy observation. Tandai eksperimen yang menggunakan privileged state sebagai `privileged_development`; jangan menyebutnya camera/telemetry-only sim-to-real.

## 13. Baseline training cadence

| Subsystem | Baseline awal | Catatan |
|---|---:|---|
| Physics integration | 10 kHz (sesuai PRD utama) | Independent dari komunikasi/rendering |
| Python FC controller | 4 kHz provisional | Ikuti konfigurasi dan validasi parent PRD |
| MAVLink ATTITUDE | **20 Hz** | Input telemetry utama RL |
| RL policy action | 20 Hz awal | Sinkron dengan attitude telemetry baseline |
| Virtual RC link | 100 Hz awal | Zero-order hold dari action terakhir; configurable |
| FPV camera capture | 60 FPS awal | Bukan berarti policy harus berjalan 60 Hz |
| FPV visual policy | 20–30 Hz awal | Configurable; frame timestamp/age wajib tersedia |
| GCS display | 20–30 FPS | Tidak boleh mengendalikan physics |

Semua frekuensi adalah baseline desain. Untuk eksperimen, ukur sim-time rate dan wall-clock throughput terpisah.

---

# PART F — GROUND CONTROL STATION

## 14. Python Ground Control Station

GCS utama berada di dalam project. GCS tidak wajib menggunakan QGroundControl atau Mission Planner.

Panel minimum:

1. **FPV Viewer:** menampilkan frame yang telah melewati Virtual Video Link.
2. **Telemetry:** attitude, angular rates, heartbeat, battery voltage/current, RC channel bila tersedia.
3. **Flight state:** arming state dan mode simulasi.
4. **Link monitor:** MAVLink message rate, packet loss, latency, stale data, video FPS/drop count, RC link status.
5. **Simulation diagnostics:** ground-truth position/velocity, motor RPM/thrust, reward components — jelas diberi label debug/training dan tidak dicampurkan dengan telemetry FC.
6. **RL monitor:** episode, reward, action, policy inference time, training/evaluation status.

GCS bersifat observer. Pada V1, GCS tidak mengirim `arm`, `set_mode`, atau control commands melalui MAVLink. Jika kelak diperlukan, command channel harus dirancang dan diuji sebagai fitur terpisah.

### 14.1 External GCS compatibility (opsional)

Project dapat menyediakan UDP MAVLink mirror (default off) agar QGroundControl/Mission Planner dapat digunakan untuk debugging interoperabilitas. Ini bukan dependency runtime dan tidak menggantikan GCS internal Python. Output mirror harus berasal dari message bytes yang sama dengan jalur internal agar hasil tampilan dapat dibandingkan.

---

# PART G — FOLDER STRUCTURE UPDATE

## 15. Struktur folder yang disarankan

Struktur berikut menggabungkan parent PRD dan tambahan Virtual FPV Ecosystem. Nama boleh disesuaikan saat implementasi, tetapi batas modul harus dipertahankan.

```text
air65-rl-simulator/
│
├── README.md
├── PROMPT_AND_PRD.md
├── VIRTUAL_FPV_ECOSYSTEM_ADDENDUM.md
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
│   ├── communication/
│   │   ├── mavlink.yaml
│   │   ├── video_link.yaml
│   │   └── rc_link.yaml
│   └── rl/
│       ├── ppo_telemetry_attitude.yaml
│       ├── ppo_telemetry_video.yaml
│       └── ppo_gate_navigation.yaml
│
├── src/
│   └── air65sim/
│       ├── __init__.py
│       ├── app.py
│       ├── core/
│       │   ├── simulator.py
│       │   ├── clock.py
│       │   ├── state.py
│       │   ├── scheduler.py
│       │   └── events.py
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
│       ├── controller/
│       │   ├── rc_input.py
│       │   ├── rates.py
│       │   ├── filters.py
│       │   ├── pid.py
│       │   ├── feedforward.py
│       │   ├── anti_windup.py
│       │   └── motor_mixer.py
│       ├── sensors/
│       │   ├── imu.py
│       │   ├── gyro.py
│       │   ├── accelerometer.py
│       │   ├── estimator.py
│       │   ├── camera.py
│       │   └── noise.py
│       ├── communication/
│       │   ├── common.py
│       │   ├── mavlink/
│       │   │   ├── codec.py
│       │   │   ├── publisher.py
│       │   │   ├── receiver.py
│       │   │   ├── scheduler.py
│       │   │   ├── virtual_link.py
│       │   │   └── message_mapping.py
│       │   ├── video/
│       │   │   ├── transmitter.py
│       │   │   ├── receiver.py
│       │   │   ├── virtual_link.py
│       │   │   ├── frame_queue.py
│       │   │   └── image_effects.py
│       │   └── rc/
│       │       ├── transmitter.py
│       │       ├── receiver.py
│       │       ├── virtual_link.py
│       │       ├── channel_mapping.py
│       │       └── failsafe.py
│       ├── world/
│       │   ├── world.py
│       │   ├── gates.py
│       │   ├── obstacles.py
│       │   └── wind.py
│       ├── visualization/
│       │   ├── renderer.py
│       │   ├── procedural_air65.py
│       │   ├── fpv_camera.py
│       │   ├── scene.py
│       │   └── hud.py
│       ├── ground_control/
│       │   ├── app.py
│       │   ├── fpv_viewer.py
│       │   ├── telemetry_panel.py
│       │   ├── link_monitor.py
│       │   ├── simulation_debug.py
│       │   └── rl_monitor.py
│       ├── rl/
│       │   ├── env.py
│       │   ├── observation_adapter.py
│       │   ├── action_adapter.py
│       │   ├── reward.py
│       │   ├── callbacks.py
│       │   ├── train.py
│       │   └── evaluate.py
│       ├── data/
│       │   ├── provenance.py
│       │   ├── dataset.py
│       │   ├── flight_log.py
│       │   └── telemetry_log.py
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
├── scripts/
├── experiments/
│   ├── configs/
│   ├── checkpoints/
│   ├── evaluations/
│   └── tensorboard/
├── logs/
└── tests/
    ├── test_physics.py
    ├── test_controller.py
    ├── test_mavlink_codec.py
    ├── test_mavlink_rate.py
    ├── test_mavlink_observation_path.py
    ├── test_video_link.py
    ├── test_rc_link.py
    ├── test_no_ground_truth_leak.py
    ├── test_gcs_read_only.py
    └── test_reproducibility.py
```

## 16. Tanggung jawab modul komunikasi

| Modul | Tanggung jawab | Boleh menulis ke physics/FC? |
|---|---|---|
| `mavlink/publisher.py` | Memilih data FC dan membentuk MAVLink messages | Tidak |
| `mavlink/codec.py` | Encode/decode MAVLink bytes | Tidak |
| `mavlink/virtual_link.py` | Delay/loss/jitter/queue untuk telemetry | Tidak |
| `mavlink/receiver.py` | Menerima dan parse bytes di sisi laptop | Tidak |
| `video/transmitter.py` | Mengambil output kamera dan menyerahkan frame ke link | Tidak |
| `video/virtual_link.py` | Memodelkan karakteristik video transport | Tidak |
| `video/receiver.py` | Mengeluarkan frame yang benar-benar diterima | Tidak |
| `rc/transmitter.py` | Mengubah action/manual input menjadi RC channels | Tidak langsung; hanya kirim ke link |
| `rc/virtual_link.py` | Memodelkan RC packet transport | Tidak langsung; hanya kirim ke receiver |
| `rc/receiver.py` | Mengirim channel hasil link ke FC input boundary | Ya, melalui API RC input yang ditentukan |
| `rl/observation_adapter.py` | Membentuk observation hanya dari MAVLink receiver dan video receiver | Tidak |
| `ground_control/*` | Monitoring dan visualisasi | Tidak |

---

# PART H — RUNTIME, DETERMINISM, DAN KONFIGURASI

## 17. Runtime mode

Project minimal menyediakan mode berikut:

| Mode | Physics | FC | MAVLink internal | Video link | GCS GUI | Tujuan |
|---|---|---|---|---|---|---|
| `headless_state_rl` | On | On | On | Off | Off | RL telemetry-only training |
| `headless_visual_rl` | On | On | On | On/offscreen | Off | RL telemetry + visual training |
| `interactive_sim` | On | On | On | On | On | Monitoring dan manual flight |
| `evaluation` | On | On | On | Sesuai policy | Opsional | Benchmark dan replay |

Ketentuan:

- MAVLink internal wajib aktif untuk mode policy yang menggunakan telemetry.
- Kamera boleh berjalan offscreen saat visual RL training.
- GCS GUI dan external UDP mirror tidak boleh menjadi dependency training.
- Mengaktifkan GCS/renderer tidak boleh mengubah trajectory physics untuk seed/action yang sama, dalam batas toleransi numerik.

## 18. Configuration example

```yaml
vehicle:
  profile: air65_champion

simulation:
  mode: headless_state_rl
  physics_rate_hz: 10000
  controller_rate_hz: 4000
  deterministic: true
  random_seed: 12345

mavlink:
  enabled: true
  protocol_version: 2
  dialect: common
  attitude_rate_hz: 20
  heartbeat_rate_hz: 1
  sys_status_rate_hz: 2
  battery_status_rate_hz: 1
  rc_channels_raw_rate_hz: 20
  transport:
    mode: in_process_virtual_link
    latency_ms: 0.0
    jitter_ms: 0.0
    packet_loss_probability: 0.0
  external_udp_mirror:
    enabled: false
    host: 127.0.0.1
    port: 14550

video:
  enabled: false
  capture_rate_hz: 60
  resolution: [640, 480]
  link:
    latency_ms: 0.0
    jitter_ms: 0.0
    frame_drop_probability: 0.0

rc_link:
  enabled: true
  protocol_model: elrs_like_channel_link
  policy_action_rate_hz: 20
  transmitter_update_rate_hz: 100
  packet_rate_hz: 100
  latency_ms: 0.0
  jitter_ms: 0.0
  packet_loss_probability: 0.0
  failsafe_timeout_ms: 100

rl:
  observation_mode: telemetry_only
  policy_rate_hz: 20
  use_ground_truth_in_observation: false
  use_ground_truth_for_reward: true
```

Semua angka pada contoh selain data vendor yang sudah dicantumkan di parent PRD adalah **default engineering/test choices**. Simpan status dan provenance untuk parameter yang kelak dikalibrasi terhadap hardware.

## 19. Clocking dan scheduling

Pisahkan:

- physics simulation time;
- sensor sample time;
- FC control loop time;
- MAVLink publication time;
- RC packet time;
- camera capture time;
- video receive time;
- RL policy time;
- wall-clock/render time.

Dalam mode accelerated/headless, semua rate komunikasi harus dihitung berdasarkan simulation time. Jangan menggunakan `time.sleep()` sebagai clock fisika. Scheduler internal harus deterministic dan mendukung event pada timestamp simulasi.

MAVLink 20 Hz berarti satu message dijadwalkan setiap 50 ms simulation time. Pada physics 10 kHz, itu setara dengan 500 physics steps per interval, tetapi FC controller dan sensor dapat memiliki rate berbeda.

---

# PART I — VALIDATION DAN ACCEPTANCE CRITERIA

## 20. MAVLink validation

- [ ] MAVLink packet dibuat dan diparse sebagai bytes; RL tidak menerima object FC secara langsung.
- [ ] `ATTITUDE` dipublikasikan pada target 20 Hz simulation time.
- [ ] Unit test mengukur interval ATTITUDE rata-rata 50 ms dan mendeteksi jitter/drop sesuai profil link.
- [ ] `ATTITUDE` berasal dari FC estimator output, bukan ground truth.
- [ ] Euler angles dan angular rates menggunakan unit yang benar (rad dan rad/s).
- [ ] `time_boot_ms` monotonik berdasarkan simulation clock.
- [ ] Heartbeat, battery, status, dan RC messages hanya diterbitkan jika sumber datanya tersedia.
- [ ] Pesan stale/missing ditandai invalid oleh observation adapter.
- [ ] Link loss tidak menyebabkan penggunaan data lama seolah-olah data baru.
- [ ] Mengaktifkan GCS atau external UDP mirror tidak mengubah physics trajectory.
- [ ] MAVLink internal tetap berjalan pada headless telemetry-driven RL.

## 21. RL data-path validation

- [ ] RL observation hanya dibangun dari MAVLink Receiver/Parser dan Video Receiver (kecuali mode privileged yang diberi label eksplisit).
- [ ] Tidak ada import/reference langsung ke `PhysicsState` atau object internal `FlightController` dari policy/observation adapter.
- [ ] Test dapat memutus MAVLink link dan membuktikan observation menjadi stale/invalid.
- [ ] Test dapat mengubah latency/jitter/packet loss dan mengukur efeknya pada policy input.
- [ ] Ground truth hanya masuk reward/evaluator/logger pada mode sim-to-real.
- [ ] Policy action melewati Virtual RC Transmitter dan Virtual RC Link sebelum mencapai FC.
- [ ] Test memastikan agent tidak menulis motor RPM/thrust secara langsung pada pilot-level mode.
- [ ] Action rate, RC link rate, dan FC loop rate terpisah dan dapat dikonfigurasi.

## 22. Video validation

- [ ] Virtual camera pose mengikuti drone dan mount configuration.
- [ ] Frame yang dilihat RL berasal dari Virtual Video Receiver.
- [ ] Capture timestamp dan receive timestamp direkam.
- [ ] Frame queue tidak mengakumulasi backlog tanpa batas.
- [ ] Frame drop/latency dapat dikonfigurasi dan reproducible berdasarkan seed.
- [ ] Mematikan video tidak memengaruhi telemetry-only state RL.
- [ ] Visualizer tidak menulis kembali ke physics.

## 23. RC link validation

- [ ] RC channel mapping diuji pada min/mid/max.
- [ ] Throttle mapping non-negative dan tidak memakai asumsi stick center yang salah.
- [ ] Link update rate independen dari RL action rate.
- [ ] Latency, jitter, packet loss, quantization, timeout dan failsafe dapat diuji.
- [ ] Packet timeout memicu failsafe yang dikonfigurasi, bukan perilaku position-hold yang tidak didukung.
- [ ] RL action sampai ke FC melalui RC input boundary.

## 24. GCS validation

- [ ] GCS dapat menampilkan FPV frame hasil Virtual Video Receiver.
- [ ] GCS menampilkan ATTITUDE pada target rate dan menunjukkan data age.
- [ ] GCS membedakan FC telemetry dari simulation ground-truth diagnostics.
- [ ] GCS menampilkan packet rate, packet loss, latency, video FPS/drop, dan RC link status.
- [ ] GCS bersifat read-only pada V1.

## 25. End-to-end acceptance test

Skenario minimum:

1. Jalankan Air65 Champion dalam mode `interactive_sim`.
2. Pastikan Python FC menstabilkan drone berdasarkan virtual IMU.
3. Kirim RC input melalui Virtual RC Transmitter dan Virtual RC Link.
4. Pastikan empat motor merespons dan physics engine memperbarui pose drone.
5. Pastikan kamera mengikuti pose drone dan frame sampai ke FPV Viewer setelah melewati video link.
6. Pastikan FC estimated attitude dipublikasikan sebagai MAVLink ATTITUDE 20 Hz.
7. Pastikan laptop MAVLink receiver memparse packet yang diterima.
8. Pastikan RL Observation Adapter membentuk input dari MAVLink dan/atau frame yang diterima, tanpa membaca ground truth.
9. Pastikan GCS menampilkan telemetry dan video yang sama-sama diterima oleh laptop.
10. Ulangi dengan delay, jitter, packet loss, video frame drop, dan RC timeout.
11. Ulangi secara headless dan buktikan bahwa telemetry-driven RL tetap menerima MAVLink melalui virtual transport internal.

---

# PART J — SIM-TO-REAL MIGRATION PLAN

## 26. Prinsip migrasi

Tujuan arsitektur virtual ini adalah menjaga **interface RL tetap sama** saat transport virtual kelak diganti dengan transport hardware. Ini bukan jaminan bahwa policy akan langsung aman atau berhasil pada hardware.

| Virtual module | Padanan ketika hardware tersedia | Yang harus divalidasi |
|---|---|---|
| `VirtualVideoCamera` | Air65 camera/C03 | FOV, mount angle, resolution, exposure |
| `VirtualVideoLink` | VTX 5.8 GHz + receiver/capture | End-to-end latency, frame rate, interference, format |
| `VirtualMAVLinkLink` | UART/ELRS/telemetry transport yang benar-benar digunakan | Firmware support, message set, update rate, latency, loss |
| `VirtualRCLink` | Ranger Micro + ELRS receiver | Packet rate, channel mapping, latency, failsafe |
| `PythonFlightController` | FC firmware target | Controller semantics, estimator, arming/failsafe; bukan interchangeable tanpa porting |
| `RLObservationAdapter` | Hardware MAVLink parser + video receiver adapter | Format, units, timestamps, rate, sensor provenance |

### 26.1 MAVLink 20 Hz pada hardware

Sebelum policy diuji pada Air65 fisik, lakukan bench test dan log:

- actual `ATTITUDE` packets per second;
- inter-arrival time distribution;
- end-to-end telemetry latency;
- packet loss/stale rate;
- UART baud rate dan congestion;
- efek `mavlink_min_txbuff`/buffering sesuai firmware yang dipakai.

Jangan berasumsi bahwa `ATTITUDE` 20 Hz tersedia hanya karena simulator Python dapat menjadwalkannya pada 20 Hz. Gunakan versi firmware dan konfigurasi hardware yang dipin, lalu ukur.

### 26.2 Konflik konfigurasi ELRS/CRSF/MAVLink

Dokumentasi Betaflight MAVLink+ELRS yang dijadikan referensi menyebut mode ELRS MAVLink dan memperingatkan agar konfigurasi CRSF Serial RX dan MAVLink telemetry tidak dipaksakan bersamaan pada konfigurasi port yang sama. Oleh karena itu:

- Project virtual boleh memisahkan `VirtualRCLink` dan `VirtualMAVLinkLink` sebagai dua interface logis.
- Hal ini **tidak membuktikan** bahwa Air65 fisik dapat memakai kedua protocol pada UART/receiver yang sama secara bersamaan.
- Integrasi fisik kelak harus memilih port/interface yang kompatibel atau menentukan mode receiver/telemetry yang sesuai.
- Jangan mengunci desain hardware sebelum memeriksa wiring, UART availability, target firmware, dan dokumentasi versi yang tepat.

### 26.3 Tidak ada klaim safety/deployment

Policy yang berhasil di simulator belum otomatis layak diterbangkan. Deployment memerlukan validasi hardware, failsafe, latency, motor/propeller envelope, pilot override, test bertahap, area aman, dan prosedur keselamatan terpisah.

---

# PART K — ROADMAP IMPLEMENTASI ADDENDUM

## 27. Urutan pengembangan

Addendum ini tidak mengganti urutan utama physics dan controller pada parent PRD. Ia menambahkan jalur komunikasi virtual setelah interface sensor/FC mulai tersedia.

| Tahap | Pekerjaan | Output |
|---|---|---|
| V0 | Define data contracts & timestamps | Message schema dan clock contract |
| V1 | MAVLink codec + publisher/receiver loopback | Bytes dapat di-encode, dikirim, diterima, dan diparse |
| V2 | FC estimator → ATTITUDE publisher 20 Hz | Telemetry berasal dari estimated state |
| V3 | Virtual MAVLink link impairment | Latency/jitter/loss/stale handling |
| V4 | RL observation adapter via MAVLink | RL menerima telemetry melalui parser |
| V5 | Virtual RC transmitter/link/receiver | RL action kembali ke FC sebagai channel input |
| V6 | Virtual FPV camera + video link + viewer | Video end-to-end pada laptop virtual |
| V7 | Python GCS integration | FPV + MAVLink + RC/link monitor + RL status |
| V8 | End-to-end sim-to-real data-path validation | Bukti seluruh jalur mengikuti batas hardware interface |

MAVLink telemetry-only RL dapat diintegrasikan sebelum video pipeline selesai. Visual FPV RL baru diaktifkan setelah video receiver dan timestamp path tervalidasi.

---

# PART L — DEPENDENCIES DAN REFERENSI

## 28. Python dependencies tambahan

Tambahkan sesuai kebutuhan melalui `pyproject.toml`:

| Package | Peran | Status |
|---|---|---|
| `pymavlink` | MAVLink message encoding/decoding | Required untuk MAVLink feature |
| `numpy` | Image/data arrays dan numerik | Parent project dependency |
| `opencv-python` | Image processing/video display utilities | Optional; gunakan hanya jika diperlukan |
| `panda3d` | Rendering scene dan virtual camera | Parent project dependency |
| `gymnasium` | RL environment API | Parent project dependency |
| `torch` | Policy neural network | Parent project dependency |
| `stable-baselines3` | PPO/SAC baseline | Parent project dependency |
| GUI toolkit (mis. `PySide6`) | In-app GCS interface | Keputusan implementasi GUI; tetap Python package |

Jangan menjadikan QGroundControl, Mission Planner, `socat`, USB capture software, ELRS configurator, atau firmware eksternal sebagai runtime dependency simulator.

## 29. Referensi MAVLink dan Betaflight

Gunakan sumber berikut sebagai titik awal dan pin versi/commit ketika implementasi dimulai. Dokumentasi dan source code dapat berubah; jangan menganggap nama parameter, message group, atau perilaku dari versi berbeda selalu sama.

- Betaflight Telemetry documentation: https://betaflight.com/docs/development/Telemetry
- Betaflight MAVLink + ELRS guide: https://betaflight.com/docs/wiki/guides/current/MAVLinkELRS
- Betaflight CLI reference: https://betaflight.com/docs/wiki/guides/current/Cli
- Betaflight source repository: https://github.com/betaflight/betaflight
- MAVLink common message set: https://mavlink.io/en/messages/common.html
- MAVLink message definitions: https://github.com/mavlink/mavlink
- pymavlink: https://github.com/ArduPilot/pymavlink
- Gymnasium: https://gymnasium.farama.org/
- Stable-Baselines3: https://stable-baselines3.readthedocs.io/
- Panda3D: https://docs.panda3d.org/

### 29.1 Referensi hardware Air65 dari parent PRD

- BETAFPV Air65 II: https://betafpv.com/collections/air-series/products/air65-ii-brushless-whoop-quadcopter
- BETAFPV 0702 Brushless Motors (2026): https://betafpv.com/products/0702-brushless-motors-2026
- BETAFPV Matrix 1S 5IN1 II FC: https://betafpv.com/collections/brushless-flight-controller/products/matrix-1s-5in1-ii-brushless-flight-controller
- BETAFPV Air65 II CLI/Firmware support: https://support.betafpv.com/hc/en-us/articles/54654422544409-CLI-and-Firmware-for-Air65-II
- BETAFPV LAVA II 1S battery: https://betafpv.com/collections/batteries/products/lava-ii-1s-battery
- BETAFPV Air65 Champion frame: https://betafpv.com/products/air65-champion-brushless-whoop-frame
- BETAFPV Air65 II frame: https://betafpv.com/products/air65-ii-brushless-whoop-frame

---

# PART M — RISKS, OPEN QUESTIONS, DAN KEPUTUSAN

## 30. Risiko teknis

| Risiko | Dampak | Mitigasi |
|---|---|---|
| MAVLink telemetry lebih lambat dari target | RL menerima state yang stale | Scheduler 20 Hz, data-age tracking, latency test, stale rejection |
| Simulator menerbitkan data yang tidak tersedia di FC fisik | Sim-to-real gap | Message provenance; larang ground-truth leakage |
| RL bypass MAVLink dan membaca FC object | Eksperimen tidak mewakili laptop/hardware path | Architectural boundary + automated test |
| FPV frames terlalu ideal | Policy gagal pada video fisik | Model latency, frame drop, noise, exposure dan domain randomization |
| RC link terlalu ideal | Policy sensitif saat link nyata terganggu | Latency/jitter/loss/failsafe profiles |
| MAVLink publisher menghambat physics loop | Nondeterminism dan throughput turun | Queue/buffer terpisah, bounded queue, non-blocking publisher |
| GCS/rendering mengubah trajectory | Evaluasi tidak reproducible | Read-only consumer, same-seed trajectory regression |
| Betaflight hardware tidak dapat memberi 20 Hz sesuai harapan | Policy input berbeda saat migrasi | Ukur firmware target; jadikan rate hardware sebagai acceptance gate |
| ELRS/CRSF/MAVLink port conflict | Integrasi fisik tidak sesuai diagram | Audit UART/protocol mode sebelum hardware integration |

## 31. Open questions yang tidak memblokir simulator V1

1. GUI toolkit GCS internal: PySide6 dengan Panda3D terpisah/embedded, atau UI Panda3D penuh.
2. Posisi dan sudut mount kamera pada unit fisik. Resolusi dan FOV sudah mengikuti datasheet C03 (`reference_data/camera_reference_c03.yaml`).
3. Video pipeline target (60 FPS atau nilai lain) setelah karakteristik kamera/receiver fisik diketahui.
4. RC packet rate profile yang akan dijadikan default eksperimen; harus configurable.
5. Apakah custom/simulator-only MAVLink debug messages diperlukan untuk position/ground-truth diagnostics. Default: tidak mengirim ground truth ke telemetry flight-controller channel.
6. Versi/commit Betaflight yang dijadikan referensi tetap untuk verifikasi message mapping dan target hardware ATTITUDE rate.
7. Jalur hardware nyata untuk MAVLink dan RC/ELRS yang kompatibel dengan konfigurasi Air65 target.

## 32. Keputusan yang sudah final untuk V1

- [x] Simulation-only; tidak ada real hardware.
- [x] Satu root project; seluruh orchestration dan modul aplikasi menggunakan Python.
- [x] Python Flight Controller bergaya Betaflight, bukan firmware Betaflight asli.
- [x] Air65 Physics Engine menjadi sumber ground truth.
- [x] FC estimator menjadi sumber estimated attitude/rate.
- [x] RL receives state feedback through MAVLink receiver/parser.
- [x] RL does not read FC/Physics internal objects directly.
- [x] RL action returns through Virtual RC Transmitter and Virtual RC/ELRS Link.
- [x] Visual RL receives frames through Virtual Video Receiver.
- [x] MAVLink ATTITUDE target is 20 Hz in simulator.
- [x] GCS internal Python is a read-only consumer of telemetry/video.
- [x] Ground truth is permitted for training reward/evaluation, not sim-to-real policy observation.
- [x] Internal MAVLink path remains enabled in headless telemetry-driven RL.
- [x] Physical hardware integration and claims of safe deployment remain out of scope.

---

# APPENDIX A — MASTER IMPLEMENTATION PROMPT

Gunakan prompt ini ketika meminta AI coding agent mengembangkan addendum pada repository AIR65 Python FPV Simulator.

```text
You are implementing the Virtual FPV Ecosystem addendum for AIR65 Python FPV Simulator.

PROJECT CONSTRAINTS
- Keep the entire application source in one Python project/root folder.
- Do not require external simulators, external flight-controller firmware, Betaflight SITL, ELRS hardware, video capture hardware, Gazebo, AirSim, Unity, or Unreal.
- The flight controller is a Python implementation inspired by Betaflight concepts. Never describe it as real Betaflight firmware or bit-exact emulation.
- Preserve the parent PRD's measured Air65 hardware data and provenance rules.

MANDATORY DATA FLOW
1. Physics Engine owns ground-truth vehicle state.
2. Virtual IMU samples physics and provides noisy/delayed sensor data.
3. FC estimator/controller consumes virtual sensor data and RC channels.
4. FC telemetry publisher creates MAVLink messages from estimated FC state and available FC/battery data.
5. MAVLink bytes pass through a virtual transport model and are decoded by the laptop-side MAVLink receiver.
6. RL observation adapter MUST consume state feedback from the MAVLink receiver/parser. It must not access FlightController or PhysicsEngine objects directly.
7. Virtual FPV camera frames must pass through Virtual Video Link and Virtual Video Receiver before reaching visual RL policy or FPV Viewer.
8. RL actions must pass through Virtual RC Transmitter and Virtual RC/ELRS Link before reaching the FC RC input boundary.
9. Ground truth may be used by reward/evaluation during training, but must not leak into sim-to-real policy observations.
10. Internal Python GCS is a read-only consumer. It must not alter physics, controller state, or RL actions.

MAVLINK REQUIREMENTS
- Use pymavlink or an equivalent Python MAVLink codec.
- Baseline protocol: MAVLink 2, common dialect.
- Publish ATTITUDE at 20 Hz simulation time (50 ms interval) as a simulator design choice.
- ATTITUDE must use FC estimated attitude and estimated angular rates, not ground truth.
- Use radians and radians/second as required by MAVLink ATTITUDE.
- Keep HEARTBEAT, SYS_STATUS, BATTERY_STATUS and optional VFR_HUD/RC_CHANNELS_RAW rates configurable.
- Do not invent GPS data for Air65. Do not label physics ground-truth position as native FC GPS/local-position telemetry.
- Track simulation timestamp, receive timestamp, sample age, invalid/stale packets and packet loss.
- Internal MAVLink path must stay active in headless RL modes that use telemetry. External UDP mirror and GCS GUI may be disabled.

VIDEO AND RC REQUIREMENTS
- Virtual Video Link must support configurable latency, jitter, frame drops, bounded frame queue and optional visual degradation.
- Virtual RC Link must support configurable update rate, latency, jitter, packet loss, channel quantization and failsafe timeout.
- RC channels and motor outputs are different signals. Do not encode RC channels as motor outputs.
- Baseline RL pilot-level action is roll/pitch/yaw/throttle; it must pass through the virtual RC link and Python flight controller.
- Do not implement bit-exact ExpressLRS or 5.8 GHz RF simulation unless specifically scoped and validated later.

TIMING BASELINE
- Physics: parent PRD target.
- FC controller: parent PRD target.
- MAVLink ATTITUDE: 20 Hz.
- RL policy action: 20 Hz initial baseline.
- Virtual RC link: 100 Hz initial configurable experiment.
- FPV camera capture: 60 FPS initial configurable experiment.
- GCS refresh: 20-30 FPS.
- Use simulation clock for deterministic scheduled messages; do not use wall-clock sleeps for physics scheduling.

IMPLEMENTATION QUALITY
- Keep modules separate and typed.
- Use bounded queues and non-blocking consumers so telemetry/video/GCS cannot stall physics.
- Add unit tests for MAVLink serialization, 20 Hz rate, estimator provenance, packet loss/stale-data handling, no ground-truth leakage, RC routing, video frame routing, and GCS read-only behavior.
- Add deterministic end-to-end tests.
- Keep every non-vendor parameter marked as design_choice, estimated, or measured with provenance.
- Do not fabricate unknown physical data.
- Implement incrementally; do not generate placeholder modules that claim functionality they do not yet have.

FIRST IMPLEMENTATION MILESTONE
Implement only the data contracts, MAVLink codec, 20 Hz ATTITUDE publisher, virtual MAVLink link, laptop-side receiver/parser, and tests proving that the RL observation adapter receives parsed MAVLink bytes rather than direct FC state. Do not start with a large GUI or visual RL network.
```

---

# APPENDIX B — IMPLEMENTATION CHECKLIST

### Data path
- [ ] FC estimator → MAVLink ATTITUDE publisher.
- [ ] MAVLink encoder produces valid bytes.
- [ ] Virtual link applies configured impairments.
- [ ] Laptop receiver parses bytes.
- [ ] RL adapter uses parsed messages only.
- [ ] GCS observes the same telemetry stream.
- [ ] Video frame passes through virtual video receiver.
- [ ] RL action passes through virtual RC link.

### Sim-to-real discipline
- [ ] Observation schema documented independently from simulator internals.
- [ ] All policy inputs are available through intended physical interfaces.
- [ ] Ground-truth fields are blocked from policy observation in sim-to-real mode.
- [ ] Data rates and latency are recorded per experiment.
- [ ] Hardware-specific assumptions are marked and tested before physical migration.

### Performance and determinism
- [ ] Physics loop is not blocked by telemetry or video queues.
- [ ] Headless mode preserves telemetry-driven observation path.
- [ ] Same seed/action sequence remains reproducible with fixed link impairment seed.
- [ ] Link impairment randomness uses a separate deterministic RNG stream from physics randomness.
- [ ] GCS enabled/disabled does not change physics trajectory.

