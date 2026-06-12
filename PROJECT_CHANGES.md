# Tong hop thay doi giua project moi va project cu

Tai lieu nay so sanh hai thu muc:

- Project moi: `D:\MMDB\Animal_Retrieval`
- Project cu: `D:\MMDB\Animal_Retrieval_Old\Animal_Retrieval`

Muc tieu cua tai lieu la tom tat nhung diem project moi da thay doi, cai tien hoac mo rong so voi project cu.

## 1. Tong quan nhanh

| Hang muc | Project cu | Project moi |
|---|---|---|
| Dataset audio | 2,260 file `.wav` | 2,260 file `.wav` |
| File raw | 1,130 file | 1,130 file |
| File processed | 1,130 file | 1,130 file |
| So thu muc loai | Giu nguyen | Giu nguyen |
| Bo dac trung | 34 chieu | 34 chieu, giu nguyen |
| Don vi luu DB | 1 vector / 1 file | nhieu vector window / 1 file |
| Search query | 1 vector toan file | nhieu query window |
| Metric retrieval | Euclidean + Cosine toan bo vector | Mixed metric: MFCC cosine, Spectral/ZCR Euclidean |
| UI debug | Waveform, Spectrogram, Comparison chart | Feature scores, Feature vectors, MFCC Debug |
| README | Chua co | Da them README |

Ket luan ngan gon: **dataset va cach trich xuat dac trung co ban khong doi, nhung project moi thay doi manh o cach index, cach retrieval, cach tinh similarity va cach hien thi debug.**

## 2. Dataset va cau truc thu muc

Hai project deu co cung tap du lieu audio:

```text
Animal-Sound/
  Aslan/
  Aslan_Processed/
  Bear/
  Bear_Processed/
  Cat/
  Cat_Processed/
  ...
```

Cac thu muc loai va thu muc `_Processed` deu ton tai o ca hai project. Khong co thay doi lon ve mat dataset.

Diem khac biet nam o cach project moi **su dung** dataset:

- Project cu co the doc raw folder, tien xu ly va tao file processed neu chua co.
- Project moi chi quet truc tiep cac folder co hau to `_Processed`.
- Project moi xem moi file processed la nguon de cat thanh nhieu window khi index.

## 3. Bo dac trung am thanh

File `extract_audio_features.py` cua hai project giong nhau. Bo feature van gom 34 chieu:

| Nhom dac trung | So chieu | Y nghia |
|---|---:|---|
| MFCC mean | 13 | Trung binh cac he so MFCC, mo ta am sac chinh |
| MFCC std | 13 | Do bien thien cua MFCC theo thoi gian |
| Spectral centroid mean/std | 2 | Do sang/toi cua am thanh |
| Spectral rolloff mean/std | 2 | Vung tan so chua phan lon nang luong |
| Spectral bandwidth mean/std | 2 | Do rong pho tan so |
| ZCR mean/std | 2 | Tan suat tin hieu cat truc 0, lien quan den do rung/nhieu |

Tong cong:

```text
13 + 13 + 2 + 2 + 2 + 2 = 34 features
```

Nhu vay, project moi **khong thay bo feature**, ma thay cach:

- cat file thanh window,
- chuan hoa feature,
- chia feature thanh cac nhom MFCC, Spectral, ZCR,
- chon metric rieng cho tung nhom.

## 4. Thay doi ve tien xu ly audio

### Project cu

Trong `pre_processing.py`, ham `clean_audio_signal(y, sr)` xu ly theo huong dua moi audio ve do dai co dinh:

```text
Band-pass filter -> trim silence -> cat/pad ve DURATION = 5 giay -> normalize
```

Neu file dai hon 5 giay, project cu chon doan 5 giay co nang luong cao nhat. Neu file ngan hon 5 giay, project cu pad them im lang vao giua.

### Project moi

Project moi doi ham thanh:

```python
clean_audio_signal(y, sr, max_duration=15.0)
```

Pipeline moi:

```text
Band-pass filter -> trim silence -> neu dai hon max_duration thi cat doan nang luong cao -> normalize
```

Diem khac:

- Khong ep moi audio thanh dung 5 giay nua.
- Cho phep giu audio ngan/dai linh hoat hon.
- Viec file qua ngan duoc xu ly rieng trong `app.py` va `indexer.py` bang cach pad du 1 window.
- Project moi phu hop hon voi retrieval theo nhieu window.

## 5. Thay doi ve database va indexing

### Project cu

`indexer.py` cu tao bang:

```text
id
file_path UNIQUE
label
34 feature columns
```

Moi file audio chi tao **mot vector dac trung**.

Quy trinh:

```text
Doc raw audio folder
-> tien xu ly neu chua co file processed
-> luu file processed
-> trich xuat 1 vector feature cho ca file
-> luu 1 dong vao MySQL
```

### Project moi

`indexer.py` moi tao lai bang moi moi lan index:

```text
id
file_path
window_index
label
34 feature columns
UNIQUE(file_path, window_index)
```

Moi file audio duoc cat thanh nhieu window:

```python
WINDOW_SEC = 1.0
HOP_SEC = 0.5
```

Quy trinh moi:

```text
Doc cac folder *_Processed
-> load tung file processed
-> neu ngan hon 1 giay thi pad cho du 1 window
-> cat thanh window 1 giay, truot 0.5 giay
-> trich xuat 34 feature cho tung window
-> luu moi window thanh 1 dong trong MySQL
```

Diem cai tien:

- DB bieu dien chi tiet hon vi moi file co nhieu doan am thanh.
- Retrieval co the so khop theo tung doan, khong bi phu thuoc vao mot vector trung binh cua ca file.
- Phu hop voi am thanh dong vat vi tieng keu co the chi xuat hien o mot vai doan trong file.

Diem can luu y:

- Project moi dung `DROP TABLE IF EXISTS audio_features`, nen index lai se xoa bang cu.
- `get_db_stats()` van dem so dong trong bang, nen tren UI con so DB co the la **so window feature rows**, khong hoan toan la so file rieng biet.
- Project moi chi quet `_Processed`, nen neu them raw audio moi thi can dam bao da co file processed tuong ung.

## 6. Thay doi ve thuat toan retrieval

### Project cu: Hybrid Euclidean + Cosine toan vector

Project cu xu ly query thanh 1 vector:

```text
upload audio
-> preprocess
-> get_features(y_clean)
-> query_vector 34 chieu
```

Sau do so voi DB:

```python
db_scaled = scaler.fit_transform(db_matrix)
query_scaled = scaler.transform(query_vector.reshape(1, -1))[0]

euclid_dists = distance.euclidean(query_scaled, row)
cosine_dists = distance.cosine(query_scaled, row)

hybrid_dists = alpha * euclid_norm + (1 - alpha) * cosine_dists
```

Ket qua lay top K dong co distance nho nhat.

Han che:

- Query la 1 vector ca file, DB cu cung la 1 vector ca file nen don gian nhung de mat thong tin theo thoi gian.
- Neu file co doan im lang, nhieu, hoac tieng keu chi xuat hien ngan, vector ca file de bi lech.
- UI co slider `alpha` de chon trong so Euclidean, nhung nguoi dung kho biet nen chon bao nhieu.
- Metric dung chung cho ca 34 chieu, chua phan biet MFCC, Spectral va ZCR.

### Project moi: Window-based Mixed Metric

Project moi xu ly query theo window:

```text
upload audio
-> preprocess
-> cat thanh window 1 giay, hop 0.5 giay
-> trich xuat feature cho tung query window
```

DB cung da duoc index theo window, nen don vi so khop la:

```text
query window <-> database window
```

Sau khi chuan hoa bang `StandardScaler`, vector 34 chieu duoc tach thanh 3 nhom:

```text
MFCC:     0:26
Spectral: 26:32
ZCR:      32:34
```

Metric moi:

```python
mfcc_dist = cosine(MFCC)
spectral_dist = euclidean(Spectral) / sqrt(6)
zcr_dist = euclidean(ZCR) / sqrt(2)

final_dist = 0.7 * mfcc_dist + 0.2 * spectral_dist + 0.1 * zcr_dist
```

Sau do:

```text
Voi moi query window:
  voi moi file trong DB:
    chon DB window giong nhat cua file do

Voi moi file:
  avg_dist = trung binh distance qua cac query window

Sap xep top K theo avg_dist tang dan
```

Similarity moi:

```python
similarity = 1 / (1 + avg_dist)
```

Diem cai tien:

- So khop dung cung don vi window giua query va DB.
- MFCC duoc uu tien 70% vi la dac trung nhan dang am sac quan trong nhat.
- Spectral va ZCR van duoc giu lai de bo sung thong tin ve pho tan so va tinh vat ly cua tin hieu.
- Average pooling giup file co nhieu window giong on dinh duoc danh gia cao hon file chi co mot window giong rat manh.
- `cdist` giup tinh khoang cach vector hoa nhanh hon cach lap tung dong bang `distance.cosine`.

## 7. Thay doi ve ket qua tra ve API

### Project cu

API `/api/search` tra ve:

```text
results:
  rank
  label
  file_path
  hybrid_score
  similarity
  euclid_score
  cosine_score

charts:
  waveform_raw
  waveform_clean
  spectrogram
  comparison
```

### Project moi

API `/api/search` tra ve them nhieu thong tin debug:

```text
results:
  rank
  label
  file_path
  hybrid_score
  similarity
  mfcc_score
  spectral_score
  zcr_score
  mfcc_similarity
  spectral_similarity
  zcr_similarity

charts:
  feature_similarity
  comparison
  mfcc_detail

debug_tables:
  mfcc

mfcc_debug:
  query_steps
  selected_windows
  selected_logmel
  selected_mfcc_heatmap
```

Thay doi nay giup project moi khong chi tra ve top 5, ma con co du thong tin trung gian de giai thich vi sao ra ket qua do.

## 8. Thay doi ve giao dien web

### Project cu

Giao dien cu co:

- Upload audio.
- Slider Top K.
- Slider `alpha (Euclidean weight)`.
- Nut search.
- Result list.
- Tab `Charts`.
- Tab `Waveform`.
- Hien thi waveform goc, waveform sau preprocess, spectrogram va chart so sanh vector.

### Project moi

Giao dien moi bo slider `alpha` va thay bang cac thanh phan debug ro hon:

- Result card hien thi rieng:
  - MFCC similarity
  - Spectral similarity
  - ZCR similarity
  - similarity tong
- Tab `Feature Scores`.
- Tab `Feature Vectors`.
- Bang MFCC similarity table.
- Nut `MFCC Debug`.
- Modal MFCC Debug hien thi lon hon, gom:
  - cac buoc tinh MFCC tu query audio,
  - selected window pair table,
  - Log-Mel comparison giua query window va DB window,
  - MFCC heatmap comparison,
  - MFCC mean/std vector chart,
  - MFCC similarity table.

Y nghia:

- Project cu phu hop de xem tin hieu am thanh.
- Project moi phu hop hon de bao cao va debug retrieval, vi no trinh bay cac dac trung duoc dung de so khop.

## 9. MFCC Debug moi

Project moi them mot man hinh debug rieng cho MFCC.

Phan 1: mo ta cach tinh MFCC tu query audio:

1. Load and visualize audio signal.
2. Pre-emphasis.
3. Framing.
4. Windowing.
5. FFT.
6. Apply Mel-filterbank.
7. DCT to MFCC.

Phan 2: debug retrieval cho top results:

- `Selected Window Pair Table`: cho biet query window nao duoc so voi DB window nao.
- `Best MFCC`: MFCC similarity cua cap window dang duoc ve.
- `Avg MFCC`: MFCC similarity trung binh qua cac query window.
- `Selected Window Log-Mel Comparison`: so sanh nang luong tren thang Mel.
- `Selected Window MFCC Heatmap Comparison`: so sanh ma tran MFCC theo thoi gian.
- `MFCC vector chart`: so sanh vector MFCC mean/std.
- `MFCC similarity table`: cho thay tung chieu MFCC giong query bao nhieu phan tram.

Day la thay doi quan trong de dap ung yeu cau:

```text
Present the intermediate results produced during the audio retrieval process.
```

## 10. Tai lieu README

Project moi them file `README.md`, trong do co:

- yeu cau cai dat,
- cach tao virtual environment,
- cach cai dependencies,
- cach cau hinh MySQL,
- cach chuan bi du lieu,
- cach index database,
- cach chay app,
- cach su dung UI,
- loi thuong gap,
- cau truc project.

Project cu khong co README tuong duong.

## 11. Nhung file gan nhu khong doi

| File | Trang thai |
|---|---|
| `extract_audio_features.py` | Giong nhau |
| `database.py` | Giong nhau |
| `requirements.txt` | Giong nhau |

`config.py` gan nhu giong nhau, khac chu yeu o mat khau MySQL:

- Project cu: password rong.
- Project moi: password local da duoc dien san.

Luu y: neu nop bai hoac dua code len GitHub, khong nen de mat khau MySQL that trong `config.py`. Nen chuyen sang `.env` hoac ghi placeholder.

## 12. Loi ich cua project moi so voi project cu

1. Retrieval phu hop hon voi du lieu am thanh dong vat.

   Tieng dong vat thuong ngan, co the chi xuat hien o mot vai doan. Window-based retrieval giup bat duoc cac doan giong nhau tot hon.

2. DB va query cung mot don vi so khop.

   DB moi luu window, query moi cung cat window. Cach nay nhat quan hon so voi lay mot vector query so voi cac bieu dien khac nhau.

3. Metric co y nghia hon.

   MFCC, Spectral va ZCR co tinh chat khac nhau nen dung metric rieng:

   - MFCC: cosine de so huong/mau am sac.
   - Spectral: Euclidean de do sai khac gia tri sau chuan hoa.
   - ZCR: Euclidean vi chi co 2 chieu vat ly.

4. Ket qua top 5 on dinh hon.

   Diem cuoi la trung binh qua cac query window, giup tranh truong hop mot file chi giong mot doan nho nhung lai duoc day len qua cao.

5. Co kha nang giai thich ket qua.

   UI moi co bang va bieu do de giai thich:

   - diem theo nhom feature,
   - vector MFCC,
   - tung chieu MFCC,
   - query window va DB window duoc chon,
   - cac buoc tao MFCC.

## 13. Nhung diem can chu y trong project moi

1. `app.py` hien kha dai va con giu nhieu block code cu dang comment.

   Nen can nhac tach bot thanh module rieng neu muon code gon hon:

   - `retrieval.py`
   - `debug_charts.py`
   - `mfcc_debug.py`

2. Indexer moi xoa bang cu moi lan index.

   Day la hanh vi co chu dich, nhung can noi ro trong bao cao hoac UI de tranh mat du lieu ngoai y muon.

3. Thong ke DB tren UI co the dang dem window rows.

   Vi bang moi luu nhieu window cho mot file, cau `SELECT COUNT(*) FROM audio_features` khong con la so file duy nhat nua.

4. Config dang co mat khau local.

   Neu chia se project, nen thay bang:

   ```python
   "password": "your_mysql_password"
   ```

5. Project moi phu thuoc vao folder `_Processed`.

   Neu them file raw moi, can chay preprocessing hoac dam bao file da nam trong thu muc processed truoc khi index.

## 14. Tom tat cuoi cung

Project cu la mot he thong retrieval co ban:

```text
1 audio file -> 1 feature vector -> Euclidean/Cosine hybrid -> top K
```

Project moi la mot he thong retrieval theo window va co debug:

```text
1 audio file -> nhieu query windows
DB file -> nhieu DB windows
MFCC/Spectral/ZCR mixed metric
average pooling theo query windows
top K files
feature scores + MFCC debug charts
```

Do do, project moi tot hon project cu o cac diem:

- so khop chi tiet hon,
- phu hop hon voi audio ngan va khong dong nhat,
- giai thich duoc ket qua trung gian,
- dap ung tot hon yeu cau bao cao project,
- UI ro hon cho viec demo va bao ve.
