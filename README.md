# Dùng quay lui hỗ trợ tìm chỗ đỗ ô tô trong trung tâm thương mại

Bài tập lớn môn **IT3160 Trí tuệ nhân tạo** (Đại học Bách khoa Hà Nội), **Nhóm 7** (5 thành viên).

Khi một ô tô đi vào bãi đỗ xe của trung tâm thương mại (TTTM), chương trình xem bãi đang còn những ô trống nào, rồi dùng **thuật toán quay lui (backtracking)** để tìm **ô trống gần cổng nhất** và chỉ đường cho xe đi tới đó. Nếu nhiều xe vào nối tiếp nhau (mỗi xe cách nhau 5 giây), xe sau sẽ không bị dẫn tới ô mà xe trước đang đi tới.

![Giao diện mô phỏng: 2 xe đang đi tới 2 ô trống khác nhau](docs/giao-dien.png)

---

## Mục lục

1. [Mục tiêu](#1-mục-tiêu)
2. [Cấu trúc thư mục](#2-cấu-trúc-thư-mục)
3. [Dữ liệu](#3-dữ-liệu)
4. [Cài đặt](#4-cài-đặt)
5. [Cách chạy](#5-cách-chạy)
6. [Thuật toán hoạt động thế nào](#6-thuật-toán-hoạt-động-thế-nào)
7. [Phân công trong nhóm](#7-phân-công-trong-nhóm)
8. [Lỗi thường gặp](#8-lỗi-thường-gặp)

---

## 1. Mục tiêu

- **Đầu vào:** bản đồ bãi xe dạng lưới 12 hàng × 36 cột, được tạo ra từ ảnh camera thật của bộ dữ liệu PKLot. Mỗi ô của lưới cho biết đó là lối đi, ô đỗ trống, ô đã có xe, v.v.
- **Đầu ra:** với mỗi xe đi vào cổng: ô đỗ được chọn, số bước phải đi và lời chỉ đường dễ hiểu, ví dụ `Đi thẳng lên 5 ô -> Rẽ trái 4 ô -> Rẽ lên 1 ô vào chỗ đỗ (Hàng 5, Cột 31)`.
- **Giải thuật AI dùng trong bài:** tìm kiếm **quay lui** có **cắt nhánh** (nhánh cận), dùng khoảng cách Manhattan để ước lượng quãng đường còn lại.
- **Mô phỏng:** giao diện 2D cho thấy xe di chuyển trên bản đồ, và có thể xem từng bước quay lui đang thử đường nào, lùi lại ở đâu, cắt nhánh ở đâu.

## 2. Cấu trúc thư mục

```
parking_car/
├── README.md                       <- file bạn đang đọc
├── tv4_backtracking_multi_car.py   <- TV4: thuật toán quay lui + chạy demo trên terminal
├── tv5_simulator_gui.py            <- TV5: giao diện mô phỏng 2D (dùng Tkinter)
├── docs/
│   └── giao-dien.png               <- ảnh chụp giao diện dùng trong README
└── 5_grid/                         <- DỮ LIỆU BẢN ĐỒ: KHÔNG có trên GitHub, phải tự thêm vào (xem mục 3)
    ├── 2012-09-11_15_16_58_jpg.rf.61d961a8....csv
    ├── 2012-09-11_15_16_58_jpg.rf.61d961a8....png
    └── ... (3.128 file .csv và 3.128 file .png)
```

Ghi chú:

- `tv5_simulator_gui.py` gọi các hàm trong `tv4_backtracking_multi_car.py`, nên **hai file .py phải nằm cùng một thư mục** và không được đổi tên file TV4.
- Mã nguồn phần xử lý ảnh, nhận diện ô trống và dựng lưới (TV1, TV2, TV3) **chưa được đưa lên GitHub**. Repo hiện chỉ có kết quả cuối của phần đó là thư mục dữ liệu `5_grid`.

## 3. Dữ liệu

### 3.1. Nguồn gốc

Dữ liệu gốc là bộ ảnh bãi đỗ xe **PKLot** trên Kaggle:
<https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset>

Nhóm xử lý ảnh qua các bước sau để ra bản đồ lưới:

```
Ảnh gốc 640x640
  -> Nắn phối cảnh (Homography) để nhìn bãi xe từ trên xuống
  -> Đặt khuôn 209 ô đỗ, đánh dấu ô nào trống, ô nào có xe
  -> Ma trận chi tiết 98x120
  -> Thu gọn thành lưới 12x36 (mỗi ô đỗ = đúng 1 ô lưới)  =>  thư mục 5_grid
```

### 3.2. Thư mục `5_grid`

- Gồm **3.128 file `.csv`**, mỗi file là bản đồ bãi xe tại một thời điểm (tên file bắt đầu bằng ngày giờ chụp, từ 11/09/2012 đến 20/11/2012). Mỗi file `.csv` có một file `.png` cùng tên để xem bằng mắt; chương trình chỉ đọc file `.csv`.
- Mỗi file `.csv` có **12 dòng × 36 cột**, mỗi giá trị là một số từ 0 đến 4:

| Giá trị | Màu trên giao diện | Ý nghĩa                              |
|:------:|--------------------|---------------------------------------|
| 0      | xám đậm            | Chặn: không đi qua, không đỗ được     |
| 1      | xám sáng           | Lối đi: xe chạy trên các ô này        |
| 2      | xanh lá            | Ô đỗ đang trống: đích đến hợp lệ      |
| 3      | đỏ                 | Ô đỗ đã có xe                         |
| 4      | xanh dương         | Ngoài ảnh: camera không nhìn thấy     |

- Bố cục bãi xe giống nhau ở mọi file: **194 ô lối đi, 209 ô đỗ, 27 ô chặn, 2 ô ngoài ảnh**. Chỉ có trạng thái của 209 ô đỗ (trống hay có xe) là thay đổi theo thời gian.
- **Cổng vào** là ô lối đi ở góc dưới bên phải: **Hàng 11, Cột 35** (hàng và cột đếm từ 0).

### 3.3. Lấy dữ liệu về máy

Thư mục `5_grid` khá nặng (hơn 6.000 file) nên không để trên GitHub. Xin nhóm file **`5_grid.zip`** (khoảng 5 MB), rồi giải nén vào **bên trong thư mục `parking_car`**, sao cho có đường dẫn `parking_car/5_grid/...csv` như sơ đồ ở mục 2.

## 4. Cài đặt

### 4.1. Cần có

- **Python 3.9 trở lên** (đã chạy thử với Python 3.12 và 3.13).
- **Tkinter** (thư viện vẽ giao diện, thường có sẵn khi cài Python). Ngoài ra **không cần cài thêm thư viện nào** bằng `pip`.

Kiểm tra nhanh trong terminal:

```bash
python3 --version
python3 -c "import tkinter; print('Tkinter OK')"
```

> Trên **Windows**, gõ `python` (hoặc `py`) thay cho `python3` ở mọi lệnh trong file này.

Nếu dòng thứ hai báo lỗi `No module named 'tkinter'`:

- **Windows / macOS:** cài lại Python từ <https://www.python.org/downloads/> (bộ cài này có sẵn Tkinter).
- **macOS dùng Homebrew:** `brew install python-tk`
- **Ubuntu / Debian:** `sudo apt install python3-tk`

### 4.2. Tải mã nguồn

```bash
git clone https://github.com/nylh6/parking_car.git
cd parking_car
```

(Không dùng git thì bấm nút **Code > Download ZIP** trên GitHub rồi giải nén.)

Sau đó thêm thư mục `5_grid` vào như hướng dẫn ở mục 3.3. Kiểm tra:

```bash
ls 5_grid | head -3        # macOS / Linux
dir 5_grid                 # Windows
```

Nếu thấy tên các file `.csv` là đã đúng.

## 5. Cách chạy

Luôn mở terminal **ở trong thư mục `parking_car`** rồi mới chạy lệnh.

### 5.1. Demo trên terminal (TV4)

```bash
python3 tv4_backtracking_multi_car.py
```

Chương trình lấy bản đồ đầu tiên trong `5_grid` (140/209 ô có xe), cho **3 xe** vào cổng, mỗi xe cách nhau **5 giây**, xe chạy 1 ô/giây. Kết quả in ra sẽ giống như sau (đã rút gọn):

```
 • File bản đồ thực tế : 2012-09-11_15_16_58_jpg.rf.61d961a86c9a16694403dfcb72cd450c.csv
 • Hiện trạng ban đầu  : 140/209 xe đang đỗ (69 ô trống)
 • Cổng xe đi vào      : Hàng 11, Cột 35
 • Giây  0s : [Xe 1 nối tiếp vào cổng]
   - Quay lui chọn ô (Hàng 5, Cột 31) — cách 10 bước (dự kiến giây 10s đỗ xong)
   - Chỉ dẫn lái xe : Đi thẳng lên 5 ô -> Rẽ trái 4 ô -> Rẽ lên 1 ô vào chỗ đỗ (Hàng 5, Cột 31)
 • Giây  5s : [Xe 2 nối tiếp vào cổng]
   - Quay lui chọn ô (Hàng 2, Cột 32) — cách 12 bước (dự kiến giây 17s đỗ xong)
 • Giây 10s : ✅ Xe 1 ĐÃ ĐỖ VÀO Ô (Hàng 5, Cột 31) -> Bản đồ tăng lên 141/209 xe (còn 68 ô trống).
 ...
```

Để thử bản đồ khác hoặc số xe khác, sửa dòng cuối của file `tv4_backtracking_multi_car.py`:

```python
run_demo_sequential_cars(frame_index=0, num_cars=3, interval_sec=5)
#                        ^ số thứ tự bản đồ (0..3127)   ^ số xe   ^ số giây giữa 2 xe
```

### 5.2. Giao diện mô phỏng (TV5)

```bash
python3 tv5_simulator_gui.py
```

Một cửa sổ hiện ra với bản đồ bãi xe ở giữa (giống ảnh đầu README). Các nút:

| Nút | Tác dụng |
|-----|----------|
| `◀ Trước`, `Sau ▶`, ô nhập số + `Mở` | Chọn 1 trong 3.128 tình huống bãi xe (đánh số 0..3127) |
| `Bãi thoáng (140/209)` | Mở tình huống #0: bãi còn nhiều chỗ |
| `Bãi đông (205/209)` | Mở tình huống #1: chỉ còn 4 chỗ |
| `Còn đúng 1 chỗ` | Mở tình huống #2270: còn 1 chỗ trống duy nhất |
| `Kín 100%` | Mở tình huống #187: hết chỗ, xe không vào được |
| `🚗 Cho Xe vào bãi` | Thả 1 xe vào cổng. Xe sau phải cách xe trước ít nhất 5 giây; trong lúc chờ, nút đổi thành `⏳ Đợi ...s` |
| `🔍 Xem Quay lui dò đường` | Chạy chậm từng bước của thuật toán quay lui trên bản đồ hiện tại |
| `↺ Làm lại bản đồ` | Xóa các xe vừa thả, đưa bản đồ về trạng thái ban đầu |

Cách đọc màn hình:

- Mỗi xe là một **chấm tròn có số** (1, 2, 3...); đường **nét đứt** là quãng đường xe còn phải đi.
- Ô đích chỉ đổi từ **xanh lá sang đỏ khi xe đã đỗ xong**, không đổi trong lúc xe còn đang chạy.
- Khi bấm `🔍 Xem Quay lui dò đường`:
  **chấm xanh** = ô đang nằm trên nhánh đang thử,
  **chấm xám** = ô đã thử rồi lùi lại (quay lui),
  **ô vuông viền cam** = nhánh bị cắt vì chắc chắn không ngắn hơn đường đã tìm được,
  **đường xanh đậm** = đường ngắn nhất tìm được cuối cùng.
- Ô chữ bên dưới bản đồ ghi nhật ký: xe nào vào lúc nào, đi tới ô nào, chỉ đường ra sao, đỗ xong lúc nào.

## 6. Thuật toán hoạt động thế nào

Toàn bộ thuật toán nằm trong hàm `find_path_backtracking()` của file `tv4_backtracking_multi_car.py`.

**Bài toán:** xe đứng ở cổng (Hàng 11, Cột 35). Tìm đường đi **ít bước nhất** tới một ô đỗ trống.

**Luật di chuyển:**

- Mỗi bước, xe đi sang 1 trong 4 ô kề bên: lên, xuống, trái, phải.
- Xe chỉ được chạy trên **lối đi (1)**. Bước cuối cùng được rẽ từ lối đi vào **ô đỗ trống (2)** nằm sát lối đi.
- Không đi lại ô đã đi trên cùng một đường (tránh đi vòng tròn).

**Các bước quay lui:**

1. **Đã tới ô trống?** Nếu đường này ngắn hơn đường tốt nhất đang có thì lưu lại. Dừng nhánh này.
2. **Cắt nhánh (nhánh cận):** lấy `số bước đã đi + khoảng cách Manhattan tới ô trống gần nhất`. Nếu con số này **không nhỏ hơn** độ dài đường tốt nhất đã tìm được, nhánh này chắc chắn không tốt hơn, nên **bỏ luôn**, không đi tiếp.
3. **Thử từng hướng:** sắp 4 hướng theo thứ tự hướng nào gần ô trống hơn thì thử trước (để sớm có một đường tốt, nhờ đó cắt được nhiều nhánh hơn). Với mỗi hướng hợp lệ:
   - **Thử (choose):** bước vào ô đó, thêm vào đường đang đi.
   - **Đi sâu:** gọi đệ quy từ ô mới.
   - **Quay lui (backtrack):** rút bước vừa đi ra khỏi đường, để thử hướng khác.

Ngoài ra, thuật toán ghi lại số bước ít nhất từng đi tới mỗi ô. Nếu lần sau tới lại ô đó mà tốn nhiều bước hơn hoặc bằng thì bỏ qua, vì đi tiếp cũng không ra đường ngắn hơn.

Hàm trả về: đường đi (danh sách tọa độ), số bước, số lần thử (`explored`), số lần lùi lại (`backtracks`) và thời gian chạy (ms).

**Khi có nhiều xe vào nối tiếp:**

- Mỗi xe vào cổng cách xe trước 5 giây.
- Các ô mà những xe trước **đang đi tới** (chưa đỗ xong) bị loại khỏi danh sách đích của xe sau (tham số `reserved_spots`), nên hai xe không bao giờ tranh cùng một ô.
- Khi xe đỗ xong, ô đó chuyển từ 2 (trống) sang 3 (có xe) trên bản đồ.
- Tốc độ xe: 1 ô/giây ở bản terminal, 1,2 ô/giây ở bản giao diện.

**Các hàm chính:**

| Hàm (file TV4) | Làm gì |
|----------------|--------|
| `load_grid_csv(path)` | Đọc 1 file `.csv` thành lưới số 12×36 |
| `discover_dataset_files()` | Liệt kê tất cả file `.csv` trong `5_grid` (xếp theo tên, tức theo thời gian) |
| `find_entry_gate(grid)` | Tìm cổng vào (ô lối đi ở góc dưới phải) |
| `count_parking_spots(grid)` | Đếm số ô có xe và số ô trống |
| `find_path_backtracking(grid, start, reserved_spots)` | Thuật toán quay lui tìm ô trống gần nhất |
| `summarize_route_for_humans(path)` | Đổi đường đi thành lời chỉ đường tiếng Việt |
| `run_demo_sequential_cars(...)` | Chạy demo nhiều xe trên terminal |

## 7. Phân công trong nhóm

| Thành viên | Phụ trách | File trên GitHub |
|-----------|-----------|------------------|
| TV1 | Tiền xử lý ảnh PKLot: lọc nhiễu, nắn phối cảnh (Homography), lấy tọa độ các ô đỗ | Chưa có |
| TV2 | Nhận diện ô trống / có xe, giả lập dòng thời gian và xe vào cổng | Chưa có |
| TV3 | Dựng bản đồ lưới 2D, cập nhật trạng thái ô theo thời gian, dữ liệu giả để thử | Chưa có (kết quả là thư mục `5_grid`) |
| TV4 | Thuật toán quay lui + cắt nhánh (nhánh cận), xử lý nhiều xe | `tv4_backtracking_multi_car.py` |
| TV5 | Giao diện mô phỏng, tích hợp, kiểm thử, báo cáo và slide | `tv5_simulator_gui.py` |

## 8. Lỗi thường gặp

| Thông báo lỗi | Nguyên nhân và cách sửa |
|---------------|-------------------------|
| `Không tìm thấy file .csv nào trong thư mục 5_grid!` | Chưa có dữ liệu. Giải nén `5_grid.zip` vào trong thư mục `parking_car` (mục 3.3). |
| `ModuleNotFoundError: No module named 'tkinter'` | Máy thiếu Tkinter. Xem cách cài ở mục 4.1. Bản terminal (5.1) vẫn chạy được mà không cần Tkinter. |
| `ModuleNotFoundError: No module named 'tv4_backtracking_multi_car'` | File TV4 bị đổi tên hoặc không nằm cùng thư mục với file TV5. |
| `python3: command not found` hoặc `'python3' is not recognized` (Windows) | Dùng `python` hoặc `py` thay cho `python3`. |
| `No such file or directory: 'tv5_simulator_gui.py'` | Terminal đang ở sai thư mục. Gõ `cd` tới thư mục `parking_car` rồi chạy lại. |

---

*Khi nộp bài, có thể sao chép file này thành `readme.txt` theo yêu cầu của môn học.*
