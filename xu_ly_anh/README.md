# Xử lý ảnh bãi đỗ xe (PKLot, bố cục 1)

Chuyển ảnh camera 640x640 thành bản đồ lưới 12x36 (`5_grid`) cho thuật toán tìm đường.

```
Ảnh gốc -> chỉnh phối cảnh -> lưới 211 ô -> nhận diện trống/có xe -> ma trận 12x36
```

Giải thích chi tiết từng file: [GIAI_THICH_CODE.md](GIAI_THICH_CODE.md)

## Cài đặt

```bash
pip install opencv-python numpy openpyxl
```

## Chạy (mở terminal trong thư mục `xu_ly_anh`)

Một ảnh (kết quả nằm trong `out/result/`):

```bash
python parking_pipeline.py duong_dan_anh.jpg
```

Toàn bộ tập train: tải [PKLot](https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset), đặt thư mục `train/` vào `xu_ly_anh/`, rồi:

```bash
python process_train.py train 5 flow
```

Bản đồ lưới nằm trong `out/train_l1/flow/5_grid/`.

## File

| File | Việc |
|---|---|
| `parking_pipeline.py` | Xử lý 1 ảnh: trạng thái ô, lối đi, ma trận |
| `process_train.py` | Chạy hàng loạt |
| `step13_demo.py` | Căn ảnh, nhận diện trống/có xe |
| `step14_route.py` | Mạng lối đi và cổng |
| `step5`, `step6`, `step11`, `step12`, `gridcells.py` | Dựng dữ liệu nền một lần (kết quả đã có sẵn trong `out/`) |
| `view_results.py`, `csv_to_xlsx.py` | Xem kết quả |
| `test_route.py` | Kiểm tra mạng lối đi |

Muốn chạy lại `step5`, `step11`, `step12` cần ảnh chỉnh tay và lưới vẽ tay (không kèm trong repo).
Độ chính xác nhận diện khoảng 92% trên các ô có nhãn PKLot. Chỉ dùng cho góc camera bố cục 1.
