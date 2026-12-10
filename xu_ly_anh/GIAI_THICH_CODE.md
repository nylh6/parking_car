# Giải thích hệ thống xử lý ảnh bãi đỗ xe (bố cục 1)

Mục tiêu: từ ảnh camera cố định của bãi đỗ xe, tạo ra **ma trận số** cho biết ô đỗ nào trống, ô nào có xe, đâu là lối đi và cổng, để thuật toán tìm đường chạy trên đó.

Ý tưởng cốt lõi: camera cố định nên **vị trí 211 ô đỗ biết trước**. Phần khó (căn ảnh, vẽ lưới, dựng lối đi) làm **một lần**. Với mỗi ảnh mới chỉ cần: chỉnh ảnh → nhìn từng ô → ghi trạng thái.

---

## 1. Sơ đồ tổng thể

```
PHẦN A. DỰNG MỘT LẦN (tạo dữ liệu nền trong out/)

 ảnh gốc 2.jpg + ảnh bạn chỉnh 3.png ──► step5_homography.py ──► H_l1.npy         (ma trận chỉnh phối cảnh)
 nhãn PKLot + H_l1.npy ───────────────► step6_map_h.py ───────► l1h_map.json      (vùng lối đi để lấy màu nền đất)
 H_l1.npy ────────────────────────────► step11_export.py ─────► H2_expanded.npy    (khung mở rộng toàn ảnh)
                                                              ► expanded_clean.png
 lưới 7.png + khung ghép 8.webp ──────► step12_composite.py ──► composite_map.json (211 ô + ma trận khung ghép)
                                          └─ gọi gridcells.py (extract_cells: tách ô từ lưới kẻ tay)

PHẦN B. CHẠY CHO MỖI ẢNH

 process_train.py (vòng lặp 3.128 ảnh)
   └─► parking_pipeline.process(img)
         ├─► step13_demo.classify(img)  chỉnh ảnh + xét trạng thái 211 ô
         ├─► step13_demo.draw(...)      tô màu lên ảnh
         └─► step14_route (adj, pos)    mạng lối đi (dựng khi nạp module)
   ├─► to_matrix / base_matrix          ma trận pixel 98×120
   └─► grid_matrix                      ma trận theo khung 12×36
        │
        ▼
 flow/1..5, states.csv, matrices.npz, grid_matrices.npz, graph.json
        │
        ▼
 thuật toán tìm đường của bạn (đọc ma trận)
```

Các file nền nằm trong `out/`: `H_l1.npy`, `H2_expanded.npy`, `composite_map.json`, `l1h_map.json`. Pipeline chỉ đọc các file này, không cần ảnh gốc của bạn nữa.

---

## 2. Các khái niệm dùng trong code

- **Homography (ma trận H, 3×3)**: phép biến đổi phối cảnh. `cv2.warpPerspective(ảnh, H, kích_thước)` đưa ảnh sang khung mới. Ở đây dùng để "ép thẳng" ảnh camera nhìn xiên, khiến ô đỗ thành hình chữ nhật thẳng.
- **SIFT + RANSAC**: SIFT tìm điểm đặc trưng trong ảnh, đối sánh hai ảnh được các cặp điểm tương ứng. RANSAC loại cặp sai và tìm ma trận H khớp nhất với phần còn lại (inlier).
- **Không gian màu Lab**: khoảng cách màu trong Lab gần với cảm nhận của mắt. Dùng để so "ô này có khác màu nền đất không".
- **Các khung toạ độ** (rất dễ nhầm):
  - *ảnh gốc* 640×640 (camera),
  - *khung H* 426×451 (ảnh bạn chỉnh phối cảnh và cắt),
  - *khung mở rộng* 833×825 (H2: toàn bộ ảnh gốc sau chỉnh, không cắt),
  - *khung ghép* 832×659 (khung ghép bạn tự làm, lưới 7.png vẽ trên khung này),
  - *khung có đệm* (khung ghép cộng thêm lề trái/phải 60, trên 40, dưới 80 px để chứa đường hai bên và cổng; toạ độ trong `result.json` thuộc khung này).

---

## 3. Phần A: dựng dữ liệu nền (chạy một lần)

> Các file này đọc ảnh của bạn trong thư mục tạm `C:\Users\Admin\AppData\Local\Temp\claude\...\images`. Muốn chạy lại thì ảnh phải còn ở đó, hoặc sửa biến `D` trong từng file.

### step5_homography.py: tìm ma trận chỉnh phối cảnh
- **Tác dụng:** tìm phép biến đổi từ ảnh gốc 2.jpg sang ảnh bạn đã chỉnh (vertical -13, horizontal -14, rồi cắt) trong 3.png. Nhờ vậy không cần biết công thức của phần mềm chỉnh ảnh.
- **Cách chạy trong code:**
  1. Đọc hai ảnh. Tạo SIFT (tối đa 4.000 điểm) và đối sánh bằng `BFMatcher.knnMatch(k=2)`.
  2. Lọc theo tỉ lệ: giữ cặp khi khoảng cách tốt nhất < 0,75 lần khoảng cách tốt nhì (loại cặp mơ hồ).
  3. `cv2.findHomography(..., RANSAC, 3.0)`: ngưỡng 3 px.
  4. Nếu số inlier ≥ 15 thì lưu `out/H_l1.npy` và tạo `h_check.png` (ảnh gốc sau khi chỉnh, chồng lên ảnh của bạn) kèm sai khác điểm ảnh trung bình để tự kiểm.
- **Kết quả đã đo:** 788 inlier trên 870 cặp, sai khác trung bình 3,6/255.

### step6_map_h.py: vùng lối đi trong khung H
- **Tác dụng:** tạo `l1h_map.json`, trong đó `grid` là lưới 8 px phân loại **0 = đi được (đường nhựa), 1 = cỏ, 2 = ô đỗ**. Pipeline chỉ dùng ô giá trị 0 để lấy màu nền đất.
- **Cách chạy:**
  1. Nhãn PKLot (hộp ô, định dạng COCO) của ảnh có nhiều ô nhất (100 ô) làm mẫu. Mỗi hộp được đưa qua H bằng `perspectiveTransform`; chỉ giữ ô nằm trọn trong khung 426×451 (71 ô).
  2. Gom ô thành hàng theo toạ độ y (cách nhau > 25 px là hàng mới).
  3. Lấy 40 ảnh cùng bố cục, chỉnh bằng H, rồi **trung vị theo từng pixel** (`np.median`): xe di chuyển nên bị loại, còn lại nền sạch.
  4. Thu nền về lưới 8 px, đổi sang HSV; pixel có H trong (30, 90) và S > 50 là cỏ.
  5. Ô đỗ được đánh dấu 2.
  6. Tự kiểm: dựng thành phần liên thông của ô giá trị 0, lấy thành phần lớn nhất, đếm ô đỗ chạm nó.
- **Ra:** `l1h_map.json`, cùng ảnh `l1h_aligned.png`, `l1h_lines.png`, `l1h_grid.png`.

### step11_export.py: khung mở rộng H2
- **Tác dụng:** tạo ma trận `H2 = T @ H` đưa **toàn bộ** ảnh gốc 640×640 sang một khung đủ lớn (833×825) để không bị cắt mất phần nào.
- **Cách chạy:**
  1. Đưa bốn góc ảnh gốc qua H, lấy hộp bao `lo..hi`.
  2. `T` là phép tịnh tiến (và co nếu hộp > 1.400 px) để góc trên trái của hộp thành (0,0).
  3. `H2 = T @ H`, lưu `H2_expanded.npy`, và lưu `expanded_clean.png` (ảnh 2.jpg qua H2, nền trắng) để bạn kẻ thêm lưới.
- **Lưu ý:** đoạn cuối file vẽ lưới cũ lên `expanded_with_old_grid.png` và **đọc `out/user_grid2.json`** (sinh bởi step10). Nếu file đó không có thì step11 sẽ lỗi. Phần này chỉ để minh hoạ, không ảnh hưởng đến H2.

### gridcells.py: hàm `extract_cells(g)` tách ô từ lưới kẻ tay
- **Tác dụng:** đọc ảnh PNG nền trong suốt (lưới bạn vẽ), trả về danh sách ô, mỗi ô có `band` (dải), `row`, `col`, `poly` (4 đỉnh).
- **Thuật toán, theo thứ tự:**
  1. `ink` = pixel có alpha > 128 (nét kẻ).
  2. **Nét ngang** `hm`: phép mở (`MORPH_OPEN`) với nhân 1×25 giữ lại phần dài ngang, loại nét dọc.
  3. **Nét dọc** `vm`: lấy nét còn lại sau khi trừ nét ngang đã nở ra, rồi đóng (`MORPH_CLOSE`, nhân 9×1) để nối các chỗ nét dọc bị đường ngang cắt.
  4. `lines()`: mỗi thành phần liên thông đủ dài (ngang ≥ 250 px, dọc ≥ 40 px) là một đường; `cv2.fitLine(DIST_HUBER)` khớp thành một đường thẳng (điểm + hướng), giữ thêm phạm vi `x0..x1`, `y0..y1`.
  5. **Chia dải:** sắp các đường dọc theo y giữa; khoảng cách > 40 px là dải mới. Gán đường ngang vào dải theo khoảng y của các đường dọc trong dải đó.
  6. **Gộp đường dọc bị đứt:** các đường cách nhau < 10 px tại độ cao giữa dải coi là một (giữ đường dài hơn).
  7. **Tạo ô:** với mỗi cặp đường dọc kề nhau, chọn các đường ngang phủ cột đó và nằm trong khoảng dọc của chính cột (cách này xử lý lưới bị lệch ở chỗ ghép). Mỗi cặp đường ngang liên tiếp tạo một hàng ô; giao điểm các đường cho 4 đỉnh.
  8. Dải chỉ có một đường ngang thì kéo xuống đáy ảnh.

### step12_composite.py: đưa 211 ô về khung mở rộng
- **Tác dụng:** tạo `composite_map.json`, gồm ma trận khung ghép → khung mở rộng và 211 ô ở cả hai khung.
- **Cách chạy:**
  1. SIFT (12.000 điểm) giữa khung ghép 8.webp và `expanded_clean.png`, lọc tỉ lệ 0,8.
  2. Lặp RANSAC để bóc từng "mảnh" (nhóm điểm theo cùng một phép biến đổi). Thực tế chỉ ra **1 mảnh** (1.751 inlier trên 1.876 điểm khớp), nên khung ghép chỉ là một homography duy nhất.
  3. `extract_cells(7.png)` ra 211 ô trong khung ghép (`poly_comp`); đưa qua ma trận mảnh ra khung mở rộng (`poly`).
  4. Lưu `label` (nhãn mảnh theo từng khối 4 px) cho trường hợp nhiều mảnh.
  5. Tự kiểm: dựng lại khung ghép từ khung mở rộng và so với 8.webp (sai khác 2,4/255).
- **Ra:** `composite_map.json` với `H` (danh sách ma trận), `comp_size` (832×659), `cells`: mỗi ô có `band`, `row`, `col`, `piece`, `poly`, `poly_comp`.

---

## 4. Phần B: chạy cho mỗi ảnh

### step13_demo.py: phần lõi xử lý ảnh
Dù tên là "demo", **pipeline nhập trực tiếp từ file này**: `classify`, `draw`, `cells`, `Hc`, `cw`, `ch`.

**Khi nạp module** (chỉ một lần):
- `T1 = 26`, `T2 = 0.55`: hai ngưỡng của quy tắc so màu.
- Đọc `H2_expanded.npy`, `H_l1.npy`, `composite_map.json` (`cells`, `Hc` là ma trận khung ghép, kích thước khung ghép `cw`, `ch`).
- `pe`: đa giác từng ô trong khung mở rộng; `pcomp`: đa giác trong khung ghép (nguyên).
- `lane`: vùng lối đi. Lấy lưới `g` của `l1h_map.json`, phóng về khung 426×451, chỉ giữ ô giá trị 0 và bỏ 136 hàng trên cùng (vùng không có nhãn), rồi đưa sang khung mở rộng bằng `H2 @ inv(H_l1)`.
- `valid`: vùng khung mở rộng có ảnh thật (ảnh trắng 640×640 đưa qua H2).
- `masks`: với mỗi ô, một mặt nạ vùng **70% giữa ô** (co đa giác về tâm), tính một lần.

**`classify(img640)`**
1. `e = warpPerspective(img640, H2, (833, 825))`: ảnh đã chỉnh.
2. Đổi sang Lab. `ground = median(lab[lane & valid])`: màu nền đất **của chính ảnh này** (bù ánh sáng từng thời điểm).
3. `far` = pixel có khoảng cách màu tới `ground` > 26.
4. Với mỗi ô: nếu dưới 50% vùng ô nằm trong ảnh thật → `None` (không rõ). Ngược lại → `True` (có xe) nếu hơn 55% pixel trong vùng ô là `far`, `False` (trống) nếu không.

**`draw(e, res)`**: đưa `e` về khung ghép (`WARP_INVERSE_MAP` với `Hc`), tô đỏ ô có xe, xanh ô trống, bỏ qua ô `None`, trộn trong suốt 40%, vẽ viền ô và dòng đếm số ô có xe.

Khối `__main__` chạy demo và đo độ chính xác với nhãn PKLot (không dùng khi chạy pipeline).

### step14_route.py: mạng lối đi
Khi nạp module (không cần gọi hàm) dựng đồ thị lối đi từ hình học của 211 ô:
- `P`: đa giác từng ô trong khung ghép. `tops`, `bots`: mép trên của hàng 0 và mép dưới của hàng cuối của mỗi cột trong dải. `curve` nội suy thành hàm `yt[b](x)`, `yb[b](x)`.
- `ly(i, x)`: độ cao lối ngang thứ i. Lối 0 nằm 28 px trên dải 0; các lối còn lại ở **giữa khe** giữa mép dưới dải trước và mép trên dải sau. `yd(x)`: đường dưới, cách đáy dải cuối 28 px.
- `XL`, `XR`: x của đường trái và phải (lệch 30 px ra ngoài ô ngoài cùng).
- **Nút:** `G` (cổng, góc dưới phải), `BL` (góc dưới trái), `('Lf', i)` và `('R', i)` (đầu trái và phải của lối i), `('A', k)` (điểm trên lối nơi ô k nối vào), `('S', k)` (tâm ô k).
- **Cạnh:** ô k nối vào lối `i = band + row` (hàng trên của dải nối lối phía trên, hàng dưới nối lối phía dưới); lối ngang nối các điểm theo x (hai chiều); đường dưới `G → BL`; đường phải và trái đi lên nối các đầu lối.
- Hằng `PL, PT, PR, PB = 60, 40, 60, 80`: lề; `pad(im)` thêm lề trắng; `P2(toạ độ)` cộng lề.
- `route(free)`: Dijkstra từ `G` tới ô trống gần nhất. **Pipeline không gọi hàm này**, nó chỉ dùng cho demo và `test_route.py`.

### parking_pipeline.py: gom thành sản phẩm
- **`edges()`**: đổi danh sách kề thành danh sách cạnh `{a, b, w, kind, oneway}`. Với `TWO_WAY = True` mọi cạnh đều hai chiều (gộp cặp hai hướng thành một). `kind` là `access` (lối → ô), `road` (đường dọc hoặc dưới) hoặc `lane` (lối ngang).
- **`process(img)`** (hàm chính, trả về `(result, aligned, overlay)`):
  1. `classify` → ảnh đã chỉnh + trạng thái.
  2. `aligned`: ảnh đã chỉnh đưa về khung ghép rồi thêm lề (sạch, không tô).
  3. `overlay`: như trên nhưng tô trạng thái, vẽ lối đi (vàng) và cổng (chấm tím).
  4. `slots`: mỗi ô có `id` dạng `b0r0c28`, `band/row/col`, `state` (`occupied`, `empty`, `unknown`), `poly`, `center` (đã cộng lề), `attach`.
  5. `nodes`: toạ độ các nút; `edges`.
- **`base_matrix(result)`**: ma trận pixel gồm lối đi (vẽ mọi cạnh, độ dày 2 ô vuông 8 px).
- **`to_matrix(result, base)`**: sao chép nền và tô đa giác từng ô bằng giá trị trạng thái (2 trống, 3 có xe, 4 không rõ), ô đỗ vẽ sau cùng nên đè lên lối đi. Ra ma trận 98×120.
- **`gate_cell(result)`**: ô cổng `[hàng, cột]`.
- **`grid_matrix(result)`** (ma trận theo khung bạn vẽ, 12×36):
  - Tính số hàng và cột của từng dải.
  - `pitch` = khoảng cách cột trung vị; `off[b]` = độ lệch cột của dải b so với dải bắt đầu xa nhất bên trái (đo theo tâm ô).
  - Hàng: lối 0, hàng ô của dải 0, lối 1, … , lối cuối. Cột 0 và cột cuối là đường trái, phải.
  - Lối ngang và hai đường dọc = 1; mỗi ô đỗ nằm ở `[hàng, 1 + off + col]` với giá trị trạng thái; ô lưới không có ô đỗ = 0.
  - Trả về `(M, cells, gate)`: ma trận, `id` → `[hàng, cột]`, và ô cổng `[11, 35]`.
- **Khối `__main__`**: chạy một ảnh, ghi `aligned.png`, `overlay.png`, `result.json`, `matrix.npy/csv`, `matrix_info.json`, `grid.csv`, `grid_info.json`; có kiểm tra: mọi ô đỗ kề một ô lối đi, và từ cổng tới được mọi ô.

### process_train.py: chạy hàng loạt
1. Đọc tham số: tập (`train`), số ảnh overlay lưu (5), `flow`, giới hạn số ảnh.
2. **Lọc bố cục 1:** lấy ảnh train có nhiều ô nhất làm mẫu, tâm ô làm tròn theo lưới 20 px thành một tập. Ảnh nào có độ giao / độ hợp > 0,5 với tập mẫu thì thuộc bố cục 1 (3.128 ảnh).
3. Với mỗi ảnh: `process(img)`; ghi `graph.json` ở ảnh đầu (cố định cho mọi ảnh); `to_matrix`, `grid_matrix`; nếu `flow` thì ghi 5 thư mục `1_original` … `5_grid` (ảnh `.jpg`/`.png` và ma trận `.csv`); ghi một dòng vào `states.csv` (chuỗi `o/e/u`).
4. Cuối cùng gói tất cả ma trận vào `matrices.npz` (98×120) và `grid_matrices.npz` (12×36).
5. `savecsv` bỏ qua file đang bị khoá (ví dụ đang mở trong Excel) thay vì dừng cả lượt chạy.

---

## 5. File tiện ích

| File | Tác dụng |
|---|---|
| `view_results.py` | Đọc `matrices.npz`: không tham số = tóm tắt; số hoặc tên = ảnh màu của một ảnh; `all` = mỗi ảnh ra một `.png` và một `.csv` vào `per_image/` |
| `csv_to_xlsx.py` | Đổi ma trận `.csv` thành bản đồ 2D trong Excel (tô theo giá trị bằng định dạng có điều kiện; ma trận nhỏ thì ô to hơn) |
| `test_route.py` | Kiểm tra mạng lối đi: mọi ô tới được từ cổng; đường một chiều đúng hướng; chọn đúng khi chỉ có một ô trống |

---

## 6. File thử nghiệm đã thay thế (không nằm trong luồng chạy)

| File | Đã thử gì |
|---|---|
| `step1_overlay.py` | Ảnh gốc → tìm vạch bằng Hough, vẽ khung ô theo nhãn gốc (vạch nhiễu, bỏ) |
| `step2_align.py` | Tự đoán góc xoay hàng ô cho từng bố cục (chỉ bố cục có hướng hàng đơn giản mới đúng) |
| `step3_classify.py` | CNN nhỏ phân loại ô trống/có xe: 94,6% trên test, không dùng trong luồng chính |
| `step4_map.py` | Bản đồ + lưới với phép xoay -1° (thay bằng khung phối cảnh) |
| `step5b_overlay.py` | Kiểm tra hộp ô PKLot đi qua H có trùng xe trong ảnh của bạn |
| `step7_color.py` | Thử quy tắc so màu với nền đất, tìm ngưỡng 26 và 0,55 trên tập valid (92% khi đo trên test) |
| `step8_grid.py` | Tách lưới kẻ tay đầu tiên (5.png) bằng Hough |
| `step9_demo.py` | Demo với lưới đầu tiên |
| `step10_grid2.py` | Tách lưới 6.png (dùng `gridcells.py`), tạo `user_grid2.json` |

Ngưỡng 26 và 0,55 ở `step13_demo.py` **sao chép tay** từ kết quả của `step7_color.py`; sửa ở step7 sẽ không tự đổi pipeline.

---

## 7. Độ chính xác và giới hạn (để trả lời câu hỏi)

- Quy tắc so màu đúng khoảng **92%** (91,9% trên 4.400 ô có nhãn PKLot của tập test; ngưỡng chọn trên tập valid).
- Sai nhiều với xe xám hoặc đen gần màu nhựa đường, và bóng râm. Chưa xem từng ô sai.
- Chỉ đúng với **bố cục 1** và camera cố định. Bãi khác thì phải làm lại lưới và ma trận H.
- Hai dải trên cùng và vùng ngoài nhãn PKLot chưa có số đo độ chính xác.
- Lối ngang đặt **giữa khe** các dải theo cấu trúc bản vẽ, chưa đo thực tế; khoảng cách tính bằng pixel, chưa đổi ra mét.
- Hướng đi: mặc định mọi lối 2 chiều (`TWO_WAY = True`); ma trận số không lưu hướng.
