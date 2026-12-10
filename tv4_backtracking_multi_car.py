"""
TV4: Thuật toán Quay lui (Backtracking) tìm chỗ đỗ xe & Quản lý xe vào cổng.

Quy ước đúng 5 giá trị ô trên bản đồ lưới 12x36:
    0 (xám đậm)   : chặn - không đi qua / không đỗ được
    1 (xám sáng)  : lối đi - xe di chuyển trên các ô này
    2 (xanh lá)   : ô đỗ trống - đích đến hợp lệ
    3 (đỏ)        : ô có xe - đã có xe đỗ
    4 (xanh dương): ngoài ảnh - vùng ngoài phạm vi camera

Quy tắc vận hành đồng nhất với giao diện TV5:
- Người dùng chủ động yêu cầu cho từng xe vào cổng (không tự động sinh xe).
- Xe sau bấm vào phải đủ khoảng cách tối thiểu 5.0 giây so với xe vào trước mới được phép qua cổng.
- Khi xe đang lăn bánh trên lối đi (1): bản đồ 2D giữ nguyên trạng thái 100%.
- Đúng thời điểm xe đi vào nằm gọn trong ô đỗ: ô đó mới đổi từ Trống (2) -> Có xe (3).

Chạy trực tiếp:
    python tv4_backtracking_multi_car.py
"""

import csv
from pathlib import Path
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 5 hằng số trạng thái bản đồ chuẩn của bộ dữ liệu
BLOCKED = 0
ROAD = 1
EMPTY_SPOT = 2
OCCUPIED = 3
OUT_OF_VIEW = 4

# Thông số vận hành dùng chung cho cả TV4 và TV5
GATE_GAP_SEC = 5.0             # Khoảng cách tối thiểu giữa 2 xe qua cổng: 5.0 giây
CAR_SPEED_CELLS_PER_SEC = 1.2  # Vận tốc di chuyển của xe trên lối đi (ô / giây)


# ==============================================================================
# 1. ĐỌC DỮ LIỆU BẢN ĐỒ TỪ FILE CSV TRONG THƯ MỤC 5_grid
# ==============================================================================

def load_grid_csv(csv_path):
    """Đọc file .csv thành ma trận số nguyên 2 chiều grid[hàng][cột]."""
    grid = []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            values = [int(float(cell.strip())) for cell in row if cell.strip() != ""]
            if values:
                grid.append(values)
    return grid


def discover_dataset_files(folder_path=None):
    """Lấy danh sách các file .csv bản đồ trong thư mục 5_grid."""
    base = Path(folder_path) if folder_path else (Path(__file__).resolve().parent / "5_grid")
    if not base.exists():
        base = Path(__file__).resolve().parent

    return sorted(
        p for p in base.rglob("*.csv")
        if not p.name.startswith("_") and not p.name.startswith("tv4_")
    )


def find_entry_gate(grid):
    """Tìm cổng vào là ô lối đi (1) ở góc dưới cùng bên phải bản đồ (Hàng 11, Cột 35)."""
    rows, cols = len(grid), len(grid[0])
    for r in range(rows - 1, -1, -1):
        for c in range(cols - 1, -1, -1):
            if grid[r][c] == ROAD:
                return (r, c)
    raise ValueError("Bản đồ không có ô lối đi (1) nào!")


def count_parking_spots(grid):
    """Đếm số ô đang có xe (3) và số ô trống (2) trên bản đồ."""
    occupied = sum(cell == OCCUPIED for row in grid for cell in row)
    empty = sum(cell == EMPTY_SPOT for row in grid for cell in row)
    return occupied, empty


# ==============================================================================
# 2. THUẬT TOÁN QUAY LUI (BACKTRACKING) TÌM CHỖ ĐỖ GẦN NHẤT
# ==============================================================================

def find_path_backtracking(grid, start, reserved_spots=None, record_trace=False):
    """
    Thuật toán QUAY LUI (Backtracking) tìm đường ngắn nhất từ cổng start tới một ô trống (2).

    Tham số:
        reserved_spots : tập hợp (set) các ô trống đang có xe vào trước đó trên đường đi tới,
                         giúp xe vào sau tự động chọn sang ô trống khác mà không tranh chỗ.
    """
    t0 = time.perf_counter()
    rows, cols = len(grid), len(grid[0])
    reserved_spots = reserved_spots or set()

    # Lấy tập hợp các ô đỗ trống hợp lệ (giá trị 2, cạnh lối đi 1, chưa có xe trước nhắm tới)
    valid_goals = set()
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == EMPTY_SPOT and (r, c) not in reserved_spots:
                for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == ROAD:
                        valid_goals.add((r, c))
                        break

    stats = {"time_ms": 0.0, "explored": 0, "backtracks": 0, "cost": None}
    trace = []

    if not valid_goals:
        stats["time_ms"] = (time.perf_counter() - t0) * 1000.0
        return [], stats, trace

    best_path = []
    best_cost = float("inf")

    visited = {start}         # Đánh dấu các ô đang đi trên nhánh hiện tại (tránh đi vòng tròn)
    current_path = [start]    # Lưu lộ trình của nhánh đang thử
    min_step_to = {start: 0}  # Lưu số bước ngắn nhất từng tới mỗi ô để bỏ qua nhánh đi vòng dài hơn

    def estimate_remaining(r, c):
        """Khoảng cách Manhattan ngắn nhất từ (r, c) tới một ô trống hợp lệ."""
        return min(abs(r - gr) + abs(c - gc) for gr, gc in valid_goals)

    def backtrack(r, c, step):
        nonlocal best_path, best_cost
        stats["explored"] += 1

        # 1. ĐIỀU KIỆN DỪNG: Đã chạm tới một ô đỗ trống -> nếu ngắn hơn kỷ lục cũ thì lưu lại
        if (r, c) in valid_goals:
            if step < best_cost:
                best_cost = step
                best_path = list(current_path)
            return

        # 2. CẮT NHÁNH: Nếu đi tiếp chắc chắn không ngắn hơn best_cost hiện có thì lùi lại luôn
        if step + estimate_remaining(r, c) >= best_cost:
            if record_trace:
                trace.append(("PRUNE", (r, c)))
            return

        # 3. XÉT 4 HƯỚNG (Lên, Xuống, Trái, Phải) - ưu tiên thử hướng gần ô trống trước
        neighbors = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
        neighbors.sort(key=lambda pos: estimate_remaining(pos[0], pos[1]))

        for nr, nc in neighbors:
            if not (0 <= nr < rows and 0 <= nc < cols) or (nr, nc) in visited:
                continue

            # Xe chỉ được đi trên Lối đi (1), hoặc bước cuối rẽ vào Ô trống hợp lệ (2)
            if grid[nr][nc] != ROAD and (nr, nc) not in valid_goals:
                continue

            next_step = step + 1
            if next_step >= min_step_to.get((nr, nc), float("inf")):
                continue
            min_step_to[(nr, nc)] = next_step

            # --- BƯỚC THỬ (CHOOSE): Tiến vào ô (nr, nc) ---
            visited.add((nr, nc))
            current_path.append((nr, nc))
            if record_trace:
                trace.append(("EXPLORE", (nr, nc)))

            backtrack(nr, nc, next_step)

            # --- BƯỚC QUAY LUI (BACKTRACK): Rút lại bước vừa đi để thử hướng khác ---
            current_path.pop()
            visited.remove((nr, nc))
            stats["backtracks"] += 1
            if record_trace:
                trace.append(("BACKTRACK", (nr, nc)))

    if record_trace:
        trace.append(("EXPLORE", start))
    backtrack(start[0], start[1], 0)

    stats["time_ms"] = (time.perf_counter() - t0) * 1000.0
    stats["cost"] = best_cost if best_path else None
    return best_path, stats, trace


# ==============================================================================
# 3. BỘ QUẢN LÝ BÃI ĐỖ & CỔNG VÀO 5 GIÂY (DÙNG CHUNG CHO CẢ TV4 VÀ TV5)
# ==============================================================================

class ParkingLotManager:
    """
    Quản lý xe qua cổng và trạng thái bản đồ 2D (dùng thống nhất ở cả TV4 và TV5):
    - Chỉ cho xe mới vào cổng khi đã cách xe trước đủ GATE_GAP_SEC (5.0 giây).
    - Không tự động sinh xe; mỗi xe vào cổng do 1 lệnh gọi request_car_entry().
    - Chỉ đổi ô đích từ 2 (Xanh lá) -> 3 (Đỏ) đúng lúc xe đi hết lộ trình vào nằm trong ô.
    """

    def __init__(self, grid, gate_gap_sec=GATE_GAP_SEC, car_speed=CAR_SPEED_CELLS_PER_SEC):
        self.grid = [row[:] for row in grid]
        self.entry_node = find_entry_gate(self.grid)
        self.gate_gap_sec = gate_gap_sec
        self.car_speed = car_speed

        self.cars = []              # Danh sách xe đã được phép vào bãi
        self.last_entry_time = None # Thời điểm (giây) xe gần nhất đi qua cổng

    def remaining_cooldown(self, current_time_sec):
        """Số giây còn phải đợi để đủ khoảng cách 5.0s so với xe trước (0.0 nếu đã đủ)."""
        if self.last_entry_time is None:
            return 0.0
        elapsed = current_time_sec - self.last_entry_time
        return max(0.0, self.gate_gap_sec - elapsed)

    def request_car_entry(self, current_time_sec):
        """
        Xử lý khi bấm nút cho 1 xe vào bãi tại thời điểm current_time_sec.
        Trả về: (status, info)
            - status == "COOLDOWN" : Chưa đủ khoảng cách 5.0s với xe trước (bị chặn).
            - status == "FULL"     : Bãi đã hết chỗ trống khả dụng.
            - status == "ENTERED"  : Xe được phép vào cổng, info là dict thông tin xe.
        """
        self.update_at_time(current_time_sec)

        wait_sec = self.remaining_cooldown(current_time_sec)
        if wait_sec > 1e-6:
            passed_sec = self.gate_gap_sec - wait_sec
            return "COOLDOWN", {"passed_sec": passed_sec, "wait_sec": wait_sec}

        reserved = {c["path"][-1] for c in self.cars if not c["parked"]}
        path, stats, _ = find_path_backtracking(self.grid, self.entry_node, reserved_spots=reserved)
        if not path:
            return "FULL", None

        car_num = len(self.cars) + 1
        duration = max(0.5, (len(path) - 1) / self.car_speed)
        car = {
            "num": car_num,
            "name": f"Xe {car_num}",
            "spawn_t": current_time_sec,
            "duration": duration,
            "arrive_t": current_time_sec + duration,
            "path": path,
            "stats": stats,
            "parked": False,
        }
        self.cars.append(car)
        self.last_entry_time = current_time_sec
        return "ENTERED", car

    def update_at_time(self, current_time_sec):
        """Kiểm tra tại current_time_sec có xe nào vừa đi vào tới ô đỗ không để đổi 2 -> 3."""
        newly_parked = []
        for car in self.cars:
            if not car["parked"] and current_time_sec >= car["arrive_t"]:
                gr, gc = car["path"][-1]
                self.grid[gr][gc] = OCCUPIED
                car["parked"] = True
                newly_parked.append(car)
        return newly_parked


# ==============================================================================
# 4. HÀM HIỂN THỊ CHỈ ĐƯỜNG DỄ ĐỌC & KIỂM THỬ TRÊN TERMINAL
# ==============================================================================

def format_spot_vn(node):
    return f"Hàng {node[0]}, Cột {node[1]}" if node else "Hết chỗ"


def summarize_route_for_humans(path):
    """Đổi lộ trình tọa độ thành lời chỉ đường dễ hiểu: 'Đi thẳng lên 5 ô -> Rẽ trái 4 ô...'."""
    if not path:
        return "Không có đường đi (Bãi đã hết chỗ)"
    if len(path) == 1:
        return f"Đỗ ngay tại ({format_spot_vn(path[0])})"

    steps = []
    for i in range(len(path) - 1):
        dr = path[i + 1][0] - path[i][0]
        dc = path[i + 1][1] - path[i][1]
        move = "UP" if dr == -1 else ("DOWN" if dr == 1 else ("LEFT" if dc == -1 else "RIGHT"))
        if steps and steps[-1][0] == move:
            steps[-1][1] += 1
        else:
            steps.append([move, 1])

    names_first = {"UP": "Đi thẳng lên", "DOWN": "Đi thẳng xuống", "LEFT": "Đi sang trái", "RIGHT": "Đi sang phải"}
    names_turn = {"UP": "Rẽ lên", "DOWN": "Rẽ xuống", "LEFT": "Rẽ trái", "RIGHT": "Rẽ phải"}

    parts = []
    for i, (move, cnt) in enumerate(steps):
        verb = names_first[move] if i == 0 else names_turn[move]
        parts.append(f"{verb} {cnt} ô")
    parts[-1] += f" vào chỗ đỗ ({format_spot_vn(path[-1])})"
    return " -> ".join(parts)


def run_manual_entry_demo(frame_index=0):
    """
    Kiểm thử đúng kịch bản bấm nút cho xe vào cổng (giống hệt thao tác trên giao diện TV5):
    - Lúc 0.0s : Bấm cho xe vào -> Xe 1 được vào.
    - Lúc 2.0s : Bấm cho xe tiếp theo vào sớm (< 5.0s) -> Hệ thống CHẶN lại.
    - Lúc 5.5s : Bấm cho xe tiếp theo vào khi đã đủ >= 5.0s -> Xe 2 được vào cổng.
    - Khi từng xe đi hết quãng đường tới ô đích -> Bản đồ 2D mới đổi ô đó từ 2 (Xanh) sang 3 (Đỏ).
    """
    csv_files = discover_dataset_files()
    if not csv_files:
        print("Không tìm thấy file .csv nào trong thư mục 5_grid!")
        return

    csv_path = csv_files[min(frame_index, len(csv_files) - 1)]
    manager = ParkingLotManager(load_grid_csv(csv_path))
    occ_init, emp_init = count_parking_spots(manager.grid)
    total = occ_init + emp_init

    print("=" * 86)
    print(" KIỂM THỬ THUẬT TOÁN QUAY LUI & QUY TẮC CỔNG VÀO CÁCH NHAU 5.0 GIÂY")
    print("=" * 86)
    print(f" • File bản đồ thực tế : {csv_path.name}")
    print(f" • Hiện trạng ban đầu  : {occ_init}/{total} xe đang đỗ ({emp_init} ô trống)")
    print(f" • Cổng xe đi vào      : {format_spot_vn(manager.entry_node)}")
    print("-" * 86)

    # Các thời điểm người dùng bấm nút "Cho Xe vào bãi"
    button_clicks_sec = [0.0, 2.0, 5.5]
    timeline_events = sorted(set(button_clicks_sec))

    idx = 0
    while idx < len(timeline_events):
        t = timeline_events[idx]

        # 1. Cập nhật nếu tại mốc t có xe vừa đi tới nằm gọn trong ô đỗ
        for parked_car in manager.update_at_time(t):
            occ_now, emp_now = count_parking_spots(manager.grid)
            spot = parked_car["path"][-1]
            print(
                f" • [t = {t:>4.1f}s] {parked_car['name']} ĐÃ ĐỖ VÀO Ô ({format_spot_vn(spot)})!\n"
                f"   -> Bản đồ 2D đổi ô này từ Xanh (2) sang Đỏ (3): {occ_now}/{total} xe (còn {emp_now} ô trống).\n"
            )

        # 2. Xử lý nếu tại mốc t người dùng bấm nút "Cho Xe vào bãi"
        if t in button_clicks_sec:
            status, info = manager.request_car_entry(t)
            occ_now, _ = count_parking_spots(manager.grid)

            if status == "COOLDOWN":
                print(
                    f" • [t = {t:>4.1f}s] Bấm cho xe vào quá sớm (mới cách xe trước {info['passed_sec']:.1f}s < 5.0s)!\n"
                    f"   -> Hệ thống CHẶN chưa cho vào cổng (cần đợi thêm {info['wait_sec']:.1f}s).\n"
                )
            elif status == "FULL":
                print(f" • [t = {t:>4.1f}s] ❌ Bấm cho xe vào nhưng bãi đã hết chỗ trống!\n")
            elif status == "ENTERED":
                car = info
                # Thêm đúng thời điểm xe này tới đích vào danh sách sự kiện cần in ra
                arrive_t = car["arrive_t"]
                if arrive_t not in timeline_events:
                    timeline_events.append(arrive_t)
                    timeline_events.sort()

                print(
                    f" • [t = {t:>4.1f}s] Bấm cho xe vào (đủ khoảng cách >= 5.0s) -> {car['name']} qua cổng!\n"
                    f"   - Quay lui thử {car['stats']['explored']} bước (lùi {car['stats']['backtracks']} lần) -> chọn ({format_spot_vn(car['path'][-1])}), cách {car['stats']['cost']} bước.\n"
                    f"   - Chỉ dẫn lái xe : {summarize_route_for_humans(car['path'])}.\n"
                    f"   - Bản đồ 2D      : Giữ nguyên {occ_now}/{total} xe (dự kiến t = {car['arrive_t']:.1f}s xe mới vào tới ô).\n"
                )

        idx += 1

    print("=" * 86)


if __name__ == "__main__":
    run_manual_entry_demo(0)
