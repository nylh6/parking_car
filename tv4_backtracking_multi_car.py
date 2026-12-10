"""
TV4: Thuật toán Quay lui (Backtracking) tìm chỗ đỗ xe cho dòng xe nối tiếp nhau.

Quy ước đúng 5 giá trị ô trên bản đồ lưới 12x36:
    0 (xám đậm)   : chặn - không đi qua / không đỗ được
    1 (xám sáng)  : lối đi - xe di chuyển trên các ô này
    2 (xanh lá)   : ô đỗ trống - đích đến hợp lệ
    3 (đỏ)        : ô có xe - đã có xe đỗ
    4 (xanh dương): ngoài ảnh - vùng ngoài phạm vi camera

Chạy trực tiếp:
    python tv4_backtracking_multi_car.py
"""

import csv
from pathlib import Path
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 5 hằng số trạng thái bản đồ
BLOCKED = 0
ROAD = 1
EMPTY_SPOT = 2
OCCUPIED = 3
OUT_OF_VIEW = 4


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
        reserved_spots : tập hợp (set) các ô trống đang có xe đi phía trước nhắm tới,
                         giúp các xe nối đuôi phía sau tự động chọn sang ô trống khác.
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
# 3. HÀM HIỂN THỊ KẾT QUẢ & MINH HỌA XE NỐI TIẾP XE (CÁCH NHAU 5 GIÂY)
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


def run_demo_sequential_cars(frame_index=0, num_cars=3, interval_sec=5):
    """Minh họa dòng xe nối tiếp nhau đi vào cổng (mỗi xe cách nhau đúng 5 giây)."""
    csv_files = discover_dataset_files()
    if not csv_files:
        print("Không tìm thấy file .csv nào trong thư mục 5_grid!")
        return

    csv_path = csv_files[min(frame_index, len(csv_files) - 1)]
    grid = load_grid_csv(csv_path)
    entry = find_entry_gate(grid)
    occ_init, emp_init = count_parking_spots(grid)
    total = occ_init + emp_init

    print("=" * 84)
    print(f" THUẬT TOÁN QUAY LUI DẪN ĐƯỜNG CHO DÒNG XE NỐI TIẾP NHAU (MỖI XE CÁCH NHAU {interval_sec} GIÂY)")
    print("=" * 84)
    print(f" • File bản đồ thực tế : {csv_path.name}")
    print(f" • Hiện trạng ban đầu  : {occ_init}/{total} xe đang đỗ ({emp_init} ô trống)")
    print(f" • Cổng xe đi vào      : {format_spot_vn(entry)}")
    print("-" * 84)

    active_cars = []  # Danh sách các xe: {"name", "spawn_t", "arrive_t", "path", "parked"}
    spawned_count = 0

    for t in range(0, 120):
        # 1. Xe nào vừa chạm tới ô đích ở giây t thì cập nhật ô đó từ Xanh (2) -> Đỏ (3) trước
        for car in active_cars:
            if not car["parked"] and t >= car["arrive_t"]:
                gr, gc = car["path"][-1]
                grid[gr][gc] = OCCUPIED
                car["parked"] = True
                occ_now, emp_now = count_parking_spots(grid)
                print(f" • Giây {t:>2}s : ✅ {car['name']} ĐÃ ĐỖ VÀO Ô ({format_spot_vn((gr, gc))}) -> Bản đồ tăng lên {occ_now}/{total} xe (còn {emp_now} ô trống).\n")

        # 2. Cứ mỗi 5 giây (t = 0s, 5s, 10s...) có 1 xe mới nối đuôi tiến vào cổng
        if spawned_count < num_cars and t == spawned_count * interval_sec:
            spawned_count += 1
            car_name = f"Xe {spawned_count}"
            reserved = {c["path"][-1] for c in active_cars if not c["parked"]}

            path, stats, _ = find_path_backtracking(grid, entry, reserved_spots=reserved)
            occ_now, _ = count_parking_spots(grid)

            if path:
                arrive_t = t + stats["cost"]  # tốc độ 1 ô / giây
                active_cars.append({
                    "name": car_name,
                    "spawn_t": t,
                    "arrive_t": arrive_t,
                    "path": path,
                    "parked": False,
                })
                print(f" • Giây {t:>2}s : [{car_name} nối tiếp vào cổng]")
                print(f"   - Quay lui chọn ô ({format_spot_vn(path[-1])}) — cách {stats['cost']} bước (dự kiến giây {arrive_t}s đỗ xong)")
                print(f"   - Chỉ dẫn lái xe : {summarize_route_for_humans(path)}")
                print(f"   - Bản đồ 2D      : Giữ nguyên {occ_now}/{total} xe (vì {car_name} đang trên đường đi).\n")
            else:
                print(f" • Giây {t:>2}s : [{car_name} vào cổng] Bãi đã hết chỗ trống -> {car_name} chờ ngoài cổng!\n")

        if spawned_count >= num_cars and all(c["parked"] for c in active_cars):
            break

    print("=" * 84)


if __name__ == "__main__":
    run_demo_sequential_cars(frame_index=0, num_cars=3, interval_sec=5)
