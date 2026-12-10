"""
TV5: Giao diện mô phỏng 2D (1 khung bản đồ lớn duy nhất) dẫn đường dòng xe nối tiếp nhau.

- Giao diện 1 khung bản đồ duy nhất ở chính giữa (không đa cửa sổ, không chia đôi màn hình).
- Hỗ trợ dòng xe nối tiếp nhau đi vào cổng (bấm '+ Cho Xe vào bãi' nhiều lần liên tiếp hoặc
  bật 'Tự động nối tiếp (5s / xe)' để cứ mỗi 5 giây có thêm 1 xe mới đi vào cổng).
- Khi các xe đang lăn bánh trên lối đi (1): bản đồ 2D giữ nguyên 100%.
- Đúng khoảnh khắc từng xe đi vào nằm gọn trong ô đích của mình: ô đó mới đổi từ Xanh (2) -> Đỏ (3).

Chạy trực tiếp:
    python tv5_simulator_gui.py
"""

import time
import tkinter as tk

from tv4_backtracking_multi_car import (
    BLOCKED,
    EMPTY_SPOT,
    OCCUPIED,
    OUT_OF_VIEW,
    ROAD,
    count_parking_spots,
    discover_dataset_files,
    find_entry_gate,
    find_path_backtracking,
    format_spot_vn,
    load_grid_csv,
    summarize_route_for_humans,
)

# Đúng 5 mã màu RGB chuẩn của bộ dữ liệu
CELL_COLORS = {
    BLOCKED: "#282828",      # 0: xám đậm    - chặn
    ROAD: "#c8c8c8",         # 1: xám sáng   - lối đi
    EMPTY_SPOT: "#00c800",   # 2: xanh lá    - ô đỗ trống
    OCCUPIED: "#dc0000",     # 3: đỏ         - ô có xe
    OUT_OF_VIEW: "#00a0ff",  # 4: xanh dương - ngoài ảnh
}

CAR_COLORS = [
    ("#1d4ed8", "#2563eb"),  # Xe 1: Xanh dương
    ("#7e22ce", "#9333ea"),  # Xe 2: Tím
    ("#0f766e", "#0d9488"),  # Xe 3: Xanh cổ vịt
    ("#b45309", "#d97706"),  # Xe 4: Cam đậm
    ("#be123c", "#e11d48"),  # Xe 5: Đỏ hồng
]


class SingleMapSequentialGUI:
    GATE_GAP_SEC = 5.0             # Bắt buộc cách xe trước đủ 5.0 giây mới được cho xe sau vào
    CAR_SPEED_CELLS_PER_SEC = 1.2  # Vận tốc xe (đường 10-15 bước đi mất ~8s-12s nên sau 5s xe trước vẫn đang chạy)
    FRAME_INTERVAL_MS = 25         # ~40 FPS mượt mà

    def __init__(self, root, csv_files):
        self.root = root
        self.csv_files = csv_files
        self.root.title("Mô phỏng Tìm chỗ đỗ xe bằng Thuật toán Quay lui (Xe nối tiếp xe)")
        self.root.configure(bg="#0f172a")

        # Căn 1 khung bản đồ to, rõ nét vừa khít chính giữa màn hình laptop
        sw = max(1024, self.root.winfo_screenwidth())
        sh = max(700, self.root.winfo_screenheight())
        self.cell_size = max(20, min(28, (sw - 120) // 36))
        self.map_w = self.cell_size * 36
        self.map_h = self.cell_size * 12

        win_w = self.map_w + 60
        win_h = min(sh - 60, self.map_h + 320)
        self.root.geometry(f"{win_w}x{win_h}+{(sw - win_w) // 2}+{max(10, (sh - win_h) // 2 - 15)}")

        self.frame_idx = 0
        self.grid = []
        self.entry_node = (11, 35)
        self.cell_rects = {}

        # Đồng hồ mô phỏng & danh sách xe nối đuôi nhau
        self.timer_id = None
        self.mode = "idle"            # "idle" | "cars" | "trace"
        self.sim_clock_start = 0.0
        self.sim_elapsed = 0.0
        self.last_spawn_wall_t = None # Thời điểm thực tế xe gần nhất đi vào cổng
        self.car_counter = 0
        self.active_cars = []         # Mỗi xe: {"num", "name", "spawn_t", "duration", "path", "colors", "parked"}

        # Trạng thái vẽ vết Quay lui dò đường
        self.trace_list = []
        self.trace_pos = 0
        self.explored_cells = set()
        self.backtracked_cells = set()
        self.pruned_cells = set()
        self.preview_path = []

        self.presets = self._find_presets()
        self._build_ui()
        self.load_frame(0)

    def _find_presets(self):
        presets = {"normal": 0, "crowded": min(1, len(self.csv_files) - 1)}
        for name, idx, target_emp in [("one_left", 2270, 1), ("full", 187, 0)]:
            if idx < len(self.csv_files):
                _, emp = count_parking_spots(load_grid_csv(self.csv_files[idx]))
                if emp == target_emp:
                    presets[name] = idx
        return presets

    def _build_ui(self):
        # 1. Thanh chọn Tình huống bãi xe
        top = tk.Frame(self.root, bg="#1e293b", padx=14, pady=7)
        top.pack(fill=tk.X)

        tk.Label(
            top, text=f"TÌNH HUỐNG BÃI XE ({len(self.csv_files):,} ảnh):",
            fg="#38bdf8", bg="#1e293b", font=("Segoe UI", 9, "bold")
        ).pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            top, text="◀ Trước", command=lambda: self.load_frame(self.frame_idx - 1),
            bg="#334155", fg="white", relief=tk.FLAT, padx=8, pady=2
        ).pack(side=tk.LEFT, padx=2)

        self.idx_var = tk.StringVar(value="0")
        ent = tk.Entry(top, textvariable=self.idx_var, width=6, justify="center", font=("Consolas", 10))
        ent.pack(side=tk.LEFT, padx=2)
        ent.bind("<Return>", lambda _e: self._jump_frame())

        tk.Button(top, text="Mở", command=self._jump_frame, bg="#475569", fg="white", relief=tk.FLAT, padx=6, pady=2).pack(side=tk.LEFT, padx=2)
        tk.Button(
            top, text="Sau ▶", command=lambda: self.load_frame(self.frame_idx + 1),
            bg="#334155", fg="white", relief=tk.FLAT, padx=8, pady=2
        ).pack(side=tk.LEFT, padx=(2, 12))

        for label, key, color in [
            ("Bãi thoáng (140/209)", "normal", "#0284c7"),
            ("Bãi đông (205/209)", "crowded", "#0369a1"),
            ("Còn đúng 1 chỗ", "one_left", "#d97706"),
            ("Kín 100%", "full", "#b91c1c"),
        ]:
            if key in self.presets:
                idx = self.presets[key]
                tk.Button(
                    top, text=label, command=lambda i=idx: self.load_frame(i),
                    bg=color, fg="white", relief=tk.FLAT, padx=8, pady=2
                ).pack(side=tk.LEFT, padx=2)

        # 2. Thanh nút điều khiển (chỉ 1 nút thêm xe duy nhất, bắt buộc cách nhau 5s)
        bar = tk.Frame(self.root, bg="#0f172a", padx=14, pady=8)
        bar.pack(fill=tk.X)

        self.add_car_btn = tk.Button(
            bar, text="🚗 Cho Xe vào bãi", command=self.on_add_next_car,
            bg="#16a34a", fg="white", font=("Segoe UI", 10, "bold"), relief=tk.FLAT, padx=14, pady=6
        )
        self.add_car_btn.pack(side=tk.LEFT, padx=4)

        tk.Button(
            bar, text="🔍 Xem Quay lui dò đường", command=self.on_show_backtracking,
            bg="#2563eb", fg="white", font=("Segoe UI", 10, "bold"), relief=tk.FLAT, padx=14, pady=6
        ).pack(side=tk.LEFT, padx=4)

        tk.Button(
            bar, text="↺ Làm lại bản đồ", command=lambda: self.load_frame(self.frame_idx),
            bg="#334155", fg="white", font=("Segoe UI", 10), relief=tk.FLAT, padx=12, pady=6
        ).pack(side=tk.LEFT, padx=4)

        self.clock_lbl = tk.Label(bar, text="t = 0.0s", fg="#facc15", bg="#0f172a", font=("Consolas", 13, "bold"))
        self.clock_lbl.pack(side=tk.RIGHT, padx=10)

        # 3. Khung BẢN ĐỒ 2D DUY NHẤT ở chính giữa
        map_box = tk.Frame(self.root, bg="#1e293b", bd=1, relief=tk.SOLID, padx=10, pady=8)
        map_box.pack(padx=14, pady=2)

        self.map_title = tk.Label(map_box, text="", fg="#4ade80", bg="#1e293b", font=("Segoe UI", 10, "bold"))
        self.map_title.pack(fill=tk.X, pady=(0, 6))

        self.canvas = tk.Canvas(map_box, width=self.map_w, height=self.map_h, bg="#090d16", highlightthickness=0)
        self.canvas.pack()

        # Chú giải đúng 5 giá trị 0..4
        leg = tk.Frame(map_box, bg="#1e293b", pady=4)
        leg.pack(fill=tk.X)
        for col_hex, txt in [
            ("#282828", "0 (xám đậm): chặn"),
            ("#c8c8c8", "1 (xám sáng): lối đi"),
            ("#00c800", "2 (xanh lá): ô đỗ trống"),
            ("#dc0000", "3 (đỏ): ô có xe"),
            ("#00a0ff", "4 (xanh dương): ngoài ảnh"),
        ]:
            tk.Frame(leg, bg=col_hex, width=12, height=12, highlightbackground="#64748b", highlightthickness=1).pack(side=tk.LEFT, padx=(6, 3))
            tk.Label(leg, text=txt, fg="#cbd5e1", bg="#1e293b", font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(0, 10))

        tk.Label(
            leg, text="Cổng vào: góc dưới-phải (Hàng 11, Cột 35)",
            fg="#fbbf24", bg="#1e293b", font=("Segoe UI", 9, "italic")
        ).pack(side=tk.RIGHT, padx=6)

        # 4. Hộp nhật ký hiển thị dòng xe nối tiếp bên dưới bản đồ
        self.log_box = tk.Text(
            self.root, height=6, bg="#1e293b", fg="#e2e8f0",
            font=("Segoe UI", 9), relief=tk.FLAT, padx=12, pady=8, wrap=tk.WORD
        )
        self.log_box.pack(fill=tk.BOTH, expand=True, padx=14, pady=(6, 12))

    def _log(self, msg):
        self.log_box.insert(tk.END, msg + "\n")
        self.log_box.see(tk.END)

    def _stop_timer(self):
        if self.timer_id is not None:
            self.root.after_cancel(self.timer_id)
            self.timer_id = None
        self.mode = "idle"
        self.add_car_btn.configure(text="🚗 Cho Xe vào bãi", bg="#16a34a")

    def _clear_trace_only(self):
        self.trace_list = []
        self.trace_pos = 0
        self.explored_cells.clear()
        self.backtracked_cells.clear()
        self.pruned_cells.clear()
        self.preview_path = []

    def _jump_frame(self):
        text = self.idx_var.get().strip()
        if text.isdigit():
            self.load_frame(int(text))
        else:
            self._log(f"⚠ Vui lòng nhập số thứ tự ảnh từ 0 đến {len(self.csv_files) - 1}.")

    def _update_title(self):
        occ, emp = count_parking_spots(self.grid)
        csv_name = self.csv_files[self.frame_idx].name[:19]
        moving_cnt = sum(not c["parked"] for c in self.active_cars)
        moving_txt = f" | Đang di chuyển trên đường: {moving_cnt} xe" if moving_cnt else ""
        self.map_title.configure(
            text=f"TÌNH HUỐNG #{self.frame_idx} ({csv_name}) — ĐÃ ĐỖ: {occ}/{occ + emp} XE (CÒN {emp} Ô TRỐNG){moving_txt}"
        )

    def load_frame(self, idx):
        self._stop_timer()
        self._clear_trace_only()
        self.active_cars.clear()
        self.car_counter = 0
        self.sim_elapsed = 0.0
        self.last_spawn_wall_t = None

        self.frame_idx = max(0, min(len(self.csv_files) - 1, idx))
        self.idx_var.set(str(self.frame_idx))

        self.grid = load_grid_csv(self.csv_files[self.frame_idx])
        self.entry_node = find_entry_gate(self.grid)
        self.clock_lbl.configure(text="t = 0.0s")

        self._draw_base_grid()
        self._update_title()
        self._redraw_overlay()

        self.log_box.delete("1.0", tk.END)
        occ, emp = count_parking_spots(self.grid)
        self._log(
            f"📌 Đã nạp Tình huống #{self.frame_idx}: hiện có {occ} xe đang đỗ, còn {emp} chỗ trống.\n"
            f"👉 Bấm '🚗 Cho Xe vào bãi' để thả xe đi vào (xe sau phải cách xe trước đủ 5.0 giây mới được vào)!"
        )

    # ------------------------------------------------------------------
    # THẢ XE VÀO BÃI (1 NÚT DUY NHẤT - BẮT BUỘC ĐỦ KHOẢNG CÁCH 5 GIÂY VỚI XE TRƯỚC)
    # ------------------------------------------------------------------

    def _remaining_cooldown_sec(self):
        """Số giây còn phải đợi để đủ khoảng cách 5.0s so với xe vào trước đó."""
        if self.last_spawn_wall_t is None:
            return 0.0
        elapsed_since_last = time.perf_counter() - self.last_spawn_wall_t
        return max(0.0, self.GATE_GAP_SEC - elapsed_since_last)

    def _update_add_button_state(self):
        rem = self._remaining_cooldown_sec()
        if rem > 0.05:
            self.add_car_btn.configure(text=f"⏳ Đợi {rem:.1f}s (cách xe trước 5s)", bg="#64748b")
        else:
            self.add_car_btn.configure(text="🚗 Cho Xe vào bãi", bg="#16a34a")

    def _ensure_car_clock_running(self):
        if self.mode != "cars":
            if self.mode == "trace":
                self._stop_timer()
            self._clear_trace_only()
            self.mode = "cars"
            now = time.perf_counter()
            if self.car_counter == 0:
                self.sim_elapsed = 0.0
            self.sim_clock_start = now - self.sim_elapsed
            self.timer_id = self.root.after(self.FRAME_INTERVAL_MS, self._step_cars_loop)

    def on_add_next_car(self):
        """Bấm cho xe vào bãi — chặn nếu chưa đủ khoảng cách 5.0 giây với xe trước."""
        rem = self._remaining_cooldown_sec()
        if rem > 0.0:
            passed = self.GATE_GAP_SEC - rem
            self._log(
                f"⏳ Chưa được vào! Xe trước mới vào được {passed:.1f}s — phải đủ khoảng cách 5.0s mới cho xe tiếp theo vào (đợi thêm {rem:.1f}s)."
            )
            return

        reserved = {c["path"][-1] for c in self.active_cars if not c["parked"]}
        path, stats, _ = find_path_backtracking(self.grid, self.entry_node, reserved_spots=reserved)
        occ, _ = count_parking_spots(self.grid)

        if not path:
            self._log("❌ Bãi đã hết chỗ trống khả dụng -> Xe không thể vào bãi!")
            return

        self._ensure_car_clock_running()
        now = time.perf_counter()
        self.sim_elapsed = now - self.sim_clock_start
        self.last_spawn_wall_t = now

        self.car_counter += 1
        num = self.car_counter
        travel_duration = (len(path) - 1) / self.CAR_SPEED_CELLS_PER_SEC

        car = {
            "num": num,
            "name": f"Xe {num}",
            "spawn_t": self.sim_elapsed,
            "duration": max(0.5, travel_duration),
            "path": path,
            "colors": CAR_COLORS[(num - 1) % len(CAR_COLORS)],
            "parked": False,
        }
        self.active_cars.append(car)
        self._update_add_button_state()
        self._update_title()
        self._log(
            f"• [t = {self.sim_elapsed:.1f}s] 🚗 {car['name']} vào cổng -> đi tới ({format_spot_vn(path[-1])}), "
            f"cách {stats['cost']} bước. Chỉ dẫn: {summarize_route_for_humans(path)}. (Bản đồ giữ nguyên {occ} xe)."
        )
        self._redraw_overlay()

    def _step_cars_loop(self):
        if self.mode != "cars":
            return

        self.sim_elapsed = time.perf_counter() - self.sim_clock_start
        self.clock_lbl.configure(text=f"t = {self.sim_elapsed:.1f}s")
        self._update_add_button_state()

        # Kiểm tra từng xe trên đường: xe nào chạm tới ô đỗ thì ĐÚNG LÚC ĐÓ mới đổi ô 2 (Xanh) -> 3 (Đỏ)
        changed = False
        for car in self.active_cars:
            if not car["parked"] and self.sim_elapsed >= car["spawn_t"] + car["duration"]:
                gr, gc = car["path"][-1]
                self.grid[gr][gc] = OCCUPIED
                car["parked"] = True
                changed = True

                rid = self.cell_rects.get((gr, gc))
                if rid is not None:
                    self.canvas.itemconfig(rid, fill=CELL_COLORS[OCCUPIED], outline=CELL_COLORS[OCCUPIED])

                occ, emp = count_parking_spots(self.grid)
                self._log(
                    f"• [t = {self.sim_elapsed:.1f}s] ✅ {car['name']} ĐÃ ĐỖ VÀO Ô ({format_spot_vn((gr, gc))})! "
                    f"-> Ô này đổi sang Đỏ (3) ({occ}/{occ + emp} xe, còn {emp} chỗ trống)."
                )

        if changed:
            self._update_title()

        self._redraw_overlay()

        any_moving = any(not c["parked"] for c in self.active_cars)
        cooldown_active = self._remaining_cooldown_sec() > 0.0
        if any_moving or cooldown_active:
            self.timer_id = self.root.after(self.FRAME_INTERVAL_MS, self._step_cars_loop)
        else:
            self.mode = "idle"
            self.timer_id = None
            self._update_add_button_state()

    # ------------------------------------------------------------------
    # XEM QUÁ TRÌNH QUAY LUI DÒ ĐƯỜNG
    # ------------------------------------------------------------------

    def on_show_backtracking(self):
        self._stop_timer()
        self._clear_trace_only()
        self.active_cars.clear()
        self._redraw_overlay()

        path, stats, trace = find_path_backtracking(self.grid, self.entry_node, record_trace=True)
        if not path:
            self._log("❌ Bãi đã kín 100% chỗ trống nên không có lộ trình khả dụng.")
            return

        self.trace_list = trace
        self.preview_path = path
        self.mode = "trace"
        self._log(f"🔍 Đang minh họa Quay lui dò đường: thử {stats['explored']} bước, lùi lại {stats['backtracks']} lần...")
        self._step_trace()

    def _step_trace(self):
        if self.mode != "trace":
            return
        for _ in range(2):
            if self.trace_pos >= len(self.trace_list):
                self._stop_timer()
                self._redraw_overlay()
                self._log(f"✅ Quay lui đã chốt được đường ngắn nhất tới ({format_spot_vn(self.preview_path[-1])})!")
                return
            action, node = self.trace_list[self.trace_pos]
            self.trace_pos += 1
            if action == "EXPLORE":
                self.explored_cells.add(node)
                self.backtracked_cells.discard(node)
            elif action == "BACKTRACK":
                self.explored_cells.discard(node)
                self.backtracked_cells.add(node)
            elif action == "PRUNE":
                self.pruned_cells.add(node)

        self._redraw_overlay()
        self.timer_id = self.root.after(40, self._step_trace)

    # ------------------------------------------------------------------
    # VẼ 1 KHUNG BẢN ĐỒ 2D DUY NHẤT
    # ------------------------------------------------------------------

    def _center(self, r, c):
        return ((c + 0.5) * self.cell_size, (r + 0.5) * self.cell_size)

    def _draw_base_grid(self):
        cv = self.canvas
        cv.delete("all")
        self.cell_rects.clear()
        cs = self.cell_size
        for r, row in enumerate(self.grid):
            for c, val in enumerate(row):
                fill = CELL_COLORS.get(val, "#000000")
                rid = cv.create_rectangle(
                    c * cs, r * cs, (c + 1) * cs, (r + 1) * cs,
                    fill=fill, outline=fill, width=0, tags="base"
                )
                self.cell_rects[(r, c)] = rid

    def _redraw_overlay(self):
        cv = self.canvas
        cv.delete("overlay")
        cs = self.cell_size

        # 1. Vẽ vết dò đường Quay lui
        for r, c in self.backtracked_cells:
            x, y = self._center(r, c)
            cv.create_oval(x - 4, y - 4, x + 4, y + 4, fill="#64748b", outline="", tags="overlay")
        for r, c in self.pruned_cells:
            x, y = self._center(r, c)
            cv.create_rectangle(x - 5, y - 5, x + 5, y + 5, outline="#f97316", width=2, tags="overlay")
        for r, c in self.explored_cells:
            x, y = self._center(r, c)
            cv.create_oval(x - 5, y - 5, x + 5, y + 5, fill="#0284c7", outline="white", tags="overlay")

        if len(self.preview_path) > 1 and not self.active_cars:
            pts = [coord for r, c in self.preview_path for coord in self._center(r, c)]
            cv.create_line(*pts, fill="#2563eb", width=4, tags="overlay")

        # 2. Vẽ tất cả các xe đang nối đuôi di chuyển trên lối đi
        for car in self.active_cars:
            if car["parked"] or self.sim_elapsed < car["spawn_t"]:
                continue

            path = car["path"]
            progress = min(1.0, (self.sim_elapsed - car["spawn_t"]) / car["duration"])
            exact_idx = progress * (len(path) - 1)
            i0 = int(exact_idx)
            frac = exact_idx - i0
            r0, c0 = path[i0]
            r1, c1 = path[min(i0 + 1, len(path) - 1)]
            px, py = self._center(r0 + (r1 - r0) * frac, c0 + (c1 - c0) * frac)

            rem = path[i0 + 1 :]
            if rem:
                pts = [px, py] + [coord for r, c in rem for coord in self._center(r, c)]
                cv.create_line(*pts, fill=car["colors"][1], width=3, dash=(6, 4), tags="overlay")

            rad = max(8, cs * 0.40)
            cv.create_oval(px - rad - 2, py - rad - 2, px + rad + 2, py + rad + 2, fill="#facc15", outline="", tags="overlay")
            cv.create_oval(px - rad, py - rad, px + rad, py + rad, fill=car["colors"][0], outline="white", width=2, tags="overlay")
            cv.create_text(px, py, text=str(car["num"]), fill="white", font=("Segoe UI", 9, "bold"), tags="overlay")


if __name__ == "__main__":
    files = discover_dataset_files()
    if not files:
        raise SystemExit("Không tìm thấy file .csv nào trong thư mục 5_grid!")
    root = tk.Tk()
    SingleMapSequentialGUI(root, files)
    root.mainloop()
