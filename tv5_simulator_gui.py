"""
TV5: Giao diện mô phỏng 2D, Tích hợp & Kiểm thử (Tkinter + Pillow - chạy ngay không cần cài thêm thư viện).

Quy tắc trạng thái bản đồ 2D chuẩn xác:
1. Không tự ý chuyển frame hay đổi màu ô trên bản đồ 2D khi xe vẫn đang đi trên đường.
2. Khi Xe 1 đang trên đường vào chỗ đỗ mà xuất hiện Xe 2 (bấm thêm xe hoặc chạy chế độ Đa xe),
   bản đồ trạng thái 2D VẪN GIỮ NGUYÊN 100% (Xe 2 tự né điểm đến và lộ trình của Xe 1 qua
   ReservationTable ngầm của hệ thống).
3. CHỈ ĐÚNG KHOẢNH KHẮC xe đi tới bước cuối cùng (nằm gọn vào trong ô đỗ) thì đúng ô đó
   trên bản đồ trạng thái 2D mới chuyển từ Trống (2 - Xanh lá) sang Có xe (3 - Đỏ)!
4. Tách riêng các Button điều khiển độc lập:
   - [Chạy 1 Xe (Thêm xe mới)]
   - [Đa Xe: Xe 2 vào khi Xe 1 đang đi]
   - [Tua Dò đường & Quay lui (B&B vs Pure)]
   - [Giả lập Ô đích bị chiếm (Test Tái tìm đường)]
   - Các nút chọn nhanh bộ Test Case thực tế từ 3,128 file trong 5_grid (Chuẩn, Đông, Còn 1 ô, Đầy 100%).

Chạy trực tiếp trên VS Code (bấm ▶ Run):
    python tv5_simulator_gui.py
"""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk
from typing import Dict, List, Optional, Set, Tuple

from PIL import Image, ImageTk

from tv4_backtracking_multi_car import (
    BLOCKED,
    EMPTY_SPOT,
    OCCUPIED,
    OUT_OF_VIEW,
    ROAD,
    BacktrackingPathfinder,
    CarRequest,
    DatasetFrameItem,
    GridGraph,
    Node,
    ParkingCoordinator,
    TraceEvent,
    auto_detect_entry_node,
    check_space_time_conflicts,
    compare_backtracking_algorithms,
    discover_dataset_frames,
    format_spot_vn,
    load_grid_from_file,
    resolve_user_dataset_dir,
    summarize_route_for_humans,
)

# Đúng 5 giá trị & mã màu RGB khớp 100% với bảng quy ước và file .png của dataset:
CELL_COLORS: Dict[int, str] = {
    BLOCKED: "#282828",      # 0: xám đậm   - chặn
    ROAD: "#c8c8c8",         # 1: xám sáng  - lối đi
    EMPTY_SPOT: "#00c800",   # 2: xanh lá   - ô đỗ trống
    OCCUPIED: "#dc0000",     # 3: đỏ        - ô có xe
    OUT_OF_VIEW: "#00a0ff",  # 4: xanh dương - ngoài ảnh
}

CAR_PALETTE = [
    ("#1d4ed8", "#60a5fa"),  # Car_1: Xanh dương đậm
    ("#7e22ce", "#c084fc"),  # Car_2: Tím
    ("#0f766e", "#2dd4bf"),  # Car_3: Xanh ngọc
    ("#b45309", "#fbbf24"),  # Car_4: Cam đậm
    ("#be123c", "#fb7185"),  # Car_5: Hồng đậm
]


class ActiveCarState:
    """Trạng thái trực quan của một xe trong phiên mô phỏng."""

    def __init__(
        self,
        car_id: str,
        color_main: str,
        color_route: str,
        spawn_tick: int,
        path: List[Node],
    ) -> None:
        self.car_id = car_id
        self.label = car_id.split("_")[-1]
        self.color_main = color_main
        self.color_route = color_route
        self.spawn_tick = spawn_tick
        self.path = list(path)
        self.parked = False

    def arrival_tick(self) -> int:
        return self.spawn_tick + len(self.path) - 1

    def position_at(self, tick: int) -> Optional[Node]:
        if tick < self.spawn_tick or not self.path:
            return None
        idx = min(tick - self.spawn_tick, len(self.path) - 1)
        return self.path[idx]


class ParkingSimulatorGUI:
    """Giao diện mô phỏng 2D song song (Ảnh gốc PNG + Bản đồ trạng thái 2D & Node-Line)."""

    CELL_W = 19
    CELL_H = 19

    def __init__(self, root: tk.Tk, frames: List[DatasetFrameItem]) -> None:
        self.root = root
        self.frames = frames
        self.root.title("TV4 & TV5 - Mô phỏng Bãi đỗ xe Thông minh 2D (Quay lui + Nhánh cận + Đa xe)")
        self.root.geometry("1460x780")
        self.root.configure(bg="#0f172a")

        self.current_frame_idx = 0
        self.base_graph: Optional[GridGraph] = None
        self.coordinator: Optional[ParkingCoordinator] = None
        self.entry_node: Node = (11, 35)
        self.tk_orig_img: Optional[ImageTk.PhotoImage] = None

        # Trạng thái mô phỏng
        self.sim_tick = 0
        self.cars: List[ActiveCarState] = []
        self.pending_spawns: List[Tuple[int, str]] = []  # [(spawn_tick, car_id)]
        self.anim_after_id: Optional[str] = None
        self.is_playing = False
        self.step_delay_ms = 360

        # Trạng thái tua quá trình dò đường / quay lui
        self.trace_events: List[TraceEvent] = []
        self.trace_cursor = 0
        self.explored_Overlay: Set[Node] = set()
        self.backtracked_Overlay: Set[Node] = set()
        self.pruned_Overlay: Set[Node] = set()
        self.show_node_line = tk.BooleanVar(value=False)
        self.use_bb_var = tk.BooleanVar(value=True)

        # Tự động tìm chỉ số các ca biên có thật trong bộ 3,128 file
        self.preset_indices = self._detect_presets()

        self._build_ui()
        self.load_frame(0)

    def _detect_presets(self) -> Dict[str, int]:
        """Lấy nhanh các frame mẫu tiêu biểu (chuẩn, đông, còn 1 ô, đầy 100%)."""
        presets: Dict[str, int] = {"normal": 0, "crowded": min(1, len(self.frames) - 1)}
        # Nếu bộ 5_grid chuẩn 3128 file có sẵn vị trí đã biết thì kiểm tra O(1) trước
        for key, candidate_idx, expected_emp in [("one_left", 2270, 1), ("full", 187, 0)]:
            if candidate_idx < len(self.frames):
                g, _ = load_grid_from_file(str(self.frames[candidate_idx].grid_path))
                if g.summary_counts()["EMPTY_SPOT(2)"] == expected_emp:
                    presets[key] = candidate_idx

        # Nếu bộ data khác thứ tự, quét nhanh tối đa 500 file đầu để tìm ca đầy / gần đầy
        if "one_left" not in presets or "full" not in presets:
            for i in range(min(len(self.frames), 600)):
                g, _ = load_grid_from_file(str(self.frames[i].grid_path))
                emp = g.summary_counts()["EMPTY_SPOT(2)"]
                if emp == 1 and "one_left" not in presets:
                    presets["one_left"] = i
                elif emp == 0 and "full" not in presets:
                    presets["full"] = i
                if "one_left" in presets and "full" in presets:
                    break
        return presets

    def _build_ui(self) -> None:
        # 1. Thanh tiêu đề & chọn Frame thực tế
        top_bar = tk.Frame(self.root, bg="#1e293b", padx=12, pady=8)
        top_bar.pack(fill=tk.X)

        tk.Label(
            top_bar,
            text=f"DATASET THẬT: {len(self.frames)} FILE (.CSV + .PNG)",
            fg="#38bdf8",
            bg="#1e293b",
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 12))

        tk.Button(
            top_bar, text="◀ Ảnh trước", command=lambda: self.load_frame(self.current_frame_idx - 1),
            bg="#334155", fg="white", relief=tk.FLAT, padx=8, pady=3
        ).pack(side=tk.LEFT, padx=2)

        self.frame_entry_var = tk.StringVar(value="0")
        ent = tk.Entry(top_bar, textvariable=self.frame_entry_var, width=6, justify="center", font=("Consolas", 10))
        ent.pack(side=tk.LEFT, padx=3)
        ent.bind("<Return>", lambda _e: self._jump_to_entered_frame())

        tk.Button(
            top_bar, text="Tới #", command=self._jump_to_entered_frame,
            bg="#475569", fg="white", relief=tk.FLAT, padx=6, pady=3
        ).pack(side=tk.LEFT, padx=2)

        tk.Button(
            top_bar, text="Ảnh sau ▶", command=lambda: self.load_frame(self.current_frame_idx + 1),
            bg="#334155", fg="white", relief=tk.FLAT, padx=8, pady=3
        ).pack(side=tk.LEFT, padx=(2, 14))

        # Các nút chọn nhanh bộ Test Case thực tế (TV5)
        tk.Label(top_bar, text="Test Case nhanh:", fg="#cbd5e1", bg="#1e293b", font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=4)
        tk.Button(
            top_bar, text="Ca chuẩn (140/209)", command=lambda: self.load_frame(self.preset_indices["normal"]),
            bg="#0284c7", fg="white", relief=tk.FLAT, padx=8, pady=3
        ).pack(side=tk.LEFT, padx=3)
        tk.Button(
            top_bar, text="Bãi đông (205/209)", command=lambda: self.load_frame(self.preset_indices["crowded"]),
            bg="#0369a1", fg="white", relief=tk.FLAT, padx=8, pady=3
        ).pack(side=tk.LEFT, padx=3)
        if "one_left" in self.preset_indices:
            idx_1 = self.preset_indices["one_left"]
            tk.Button(
                top_bar, text=f"Gần đầy - còn 1 ô (#{idx_1})", command=lambda: self.load_frame(idx_1),
                bg="#d97706", fg="white", relief=tk.FLAT, padx=8, pady=3
            ).pack(side=tk.LEFT, padx=3)
        if "full" in self.preset_indices:
            idx_f = self.preset_indices["full"]
            tk.Button(
                top_bar, text=f"Đầy 100% (#{idx_f})", command=lambda: self.load_frame(idx_f),
                bg="#b91c1c", fg="white", relief=tk.FLAT, padx=8, pady=3
            ).pack(side=tk.LEFT, padx=3)

        tk.Checkbutton(
            top_bar, text="Hiện Node-Line", variable=self.show_node_line, command=self._redraw_grid,
            bg="#1e293b", fg="#e2e8f0", selectcolor="#0f172a", activebackground="#1e293b"
        ).pack(side=tk.RIGHT, padx=6)

        tk.Checkbutton(
            top_bar, text="Dùng Nhánh cận (B&B)", variable=self.use_bb_var,
            bg="#1e293b", fg="#4ade80", selectcolor="#0f172a", activebackground="#1e293b",
            font=("Segoe UI", 9, "bold")
        ).pack(side=tk.RIGHT, padx=6)

        # 2. Thanh BUTTON CHẠY RIÊNG TỪNG CHẾ ĐỘ (Đúng theo yêu cầu tách nút!)
        ctrl_bar = tk.Frame(self.root, bg="#0f172a", padx=12, pady=8)
        ctrl_bar.pack(fill=tk.X)

        tk.Button(
            ctrl_bar,
            text="🚗 Chạy 1 Xe (Thêm xe vào bãi)",
            command=self.action_spawn_one_car,
            bg="#16a34a", fg="white", font=("Segoe UI", 10, "bold"), relief=tk.FLAT, padx=12, pady=6
        ).pack(side=tk.LEFT, padx=4)

        tk.Button(
            ctrl_bar,
            text="🚗🚗 Chạy Đa Xe (Xe 2 vào khi Xe 1 đang đi)",
            command=self.action_run_two_cars_demo,
            bg="#7c3aed", fg="white", font=("Segoe UI", 10, "bold"), relief=tk.FLAT, padx=12, pady=6
        ).pack(side=tk.LEFT, padx=4)

        tk.Button(
            ctrl_bar,
            text="🔍 Tua Dò đường & Quay lui",
            command=self.action_animate_search_trace,
            bg="#2563eb", fg="white", font=("Segoe UI", 10, "bold"), relief=tk.FLAT, padx=12, pady=6
        ).pack(side=tk.LEFT, padx=4)

        tk.Button(
            ctrl_bar,
            text="⚡ Giả lập Ô đích bị chiếm (Test Tái tìm đường)",
            command=self.action_steal_active_car_spot,
            bg="#ea580c", fg="white", font=("Segoe UI", 10, "bold"), relief=tk.FLAT, padx=12, pady=6
        ).pack(side=tk.LEFT, padx=4)

        self.pause_btn = tk.Button(
            ctrl_bar,
            text="⏸ Tạm dừng",
            command=self.action_toggle_pause,
            bg="#475569", fg="white", font=("Segoe UI", 10), relief=tk.FLAT, padx=10, pady=6
        )
        self.pause_btn.pack(side=tk.LEFT, padx=4)

        tk.Button(
            ctrl_bar,
            text="↺ Reset Bản đồ này",
            command=lambda: self.load_frame(self.current_frame_idx),
            bg="#334155", fg="white", font=("Segoe UI", 10), relief=tk.FLAT, padx=10, pady=6
        ).pack(side=tk.LEFT, padx=4)

        self.clock_lbl = tk.Label(
            ctrl_bar, text="t = 0s", fg="#facc15", bg="#0f172a", font=("Consolas", 13, "bold")
        )
        self.clock_lbl.pack(side=tk.RIGHT, padx=10)

        # 3. Khung hiển thị SONG SONG (Trái: Ảnh PNG thật | Phải: Bản đồ 2D trạng thái & Node-Line)
        mid_frame = tk.Frame(self.root, bg="#0f172a", padx=12, pady=4)
        mid_frame.pack(fill=tk.BOTH, expand=True)

        # Panel trái
        left_panel = tk.Frame(mid_frame, bg="#1e293b", bd=1, relief=tk.SOLID)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))

        self.left_title = tk.Label(
            left_panel, text="ẢNH GỐC DATASET (.PNG)", fg="#e2e8f0", bg="#1e293b", font=("Segoe UI", 10, "bold"), pady=6
        )
        self.left_title.pack(fill=tk.X)

        self.img_canvas = tk.Canvas(left_panel, width=684, height=264, bg="#090d16", highlightthickness=0)
        self.img_canvas.pack(padx=8, pady=8)

        # Bảng tóm tắt dễ hiểu cho người không chuyên IT ngay dưới ảnh trái
        self.metrics_lbl = tk.Label(
            left_panel,
            text="",
            fg="#e2e8f0",
            bg="#0f172a",
            justify=tk.LEFT,
            anchor="nw",
            font=("Segoe UI", 10),
            wraplength=660,
            padx=12,
            pady=10,
        )
        self.metrics_lbl.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        # Panel phải
        right_panel = tk.Frame(mid_frame, bg="#1e293b", bd=1, relief=tk.SOLID)
        right_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(6, 0))

        self.right_title = tk.Label(
            right_panel,
            text="BẢN ĐỒ TRẠNG THÁI 2D & NODE-LINE (CHỈ ĐỔI Ô XANH -> ĐỎ KHI XE ĐÃ VÀO Ô)",
            fg="#4ade80",
            bg="#1e293b",
            font=("Segoe UI", 10, "bold"),
            pady=6,
        )
        self.right_title.pack(fill=tk.X)

        self.grid_canvas = tk.Canvas(
            right_panel,
            width=36 * self.CELL_W + 4,
            height=12 * self.CELL_H + 4,
            bg="#090d16",
            highlightthickness=0,
        )
        self.grid_canvas.pack(padx=8, pady=8)

        # Chú giải đúng 5 giá trị 0..4 theo bảng quy ước đề bài
        legend_frame = tk.Frame(right_panel, bg="#1e293b", pady=2)
        legend_frame.pack(fill=tk.X, padx=10)
        for col_hex, txt in [
            ("#282828", "0 (xám đậm): chặn"),
            ("#c8c8c8", "1 (xám sáng): lối đi"),
            ("#00c800", "2 (xanh lá): ô đỗ trống"),
            ("#dc0000", "3 (đỏ): ô có xe"),
            ("#00a0ff", "4 (xanh dương): ngoài ảnh"),
        ]:
            swatch = tk.Frame(legend_frame, bg=col_hex, width=12, height=12, highlightbackground="#64748b", highlightthickness=1)
            swatch.pack(side=tk.LEFT, padx=(6, 3))
            tk.Label(legend_frame, text=txt, fg="#cbd5e1", bg="#1e293b", font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(0, 8))

        # Nhật ký sự kiện trực quan
        tk.Label(
            right_panel, text="NHẬT KÝ TRẠNG THÁI THEO THỜI GIAN:", fg="#94a3b8", bg="#1e293b",
            anchor="w", font=("Segoe UI", 9, "bold")
        ).pack(fill=tk.X, padx=10, pady=(6, 2))

        self.log_box = tk.Text(
            right_panel, height=10, bg="#0f172a", fg="#e2e8f0", font=("Consolas", 9),
            relief=tk.FLAT, padx=8, pady=6
        )
        self.log_box.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

    def _log(self, msg: str) -> None:
        self.log_box.insert(tk.END, msg + "\n")
        self.log_box.see(tk.END)

    def _cancel_anim(self) -> None:
        if self.anim_after_id is not None:
            self.root.after_cancel(self.anim_after_id)
            self.anim_after_id = None
        self.is_playing = False
        self.pause_btn.configure(text="⏸ Tạm dừng")

    def _jump_to_entered_frame(self) -> None:
        try:
            idx = int(self.frame_entry_var.get().strip())
            self.load_frame(idx)
        except ValueError:
            messagebox.showwarning("Sai định dạng", f"Hãy nhập chỉ số ảnh từ 0 đến {len(self.frames) - 1}")

    def load_frame(self, idx: int) -> None:
        """Nạp 1 frame từ dataset 5_grid và đặt lại trạng thái mô phỏng sạch sẽ."""
        self._cancel_anim()
        idx = max(0, min(len(self.frames) - 1, idx))
        self.current_frame_idx = idx
        self.frame_entry_var.set(str(idx))

        item = self.frames[idx]
        g, f_entry = load_grid_from_file(str(item.grid_path))
        self.base_graph = g.copy()
        self.coordinator = ParkingCoordinator(g.copy())
        self.entry_node = f_entry if f_entry is not None else auto_detect_entry_node(g)

        self.sim_tick = 0
        self.cars.clear()
        self.pending_spawns.clear()
        self.trace_events.clear()
        self.explored_Overlay.clear()
        self.backtracked_Overlay.clear()
        self.pruned_Overlay.clear()

        self.clock_lbl.configure(text="t = 0s")
        self.left_title.configure(text=f"ẢNH GỐC #{idx}: {item.grid_path.name[:29]}...")
        self._load_left_png(item)
        self._update_benchmark_panel()
        self._update_status_header()
        self._redraw_grid()

        self.log_box.delete("1.0", tk.END)
        counts = self.coordinator.graph.summary_counts()
        tot = counts["EMPTY_SPOT(2)"] + counts["OCCUPIED(3)"]
        self._log(
            f"[Nạp Frame #{idx}] {item.grid_path.name}\n"
            f" -> Trạng thái gốc: {counts['OCCUPIED(3)']}/{tot} ô có xe ({counts['EMPTY_SPOT(2)']} ô trống) | Cổng vào: {self.entry_node}\n"
            f" -> Hãy bấm một trong các nút ở trên để chạy riêng từng kịch bản!"
        )

    def _load_left_png(self, item: DatasetFrameItem) -> None:
        self.img_canvas.delete("all")
        if item.image_path and item.image_path.exists():
            pil_img = Image.open(str(item.image_path)).convert("RGB")
            pil_img = pil_img.resize((684, 228), Image.Resampling.NEAREST)
            self.tk_orig_img = ImageTk.PhotoImage(pil_img)
            self.img_canvas.create_image(342, 132, image=self.tk_orig_img)
        else:
            self.img_canvas.create_text(
                342, 132, text="(Không tìm thấy file .png cùng tên)", fill="#94a3b8", font=("Segoe UI", 11)
            )

    def _update_benchmark_panel(self) -> None:
        assert self.base_graph is not None
        counts = self.base_graph.summary_counts()
        emp = counts["EMPTY_SPOT(2)"]
        occ = counts["OCCUPIED(3)"]
        tot = emp + occ

        pure, bb, _ = compare_backtracking_algorithms(
            self.base_graph,
            start=self.entry_node,
            goal=None,
            label=f"Ảnh #{self.current_frame_idx + 1}",
            pure_max_expansions=50_000,
        )
        pure_ms = pure.stats.execution_time_sec * 1000.0
        bb_ms = bb.stats.execution_time_sec * 1000.0
        speedup = (
            pure.stats.execution_time_sec / bb.stats.execution_time_sec
            if bb.stats.execution_time_sec > 1e-9
            else 1.0
        )
        saved_pct = (
            (1.0 - bb.stats.backtrack_steps / pure.stats.backtrack_steps) * 100.0
            if pure.stats.backtrack_steps > 0
            else 0.0
        )
        spot_str = format_spot_vn(bb.path[-1]) if bb.path else "Hết chỗ trống"
        dist_str = f"{bb.stats.best_cost} bước" if bb.stats.best_cost is not None else "-"
        guide_str = summarize_route_for_humans(bb.path)

        text = (
            f"📊 TÓM TẮT KẾT QUẢ TRÊN ẢNH #{self.current_frame_idx + 1} (Đang đỗ {occ}/{tot} xe, còn {emp} chỗ trống):\n\n"
            f"• Chỗ đỗ gần cổng nhất : {spot_str} (Khoảng cách: {dist_str})\n"
            f"• Hướng dẫn lái xe     : {guide_str}\n\n"
            f"⚡ SO SÁNH 2 CÁCH TÌM ĐƯỜNG:\n"
            f"  1. Dò mù khắp bãi (Quay lui thường) : Mất {pure_ms:.2f} mili-giây | Phải thử sai rồi lùi lại {pure.stats.backtrack_steps:,} lần\n"
            f"  2. Dò thông minh (Có Nhánh cận)     : Chỉ {bb_ms:.2f} mili-giây | Chỉ lùi lại {bb.stats.backtrack_steps:,} lần\n"
            f"  => KẾT LUẬN: Cách thông minh NHANH GẤP {speedup:.1f} LẦN (bỏ qua {saved_pct:.1f}% số bước dò thừa)!"
        )
        self.metrics_lbl.configure(text=text)

    def _update_status_header(self) -> None:
        assert self.coordinator is not None
        counts = self.coordinator.graph.summary_counts()
        occ = counts["OCCUPIED(3)"]
        emp = counts["EMPTY_SPOT(2)"]
        tot = occ + emp
        self.right_title.configure(
            text=f"BẢN ĐỒ TRẠNG THÁI 2D: {occ}/{tot} Ô CÓ XE ({emp} Ô TRỐNG) — CHỈ ĐỔI KHI XE ĐÃ VÀO Ô"
        )

    def _clear_search_overlay(self) -> None:
        self.explored_Overlay.clear()
        self.backtracked_Overlay.clear()
        self.pruned_Overlay.clear()

    # ------------------------------------------------------------------
    # CÁC BUTTON CHỨC NĂNG ĐỘC LẬP
    # ------------------------------------------------------------------

    def _spawn_car_now(self, car_id: Optional[str] = None) -> Optional[ActiveCarState]:
        """Lập kế hoạch và thả ngay 1 xe tại thời điểm sim_tick hiện tại (KHÔNG sửa bản đồ 2D!)."""
        assert self.coordinator is not None
        idx_num = len(self.cars) + 1
        cid = car_id or f"Car_{idx_num}"
        col_main, col_route = CAR_PALETTE[(idx_num - 1) % len(CAR_PALETTE)]

        occ_before = self.coordinator.graph.summary_counts()["OCCUPIED(3)"]
        res = self.coordinator.plan_for_car(
            CarRequest(car_id=cid, entry_node=self.entry_node, arrival_time_sec=self.sim_tick),
            use_branch_and_bound=self.use_bb_var.get(),
            record_trace=True,
        )
        occ_after = self.coordinator.graph.summary_counts()["OCCUPIED(3)"]
        assert occ_before == occ_after, "Bản đồ trạng thái 2D tuyệt đối không được đổi khi xe mới xuất hiện!"

        car_vn = cid.replace("Car_", "Xe ")
        if not res.stats.found or not res.path:
            self._log(
                f"• Giây {self.sim_tick}s: ❌ {car_vn} vào cổng nhưng bãi đã HẾT CHỖ TRỐNG -> {car_vn} chờ ngoài cổng!"
            )
            return None

        car = ActiveCarState(
            car_id=cid,
            color_main=col_main,
            color_route=col_route,
            spawn_tick=self.sim_tick,
            path=res.path,
        )
        self.cars.append(car)
        self._log(
            f"• Giây {self.sim_tick}s: 🚗 {car_vn} vào cổng -> được chỉ tới ({format_spot_vn(res.path[-1])}), cách {res.stats.best_cost} bước.\n"
            f"   Chỉ đường: {summarize_route_for_humans(res.path)}.\n"
            f"   (Bãi xe vẫn giữ nguyên {occ_after} xe đang đỗ vì {car_vn} chưa vào tới ô)."
        )
        return car

    def action_spawn_one_car(self) -> None:
        """Button 1: Thả 1 xe mới vào bãi ngay tại thời điểm hiện tại."""
        self._clear_search_overlay()
        # Nếu ở giây hiện tại cổng đang có xe vừa xuất phát đứng chiếm, nhích 1 nhịp thời gian
        assert self.coordinator is not None
        if not self.coordinator.reservation.is_vertex_free(self.entry_node, self.sim_tick, f"Car_{len(self.cars)+1}"):
            self._advance_one_tick()

        car = self._spawn_car_now()
        self._redraw_grid()
        if car is not None and not self.is_playing:
            self._start_simulation_loop()

    def action_run_two_cars_demo(self) -> None:
        """
        Button 2: Chạy kịch bản Đa Xe chuẩn trên bản đồ hiện tại:
        - t = 0s: Car_1 xuất phát từ cổng.
        - t = 4s (khi Car_1 đang chạy giữa đường, CHƯA vào tới ô!): Car_2 xuất hiện ở cổng.
        - Bản đồ trạng thái 2D KHÔNG HỀ ĐỔI khi Car_1 đang chạy hay khi Car_2 xuất hiện;
          chỉ đổi đúng giây từng xe thực sự chui vào ô của mình!
        """
        self.load_frame(self.current_frame_idx)
        c1 = self._spawn_car_now("Car_1")
        if c1 is None:
            self._redraw_grid()
            return
        # Hẹn lịch thả Car_2 khi Car_1 mới đi được nửa đường (ví dụ t = 4s)
        spawn_t2 = max(2, min(4, max(2, (len(c1.path) - 1) // 2)))
        self.pending_spawns.append((spawn_t2, "Car_2"))
        self._log(
            f" -> Đã hẹn lịch: Car_2 sẽ xuất hiện tại cổng lúc t={spawn_t2}s (ngay khi Car_1 đang đi giữa đường)!"
        )
        self._redraw_grid()
        self._start_simulation_loop()

    def action_steal_active_car_spot(self) -> None:
        """
        Button 4: Chỉ khi người dùng chủ động bấm nút này lúc xe đang chạy trên đường,
        ô đích của xe đó mới bị đánh dấu có xe khác đỗ vào để kiểm thử Tái tìm đường!
        """
        assert self.coordinator is not None
        moving_cars = [c for c in self.cars if not c.parked and self.sim_tick < c.arrival_tick()]
        if not moving_cars:
            messagebox.showinfo(
                "Chưa có xe đang chạy",
                "Hãy bấm 'Chạy 1 Xe' hoặc 'Chạy Đa Xe' rồi bấm nút này LÚC XE ĐANG ĐI TRÊN ĐƯỜNG để test Tái tìm đường!",
            )
            return

        target_car = moving_cars[0]
        old_goal = target_car.path[-1]
        cur_pos = target_car.position_at(self.sim_tick)
        if cur_pos is None or cur_pos == old_goal:
            return

        # Cập nhật đúng 1 ô old_goal thành OCCUPIED theo yêu cầu bấm nút của người dùng
        self.coordinator.graph.set_value(old_goal, OCCUPIED)
        self._update_status_header()

        rep = self.coordinator.replan_from_current(
            car_id=target_car.car_id,
            current_node=cur_pos,
            current_time_sec=self.sim_tick,
            use_branch_and_bound=self.use_bb_var.get(),
            record_trace=True,
        )
        if rep.stats.found and rep.path:
            target_car.path = list(rep.path)
            self._log(
                f"[t={self.sim_tick}s] ⚡ SỰ KIỆN: Ô {old_goal} vừa bị xe nội bộ đỗ mất khi {target_car.car_id} đang ở {cur_pos}!\n"
                f"         -> {target_car.car_id} TÁI TÌM ĐƯỜNG thành công sang ô mới {rep.path[-1]} "
                f"(về đích lúc t={target_car.arrival_tick()}s)!"
            )
        else:
            # Xe dừng tại vị trí hiện tại nếu cả bãi đã hết sạch chỗ
            target_car.path = target_car.path[: max(1, self.sim_tick - target_car.spawn_tick + 1)]
            target_car.parked = True
            self._log(
                f"[t={self.sim_tick}s] ⚡ Ô {old_goal} bị chiếm và bãi đã HẾT SẠCH chỗ trống khác -> {target_car.car_id} dừng chờ!"
            )
        self._redraw_grid()

    def action_animate_search_trace(self) -> None:
        """Button 3: Tua trực quan quá trình thuật toán Dò đường & Quay lui (không sửa trạng thái bản đồ 2D)."""
        self._cancel_anim()
        assert self.coordinator is not None
        self._clear_search_overlay()

        finder = BacktrackingPathfinder(
            self.coordinator.graph,
            use_branch_and_bound=self.use_bb_var.get(),
            use_manhattan_bound=self.use_bb_var.get(),
        )
        res = finder.find_nearest_spot(self.entry_node, record_trace=True, max_expansions=4000)
        self.trace_events = res.trace
        self.trace_cursor = 0
        algo_name = "Nhánh cận (B&B)" if self.use_bb_var.get() else "Quay lui thuần (Pure)"
        self._log(
            f"[Tua thuật toán - {algo_name}] Tổng {len(self.trace_events)} sự kiện "
            f"(duyệt={res.stats.explored_states}, quay lui={res.stats.backtrack_steps}, cắt tỉa={res.stats.pruned_by_bound})."
        )
        self.is_playing = True
        self._step_trace_animation(res.path)

    def _step_trace_animation(self, final_path: List[Node]) -> None:
        if not self.is_playing:
            return
        batch = 1 if len(self.trace_events) <= 180 else 12
        for _ in range(batch):
            if self.trace_cursor >= len(self.trace_events):
                self.is_playing = False
                self._redraw_grid(highlight_path=final_path)
                self._log(" -> Đã tua xong quá trình dò đường! (Bản đồ trạng thái 2D vẫn giữ nguyên 100%).")
                return
            ev = self.trace_events[self.trace_cursor]
            self.trace_cursor += 1
            if ev.action == "EXPLORE":
                self.explored_Overlay.add(ev.node)
                self.backtracked_Overlay.discard(ev.node)
            elif ev.action == "BACKTRACK":
                self.explored_Overlay.discard(ev.node)
                self.backtracked_Overlay.add(ev.node)
            elif ev.action == "PRUNE_BOUND":
                self.pruned_Overlay.add(ev.node)

        self._redraw_grid()
        self.anim_after_id = self.root.after(35, lambda: self._step_trace_animation(final_path))

    def action_toggle_pause(self) -> None:
        if self.is_playing:
            self._cancel_anim()
            self.pause_btn.configure(text="▶ Tiếp tục")
        else:
            if any(not c.parked for c in self.cars) or self.pending_spawns:
                self._start_simulation_loop()

    # ------------------------------------------------------------------
    # VÒNG LẶP THỜI GIAN MÔ PHỎNG XE CHẠY
    # ------------------------------------------------------------------

    def _start_simulation_loop(self) -> None:
        self._cancel_anim()
        self.is_playing = True
        self.pause_btn.configure(text="⏸ Tạm dừng")
        self.anim_after_id = self.root.after(self.step_delay_ms, self._simulation_tick_loop)

    def _advance_one_tick(self) -> bool:
        """Tiến đồng hồ 1 giây; CHỈ đổi ô 2 -> 3 khi xe thực sự đã đi vào nằm trong ô."""
        assert self.coordinator is not None
        self.sim_tick += 1
        self.clock_lbl.configure(text=f"t = {self.sim_tick}s")

        # 1) Kiểm tra các xe hẹn giờ xuất hiện ở cổng (ví dụ Car_2 vào lúc Car_1 đang đi)
        due = [item for item in self.pending_spawns if item[0] <= self.sim_tick]
        self.pending_spawns = [item for item in self.pending_spawns if item[0] > self.sim_tick]
        for _t_due, cid in due:
            self._spawn_car_now(cid)

        # 2) CHỈ khi xe chạm đích (current_time_sec >= arrival_tick) mới cập nhật bản đồ 2D (2 -> 3)!
        newly_parked = self.coordinator.sync_arrived_cars(self.sim_tick)
        for cid, spot in newly_parked:
            for c in self.cars:
                if c.car_id == cid:
                    c.parked = True
            counts = self.coordinator.graph.summary_counts()
            tot = counts["OCCUPIED(3)"] + counts["EMPTY_SPOT(2)"]
            self._log(
                f"[t={self.sim_tick}s] ✅ {cid} ĐÃ VÀO TỚI Ô {spot}! "
                f"-> Bây giờ bản đồ 2D mới đổi ô {spot} từ Xanh (2) sang Đỏ (3) ({counts['OCCUPIED(3)']}/{tot} ô có xe)."
            )
            self._update_status_header()

        # Kiểm tra còn xe nào đang di chuyển hoặc sắp xuất hiện không
        still_active = any(not c.parked and self.sim_tick < c.arrival_tick() for c in self.cars) or bool(
            self.pending_spawns
        )
        if not still_active and self.cars:
            items = self.coordinator.reservation.items()
            conflicts = check_space_time_conflicts(
                {cid: p for cid, p, _ in items},
                start_times={cid: st for cid, _, st in items},
            )
            self._log(
                f"[Hoàn tất tại t={self.sim_tick}s] Mọi xe đã vào ô an toàn | "
                f"Kiểm tra xung đột Space-Time: {'PASS (0 xung đột)' if not conflicts else conflicts}"
            )
        return still_active

    def _simulation_tick_loop(self) -> None:
        if not self.is_playing:
            return
        keep_going = self._advance_one_tick()
        self._redraw_grid()
        if keep_going:
            self.anim_after_id = self.root.after(self.step_delay_ms, self._simulation_tick_loop)
        else:
            self._cancel_anim()

    # ------------------------------------------------------------------
    # VẼ BẢN ĐỒ TRẠNG THÁI 2D + NODE-LINE + XE
    # ------------------------------------------------------------------

    def _cell_center(self, r: int, c: int) -> Tuple[float, float]:
        return (2 + c * self.CELL_W + self.CELL_W / 2.0, 2 + r * self.CELL_H + self.CELL_H / 2.0)

    def _redraw_grid(self, highlight_path: Optional[List[Node]] = None) -> None:
        if self.coordinator is None:
            return
        cv = self.grid_canvas
        cv.delete("all")
        g = self.coordinator.graph

        # 1. Vẽ liền mạch đúng 5 màu RGB chuẩn (0, 1, 2, 3, 4) giống hệt ảnh .png gốc
        for r in range(g.rows):
            for c in range(g.cols):
                val = g.grid[r][c]
                fill = CELL_COLORS.get(val, "#000000")
                x1 = 2 + c * self.CELL_W
                y1 = 2 + r * self.CELL_H
                x2 = x1 + self.CELL_W
                y2 = y1 + self.CELL_H
                cv.create_rectangle(x1, y1, x2, y2, fill=fill, outline=fill, width=0)

        # 2. Vẽ đồ thị Node-Line trên các trục lối đi (ROAD=1) nếu bật
        if self.show_node_line.get():
            for r in range(g.rows):
                for c in range(g.cols):
                    if g.grid[r][c] != ROAD:
                        continue
                    cx, cy = self._cell_center(r, c)
                    for nr, nc in ((r, c + 1), (r + 1, c)):
                        if 0 <= nr < g.rows and 0 <= nc < g.cols and g.grid[nr][nc] == ROAD:
                            nx, ny = self._cell_center(nr, nc)
                            cv.create_line(cx, cy, nx, ny, fill="#94a3b8", width=1)
                    cv.create_oval(cx - 1.5, cy - 1.5, cx + 1.5, cy + 1.5, fill="#64748b", outline="")

        # 3. Lớp overlay khi người dùng bấm nút "Tua Dò đường & Quay lui"
        for r, c in self.backtracked_Overlay:
            cx, cy = self._cell_center(r, c)
            cv.create_oval(cx - 4, cy - 4, cx + 4, cy + 4, fill="#64748b", outline="")
        for r, c in self.pruned_Overlay:
            cx, cy = self._cell_center(r, c)
            cv.create_rectangle(cx - 4, cy - 4, cx + 4, cy + 4, outline="#f97316", width=2)
        for r, c in self.explored_Overlay:
            cx, cy = self._cell_center(r, c)
            cv.create_oval(cx - 4.5, cy - 4.5, cx + 4.5, cy + 4.5, fill="#38bdf8", outline="white")

        if highlight_path and len(highlight_path) > 1:
            pts: List[float] = []
            for r, c in highlight_path:
                pts.extend(self._cell_center(r, c))
            cv.create_line(*pts, fill="#2563eb", width=3)

        # 4. Vẽ lộ trình dự kiến & biểu tượng các xe ĐANG DI CHUYỂN trên lối đi (1).
        # Khi xe đã đỗ vào ô (car.parked=True), ô đó đã chuyển thành màu Đỏ (3) chuẩn của bản đồ!
        for car in self.cars:
            if car.parked:
                continue
            pos = car.position_at(self.sim_tick)
            if pos is None:
                continue
            cur_idx = min(self.sim_tick - car.spawn_tick, len(car.path) - 1)
            remaining = car.path[cur_idx:]
            if len(remaining) > 1:
                pts = []
                for r, c in remaining:
                    pts.extend(self._cell_center(r, c))
                cv.create_line(*pts, fill=car.color_route, width=3, dash=(4, 2))

            px, py = self._cell_center(*pos)
            radius = 7.5
            cv.create_oval(
                px - radius, py - radius, px + radius, py + radius,
                fill=car.color_main, outline="white", width=2
            )
            cv.create_text(px, py, text=car.label, fill="white", font=("Segoe UI", 8, "bold"))


def main() -> None:
    data_dir = resolve_user_dataset_dir(None, force_pick=False)
    frames = discover_dataset_frames(data_dir)
    if not frames:
        raise SystemExit(f"Không tìm thấy dữ liệu .csv hợp lệ trong: {data_dir}")

    root = tk.Tk()
    ParkingSimulatorGUI(root, frames)
    root.mainloop()


if __name__ == "__main__":
    main()
