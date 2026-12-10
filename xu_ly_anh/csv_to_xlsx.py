"""Biến ma trận .csv (bước 4_matrix) thành bản đồ 2D trong Excel: ô nào có giá trị gì thì tô màu đó (tô theo quy tắc, sửa số là đổi màu).
Dùng:  python csv_to_xlsx.py duong_dan.csv [ra.xlsx]
Màu: 0 chặn (xám đậm), 1 lối đi (xám sáng), 2 ô TRỐNG (xanh lá), 3 ô có xe (đỏ), 4 ngoài ảnh (xanh dương)."""
import sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import PatternFill, Font
from openpyxl.utils import get_column_letter as L

COLORS = {0: '282828', 1: 'C8C8C8', 2: '00C800', 3: 'DC0000', 4: '00A0FF'}
NAMES = {0: 'chặn', 1: 'lối đi', 2: 'ô TRỐNG', 3: 'ô có xe', 4: 'ngoài ảnh'}
src = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else src.rsplit('.', 1)[0] + '.xlsx'
M = np.loadtxt(src, delimiter=',', dtype=int); h, w = M.shape
wb = Workbook(); ws = wb.active; ws.title = 'ban_do'
for r in range(h):
    for c in range(w): ws.cell(r + 1, c + 1, int(M[r, c]))
cw_, rh = (1.6, 9) if w > 60 else (4.2, 24)                                          # ma trận pixel (to) -> ô nhỏ; ma trận theo khung (nhỏ) -> ô to, gần vuông
for c in range(1, w + 1): ws.column_dimensions[L(c)].width = cw_
for r in range(1, h + 1): ws.row_dimensions[r].height = rh
rng = f'A1:{L(w)}{h}'
for v, col in COLORS.items():                                                        # tô màu + giấu số (chữ cùng màu nền)
    ws.conditional_formatting.add(rng, CellIsRule(operator='equal', formula=[str(v)], fill=PatternFill('solid', bgColor=col), font=Font(color=col, size=1)))
lx = w + 3                                                                           # chú giải bên phải
for i, (v, col) in enumerate(COLORS.items()):
    ws.cell(2 + 2 * i, lx, v).fill = PatternFill('solid', fgColor=col); ws.cell(2 + 2 * i, lx + 1, NAMES[v]); ws.cell(2 + 2 * i, lx).font = Font(color='FFFFFF' if v in (0, 3) else '000000')
ws.column_dimensions[L(lx)].width = 4; ws.column_dimensions[L(lx + 1)].width = 12
ws.sheet_view.zoomScale = 100; ws.sheet_view.showGridLines = False
wb.save(out); print(f'đã lưu {out} ({h}x{w}); mở bằng Excel: ô tô màu theo giá trị')
