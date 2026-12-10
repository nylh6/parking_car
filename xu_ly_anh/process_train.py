"""Chạy parking_pipeline cho toàn bộ ảnh bố cục 1 trong một tập (mặc định train).
Dùng:   python process_train.py [tap=train] [so_anh_overlay=5] [flow] [gioi_han_so_anh]
        'flow' = mỗi ảnh xuất đủ các bước vào out/<tap>_l1/flow/: 1_original, 2_aligned, 3_overlay, 4_matrix (ma trận pixel), 5_grid (ma trận THEO KHUNG: 1 ô lưới = 1 ô đỗ; .png xem + .csv cho thuật toán)
Ra (out/<tap>_l1/):
  graph.json   mạng lối đi + hình học ô (cố định cho mọi ảnh): slots (id, poly, center, attach), nodes, edges, gate
  states.csv   mỗi dòng: ten_file,chuoi_trang_thai  (1 ký tự/ô theo thứ tự slots: o=có xe, e=trống, u=ngoài ảnh)
  matrices.npz  names (N,), M (N,hàng,cột) int8: 0 chặn, 1 lối đi, 2 ô TRỐNG, 3 ô có xe, 4 ngoài ảnh; gate_cell [hàng,cột]; cell=8px
  grid_matrices.npz  names (N,), G (N,12,36) int8 ma trận theo khung (cùng ý nghĩa giá trị), gate_cell, slot_cells (id -> [hàng,cột])
  overlay_*.png  vài ảnh minh hoạ đầu tiên"""
import sys, os, json, csv, collections
import cv2
import numpy as np
from parking_pipeline import process, to_matrix, base_matrix, gate_cell, grid_matrix, CELL, LEGEND

split = sys.argv[1] if len(sys.argv) > 1 else 'train'
n_overlay = int(sys.argv[2]) if len(sys.argv) > 2 else 5
flow = len(sys.argv) > 3 and sys.argv[3] == 'flow'
limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
def savecsv(path, M):                                                    # file đang mở trong Excel thì Windows chặn ghi: giữ bản cũ (cùng nội dung vì xử lý cố định)
    try: np.savetxt(path, M, fmt='%d', delimiter=',')
    except PermissionError: print('file đang bị khoá, giữ bản cũ:', path)
COL = np.array([[40, 40, 40], [200, 200, 200], [0, 200, 0], [0, 0, 220], [255, 160, 0]], np.uint8)   # chặn, lối đi, trống, có xe, ngoài ảnh
d = json.load(open(f'train/_annotations.coco.json'))                     # bố cục 1 xác định bằng ảnh nhiều ô nhất của train
by = collections.defaultdict(list)
for a in d['annotations']: by[a['image_id']].append(a)
sig = lambda A: frozenset((int(a['bbox'][0] + a['bbox'][2] / 2) // 20, int(a['bbox'][1] + a['bbox'][3] / 2) // 20) for a in A)
ref = sig(by[max(by, key=lambda i: len(by[i]))])
if split != 'train':
    d = json.load(open(f'{split}/_annotations.coco.json')); by = collections.defaultdict(list)
    for a in d['annotations']: by[a['image_id']].append(a)
imgs = [im for im in d['images'] if by[im['id']] and len(sig(by[im['id']]) & ref) / len(sig(by[im['id']]) | ref) > .5]
imgs = imgs[:limit]
print(f'{split}: {len(imgs)}/{len(d["images"])} ảnh thuộc bố cục 1')
out = f'out/{split}_l1'; os.makedirs(out, exist_ok=True); code = {'occupied': 'o', 'empty': 'e', 'unknown': 'u'}
mats, names, base, grids = [], [], None, []
with open(f'{out}/states.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    for i, im in enumerate(imgs):
        img = cv2.imread(f"{split}/{im['file_name']}")
        if img is None or img.shape[:2] != (640, 640): print('bỏ qua', im['file_name']); continue
        r, aligned, ov = process(img)
        if i == 0: json.dump({k: r[k] for k in ('frame_size', 'pad', 'two_way', 'gate', 'slots', 'nodes', 'edges')}, open(f'{out}/graph.json', 'w', encoding='utf-8'), ensure_ascii=False)
        if i < n_overlay: cv2.imwrite(f'{out}/overlay_{i}.png', ov)
        base = base_matrix(r) if base is None else base; mats.append(to_matrix(r, base)); names.append(im['file_name']); gc = gate_cell(r)
        Gm, gcells, ggate = grid_matrix(r); grids.append(Gm)
        if flow:                                                             # các bước của luồng, mỗi bước 1 thư mục, cùng tên ảnh gốc
            stem = im['file_name'].rsplit('.jpg', 1)[0]; Mi = mats[-1]
            for sub in ('1_original', '2_aligned', '3_overlay', '4_matrix', '5_grid'): os.makedirs(f'{out}/flow/{sub}', exist_ok=True)
            cv2.imwrite(f'{out}/flow/1_original/{stem}.jpg', img); cv2.imwrite(f'{out}/flow/2_aligned/{stem}.jpg', aligned, [cv2.IMWRITE_JPEG_QUALITY, 90])
            cv2.imwrite(f'{out}/flow/3_overlay/{stem}.jpg', ov, [cv2.IMWRITE_JPEG_QUALITY, 90]); cv2.imwrite(f'{out}/flow/4_matrix/{stem}.png', cv2.resize(COL[Mi], None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST))
            savecsv(f'{out}/flow/4_matrix/{stem}.csv', Mi)
            savecsv(f'{out}/flow/5_grid/{stem}.csv', Gm)
            cv2.imwrite(f'{out}/flow/5_grid/{stem}.png', cv2.resize(COL[Gm], None, fx=20, fy=20, interpolation=cv2.INTER_NEAREST))
        w.writerow([im['file_name'], ''.join(code[s['state']] for s in r['slots'])])
        if (i + 1) % 100 == 0: print(f'{i + 1}/{len(imgs)}', flush=True)
np.savez_compressed(f'{out}/matrices.npz', names=np.array(names), M=np.stack(mats), gate_cell=gc, cell=CELL, legend=json.dumps(LEGEND, ensure_ascii=False))
np.savez_compressed(f'{out}/grid_matrices.npz', names=np.array(names), G=np.stack(grids), gate_cell=ggate, slot_cells=json.dumps(gcells), legend=json.dumps(LEGEND, ensure_ascii=False))
print('xong ->', out)
