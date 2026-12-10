"""Bước 11: xuất khung mở rộng (toàn bộ ảnh gốc sau chỉnh phối cảnh) để kẻ thêm lưới. Lưu H2 = T @ H và T."""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import cv2, json, collections, numpy as np
H = np.load('out/H_l1.npy'); c = cv2.perspectiveTransform(np.float32([[[0, 0], [640, 0], [640, 640], [0, 640]]]), H)[0]; print('góc ảnh gốc sau H:', c.round().tolist())
lo = np.floor(c.min(0)).astype(int); hi = np.ceil(c.max(0)).astype(int); print('hộp bao', lo, hi, '=> kích thước', hi - lo)
MAXS = 1400; s = min(1, MAXS / max(hi - lo))                       # giới hạn kích thước để dễ mở trong phần mềm vẽ
T = np.array([[s, 0, -lo[0] * s], [0, s, -lo[1] * s], [0, 0, 1.]]); H2 = T @ H; W2, Ht2 = (np.ceil((hi - lo) * s)).astype(int)
np.save('out/H2_expanded.npy', H2); print('khung mở rộng', W2, 'x', Ht2, ', tỉ lệ', round(s, 3))
d = json.load(open('train/_annotations.coco.json')); by = collections.defaultdict(list)
for a in d['annotations']: by[a['image_id']].append(a)
fn = {im['id']: im['file_name'] for im in d['images']}
sig = lambda A: frozenset((int(a['bbox'][0] + a['bbox'][2] / 2) // 20, int(a['bbox'][1] + a['bbox'][3] / 2) // 20) for a in A); ref = sig(by[max(by, key=lambda i: len(by[i]))])
# ảnh gốc của bạn (nhiều xe) làm nền để kẻ
D = r'C:\Users\Admin\AppData\Local\Temp\claude\24c0c953a799a558\3406746a-f1de-4002-ad6b-e7ef802bea59\images'
w = cv2.warpPerspective(cv2.imread(D + r'\2.jpg'), H2, (W2, Ht2), borderValue=(255, 255, 255)); cv2.imwrite('out/expanded_clean.png', w)
v = w.copy(); T_ = np.linalg.inv(np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1.]]))
for cl in json.load(open('out/user_grid2.json'))['cells']:       # lưới cũ (khung 426x451) -> khung mở rộng: dùng H2 @ inv(H)
    p = cv2.perspectiveTransform(np.float32(cl['poly']).reshape(1, -1, 2), H2 @ np.linalg.inv(H))[0]; cv2.polylines(v, [p.astype(np.int32)], True, (0, 255, 255), 2)
cv2.imwrite('out/expanded_with_old_grid.png', v)
