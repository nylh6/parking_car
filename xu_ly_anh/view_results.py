"""Xem kết quả process_train: ma trận của từng ảnh nằm TRONG matrices.npz (không phải 1 ảnh/1 file).
Dùng:  python view_results.py            -> tóm tắt cả tập
       python view_results.py 25         -> lưu ảnh màu của ảnh thứ 25   (hoặc một phần tên file: python view_results.py 2012-10-28_15_07)
       python view_results.py all        -> mỗi ảnh gốc ra 1 .png (nhìn) + 1 .csv (ma trận), vào out/train_l1/per_image/
Màu: xám đậm=chặn, xám sáng=lối đi, XANH=ô trống, ĐỎ=ô có xe, xanh dương=ngoài ảnh."""
import sys, os, numpy as np, cv2
sys.stdout.reconfigure(encoding="utf-8")
D = 'out/train_l1'; z = np.load(f'{D}/matrices.npz'); M, names = z['M'], z['names']
COL = np.array([[40, 40, 40], [200, 200, 200], [0, 200, 0], [0, 0, 220], [255, 160, 0]], np.uint8)
img = lambda m: cv2.resize(COL[m], None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
a = sys.argv[1] if len(sys.argv) > 1 else None
if a is None:
    print(f'{len(M)} ảnh, mỗi ma trận {M.shape[1]}x{M.shape[2]}, ô vuông {int(z["cell"])}px, điểm xuất phát [hàng,cột] = {z["gate_cell"].tolist()}')
    free = (M == 2).sum((1, 2)); print('ô vuông TRỐNG mỗi ảnh: trung bình %.0f, ít nhất %d, nhiều nhất %d; ảnh không còn ô trống nào: %d' % (free.mean(), free.min(), free.max(), (free == 0).sum()))
    print('3 ảnh đầu:', *names[:3], sep='\n  ')
elif a == 'all':
    o = f'{D}/per_image'; os.makedirs(o, exist_ok=True)
    for k, n in enumerate(names):                                    # mỗi ảnh gốc -> 1 ảnh màu (để nhìn) + 1 csv (ma trận cho thuật toán)
        stem = str(n).rsplit('.jpg', 1)[0]; cv2.imwrite(f'{o}/{stem}.png', img(M[k])); np.savetxt(f'{o}/{stem}.csv', M[k], fmt='%d', delimiter=',')
    print(f'đã lưu {len(M)} ảnh .png và {len(M)} ma trận .csv vào {o}/')
else:
    k = int(a) if a.isdigit() else next(i for i, n in enumerate(names) if a in n)
    cv2.imwrite(f'{D}/view_{k}.png', img(M[k])); print(f'{names[k]} -> {D}/view_{k}.png | ô trống {(M[k] == 2).sum()}, ô có xe {(M[k] == 3).sum()}')
