"""Bước 5: tìm homography ảnh gốc -> ảnh bạn đã chỉnh phối cảnh (V-13, H-14) bằng SIFT + RANSAC."""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import cv2, numpy as np
D = r'C:\Users\Admin\AppData\Local\Temp\claude\24c0c953a799a558\3406746a-f1de-4002-ad6b-e7ef802bea59\images'
a = cv2.imread(D + r'\2.jpg'); b = cv2.imread(D + r'\3.png'); print('gốc', a.shape, 'đã chỉnh', b.shape)
s = cv2.SIFT_create(4000); ka, da = s.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None); kb, db = s.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
m = [x for x, y in cv2.BFMatcher().knnMatch(da, db, k=2) if x.distance < .75 * y.distance]
pa = np.float32([ka[x.queryIdx].pt for x in m]); pb = np.float32([kb[x.trainIdx].pt for x in m])
H, inl = cv2.findHomography(pa, pb, cv2.RANSAC, 3.0)
print(f'khớp {len(m)}, inlier {int(inl.sum())}'); print(np.round(H, 5))
if inl.sum() >= 15:
    np.save('out/H_l1.npy', H); w = cv2.warpPerspective(a, H, (b.shape[1], b.shape[0]))
    cv2.imwrite('out/h_check.png', np.hstack([w, b, cv2.addWeighted(w, .5, b, .5, 0)]))
    e = np.abs(w.astype(int) - b.astype(int)).mean(); print(f'sai khác điểm ảnh trung bình {e:.1f}/255')
