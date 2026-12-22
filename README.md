# hillrecover-lab — khôi phục khóa Hill từ quan sát hỏng thưa trên F_p

Mô phỏng chính xác bài toán khôi phục ma trận khả nghịch trên trường hữu hạn
từ quan sát tuyến tính hỏng thưa, lấy cảm hứng từ abstract
[arXiv:2612.34517](https://arxiv.org/abs/2612.34517v1) (Deniz Akkaya,
nộp 21/12/2026). **Chỉ đọc abstract, chưa đọc toàn văn** — mô hình dưới đây là
tái dựng tường minh, số liệu là của mô phỏng này, không phải của bài báo.

## Mô hình

Khóa `K` khả nghịch `n×n` trên `F_p`, block bản rõ `x_j` đã biết
(known-plaintext), quan sát `y_j = K·x_j + e_j` với `e_j = 0` (block sạch)
hoặc `e_j ≠ 0` (block hỏng). Khôi phục = cực tiểu hoá **metric block rời rạc**
của phần dư (số block `K'·x_j ≠ y_j`) trên `K'` khả nghịch; bản relaxation bỏ
ràng buộc khả nghịch. Thuật toán: vét cạn khóa (quy mô nhỏ), vét cạn tập con
`n` block giải khóa ứng viên rồi chấm điểm, và biến thể **đồng thuận băm**
(đếm ứng viên trùng lặp từ mọi tập con, chỉ chấm điểm ứng viên trùng nhất).
Xác suất một đối thủ hoà/thắng khóa thật tính chính xác bằng `Fraction`
(siêu hình học × nhị thức), union bound trên mọi đối thủ theo hạng.

## Phát hiện chính (benchmark 8 bảng, ~91 giây; 17 test)

- **Census chính xác mọi mẫu lỗi** (`p=3, n=2, m=6`, `d_min=2`): bán kính giải
  mã duy nhất chỉ bảo đảm `t=0`, nhưng thực tế khóa thật vẫn là minimizer duy
  nhất ở 79,2% mẫu `t=1`, 60,0% ở `t=2`, 31,0% ở `t=3` (hỏng một nửa);
  hoà chiếm phần lớn thất bại trước khi bị thắng hẳn (t=3: hoà 51,0%,
  bị thắng 18,0%). Nhận dạng được vượt xa bán kính duy nhất là hiện tượng
  xác suất, không phải bảo đảm trường hợp xấu nhất.
- **Lỗi đối kháng chạm đúng biên**: với `D` đạt `d_min=8` (bản rõ ngẫu nhiên
  `p=5, m=12`) và `e_j = D·x_j`, đối thủ `K+D` hoà tại `t=4=d_min/2` và thắng
  từ `t=5` — bán kính `floor((d_min−1)/2)` là sắc. Cấu trúc bản rõ quyết định
  `d_min`: ngẫu nhiên 8, hai hướng lặp 6, một hướng duy nhất 0 (không nhận
  dạng được dù không nhiễu), cơ sở lặp `p=29, m=20` cho 10.
- **Relaxation sinh ứng viên suy biến**: `p=5, n=2, m=6, t=3`: 10/40 trial
  minimizer relaxation có ma trận suy biến, trung bình 2,55 minimizer;
  loại ứng viên suy biến theo thứ tự điểm khôi phục đúng optimum khả nghịch
  nhưng không cứu được nhận dạng (relaxation mất khóa 5/40, khả nghịch 3/40).
  Ở `m=10, t=8` cả hai mất khóa 39/40 — hỏng 80% với chỉ 2 block sạch là
  ngoài vùng nhận dạng, không phải lỗi thuật toán.
- **Hạng bản rõ là điều kiện tiên quyết**: không nhiễu, `p=3, n=3`: hạng 3 →
  đúng 1 khóa khớp; hạng 2 → 18 khóa; hạng 1 → 432; hạng 0 → 11.232 = |GL(3,3)|.
  Khớp công thức `∏_{i=r}^{n−1}(p^n − p^i)` ở mọi trường hợp liệt kê.
- **Giải mã tập con thắng vét cạn khóa theo cấp số nhân**: `p=29, n=4, m=40,
  t=20`: 91.390 tập con so |GL(4,29)| ≈ 2,41×10²³, khôi phục đúng trong
  4,8 giây (Python thuần). Đồng thuận băm chỉ chấm 20 ứng viên thay vì
  9.209 (`n=3`) mà vẫn đúng, vì khóa thật trùng lặp 1.102 lần so 6 của á quân
  (mọi tập con sạch đều sinh khóa thật: số trùng ≈ C(số block khớp, 2)).
- **Hỏng 99% vẫn khôi phục được — nhưng sát ngưỡng**: `m=2000`, hỏng 1980
  (20 block sạch): đúng, trùng đỉnh 183/65, 19,4 giây cho ~2 triệu tập con.
  `m=1000`, hỏng 990 (10 sạch): đúng nhưng trùng đỉnh 44/43 — một đối thủ
  khớp 12 block (trùng ≈ C(12,2)=66) sẽ thắng khóa thật khớp 10; trường hợp
  như vậy đã quan sát được ở seed khác (điểm đối thủ 988 < 990). Đây là giới
  hạn nhận dạng, không thuật toán nào sửa được.
- **Union bound lượng hoá ngưỡng "hơn 99% block hỏng"**: hỏng 99% cần
  `m=1000` mới đưa bound xuống 0,427 và `m=2000` xuống 2,07×10⁻⁶; hỏng 95%
  chỉ cần `m=200` (2,95×10⁻⁶), hỏng 90% cần `m=100` (1,01×10⁻⁷). Ngược lại
  giữ cố định số block sạch rồi thêm block hỏng làm bound *xấu đi*
  (sạch 10: `m=100` → 1,01×10⁻⁷ nhưng `m=1000` → 0,427) vì mỗi block hỏng là
  thêm cơ hội đối thủ khớp tình cờ với xác suất `1/(p^n−1)` mỗi block.
- **Kích thước công thức**: khai triển hoán vị của định thức bùng nổ giai thừa
  (`n=8`: 40.320 hạng tử, 322.560 thừa số) trong khi chứng chỉ ma trận nghịch
  đảo là đa thức (128 biến, 64 phương trình, 512 tích) — đúng tương phản
  abstract nêu; nhưng giải mã tập con còn rẻ hơn cả hai ở `n≤4` vì chỉ cần
  `C(m,n)` lần giải hệ tuyến tính.

## Chạy

```bash
python3 -m unittest discover -s tests   # 17 test
python3 -m benchmarks.bench             # 8 bảng, ~91 giây
```

Chỉ dùng thư viện chuẩn Python. Giấy phép MIT.

## English summary

Exact small-scale simulation of recovering an invertible Hill-cipher key over
`F_p` from sparse-corrupted known-plaintext blocks (reconstructed from the
abstract of arXiv:2612.34517 only). Exhaustive census over all error patterns,
unique-decoding radius vs. adversarial errors, singular relaxation candidates,
rank-deficient plaintext key counts, block-subset decoding with a
hash-consensus variant (duplicate candidates ≈ C(matches, 2)), and an exact
competitor union bound showing 99% corruption needs ~1000–2000 blocks at
`n=2, p=29` while adding corrupted blocks at fixed clean count hurts
identifiability. Standard library only; 17 tests, 8 benchmark tables.
