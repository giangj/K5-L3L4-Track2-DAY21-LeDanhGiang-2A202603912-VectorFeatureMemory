# Báo cáo Lab 21: tra giao dịch tương tự trong luồng phê duyệt thẻ

Họ tên: LÊ DANH GIANG · MSSV: 2A202603912 · Mã học viên (`--team`): `2A202603912`

Máy đo: CPU Intel(R) Core(TM) i3-7020U @ 2.30GHz, số lõi: 2 nhân vật lý / 4 luồng logic, RAM: 11.9 GB, hệ điều hành: Windows 11 (chạy client benchmark qua WSL2 Ubuntu 24.04 + `.venv` ext4), compose dùng: `compose.yaml` + `compose.small.yaml` (mỗi container ghim 2 lõi, 3 GB RAM; đã tắt toàn bộ container khác trước khi đo).

---

## Phần A: ngân sách SLO

**A1.** Bảng chia ngân sách 100 ms cho cả luồng phê duyệt thẻ:

| Bước trong luồng phê duyệt | Ước lượng (ms) | Lý do |
|---|---:|---|
| Mạng biên, TLS termination & API gateway | 15 (p99) | Giao tiếp từ POS/issuer switch vào hệ thống core ngân hàng. |
| Feature engineering & truy vấn trạng thái thẻ/hạn mức | 20 (p99) | Đọc số dư, velocity 24 giờ, chuẩn hoá vector trước giao dịch. |
| Tra vector (tìm k=10 hàng xóm tương tự) | ≤ 25 (p99) | Ràng buộc SLO thành phần để không làm tràn ngân sách 100 ms. |
| Rule engine + chấm điểm model gian lận + quyết định | 25 (p99) | Kết hợp điểm hàng xóm với mô hình phân loại và luật nghiệp vụ. |
| Ghi audit log bất biến & phản hồi | 15 (p99) | Lưu vết giao dịch, kiểm tra toàn vẹn, trả mã chấp thuận/từ chối. |

Vì sao SLO đặt trên **p99** chứ không phải trung bình: trung bình che giấu độ trễ đuôi (tail latency). Trong luồng phê duyệt thẻ thời gian thực, nếu p99 vượt ngân sách thì 1% giao dịch chậm nhất (tương ứng 20 giao dịch/giây ở mức 2.000 TPS) sẽ hết thời gian chờ, buộc phải fallback sang giám sát bất đồng bộ hoặc bỏ qua bước tra vector — khiến giao dịch gian lận lọt qua trước khi bị phát hiện.

**A2.** Exact kNN trên PaySim (`results/fraud.csv`, dòng `index=none`, `memory=70.119` dòng × 10 chiều): **p50 = 21.854 ms**, **p99 = 105.593 ms** (catch@1% = 0.8915, AUC = 0.9796).
- Với 70.119 dòng, exact search đã **vượt xa ngân sách p99 ≤ 25 ms** (105.593 ms > 25 ms), nên **cần ANN** ngay cả ở quy mô ~70K nếu chạy trong luồng đồng bộ p99 ≤ 25 ms.
- Ước lượng quy mô bắt buộc có ANN: chi phí exact kNN tăng tuyến tính `O(N · d)`. Từ p99 = 105.593 ms tại N ≈ 70.000 (10 chiều), ngưỡng giữ p99 ≤ 25 ms của exact search chỉ vào khoảng ~16.500 dòng (ở 10 chiều) và còn thấp hơn nữa (~vài trăm đến ~1.000 dòng) ở 768 chiều (như `full_scan_threshold ~2560` trên Qdrant). Vì vậy từ quy mô vài chục nghìn giao dịch trở lên (hoặc hàng triệu – 100 triệu giao dịch thực tế), ANN là bắt buộc.

**A3.** Kết quả `ramp` trên Cohere 100K (`results/ramp.csv`, `results/ramp.png`, `pg-hnsw`, `ef_search=40`):
- **Đầu gối (knee):** tại **`conc = 4`** (`QPS = 731.2`, `mean = 5.47 ms`, `p50 = 4.96 ms`, `p99 = 18.18 ms`, `server_cores = 1.81 / 2.0`). Từ `conc = 8` trở đi (`QPS = 746.1`, `p99 = 34.20 ms` > 25 ms, `server_cores = 1.88`), CPU container Postgres bão hoà; đến `conc = 16` thì QPS giảm xuống `514.0` và `p99` vọt lên `124.17 ms`.
- **Kiểm định luật Little (`L = X · R`):** trước và tại đầu gối (`conc = 1, 2, 4`), `littles_L` lần lượt là `1.00`, `2.00`, `4.00` (khớp chính xác tuyệt đối với `conc`), và sau đầu gối (`conc = 8, 16, 32`) là `8.01`, `16.06`, `31.87`, xác nhận hệ thống vận hành theo đúng mô hình closed loop (`L = X · R`).
- **Số replica cho 2.000 TPS giờ cao điểm:** tại điểm đạt SLO p99 ≤ 25 ms ngay trước đầu gối (`conc = 4`), một replica 2 lõi xử lý tối đa **731.2 QPS**. Số replica tối thiểu = `ceil(2000 / 731.2) = 3` replica (nếu giữ biên an toàn tải 70% để tránh chạm bão hoà khi có dao động: `ceil(2000 / (731.2 × 0.7)) = 4` replica).

---

## Phần B: index và đánh đổi

**B1.** Bảng tổng hợp 5 cấu hình trên Cohere 100K (`results/sweep.csv`, `results/pareto.png`, `conc = 8`):

| engine | `--opt` | build (s) | dung lượng (MB) | RAM (MB) | `--set` rẻ nhất đạt recall ≥ 0,90 | recall | QPS |
|---|---|---:|---:|---:|---|---:|---:|
| `pg-hnsw` | _(mặc định)_ | 166.8 | 371.1 | 875.2 | `ef_search=20` | 0.9026 | 956.6 |
| `pg-halfvec` | _(mặc định)_ | 121.7 | 185.6 | 868.8 | `ef_search=20` | 0.9020 | 926.0 |
| `pg-vchordrq` | _(mặc định)_ | 36.2 | 394.5 | 894.9 | `probes=10` | 0.9032 | 597.2 |
| `qd-int8` | _(mặc định)_ | 34.2 | 755.0 | 791.0 | `ef=32` | 0.9022 | 804.5 |
| `qd-binary` | _(mặc định)_ | 22.0 | 342.0 | 391.8 | _(không đạt ≥ 0,90; max 0.6552 tại `ef=256`)_ | 0.6552 | 708.4 |

- **VectorChord (`pg-vchordrq`) so với `pg-hnsw`:** Build nhanh hơn **4.61×** (`36.2 s` so với `166.8 s`) nhờ phân cụm IVF + lượng tử hoá RaBitQ song song thay vì chèn tuần tự từng đỉnh vào đồ thị nhiều tầng. Đổi lại, tại ngưỡng `recall ≥ 0.90`, `pg-vchordrq` có QPS thấp hơn (`597.2` so với `956.6` của `pg-hnsw`), `p99(c=8)` cao hơn (`51.37 ms` so với `31.53 ms`), và file index lớn hơn nhẹ (`394.5 MB` so với `371.1 MB`).
- **`pg-halfvec`:** Giảm dung lượng index đúng **50.0%** (`185.6 MB` so với `371.1 MB`) vì lưu mỗi chiều bằng float16 (2 byte) thay vì float32 (4 byte). Khi bảng/index đủ lớn so với `shared_buffers` hoặc băng thông RAM, kích thước nhỏ hơn giúp tăng tỉ lệ cache hit và giảm lượng byte đọc từ page buffer, giúp giảm thời gian build (`121.7 s` so với `166.8 s`) và giữ QPS tương đương/cao hơn ở một số mức `ef_search` (ví dụ tại `ef_search=80`: `501.9` QPS so với `479.8` QPS).

**B2.** Chạy lặp lại 3 lần cùng điểm `pg-hnsw` (`ef_search=40`, `conc=8`, `results/sweep.csv`):
- **QPS:** `680.9`, `751.1`, `702.6` (trung bình `711.5`, biên độ dao động `70.2` QPS ≈ **±4.9%**; `p99(c=8)` dao động `36.70 – 49.60 ms`).
- **Recall:** cố định `0.9552` ở cả 3 lần (do cùng một đồ thị đã build sẵn và truy vấn cố định).
- **Khác biệt tối thiểu đáng tin:** giữa hai cấu hình đo cùng máy, chênh lệch QPS dưới **~10%** (khoảng 2× độ trải lặp lại trên `conc=8`) chưa đủ tin cậy để kết luận cấu hình này nhanh hơn cấu hình kia.

**B3.** Kết quả trên tập PaySim (`results/fraud.csv`, memory = 70.119 giao dịch, query = 9.526 giao dịch gồm 4.526 ca gian lận):

| index | tham số | recall@k | fill | catch@1% | AUC | p99 (ms) |
|---|---|---:|---:|---:|---:|---:|
| `none` | `exact` | 1.0000 | 1.00 | 0.8915 | 0.9796 | 105.593 |
| `hnsw` | `m=16,ef_c=64`, `ef_search=5` (3 lần) | 0.4754 – 0.4873 | 0.5006 | 0.8734 – 0.8862 | 0.9633 – 0.9673 | 2.836 – 3.107 |
| `hnsw` | `m=16,ef_c=64`, `ef_search=10` (3 lần) | 0.9443 – 0.9625 | 1.00 | 0.8694 – 0.8856 | 0.9767 – 0.9789 | 3.139 – 4.733 |
| `hnsw` | `m=16,ef_c=64`, `ef_search=40` (3 lần) | 0.9583 – 0.9700 | 1.00 | 0.8796 – 0.8897 | 0.9784 – 0.9793 | 3.436 – 3.861 |
| `hnsw` | `m=16,ef_c=64`, `ef_search=100` (3 lần) | 0.9665 – 0.9740 | 1.00 | 0.8833 – 0.8911 | 0.9792 – 0.9794 | 3.384 – 5.325 |
| `hnsw` | `m=4,ef_c=16`, `ef_search=5` (3 lần) | 0.3867 – 0.4505 | 0.5005–0.5006 | 0.8418 – 0.8548 | 0.9458 – 0.9615 | 2.687 – 5.287 |
| `hnsw` | `m=4,ef_c=16`, `ef_search=10` (3 lần) | 0.6455 – 0.8506 | 1.00 | 0.8456 – 0.8679 | 0.9599 – 0.9754 | 2.513 – 2.969 |
| `hnsw` | `m=4,ef_c=16`, `ef_search=40` (3 lần) | 0.6753 – 0.8766 | 1.00 | 0.8674 – 0.8822 | 0.9691 – 0.9772 | 2.865 – 3.500 |
| `ivfflat` | `lists=265`, `probes=1` | 0.8782 | 0.9991 | 0.8911 | 0.9776 | 4.674 |
| `ivfflat` | `lists=265`, `probes=4` | 0.9983 | 1.00 | 0.8913 | 0.9796 | 9.239 |

- **B3a.** Cấu hình có `fill < 1`: `hnsw.ef_search=5` (cả `m=16` và `m=4`) cho `fill = 0.5005–0.5006` (trung bình chỉ trả về ~5 dòng thay vì `k = 10`) và `ivfflat.probes=1` cho `fill = 0.9991`. Nguyên nhân: HNSW chỉ trả tối đa `ef_search` ứng viên từ danh sách tìm kiếm (với `k=10` thì `5/10 = 0.50`), còn `ivfflat` khi `probes=1` có thể rơi vào cụm nhỏ hơn `k` phần tử. Postgres **không phát sinh exception**, truy vấn vẫn trả HTTP/SQL 200 bình thường. Trong production phải giám sát metric **`result_count_ratio` (`len(results) / k`, `fill_p01` hoặc tỉ lệ query trả < k kết quả)**.
- **B3b.** So sánh giảm recall vs giảm catch@1%:
  - Ở `m=16`, `ef_search=5`: `recall` tụt mạnh từ ~0.96 xuống `0.4754–0.4873` (mất ~48 điểm phần trăm chủ yếu do `fill = 0.50`), nhưng `catch@1%` chỉ giảm nhẹ từ `0.880–0.891` xuống `0.8734–0.8862` (mất ~0.005–0.015). Cơ chế: điểm gian lận có trọng số `1 / (distance + 0.001)`, nên **5 hàng xóm gần nhất đã quyết định phần lớn điểm số** và các ca gian lận PaySim tập trung rất cô đặc (97.55% có đặc trưng rút cạn tài khoản).
  - Ở `m=4`, `ef_construction=16`: đồ thị thưa làm nhiều nút bị cô lập cục bộ, khiến kết quả **dao động rất mạnh giữa 3 lần build** (`recall` tại `ef_search=40` trải từ `0.6753` đến `0.8766`, chênh lệch giữa các lần build tới `0.201`!), làm `catch@1%` giảm rõ hơn xuống `0.8418–0.8822` vì mất luôn cả những hàng xóm gần nhất.
  - **Kết luận cho hội đồng:** Đặt SLO kỹ thuật trên **cả recall@k (và fill = 1.0)** lẫn kiểm định định kỳ trên **catch@FPR (chỉ số nghiệp vụ)** — vì recall@k đo độ trung thực của lớp tra cứu độc lập với phân phối nhãn, còn catch@FPR bảo đảm chất lượng quyết định chống gian lận cuối cùng.
- **B3c.** Tại PaySim 70K, exact search có `p99 = 105.593 ms` (đã vượt 25 ms), còn HNSW `m=16, ef_search=40` chỉ tốn `p99 = 3.436–3.861 ms` (nhanh hơn **~28×**). Ở quy mô **100 triệu giao dịch**, chi phí exact scan tăng ~1.428× lên hàng chục giây/truy vấn và vượt quá băng thông RAM; chỉ ANN (`O(log N)`) mới giữ được p99 dưới 25 ms.
- **B3d.** Tỉ lệ gian lận PaySim tăng mạnh từ tuần đầu (`0.00225`, tuần 1 `0.00149`) lên tuần 3–4 (`0.01881` và `0.02815`). Nếu bộ nhớ vector không cập nhật hồ sơ gian lận mới ("già" đi), các mẫu tấn công mới sẽ không có hàng xóm gần nhất tương ứng trong index -> `catch@1%` suy giảm dù `recall@k` trên tập cũ vẫn cao. Đây là lý do Phần D bắt buộc `insert_lag_p99_s ≤ 2.0 s`.

---

## Phần C: lọc theo chi nhánh và RLS

Bảng tổng hợp Phần C (`results/branch.csv`, 180K giao dịch, 300 truy vấn, `k = 10`, `ef_search = 40`):

| chi nhánh (tỉ lệ) | chế độ | fill | recall | p99 (ms) | `foreign_rows` | `plan` |
|---|---|---:|---:|---:|---:|---|
| 1 (`9.78%`) | `post-filter` / `rls` | 0.388 | 0.3700 | 3.826 / 6.598 | 0 / 0 | `HNSW index scan` |
| 1 (`9.78%`) | `iterative-strict` / `rls-iterative` | 1.000 | 0.9303 | 3.314 / 6.753 | 0 / 0 | `HNSW index scan` |
| 1 (`9.78%`) | `iterative-relaxed` | 1.000 | 0.9340 | 19.546 | 0 | `HNSW index scan` |
| 1 (`9.78%`) | `exact-btree` | 1.000 | 1.0000 | 27.708 | 0 | `btree bitmap + sort` |
| 1 (`9.78%`) | `qdrant` | 1.000 | 0.9967 | 18.858 | 0 | `qdrant filtered HNSW: 17605 points match` |
| 18 (`1.04%`) | `post-filter` / `rls` | 0.046 | 0.0460 | 2.082 / 6.368 | 0 / 0 | `HNSW index scan` |
| 18 (`1.04%`) | `iterative-strict` / `rls-iterative` | 1.000 | 0.9257 | 19.192 / 24.624 | 0 / 0 | `HNSW index scan` |
| 18 (`1.04%`) | `iterative-relaxed` | 1.000 | 0.9563 | 11.009 | 0 | `HNSW index scan` |
| 18 (`1.04%`) | `exact-btree` | 1.000 | 1.0000 | 9.298 | 0 | `btree bitmap + sort` |
| 18 (`1.04%`) | `qdrant` | 1.000 | 1.0000 | 10.463 | 0 | `qdrant payload-index scan (exact): 1864 points match` |
| 95 (`0.20%`) | `post-filter` / `rls` | 1.000 | 1.0000 | 2.491 / 6.051 | 0 / 0 | `btree bitmap + sort` |
| 95 (`0.20%`) | `iterative-strict` / `rls-iterative` | 1.000 | 1.0000 | 3.503 / 11.211 | 0 / 0 | `btree bitmap + sort` |
| 95 (`0.20%`) | `iterative-relaxed` | 1.000 | 1.0000 | 3.063 | 0 | `btree bitmap + sort` |
| 95 (`0.20%`) | `exact-btree` | 1.000 | 1.0000 | 3.326 | 0 | `btree bitmap + sort` |
| 95 (`0.20%`) | `qdrant` | 1.000 | 1.0000 | 6.087 | 0 | `qdrant payload-index scan (exact): 358 points match` |

- **C1.** Fill kỳ vọng tính tay = `min(1, (ef_search × share) / k)`:
  - Chi nhánh 1 (`9.78%`): kỳ vọng `(40 × 0.0978) / 10 = 0.391` → số đo thực tế **`0.388`** (`post-filter` và `rls`).
  - Chi nhánh 18 (`1.04%`): kỳ vọng `(40 × 0.0104) / 10 = 0.042` → số đo thực tế **`0.046`** (`post-filter` và `rls`).
  - Giao dịch viên ở chi nhánh 1% khi dùng `post-filter`/`rls` thường chỉ thấy **0–1 giao dịch** (trung bình 0.46 dòng thay vì 10), rất nhiều truy vấn trả về rỗng.
  - Vì sao kiểm thử chỉ đếm `foreign_rows = 0` chưa đủ: cả `post-filter` và `rls` đều có `foreign_rows = 0`, nhưng hệ thống đang **hỏng chức năng** với `recall = 0.046` (gần như mù thông tin ở chi nhánh nhỏ). Do đó CI bắt buộc kiểm đồng thời `foreign_rows == 0` và `fill == 1.0` / `recall >= ngưỡng`.

- **C2.** Ở chi nhánh nhỏ nhất 95 (`0.199%`, chỉ 358 dòng), Postgres planner tự chuyển sang **`btree bitmap + sort`** cho tất cả các chế độ Postgres, nên `fill = 1.0`, `recall = 1.0`, `p99 = 2.49–11.21 ms`. Ở chi nhánh lớn 1 (`9.78%`, 17.605 dòng), `exact-btree` tốn **`p99 = 27.708 ms`** (> 25 ms, quá ngân sách).
  - **Luật chọn đường theo kích thước chi nhánh:** nếu số dòng khớp `N_branch ≤ ~2.500–3.000` (tương đương ~1.5% của 180K), dùng exact scan qua btree/payload index (`recall = 1.0`, `p99 ≤ 10 ms`); nếu lớn hơn, dùng `HNSW iterative scan` (hoặc filtered HNSW).

- **C3.** `iterative-strict` giữ nguyên thứ tự khoảng cách chính xác từ đồ thị nên `p99` ở chi nhánh 1% lên tới `19.192 ms` (`rls-iterative` là `24.624 ms`); `iterative-relaxed` nới lỏng thứ tự duyệt để giảm bước nhảy đồ thị giúp chi nhánh 1% nhanh hơn (`p99 = 11.009 ms`, `recall = 0.9563`) nhưng đánh đổi rủi ro thứ tự top-k hơi lệch và có thể tốn thêm bước sort ngoài (`19.546 ms` ở chi nhánh 10%). Bản `relaxed` **bắt buộc phải bọc CTE `MATERIALIZED` và `ORDER BY` lại bên ngoài**; nếu quên, Postgres trả sai thứ tự top-k thực sự (hoặc nếu không `MATERIALIZED`, planner có thể push-down `LIMIT` làm mất bước chấm lại).

- **C4.** Kết quả 8 phép thử rò rỉ (`results/leak-20261207-202503.json`):

| phép thử | số dòng thấy | dòng chi nhánh khác | ý nghĩa |
|---|---:|---:|---|
| `analyst + SET LOCAL branch` | 1.864 | 0 | Đường chuẩn an toàn trong transaction. |
| `analyst, quên đặt branch` | 0 | 0 | Fail-closed: thiếu ngữ cảnh trả rỗng, không lộ toàn bảng. |
| `pool: request trước SET (session), request sau quên` | 17.605 | 17.605 | Rò chéo chi nhánh do ngữ cảnh session dính trên connection pool. |
| `view của superuser (security_invoker=false)` | 180.000 | 178.136 | View chạy bằng quyền owner (superuser) nên bỏ qua RLS. |
| `view security_invoker=true` | 1.864 | 0 | Sửa đúng: view chạy bằng quyền role `analyst`. |
| `hàm SECURITY DEFINER (top-k)` | 10 | 8 | Hàm chạy bằng quyền owner nên trả top-k toàn ngân hàng. |
| `hàm SECURITY INVOKER (top-k)` | 2 | 0 | Sửa đúng: mặc định INVOKER tuân theo RLS. |
| `role BYPASSRLS (etl_job)` | 180.000 | 178.136 | Đúng thiết kế cho ETL nhưng là rủi ro đặc quyền cần audit chặt. |

  **Cách sửa & kiểm thử CI cho 4 đường lách (`docs/GUIDE.md` mục 2.4):**
  1. *Connection pool:* Chỉ dùng `SET LOCAL` (hoặc `set_config(..., true)`) trong transaction và `RESET ALL` khi trả connection. **CI test:** Mở 1 connection pool, chạy `SET app.branch_id = '1'` ở request 1, trả connection rồi chạy request 2 không set -> assert `visible_rows == 0`.
  2. *View thường:* Tạo view với `WITH (security_invoker = true)` (Postgres 15+). **CI test:** Truy vấn `pg_views` / `pg_class.reloptions` hoặc chạy `SELECT` dưới role `analyst` cho nhánh 18 -> assert `foreign_rows == 0`.
  3. *Hàm `SECURITY DEFINER`:* Không dùng cho truy vấn người dùng; giữ mặc định `SECURITY INVOKER` (hoặc kiểm tra `app.branch_id` tường minh nếu bắt buộc). **CI test:** Quét `pg_proc WHERE prosecdef = true` trong schema ứng dụng và gọi thử dưới role `analyst` -> assert không trả `foreign_rows > 0`.
  4. *Role `BYPASSRLS`:* Không bao giờ cấp cho account ứng dụng/API, chỉ dành cho ETL có audit log. **CI test:** Truy vấn `pg_roles WHERE rolbypassrls = true` và fail build nếu danh sách khác whitelist ETL đã phê duyệt.

- **C5.** Ở chi nhánh 1 (`17.605` điểm > `full_scan_threshold ~2560`), Qdrant chạy **filtered HNSW** (`recall = 0.9967`, `p99 = 18.858 ms`); ở chi nhánh 18 (`1.864` điểm) và 95 (`358` điểm < `2560`), Qdrant tự chuyển sang **payload-index scan (exact)** (`recall = 1.0000`, `p99 = 10.463 ms` và `6.087 ms`). Ngưỡng `full_scan_threshold` của Qdrant trùng khớp hoàn toàn về nguyên lý với luật chọn đường đề xuất ở C2 (chỉ làm exact scan khi tập con nhỏ hơn ngưỡng chi phí quét tuần tự).
  - **Cơ chế bắt buộc filter `branch_id` cho Qdrant:** Đặt một **API gateway / service middleware xác thực JWT** trích xuất `branch_id` từ token (không tin tham số client gửi lên) và ép cứng `FieldCondition(key="branch_id", match=MatchValue(value=jwt_branch))` vào mọi `query_points`. **Cái giá:** mất lớp phòng vệ chiều sâu tại tầng DB (nếu có lỗ hổng ở service hoặc truy cập gRPC trực tiếp không qua gateway thì toàn bộ collection bị lộ), đồng thời phải duy trì đồng bộ hệ thống phân quyền riêng ngoài Postgres.

---

## Phần D: cuộc đua giờ cao điểm

- **Dòng leaderboard tốt nhất (`results/leaderboard.csv`) và `results/race-2A202603912-qd-int8-20261207-203435.json`:**
  `team=2A202603912`, `engine=qd-int8`, `opt=""`, `set="ef=40"`, `QPS = 557.7`, `p99_ms = 83.82 ms`, `recall = 0.926`, `ghosts = 0`, `write_ratio = 0.996`, `slo_met = False` (`failed = p99,no_errors`: trên máy đo 2 lõi `compose.small.yaml`, `conc=16` nằm xa sau đầu gối `conc=4`, và `errors=16` phát sinh lúc khởi tạo `qdrant_client` quá cửa sổ `warm=3s`, không có lỗi truy vấn runtime).
- **`insert_lag_p99_s`: `0.713 s`** (≤ 2.0 s) · **`erasure_lag_p99_s`: `0.619 s`** · **`write_ratio`: `0.996`** (2.995/3.000 insert, 239/240 customer erased).

**Năm câu giải thích lựa chọn cấu hình `qd-int8` (`opt=""`, `set="ef=40"`):**
1. Trên đường cong Pareto Phần B1 (`results/sweep.csv`), `qd-int8` đạt `recall = 0.9022` ở `ef=32` (`804.5 QPS`) và `0.9511` ở `ef=64` (`632.9 QPS`), chiếm ưu thế rõ rệt về cân bằng QPS/recall so với `pg-vchordrq` (`597.2 QPS` tại `probes=10`).
2. Chọn `ef=40` thay vì `ef=32` để giữ `recall = 0.926` — tạo biên an toàn `+0.026` trên ngưỡng `0.90`, tránh rủi ro trượt SLO khi chạy lại trên máy giảng viên hoặc khi tập dữ liệu có ghi/xoá đồng thời.
3. Trong tập dượt `churn` ở `conc=16` (`results/churn-pg-halfvec-20261207-203228.json`), `pg-halfvec` bị nghẽn ghi nghiêm trọng (`write_ratio = 0.339`, `insert_lag_p99_s = 27.622 s` > 2 s), trong khi `qd-int8` nuốt trọn tải ghi/xoá với `write_ratio = 0.996` và `insert_lag_p99_s = 0.713 s` nhờ kiến trúc segment bất biến + optimizer nền.
4. Dữ liệu Phần C (`results/branch.csv`) cho thấy Qdrant kết hợp payload index luôn đạt `fill = 1.0` và `recall = 0.9967–1.0000` ở mọi kích thước chi nhánh (`10%`, `1%`, `0.2%`) mà không gặp lỗi thiếu dòng như HNSW post-filter.
5. Do máy cá nhân chỉ có 2 nhân vật lý (đầu gối Phần A3 nằm ở `conc = 4`, `731.2 QPS`), ở `conc = 16` CPU bị quá tải khiến `p99 = 83.82 ms` trên máy đo; trên máy chuẩn 8+ lõi (4 lõi riêng cho Qdrant ở `compose.yaml`), cấu hình `qd-int8` `ef=40` sẽ có dư địa CPU để đưa `p99` về dưới `25 ms` trong khi giữ nguyên `recall ≈ 0.926`, `0 ghost` và `insert_lag_p99 < 1 s`.

---

## Phần E: memo kiến trúc cho hội đồng rủi ro

**Kính gửi Hội đồng Rủi ro,**
**Đề xuất lựa chọn:** **Kiến trúc kết hợp (Postgres lưu giao dịch/RLS + Qdrant `qd-int8` tách riêng làm bộ nhớ tra cứu vector thời gian thực)**, trong đó gateway dịch vụ đồng bộ ghi/xoá và ép bộ lọc `branch_id` ở mọi truy vấn.

1. **Số đo vận hành:** Trên cấu hình đề xuất `qd-int8` (`ef=40`), hệ thống đạt `recall = 0.926`, `insert_lag_p99_s = 0.713 s`, `erasure_lag_p99_s = 0.619 s`, `0 ghost` và `write_ratio = 0.996` dưới tải 16 client + 50 insert/s + 4 xoá khách/s (`results/leaderboard.csv`); trên máy 2 lõi `p99 = 83.82 ms` (`557.7 QPS`), tại `conc=8` đạt `p99 = 26.73–39.52 ms` (`632.9–804.5 QPS`, `results/sweep.csv`). Với lọc chi nhánh 1%, Qdrant đạt `fill = 1.0`, `recall = 1.0`, `p99 = 10.463 ms` (`results/branch.csv`); trên PaySim `catch@1% = 0.8796–0.8897` ở HNSW `ef_search=40` (`results/fraud.csv`).
2. **Cô lập chi nhánh:** Tầng Postgres áp dụng RLS + `FORCE ROW LEVEL SECURITY` fail-closed; tầng Qdrant dùng payload index `branch_id` kết hợp API gateway ép filter từ JWT. Đã kiểm thử đủ 8 phép rò rỉ (`results/leak-20261207-202503.json`), chỉ ra và khoá 4 đường lách (pool session leak -> dùng `SET LOCAL`, view -> `security_invoker=true`, hàm `SECURITY DEFINER` -> `INVOKER`, `BYPASSRLS` -> giới hạn cho ETL có audit). **Rủi ro còn lại:** Qdrant không có RLS nội tại, nên nếu lộ kết nối gRPC nội bộ vượt qua gateway có thể truy cập chéo chi nhánh; cần mTLS + network policy chặt giữa service và Qdrant.
3. **Dữ liệu nhạy cảm và quyền xoá:** Theo **Luật Bảo vệ dữ liệu cá nhân 91/2025/QH15** và **Nghị định 356/2025/NĐ-CP** (Điều 4 khoản 1 điểm k NĐ 356/2025 xếp thông tin thẻ và lịch sử giao dịch là *dữ liệu cá nhân nhạy cảm*), vector giao dịch có khả năng gắn lại định danh qua `customer_id`/bảng lineage nên không mặc định là dữ liệu đã khử nhận dạng (Điều 2 khoản 1, Điều 12 khoản 1 Luật 91/2025). Khách hàng có quyền yêu cầu xoá (Điều 4 khoản 1 điểm d, Điều 14 khoản 1 Luật 91/2025), thực hiện qua bảng lineage theo `customer_id`: đo thực tế `erasure_lag_p99_s = 0.619 s` (rất nhỏ so với hạn **20 ngày** tại Điều 5 khoản 4 NĐ 356/2025 — nút thắt nằm ở **quy trình xác minh & phê duyệt**, không phải kỹ thuật). Về xoá an toàn (Điều 14 khoản 3 Luật 91/2025): lệnh xoá chỉ đánh dấu tombstone ngăn truy vấn (`0 ghost`), dữ liệu chỉ biến mất vật lý khỏi đĩa sau `VACUUM` (Postgres) hoặc segment optimizer/compaction (Qdrant) và trên bản backup theo vòng đời lưu trữ; nên cần ép compaction định kỳ và mã hoá đĩa. Trường hợp thuộc ngoại lệ **phòng, chống tội phạm / quy định pháp luật chuyên ngành** (Điều 14 khoản 2, Điều 19 khoản 1 điểm b Luật 91/2025), ngân hàng được giữ lại hồ sơ gốc có thông báo cho chủ thể (Điều 14 khoản 5) và phải **tách/gỡ vector khỏi index phục vụ tra cứu thời gian thực** (hoặc chuyển sang kho lưu trữ cách ly chỉ phục vụ điều tra).
4. **Vận hành theo Thông tư 09/2020/TT-NHNN** *(lưu ý kiểm tra văn bản sửa đổi sau năm 2020 trước khi ban hành chính thức)*: Luồng phê duyệt thẻ chạy 24/7 không chấp nhận ngừng ngoài kế hoạch nên tối thiểu thuộc **Cấp độ 3** (Điều 5 khoản 4 điểm c; Cấp độ 4 nếu ≥ 10 triệu khách hàng). Vector gắn với giao dịch thuộc *Thông tin cá nhân / Thông tin bí mật* (Điều 4 khoản 3–4), bắt buộc **mã hoá khi lưu trữ & truyền tải** và có phương án chống thất thoát dữ liệu (Điều 8 khoản 3–4). Phải thực hiện: sao lưu tự động trong 24 giờ, đưa ra nơi khác chậm nhất ngày làm việc kế tiếp, diễn tập khôi phục hằng năm (Điều 22); lưu log truy cập/cấu hình/hiệu năng tập trung 3 tháng trực tuyến và 1 năm sao lưu, đồng bộ giờ NTP, không cho admin sửa log mình (Điều 26); mỗi người một tài khoản, tài khoản dịch vụ gắn người chịu trách nhiệm, tài khoản quản trị truy cập qua máy trung gian có kiểm soát thời gian (Điều 28). Thêm Qdrant làm hệ thống thứ hai đồng nghĩa phải nhân đôi các kiểm soát này (mã hoá volume, snapshot định kỳ, log tập trung, phân quyền/mTLS riêng và kiểm tra an toàn trước khi lên production theo Điều 37, 42).
5. **Rollback:** Nếu index/cấu hình mới làm giảm `catch@1%`, thực hiện chuyển hướng (feature flag / blue-green collection alias trên Qdrant hoặc swap index trên Postgres) về collection/cấu hình ổn định trước đó trong **< 1 phút** (Điều 41 TT 09/2020).
6. **Giới hạn của bằng chứng:** (i) PaySim là dữ liệu mô phỏng mobile money; (ii) Cohere 100K là vector văn bản Wikipedia, chỉ dùng làm proxy độ khó; (iii) bài đo dùng **closed loop**, đánh giá thấp độ trễ đuôi so với lưu lượng open loop thực tế; (iv) tập 100K vector nằm gọn trong RAM, chưa phản ánh áp lực I/O đĩa/DiskANN ở quy mô hàng chục – trăm triệu giao dịch; (v) máy đo 2 lõi (`compose.small.yaml`) bão hoà sớm tại `conc = 4`.

---

## Ghi chú dùng AI

- **Người thực hiện:** LÊ DANH GIANG (MSSV: `2A202603912`) trực tiếp chạy đo đạc, chọn cấu hình và kiểm chứng toàn bộ số liệu, đồ thị và kiểm thử hình thức (`python3 -m labkit`).
- **Công cụ hỗ trợ:** Gemini/Antigravity — chỉ dùng để tra cứu khái niệm, hỗ trợ gỡ lỗi môi trường WSL2/Docker và rà soát câu chữ; mọi con số trong báo cáo đều được đối chiếu trực tiếp từ các tệp do `lab.py` sinh ra trong `results/`.
