# Slide TV3 — Phân cụm khuôn mặt (K-Means, GMM) và độ đo

## Slide 1 — Bài toán và thiết lập

- Phân cụm không dùng nhãn: "những ảnh nào là cùng một người?" Dữ liệu: 400 ảnh Olivetti, 40 người, k = 40.
- Năm không gian đặc trưng: Pixel (4096 chiều), LBP (2891), PCA (50), LBP + PCA (50), LDA* (39 chiều, học bằng nhãn nên chỉ là cận trên).
- Mỗi cấu hình chạy 5 lần với seed khác nhau; báo cáo trung bình ± độ lệch chuẩn.
- K-Means, GMM, silhouette, RI, ARI, purity đều tự cài bằng NumPy; `tests/test_clustering.py` đối chiếu với scikit-learn (3 test đạt).

**Hình gợi ý:** sơ đồ luồng ở mục 4 của báo cáo (ảnh → đặc trưng → K-Means/GMM → độ đo), nhấn nhánh phân cụm.

## Slide 2 — K-Means, GMM và các độ đo

- K-Means: cực tiểu inertia `J = Σ‖x − μ‖²`; khởi tạo k-means++, chạy 10 lần giữ lần tốt nhất, xử lý cụm rỗng.
- GMM: EM với hiệp phương sai chéo (số ảnh N ≪ số chiều d nên ma trận đầy đủ suy biến); bước E tính bằng log-sum-exp để tránh underflow; khởi tạo từ K-Means.
- Độ đo trong: silhouette (không cần nhãn, chỉ so sánh trong cùng một không gian). Độ đo ngoài: RI, ARI, purity.
- Với 40 lớp, RI luôn trên 0,96 dù phân cụm kém; ARI loại phần ngẫu nhiên nên báo cáo dựa vào ARI và purity.

**Hình gợi ý:** công thức ARI và một ví dụ nhỏ giải thích vì sao RI cao mà ARI thấp.

## Slide 3 — Kết quả phân cụm trên toàn bộ Olivetti

- Không dùng nhãn, tốt nhất: LBP + PCA + GMM, ARI `0,639 ± 0,014`, purity `0,767`.
- LBP: ARI `0,575`, purity `0,736`; PCA (GMM): `0,440` và `0,638`; Pixel: `0,383` và `0,609`.
- LDA* đạt ARI `0,913`, purity `0,944` nhưng học bằng nhãn của chính tập đang phân cụm, nên không so sánh được với các hàng còn lại.
- GMM trùng K-Means ở 4096 và 2891 chiều (hầu như mọi ảnh có responsibility > 0,99); ở 50 chiều GMM nhỉnh hơn 0,02–0,03, cùng cỡ độ lệch chuẩn.

**Hình:** bảng kết quả (Bảng "Phân cụm 400 ảnh Olivetti" ở mục 6.4) hoặc biểu đồ cột ARI theo đặc trưng.

## Slide 4 — t-SNE và ảnh đại diện cụm

- t-SNE: ở LBP + PCA các nhóm gọn hơn Pixel và PCA, nơi ảnh nhiều người chồng lấn; ở LDA* các nhóm tách hẳn.
- K-Means trên PCA: 20/40 cụm chỉ chứa một người nhưng thường nhỏ (4–10 ảnh); các cụm lớn nhất (16–23 ảnh) có purity chỉ 0,19–0,47.
- Hai kiểu lỗi: một người bị tách thành nhiều cụm; nhiều người bị gộp vào một cụm.

**Hình:** `figures/clustering/tsne_grid.png`, `figures/clustering/cluster_representatives.png`.

## Slide 5 — LDA và rò rỉ nhãn (điểm nhấn)

- LDA học bằng nhãn; phân cụm trên chính tập đã dùng để học là rò rỉ nhãn.
- Kiểm tra công bằng: học PCA/LDA trên 30 người, phân cụm 10 người chưa từng thấy (100 ảnh, k = 10).
- Kết quả (ARI / purity, K-Means): LDA `0,790 / 0,890`; LBP `0,662 / 0,788`; PCA `0,434 / 0,652`; LBP + PCA `0,384 / 0,592`.
- LBP + PCA đảo từ hạng nhất xuống hạng cuối: giả thuyết là PCA học trên người cũ giữ các hướng biến thiên của người cũ (chưa kiểm chứng riêng).
- Bài học: LDA với PCA đứng trước quá nhiều chiều (N − C = 360, vì học trên cả 400 ảnh) làm S_W gần suy biến, cho ARI = 1,000 ảo; dùng PCA 50 chiều. Cùng nguyên nhân với kết quả 1-NN 96,8% → 52,0% ở phần của Tuấn.

**Hình:** bảng "Phân cụm 10 người mới" ở mục 6.4 và `figures/clustering/cluster_dim_lda.png`.

## Slide 6 — Số chiều, số cụm và kết luận

- Số chiều PCA: ARI tăng từ khoảng 0,24 (5 chiều) lên khoảng 0,41 (30 chiều) rồi đi ngang tới 150 chiều. Số chiều LDA trên người mới: tăng đều từ khoảng 0,35 (2 chiều) lên khoảng 0,80 (29 chiều).
- Chọn số cụm: elbow và silhouette trên PCA không tìm lại được k = 40 (silhouette đạt cực đại gần k = 75); k trong thí nghiệm lấy từ nhãn.
- Kết luận: không nhãn thì dùng LBP + PCA (ARI 0,64); có một tập người khác có nhãn để học thì LDA tốt nhất (ARI 0,79).
- Hạn chế: Olivetti nhỏ; thí nghiệm người mới chỉ có 100 ảnh nên độ lệch chuẩn lớn (0,02–0,08).

**Hình:** `figures/clustering/cluster_dim_pca.png`, `figures/clustering/cluster_dim_lda.png`, `figures/clustering/cluster_elbow.png`, `figures/clustering/cluster_silhouette_k.png`.

## Slide 7 — Kernel PCA (điểm cộng)

- Tự cài Kernel PCA bằng NumPy: ma trận nhân → căn giữa → `eigh` → chiếu mẫu mới; đối chiếu scikit-learn cho ba nhân (tuyến tính, đa thức, RBF) trong `tests/test_kernel_pca.py`.
- Nhân RBF `k(x, y) = exp(−γ‖x − y‖²)` với γ = 1 / trung vị bình phương khoảng cách giữa các cặp ảnh = `0,00261` (không dùng nhãn).
- 50 chiều: ARI `0,445` (K-Means) và `0,462` (GMM), cao hơn PCA tuyến tính cùng số chiều (`0,412` và `0,440`) và Pixel (`0,383`); purity `0,640` và `0,649`. Cải thiện nhỏ nhưng nhất quán, vẫn thấp hơn LBP (`0,575`).
- Độ nhạy theo γ (K-Means, một lần chạy mỗi điểm): ARI khoảng `0,38` ở 0,25×, `0,445` ở 1×, khoảng `0,48` ở 2×, rồi tụt xuống khoảng `0,35` ở 4×. γ nhỏ làm nhân gần tuyến tính, γ lớn làm ma trận nhân gần ma trận đơn vị.

**Hình:** `figures/clustering/cluster_kernel_pca_gamma.png`. Nếu thiếu thời gian, đặt slide này làm slide dự phòng.

## Khai báo hỗ trợ AI

AI (Claude) hỗ trợ cài đặt K-Means, GMM, các độ đo và Kernel PCA, soạn notebook phân cụm và bản nháp báo cáo, slide. Số liệu trên được chạy thật trên Olivetti; thành viên TV3 chạy kiểm thử, kiểm tra lại số liệu và chịu trách nhiệm phần này.
