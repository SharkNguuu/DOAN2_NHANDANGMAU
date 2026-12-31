# Slide TV3 — Phân cụm khuôn mặt (K-Means, GMM) và độ đo

## Slide 1 — Bài toán, phương pháp và độ đo

- Phân cụm không dùng nhãn: "những ảnh nào là cùng một người?" Số cụm k = 40 (bằng số người); mỗi cấu hình chạy 5 seed, báo cáo trung bình ± độ lệch chuẩn.
- Năm không gian đặc trưng: Pixel (4096 chiều), LBP (2891), PCA (50), LBP + PCA (50), LDA* (39 chiều; học bằng nhãn nên chỉ là cận trên).
- K-Means: cực tiểu inertia, khởi tạo k-means++, chạy 10 lần giữ lần tốt nhất. GMM: EM, hiệp phương sai chéo (số ảnh ≪ số chiều), log-sum-exp, khởi tạo từ K-Means.
- Độ đo: silhouette (chỉ so trong cùng một không gian), RI, ARI, purity. Với 40 lớp RI luôn trên 0,96 nên dựa vào ARI và purity.
- Tất cả tự cài bằng NumPy và đối chiếu với scikit-learn bằng test tự động.

**Hình gợi ý:** công thức ARI kèm ví dụ nhỏ cho thấy RI cao mà ARI thấp.

## Slide 2 — Kết quả phân cụm trên toàn bộ ảnh

| Đặc trưng | ARI K-Means | ARI GMM | Purity GMM |
| --- | --- | --- | --- |
| Pixel (4096) | 0,383 | 0,384 | 0,609 |
| PCA (50) | 0,412 | 0,440 | 0,638 |
| LBP (2891) | 0,575 | 0,575 | 0,736 |
| LBP + PCA (50) | 0,622 | **0,639** | **0,767** |
| LDA* (39) | 0,913 | 0,913 | 0,944 |

- Không dùng nhãn, tốt nhất: LBP + PCA + GMM, ARI `0,639 ± 0,014`, purity `0,767`.
- LDA* đạt ARI `0,913` nhưng học bằng nhãn của chính tập đang phân cụm, nên không so sánh được với các hàng khác.
- GMM trùng K-Means ở 4096 và 2891 chiều (mọi ảnh có responsibility > 0,99); ở 50 chiều GMM nhỉnh hơn 0,02–0,03, cùng cỡ độ lệch chuẩn.

Số đầy đủ kèm độ lệch chuẩn: bảng "Phân cụm 400 ảnh Olivetti" ở mục 6.4 của báo cáo.

## Slide 3 — Cụm trông như thế nào

- t-SNE: LBP + PCA các nhóm gọn hơn Pixel và PCA (ảnh nhiều người chồng lấn ở giữa); LDA* tách hẳn.
- K-Means trên PCA: 20/40 cụm chỉ chứa một người nhưng nhỏ (4–10 ảnh); các cụm lớn nhất (16–23 ảnh) có purity chỉ 0,19–0,47.
- Hai kiểu lỗi: một người bị tách thành nhiều cụm; nhiều người bị gộp vào một cụm.

**Hình:** `figures/clustering/tsne_grid.png`, `figures/clustering/cluster_representatives.png`.

## Slide 4 — LDA và rò rỉ nhãn (điểm nhấn)

| 10 người mới, K-Means | ARI | Purity |
| --- | --- | --- |
| LDA (PCA 50) | **0,790** | **0,890** |
| LBP | 0,662 | 0,788 |
| PCA | 0,434 | 0,652 |
| LBP + PCA | 0,384 | 0,592 |

- LDA học bằng nhãn; phân cụm trên chính tập đã dùng để học là rò rỉ nhãn. Kiểm tra công bằng: học trên 30 người, phân cụm 10 người chưa từng thấy (k = 10).
- LBP + PCA đảo từ hạng nhất xuống hạng cuối: giả thuyết là PCA học trên người cũ (chưa kiểm chứng riêng).
- Bài học: LDA với PCA đứng trước quá nhiều chiều (N − C = 360, vì học trên cả 400 ảnh) làm S_W gần suy biến và cho ARI = 1,000 ảo; dùng PCA 50 chiều. Cùng nguyên nhân với kết quả 1-NN 96,8% → 52,0% ở phần PCA/LDA.

**Hình:** `figures/clustering/cluster_dim_lda.png`.

## Slide 5 — Số chiều, số cụm và kết luận

- PCA: ARI tăng từ khoảng 0,24 (5 chiều) lên khoảng 0,41 (30 chiều) rồi đi ngang. LDA trên người mới: tăng đều từ khoảng 0,35 (2 chiều) lên khoảng 0,80 (29 chiều).
- Elbow và silhouette không tìm lại được k = 40 (silhouette đạt cực đại gần k = 75); k trong thí nghiệm lấy từ nhãn.
- Kết luận: không có nhãn thì dùng LBP + PCA (ARI 0,64); có một tập người khác có nhãn thì LDA tốt nhất (ARI 0,79).
- Hạn chế: thí nghiệm người mới chỉ có 100 ảnh nên độ lệch chuẩn lớn (0,02–0,08).

**Hình:** `figures/clustering/cluster_dim_pca.png`, `figures/clustering/cluster_dim_lda.png`, `figures/clustering/cluster_elbow.png`.

## Slide dự phòng — Kernel PCA (điểm cộng)

- Tự cài bằng NumPy: ma trận nhân → căn giữa → `eigh` → chiếu mẫu mới; đối chiếu scikit-learn cho ba nhân (tuyến tính, đa thức, RBF).
- Nhân RBF `k(x, y) = exp(−γ‖x − y‖²)`, γ = 1 / trung vị bình phương khoảng cách giữa các cặp ảnh = `0,00261` (không dùng nhãn).
- 50 chiều: ARI `0,445` (K-Means) và `0,462` (GMM), cao hơn PCA tuyến tính (`0,412` và `0,440`) và Pixel (`0,383`); vẫn thấp hơn LBP (`0,575`).
- Độ nhạy theo γ (K-Means, một lần chạy mỗi điểm): ARI khoảng `0,38` ở 0,25×, `0,445` ở 1×, khoảng `0,48` ở 2×, tụt khoảng `0,35` ở 4×. γ nhỏ làm nhân gần tuyến tính, γ lớn làm ma trận nhân gần ma trận đơn vị.

**Hình:** `figures/clustering/cluster_kernel_pca_gamma.png`.

## Khai báo hỗ trợ AI

AI (Claude) hỗ trợ cài đặt K-Means, GMM, các độ đo và Kernel PCA, soạn notebook phân cụm và bản nháp báo cáo, slide. Số liệu trên được chạy thật trên Olivetti; thành viên TV3 chạy kiểm thử, kiểm tra lại số liệu và chịu trách nhiệm phần này.
