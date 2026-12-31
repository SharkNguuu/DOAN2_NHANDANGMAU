# PCA/LDA và nhận dạng có giám sát — phần Tuấn (khoảng 5 phút)

**Thời lượng dự kiến:** 4 phút 45 giây, 5 slide. Phần giới thiệu tập Olivetti nằm ở phần của Thông; không lặp lại.

## Slide 1 — Câu hỏi và cách đánh giá (35 giây)

| Đặc trưng | Số chiều | Khoảng cách |
| --- | --- | --- |
| LBP (uniform, 7×7) | 2891 | chi bình phương |
| PCA | 50 | Euclid |
| LDA (PCA 100 trước) | 39 | Euclid |
| LBP + PCA | 100 | Euclid |

- So sánh bốn biểu diễn ảnh — LBP, PCA, LDA, LBP→PCA — với k-NN và Softmax.
- k-NN dùng `k=1`; Softmax tự cài, học bằng gradient descent, có phạt L2.
- Dùng 5-fold stratified CV, seed 0; PCA/LDA và chuẩn hóa Softmax chỉ fit trên train fold.

**Hình:** sơ đồ `đặc trưng → bộ phân lớp → dự đoán`; ghi chú train/test bên trong từng fold.

## Slide 2 — Hai cách biểu diễn: PCA và LDA (60 giây)

- PCA dùng thin SVD sau khi trừ ảnh trung bình; giữ pixel ở thang gốc, không z-score trước PCA.
- Giữ 90–95% phương sai cần khoảng 81–134 chiều; Eigenfaces cho thấy các hướng biến thiên chính của khuôn mặt.
- LDA tìm hướng tăng phân tán giữa người, giảm phân tán trong cùng người; PCA 100 chiều đứng trước LDA, tối đa 39 hướng Fisher.

**Hình:** `figures/pca_lda/eigenfaces.png`, `figures/pca_lda/fisherfaces.png`.

## Slide 3 — Kết quả nhận dạng (75 giây)

| Biểu diễn | k-NN | Softmax |
| --- | ---: | ---: |
| LBP | 98,00% | 99,50% |
| PCA | 91,75% | 96,00% |
| LDA (PCA 100) | 96,75% | 96,00% |
| LBP + PCA | 96,50% | **99,75%** |

- LBP + PCA + Softmax đúng 399/400 ảnh; LBP + Softmax đạt 99,50%.
- k-NN `k=1` trùng dự đoán với scikit-learn 100%; các khác biệt ở `k=3` đều là trường hợp hòa phiếu.

**Hình:** bảng đầy đủ ở `tables/pca_lda/cv_results.md` và confusion matrix ở `figures/pca_lda/confusion_matrix.png`.

## Slide 4 — Vì sao cần chọn chiều PCA trước LDA? (70 giây)

- PCA 100 chiều trước LDA đạt 96,75% (độ lệch chuẩn 1,27 điểm phần trăm); giữ 280 chiều chỉ đạt 52,00% (8,39 điểm phần trăm).
- Condition number của scatter trong lớp tăng từ khoảng `5×10²` lên `10⁸`; các hướng phương sai nhỏ bị khuếch đại và làm khoảng cách k-NN nhiễu.
- Với PCA 100, khoảng 30 hướng LDA đã đạt khoảng 97%; dùng đủ 39 hướng không đảm bảo tốt hơn.

**Hình:** `figures/pca_lda/lda_pre_pca_sweep.png`; nêu một cặp 100/280 chiều thay vì trình bày cả sweep.

## Slide 5 — Kết luận và bàn giao (45 giây)

- Trên thiết lập này, LBP + PCA + Softmax đứng đầu; PCA nén ảnh tốt, còn LDA cần PCA tiền xử lý vừa phải.
- Mọi phép học được fit riêng trong train fold; phần phân cụm sau đây cũng học LDA trên người khác để tránh rò rỉ nhãn.
- Lặp lại với 10 cách chia fold khác: LBP + PCA (99,67% ± 0,11) và LBP (99,62% ± 0,13) với Softmax vẫn dẫn đầu, ngang nhau.
- Kết quả xác nhận trên Olivetti; chưa khái quát sang dữ liệu ngoài đời chỉ từ bộ này.

**Hình gợi ý:** sơ đồ tóm tắt luồng tốt nhất.

**Khai báo AI (để ở ghi chú hoặc chân trang, không tính vào thời lượng nói):** AI hỗ trợ hiện thực hóa/rà soát PCA, LDA, k-NN, Softmax và pipeline; xây dựng thí nghiệm, kiểm tra rò rỉ/gradient, đối chiếu scikit-learn và soạn bản nháp báo cáo/slide. Tuấn chạy lại, rà soát số liệu và chịu trách nhiệm phần này.
