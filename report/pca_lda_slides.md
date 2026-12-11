# Slide TV2 — PCA/LDA và nhận dạng có giám sát

## Slide 1 — Bài toán và quy trình

- Nhận dạng 40 danh tính trên 400 ảnh Olivetti, 64×64; mỗi người có 10 ảnh.
- So sánh bốn biểu diễn: LBP, PCA, LDA và LBP→PCA.
- Mỗi biểu diễn kết hợp với k-NN và Softmax; đánh giá 5-fold stratified, seed 0.
- Giữ PCA/LDA và chuẩn hóa Softmax bên trong mỗi fold để tránh rò rỉ dữ liệu.

**Hình gợi ý:** sơ đồ `ảnh → LBP/PCA/LDA → k-NN/Softmax → dự đoán`, kèm 4–6 ảnh Olivetti mẫu.

## Slide 2 — PCA và LDA

- PCA căn tâm ảnh, phân rã thin SVD; `λ=σ²/(N−1)`, Eigenfaces là các hàng của `Vᵀ`.
- Chọn 90–95% phương sai cần 81–134 chiều trên các train fold; kiểm tra reconstruction khớp tổng trị riêng bỏ (sai số số học < `6e-14`).
- LDA tính `S_W`, `S_B`, tối ưu `J(w)=wᵀS_Bw / wᵀS_Ww`.
- PCA tiền xử lý trước LDA được khảo sát; pipeline hiện mặc định 100 chiều, tốt và ổn định hơn baseline 280 chiều.
- Fisherfaces giải `S_Bw=λS_Ww` có ridge; tối đa `C−1=39` chiều phân biệt.
- So với sklearn: PCA top-10 cosine nhỏ nhất 1.000; LDA cùng PCA projection cosine nhỏ nhất 0.999998.

**Hình:** `figures/pca_lda/eigenfaces.png`, `figures/pca_lda/fisherfaces.png` và mũi tên PCA→LDA.

## Slide 3 — Bộ phân lớp và kiểm soát đánh giá

- k-NN: Euclidean cho PCA/LDA; chi-square cho histogram LBP; xử lý phiếu hòa xác định.
- Softmax: cross-entropy + L2; gradient descent, z-score fit trên train fold.
- CV gộp 4 luồng × 2 classifier; bảng có accuracy ± std, F1 macro, train/predict time.
- Confusion matrix được cộng qua mọi fold; mọi ảnh có đúng một dự đoán test.

**Hình gợi ý:** block công thức chi-square/softmax và sơ đồ một fold train/test.

## Slide 4 — Kết quả nhận dạng

- Tốt nhất: LBP→PCA + Softmax, accuracy `0.9975 ± 0.0050`, F1 macro `0.9973`.
- LBP + Softmax đạt `0.9950 ± 0.0061`; LBP + k-NN đạt `0.9800 ± 0.0100`.
- PCA + Softmax đạt `0.9600`; LDA (PCA 100) + Softmax `0.9600`; LDA (PCA 100) + k-NN `0.9675`.
- Confusion matrix có một lỗi: `s10 → s8`; tổng 399/400 đúng.
- So sánh holdout: Softmax và LogisticRegression cùng accuracy `0.8375`, dự đoán trùng `93.75%`.
- Với k-NN, `k=1` trùng sklearn `100%`; ở `k=3`, các dự đoán khác đều rơi vào ca hòa phiếu.

**Hình:** `figures/pca_lda/confusion_matrix.png` và bảng accuracy trong `tables/pca_lda/cv_results.md`.

## Slide 5 — Số chiều, khuyến nghị và giới hạn

- PCA: điểm gối khoảng 30–50; fold 0 giữ 84.22% phương sai ở 50 chiều, với accuracy k-NN `0.9175` và Softmax `0.9575`.
- Thử bỏ PC1–PC3 không cải thiện ổn định; ở k=100, k-NN đổi `0.9200→0.9300`, Softmax giữ `0.9575`. Pixel không z-score; PCA được fit bên trong từng fold.
- Tăng lên 100–200 chiều gần như không tăng kết quả; Softmax dao động nhẹ.
- PCA trước LDA 100 chiều cho 1-NN `0.9675 ± 0.0127`; 280 chiều giảm còn `0.5200 ± 0.0839` trên Olivetti 64×64.
- Sau PCA 100, LDA + k-NN đạt `0.9700` ở khoảng 30 chiều; giới hạn lý thuyết vẫn là 39.
- k-NN tốt nhất tại `k=1`; loss Softmax giảm nhanh hơn trong dải learning rate 0.01→0.2.
- Embedding LDA cho phân cụm được tạo out-of-fold; nhãn test không tham gia fit LDA của chính mẫu đó.

**Hình:** `figures/pca_lda/pca_dimension_sweep.png`, `figures/pca_lda/lda_dimension_sweep.png`, `figures/pca_lda/lda_pre_pca_sweep.png`, `figures/pca_lda/knn_k_sweep.png`.

## Khai báo hỗ trợ AI

AI hỗ trợ triển khai thuật toán, kiểm tra rò rỉ/gradient, tạo thí nghiệm và biên soạn bản nháp slide. Số liệu trên được chạy thật; nhóm xác nhận lại trên bộ ảnh chính thức trước khi nộp.
