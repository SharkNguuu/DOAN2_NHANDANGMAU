Chào Tuấn, đây là phần việc **TV2** của bạn trong Đồ án 2 môn Nhận dạng: *nhận dạng khuôn mặt bằng LBP, PCA, LDA và phân cụm* (45% điểm môn).
Bạn phụ trách **giảm chiều PCA/LDA và bài toán nhận dạng có giám sát**, tương ứng rubric mục 3 (1.5đ) và mục 4 (2.0đ). Đây là phần nặng điểm nhất.

**Quy định chung (bắt buộc)**
- Tự cài phần tính toán lõi bằng NumPy/SciPy (được dùng `np.linalg.svd`, `np.linalg.eigh`, `scipy.linalg.eigh`). scikit-learn chỉ dùng để đối chiếu kết quả.
- Không chép code từ nhóm khác hay Internet mà không trích dẫn: vi phạm là 0 điểm cả đồ án.
- Nếu có dùng AI hỗ trợ thì ghi lại để nhóm khai báo trong báo cáo.
- Giữ nguyên giao diện kiểu sklearn đã có (`fit` trả về `self`, `transform`, `predict`), vì Thiên (TV3) dùng PCA/LDA của bạn cho phân cụm.

**Cách làm**
1. Chấp nhận lời mời GitHub, clone repo https://github.com/SharkNguuu/DOAN2_NHANDANGMAU rồi tạo nhánh: `git switch -c pca-lda` (làm theo từng bước trong `docs/giao_viec/HUONG_DAN_GIT.md`), rồi cài môi trường: `pip install -r requirements.txt`.
2. Dữ liệu chính là **Olivetti**, tự tải về `data/raw/` lần đầu gọi `data.load_dataset('olivetti')` (khoảng 1,4 MB), không cần tải tay. Mọi bảng kết quả trong báo cáo dùng Olivetti, 5-fold CV phân tầng, `random_state=0` để số liệu của 3 người khớp nhau. **Việc phụ (khi phần chính đã xong):** chạy lại thí nghiệm của bạn trên LFW (`data.load_dataset('lfw')`, 62 người, 2 063 ảnh chụp ngoài đời, tự tải) để báo cáo so sánh độ sụt giữa ảnh chụp trong phòng (Olivetti) và ảnh thật. Bảng kết quả chính vẫn là Olivetti.
3. Điền mọi chỗ có `TODO(TV2)` trong `src/pca_lda.py` và `src/classifiers.py`. Khung chạy CV trong `src/pipelines.py` đã viết sẵn.
4. Kiểm tra: `python -m pytest tests/test_pca_lda_clf.py -v`. Phải chuyển hết từ *skipped* sang *passed*; test này đối chiếu trực tiếp với sklearn.

**Việc cần làm**
1. **PCA** (Eigenfaces):
   - Dùng SVD hoặc mẹo ma trận N×N.
   - Hỗ trợ `n_components` là số nguyên hoặc tỉ lệ phương sai.
   - Có `explained_variance_ratio_` và `inverse_transform`.
   - Vẽ ảnh trung bình, top-16 eigenfaces, đường phương sai tích luỹ, ảnh tái tạo với k = 10/50/100.
2. **LDA** (Fisherfaces):
   - Tính S_W, S_B, giải bài toán trị riêng tổng quát.
   - PCA xuống N−C chiều trước để tránh S_W suy biến.
   - Vẽ top-16 fisherfaces.
3. **Bộ phân lớp**:
   - `pairwise_distances` với euclidean, cosine, chi2. Chi2 dùng cho histogram LBP của Thông.
   - `KNNClassifier`. Push sớm vì Thông cần để khảo sát LBP.
   - `SoftmaxRegression` bằng gradient descent, có L2 và `loss_history_` để vẽ đường loss.
4. **Bài toán 1**:
   - Chạy 4 luồng (LBP, PCA, LDA, LBP+PCA) × 2 bộ phân lớp (k-NN, Softmax) bằng `cross_validate` 5-fold.
   - Lập bảng accuracy ± std, F1 macro, thời gian train/predict.
   - Vẽ confusion matrix cho cấu hình tốt nhất.
   - Đối chiếu từng mô hình với sklearn (`PCA`, `LinearDiscriminantAnalysis`, `KNeighborsClassifier`, `LogisticRegression`).
5. **Khảo sát số chiều**:
   - Vẽ accuracy theo số chiều PCA (5…200) và LDA (1…C−1), với cả 2 bộ phân lớp.
   - Thêm khảo sát k của k-NN và learning rate của Softmax.
6. **Notebook**: làm trong `notebooks/pca_lda.ipynb`. Lưu hình vào `outputs/`.
7. **Báo cáo** (xem `report/outline.md`):
   - Mục 5.2 PCA/LDA: công thức, pseudocode.
   - Mục 5.3 k-NN/Softmax.
   - Mục 6.1 kết quả nhận dạng.
   - Phần số chiều trong mục 6.2.
   - Khoảng 6 trang. Làm 4–5 slide tương ứng.

**Mốc thời gian**
- Tuần 1: PCA.
- Tuần 2: LDA và k-NN, push sớm.
- Tuần 3: Softmax, 4 luồng và CV.
- Tuần 4: khảo sát số chiều, đối chiếu sklearn.
- Tuần 5: báo cáo và slide.

Xong phần nào thì push nhánh `pca-lda` và tạo pull request hoặc báo nhóm để gộp vào `main`.
