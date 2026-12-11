Chào Thiên, đây là phần việc **TV3** của bạn trong Đồ án 2 môn Nhận dạng: *nhận dạng khuôn mặt bằng LBP, PCA, LDA và phân cụm* (45% điểm môn).
Bạn phụ trách **phân cụm khuôn mặt (không giám sát), trực quan hoá, demo, và ghép notebook/báo cáo/slide**, tương ứng rubric mục 5 (1.5đ) và điểm cộng (0.5–1.5đ).

**Quy định chung (bắt buộc)**
- Tự cài phần tính toán lõi bằng NumPy. scikit-learn chỉ dùng để đối chiếu, và để chạy t-SNE (chỉ dùng cho trực quan hoá).
- Không chép code từ nhóm khác hay Internet mà không trích dẫn: vi phạm là 0 điểm cả đồ án.
- Nếu có dùng AI hỗ trợ thì ghi lại để nhóm khai báo trong báo cáo.
- Giữ nguyên giao diện đã có trong khung (`fit`, `predict`, `fit_predict`, thuộc tính `labels_`).

**Cách làm**
1. Chấp nhận lời mời GitHub, clone repo https://github.com/SharkNguuu/DOAN2_NHANDANGMAU rồi tạo nhánh: `git switch -c kmeans-gmm` (làm theo từng bước trong `docs/giao_viec/HUONG_DAN_GIT.md`), rồi cài môi trường: `pip install -r requirements.txt`.
2. Dữ liệu chính là **Olivetti**, tự tải về `data/raw/` lần đầu gọi `data.load_dataset('olivetti')` (khoảng 1,4 MB), không cần tải tay. Mọi bảng kết quả trong báo cáo dùng Olivetti, 5-fold CV phân tầng, `random_state=0` để số liệu của 3 người khớp nhau. **Việc phụ (khi phần chính đã xong):** chạy lại thí nghiệm của bạn trên LFW (`data.load_dataset('lfw')`, 62 người, 2 063 ảnh chụp ngoài đời, tự tải) để báo cáo so sánh độ sụt giữa ảnh chụp trong phòng (Olivetti) và ảnh thật. Bảng kết quả chính vẫn là Olivetti.
3. Điền mọi chỗ có `TODO(TV3)` trong `src/clustering.py` và `demo/webcam_demo.py`.
4. Kiểm tra: `python -m pytest tests/test_clustering.py -v`. Phải chuyển hết từ *skipped* sang *passed*; test này đối chiếu trực tiếp với sklearn.
5. Trong lúc chờ LBP của Thông và PCA/LDA của Tuấn, chạy thử phân cụm trên ảnh làm phẳng hoặc `data.make_synthetic_faces()`.

**Việc cần làm**
1. **K-Means**: khởi tạo k-means++, chạy nhiều lần (`n_init`), lưu `inertia_`.
2. **GMM**: thuật toán EM, hiệp phương sai dạng diag, dùng log-sum-exp để tránh tràn số, khởi tạo bằng K-Means. Có thể làm thêm phân cụm phân cấp (Ward) để so sánh.
3. **Độ đo phân cụm**: silhouette, Rand Index, ARI, purity, tự cài.
4. **Bài toán 2**:
   - Chạy {K-Means, GMM} × {LBP, PCA, LDA, LBP+PCA} với k = số người.
   - Lập bảng silhouette / RI / ARI / purity.
   - Khảo sát số chiều PCA/LDA ảnh hưởng thế nào đến purity/ARI (có biểu đồ).
   - Vẽ elbow hoặc silhouette theo k.
5. **Trực quan hoá**:
   - t-SNE 2D cho từng không gian đặc trưng, tô màu theo nhãn thật và theo cụm.
   - Vẽ ảnh đại diện của mỗi cụm.
   - Điểm cộng: tự cài kernel PCA.
6. **Demo (điểm cộng)**:
   - `demo/webcam_demo.py`: Haar cascade, rồi tiền xử lý, rồi pipeline tốt nhất của Tuấn. Gán "Unknown" nếu khoảng cách vượt ngưỡng.
     Demo trực tiếp cần nhận ra người trước camera, mà Olivetti không có ảnh nhóm mình: chụp mỗi thành viên khoảng 20 ảnh vào `data/raw/custom/<tên>/` (xem `data/README.md`), huấn luyện demo trên ảnh này (có thể gộp thêm Olivetti làm người lạ). Ảnh tự chụp không đưa lên git.
     Tiền xử lý mỗi khung hình phải **bật căn chỉnh**: gọi `preprocess.align_face(img, out_size)` (dò mặt, dò mắt, đưa 2 mắt về vị trí chuẩn) rồi `equalize_hist`. Báo cáo mục 3 và 6.2.3 đã ghi là demo webcam dùng căn chỉnh, vì ảnh webcam lệch vị trí và góc nhiều hơn Olivetti.
   - Quay video demo khoảng 1 phút.
   - Nếu còn thời gian: làm baseline đặc trưng học sâu (FaceNet) để so với LBP.
7. **Ghép sản phẩm** (tuần 4–5):
   - Phân cụm làm trong `notebooks/kmeans_gmm.ipynb`; notebook nộp `notebooks/main.ipynb` ghép từ `lbp.ipynb`, `pca_lda.ipynb`, `kmeans_gmm.ipynb`, chạy được từ đầu đến cuối.
   - README.
   - Báo cáo PDF 15–20 trang theo `report/outline.md`: ghép phần của Thông và Tuấn; có bảng phân công và tỷ lệ đóng góp; có khai báo sử dụng AI.
   - Slide khoảng 15 phút.
8. **Báo cáo phần của bạn**: mục 4 Thiết kế hệ thống, mục 5.4 K-Means/GMM/độ đo, mục 6.3 phân cụm, phần webcam trong mục 6.4. Khoảng 4–5 trang.

**Mốc thời gian**
- Tuần 1: K-Means.
- Tuần 2: GMM và các độ đo.
- Tuần 3: chạy trên đặc trưng thật, t-SNE.
- Tuần 4: demo webcam, ghép notebook.
- Tuần 5: ghép báo cáo và slide, tập trình bày.

Xong phần nào thì push nhánh `kmeans-gmm` và tạo pull request hoặc báo nhóm để gộp vào `main`.
