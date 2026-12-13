Chào Thông, đây là phần việc **TV1** của bạn trong Đồ án 2 môn Nhận dạng: *nhận dạng khuôn mặt bằng LBP, PCA, LDA và phân cụm* (45% điểm môn).
Bạn phụ trách **dữ liệu, tiền xử lý, căn chỉnh khuôn mặt và đặc trưng LBP**, tương ứng rubric mục 1 (1.0đ) và mục 2 (1.5đ).

**Quy định chung (bắt buộc)**
- Tự cài phần tính toán lõi bằng NumPy. scikit-learn/OpenCV chỉ dùng để đối chiếu, đọc/resize ảnh, phát hiện mặt bằng Haar cascade.
- Không chép code từ nhóm khác hay Internet mà không trích dẫn: vi phạm là 0 điểm cả đồ án.
- Nếu có dùng AI hỗ trợ thì ghi lại để nhóm khai báo trong báo cáo.
- Giữ nguyên giao diện hàm/lớp đã có trong khung, vì TV2 và TV3 gọi vào code của bạn.

**Cách làm**
1. Chấp nhận lời mời GitHub, clone repo https://github.com/SharkNguuu/DOAN2_NHANDANGMAU rồi tạo nhánh: `git switch -c lbp` (làm theo từng bước trong `docs/giao_viec/HUONG_DAN_GIT.md`), rồi cài môi trường: `pip install -r requirements.txt`.
2. Tải ORL/AT&T vào `data/raw/orl/s1..s40/` (xem `data/README.md`).
3. Điền mọi chỗ có `TODO(TV1)` trong `src/preprocess.py` và `src/lbp.py`. Đọc docstring để biết công thức và quy ước.
4. Kiểm tra: `python -m pytest tests/test_lbp.py -v`. Phải chuyển hết từ *skipped* sang *passed*.

**Việc cần làm**
1. **Tiền xử lý** (`src/preprocess.py`):
   - Tự cài `equalize_hist` (histogram → CDF → ánh xạ), có đối chiếu với `cv2.equalizeHist`.
   - Cài `align_face`: dùng Haar cascade tìm mặt và 2 mắt, xoay cho 2 mắt nằm ngang, cắt và resize. Đếm số ảnh không căn chỉnh được.
2. **Phân tích dữ liệu**: số người, số ảnh/người, kích thước, ảnh mẫu, histogram độ sáng trước/sau cân bằng.
3. **LBP** (`src/lbp.py`):
   - `lbp_basic` vectoá (không dùng vòng for trên từng pixel).
   - Bảng tra `uniform` (59 bin) và `rotation-invariant` (36 bin).
   - `grid_histogram` theo lưới ô.
   - Điểm cộng: LBP tròn (P, R) với nội suy song tuyến, hoặc biến thể riu2.
4. **Khảo sát LBP** (cần `KNNClassifier` của Tuấn, dùng khoảng cách chi2, 5-fold CV):
   - So sánh 3 biến thể basic / uniform / ri.
   - So sánh kích thước lưới 4×4, 7×7, 8×8, 10×10.
   - Vẽ biểu đồ accuracy theo kích thước lưới bằng `viz.plot_curves`.
5. **Nâng cao (điểm cộng)**: tạo ảnh che khuất (kính đen ở vùng mắt, khẩu trang nửa dưới, khối ngẫu nhiên). Đo accuracy khi train trên ảnh sạch và test trên ảnh che, so LBP với PCA/LDA.
6. **Notebook**: làm trong `notebooks/lbp.ipynb`. Lưu hình vào `outputs/`.
7. **Báo cáo** (xem `report/outline.md`):
   - Mục 3 Dữ liệu và tiền xử lý.
   - Mục 5.1 Phương pháp LBP: công thức, uniform/ri, histogram lưới, pseudocode.
   - Phần LBP trong mục 6.2 và phần che khuất trong mục 6.4.
   - Khoảng 5 trang. Làm 3–4 slide tương ứng.

**Việc nhận thêm từ Thiên** (chia lại để giảm tải cho Thiên)
8. **Demo webcam (điểm cộng)**, `demo/webcam_demo.py`:
   - Huấn luyện trên ảnh tự chụp `data/raw/custom/<tên>/` (mỗi thành viên khoảng 20 ảnh, không đưa lên git), có thể gộp Olivetti làm người lạ.
   - Mỗi khung hình: Haar cascade, `preprocess.align_face`, `equalize_hist`, pipeline tốt nhất của Tuấn (`make_pipeline` + `KNNClassifier`); gán "Unknown" khi khoảng cách vượt ngưỡng.
   - Quay video demo khoảng 1 phút; viết phần webcam trong mục 6.4.
   - **Đã làm:** `--capture <tên>` để chụp ảnh, chạy trực tiếp, `--image` cho ảnh tĩnh, `--evaluate` cho số liệu báo cáo (nháp ở mục 6.4.3 của `report/du_lieu_lbp.md`). Còn lại: gom ảnh của 3 người, chạy thử trực tiếp, quay video.
9. **Ghép báo cáo PDF 15–20 trang** theo `report/outline.md`:
   - Ghép `report/du_lieu_lbp.md`, `report/pca_lda_recognition.md` của Tuấn và phần phân cụm của Thiên; thống nhất số hình, số bảng, tài liệu tham khảo.
   - Thêm bảng phân công và tỷ lệ đóng góp, mục khai báo sử dụng AI.

**Mốc thời gian**
- Tuần 1: dữ liệu và tiền xử lý.
- Tuần 2: LBP, push sớm để Tuấn và Thiên dùng.
- Tuần 3: khảo sát LBP.
- Tuần 4: ảnh che khuất.
- Tuần 4–5: demo webcam, ghép báo cáo PDF, slide phần của bạn.

Xong phần nào thì push nhánh `lbp` và tạo pull request hoặc báo nhóm để gộp vào `main`.
