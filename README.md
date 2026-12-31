# Đồ án 2 – Nhận dạng khuôn mặt: LBP, PCA, LDA và Phân cụm

Môn Nhận dạng – Khoa Toán-Tin, ĐH KHTN, ĐHQG-HCM.

Pipeline: **ảnh → tiền xử lý → đặc trưng (LBP / PCA / LDA / LBP+PCA) → phân lớp (k-NN, Logistic Regression) và phân cụm (K-Means, GMM)**.
Toàn bộ phần tính toán lõi (LBP, PCA, LDA, k-NN, LogReg, K-Means, GMM, các độ đo) được tự cài đặt bằng NumPy;
scikit-learn chỉ dùng để tải dữ liệu, đối chiếu và vẽ t-SNE; SciPy giải bài toán trị riêng tổng quát của LDA; OpenCV dò mặt/mắt và nội suy ảnh.

## Cài đặt

Repo: https://github.com/SharkNguuu/DOAN2_NHANDANGMAU — thành viên mới xem [docs/giao_viec/HUONG_DAN_GIT.md](docs/giao_viec/HUONG_DAN_GIT.md) để nhận lời mời, clone và làm việc theo nhánh.

Cần Python 3.10 trở lên (nhóm đã kiểm tra với 3.13). Tạo môi trường ảo riêng cho project, không cài vào Python chung của máy:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

- PowerShell báo *"running scripts is disabled"* khi kích hoạt: chạy `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` một lần, hoặc gọi thẳng `.venv\Scripts\python.exe` thay cho `python`.
- Sau khi kích hoạt, dấu nhắc có `(.venv)` ở đầu. Mỗi lần mở terminal mới phải kích hoạt lại.
- Cài mất khoảng 10 phút, chủ yếu do `jupyter`. OpenCV phải là bản 4.x (bản 5 bỏ Haar cascade).
- VS Code: chọn interpreter `.venv\Scripts\python.exe` (Ctrl+Shift+P → *Python: Select Interpreter*); notebook chọn kernel `.venv`.

Dữ liệu: tập chính là **Olivetti** (bản 64×64 của ORL), tự tải về `data/raw/` lần đầu gọi `data.load_olivetti()`. Tập kiểm chứng phụ **LFW** (ảnh ngoài đời, 62 người) tự tải qua `data.load_dataset("lfw")`, khoảng 200 MB. Muốn dùng ORL gốc 92×112 thì giải nén vào `data/raw/orl/` (xem [data/README.md](data/README.md)).

## Chạy

```powershell
python -m pytest tests -v          # kiểm tra giao diện + đối chiếu với scikit-learn
jupyter notebook notebooks/main.ipynb          # notebook nộp: tái tạo các kết quả chính của báo cáo
python experiments/repeated_cv.py  # lặp lại kiểm định chéo với 10 cách chia (khoảng 3 phút)
python report/build_pdf.py         # dựng report/bao_cao.pdf từ report/bao_cao.md (cần Chrome hoặc Edge, có mạng)
python report/build_slides.py      # dựng report/slides_chung.pptx từ ba file *_slides.md
jupyter notebook notebooks/kmeans_gmm.ipynb    # chỉ phần phân cụm (TV3); hình và bảng lưu vào outputs/
python demo/webcam_demo.py --capture <ten>        # chụp ảnh cho một người vào data/raw/custom/
python demo/webcam_demo.py --strangers 10         # demo webcam (nâng cao), Q thoát
python demo/webcam_demo.py --evaluate --data olivetti   # đánh giá người quen / người lạ, không cần camera
```

`main.ipynb` chạy hết khoảng 10 phút. Nhớ kích hoạt `.venv` trước khi mở: phiên bản OpenCV khác (ví dụ 5.x) làm kết quả căn chỉnh lệch nhẹ so với báo cáo.

## Cấu trúc thư mục

```
data/            dữ liệu (raw/ không đưa lên git)
src/
  data.py        [CHUNG] đọc dữ liệu, chia tập, k-fold
  metrics.py     [CHUNG] accuracy, precision/recall/F1 macro, confusion matrix
  viz.py         [CHUNG] vẽ lưới ảnh, confusion matrix, đường khảo sát
  preprocess.py  [TV1]  chuyển xám, cân bằng sáng, resize, căn chỉnh mặt
  lbp.py         [TV1]  LBP cơ bản / uniform / ri / riu2 / tròn (P,R), histogram lưới ô
  occlusion.py   [TV1]  ảnh che khuất giả lập (kính, khẩu trang, khối)
  pca_lda.py     [TV2]  PCA (Eigenfaces), LDA (Fisherfaces)
  classifiers.py [TV2]  k-NN, Logistic Regression (softmax, gradient descent)
  pipelines.py   [TV2]  4 luồng đặc trưng + cross-validation
  clustering.py  [TV3]  K-Means, GMM, silhouette, Rand Index, ARI, purity
  kernel_pca.py  [TV3]  Kernel PCA (điểm cộng): nhân tuyến tính / đa thức / RBF
experiments/lbp_experiments.py  khảo sát LBP + che khuất (TV1)
experiments/alignment_experiment.py  căn chỉnh trên ảnh bị lệch (TV1)
experiments/lbp_make_figures.py  sinh hình cho báo cáo phần LBP (TV1)
experiments/demo_team_eval.py  đánh giá demo trên ảnh webcam của nhóm (TV1, cần data/raw/custom)
experiments/pca_lda_experiments.py  các khảo sát PCA/LDA, k-NN, Softmax (TV2)
experiments/pca_lda_report.py  chạy các khảo sát trên, sinh hình và bảng của báo cáo (TV2)
experiments/repeated_cv.py     lặp lại bảng nhận dạng chính với 10 cách chia fold (chung)
notebooks/
  lbp.ipynb        dữ liệu, tiền xử lý, LBP, che khuất
  pca_lda.ipynb    Eigenfaces, Fisherfaces, nhận dạng có giám sát
  kmeans_gmm.ipynb phân cụm khuôn mặt
  main.ipynb       notebook nộp, ghép từ 3 notebook trên
demo/webcam_demo.py    demo nhận dạng trực tiếp (TV1)
report/                bao_cao.md/.pdf (bản nộp), slides_chung.pptx, bản nháp từng phần, hình và bảng
tests/                 test giao diện và đối chiếu sklearn
outputs/               hình, bảng kết quả sinh ra
```

## Quy ước giao tiếp giữa các module

| Thành phần | Đầu vào | Đầu ra |
|---|---|---|
| `load_*()` | đường dẫn | `X` (N, H, W) `float32` trong [0,1], `y` (N,) `int` |
| Bộ trích đặc trưng (`LBPExtractor`, `PCA`, `LDA`) | `X` (N, H, W) hoặc (N, d) | `(N, k)` |
| Bộ phân lớp | `fit(X, y)`, `predict(X)` | `(N,)` nhãn |
| Bộ phân cụm | `fit(X)`, `predict(X)`, thuộc tính `labels_` | `(N,)` cụm |

Mọi lớp tuân theo kiểu sklearn: `fit` trả về `self`, có `fit_transform`/`fit_predict` khi phù hợp.
Mọi hàm ngẫu nhiên nhận `random_state` để tái lặp.

## Phân công

| Mã | Thành viên | Phụ trách | Rubric |
|---|---|---|---|
| TV1 | Trần Ngọc Thông | Dữ liệu, tiền xử lý, căn chỉnh mặt, LBP (4 biến thể và LBP tròn), thử nghiệm che khuất, demo webcam, ghép báo cáo | 1, 2, 8 (~3đ) |
| TV2 | Đồng Thanh Tuấn | PCA, LDA, Eigen/Fisherfaces, k-NN + LogReg, 4 luồng × 2 bộ phân lớp, CV, khảo sát số chiều | 3, 4 (3.5đ) |
| TV3 | Lương Trọng Thiên | K-Means, GMM, Kernel PCA, độ đo phân cụm, t-SNE, ghép notebook và slide | 5, 8 (~2đ) |

Mỗi người làm trên nhánh riêng (`lbp`, `pca-lda`, `kmeans-gmm`) rồi gộp vào `main`.
Hướng dẫn chi tiết từng người: [docs/giao_viec/](docs/giao_viec/).

## Khai báo sử dụng AI
Khung project được dựng với sự hỗ trợ của trợ lý AI (Claude). Phần TV3: Claude hỗ trợ cài đặt `src/clustering.py`, `src/kernel_pca.py`,
soạn `notebooks/kmeans_gmm.ipynb` và bản nháp báo cáo mục 4, 5.4, 6.4; thành viên TV3 chạy kiểm thử
(`tests/test_clustering.py`, `tests/test_kernel_pca.py`) và chịu trách nhiệm phần này.
Phần TV1: thành viên TV1 phụ trách dữ liệu, tiền xử lý, LBP và demo, thu thập ảnh webcam cùng nhóm, chạy thử và chịu
trách nhiệm phần này; Claude hỗ trợ viết mã, kiểm thử và soạn bản nháp notebook, báo cáo, slide.
Phần TV2: AI hỗ trợ hiện thực hóa và rà soát `src/pca_lda.py`, `src/classifiers.py`, `src/pipelines.py`; xây dựng thí nghiệm,
kiểm tra rò rỉ dữ liệu/gradient và đối chiếu với scikit-learn; soạn bản nháp báo cáo nhận dạng và slide. Tuấn chạy lại,
rà soát số liệu trên Olivetti và chịu trách nhiệm nội dung phần này.
Nhóm chịu trách nhiệm toàn bộ mã nguồn nộp.
