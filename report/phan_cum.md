# Phần báo cáo của TV3 – Thiên: mục 4, 5.4, 6.3 (để ghép vào báo cáo chung)

> Trạng thái: đã có đủ số liệu, còn một chỗ chờ kết quả kiểm chứng GMM (tìm chuỗi `[ĐIỀN`).
> Trích dẫn đang ở dạng *(tác giả, năm)*; khi ghép đổi sang số thứ tự theo danh mục chung của nhóm.

## 4. Thiết kế hệ thống

Hệ thống nhận ảnh khuôn mặt xám, qua tiền xử lý, trích đặc trưng, rồi đi theo hai nhánh: **phân lớp có giám sát**
(k-NN, Softmax Regression, đánh giá bằng 5-fold CV phân tầng) và **phân cụm không giám sát** (K-Means, GMM).
Cả hai nhánh dùng chung các bước đầu để số liệu so sánh được.

```
ảnh ──► tiền xử lý ──► đặc trưng ──┬─► phân lớp (k-NN, Softmax) ──► Accuracy, F1, confusion matrix
        (xám, căn chỉnh,   LBP        │
         cân bằng sáng,    PCA        └─► phân cụm (K-Means, GMM) ──► silhouette, RI, ARI, purity
         resize)           LDA                                          t-SNE, ảnh đại diện cụm
                           LBP+PCA
                              │
                              └─► demo webcam: Haar → căn chỉnh → đặc trưng → 1-NN + ngưỡng "Unknown"
```

**Cấu trúc mã** (thư mục `src/`): `data.py` (đọc dữ liệu, chia tập, k-fold phân tầng), `preprocess.py` (xám, cân bằng
histogram, căn chỉnh theo hai mắt), `lbp.py`, `pca_lda.py`, `classifiers.py`, `pipelines.py` (ghép các bước và chạy
cross-validation), `clustering.py` (K-Means, GMM, độ đo phân cụm), `metrics.py`, `viz.py`.
Ngoài ra có `tests/` (đối chiếu với scikit-learn), `notebooks/` (một notebook cho mỗi thành viên, ghép thành
`main.ipynb`) và `demo/`.

**Các quyết định thiết kế**
- *Quy ước dữ liệu thống nhất:* ảnh là mảng `(N, H, W)` kiểu `float32` trong [0, 1]; mọi bước đặc trưng có giao diện
  `fit` / `transform` / `fit_transform`, nên ghép được bằng lớp `Pipeline` mà không đổi mã.
- *Tự cài phần lõi bằng NumPy:* LBP, PCA, LDA, k-NN, Softmax, K-Means, GMM, các độ đo. scikit-learn chỉ dùng để
  đối chiếu trong test và để chạy t-SNE (chỉ phục vụ trực quan hoá). OpenCV chỉ dùng để dò mặt/mắt và `warpAffine`.
- *Công bằng giữa các phương pháp:* cùng một tập Olivetti, cùng 5-fold CV phân tầng với `random_state = 0`.
- *Kiểm thử:* mỗi thành phần lõi có test đối chiếu kết quả với scikit-learn trên dữ liệu nhỏ.

---

## 5.4 K-Means, GMM và các độ đo phân cụm

Cho tập $\{x_i\}_{i=1}^N \subset \mathbb{R}^d$ và số cụm $k$ (đặt bằng số người).

**K-Means** (Lloyd, 1982) tìm các tâm $\mu_1,\dots,\mu_k$ làm nhỏ nhất tổng bình phương khoảng cách trong cụm
(inertia): $J = \sum_i \lVert x_i - \mu_{c(i)} \rVert^2$. Thuật toán lặp hai bước: *gán* mỗi điểm cho tâm gần nhất,
*cập nhật* mỗi tâm thành trung bình các điểm của cụm. $J$ không tăng sau mỗi vòng nên thuật toán hội tụ, nhưng chỉ
tới cực tiểu địa phương, vì vậy chất lượng phụ thuộc cách khởi tạo. Chúng tôi dùng **k-means++** (Arthur &
Vassilvitskii, 2007): tâm đầu chọn ngẫu nhiên, mỗi tâm sau được chọn với xác suất tỉ lệ $D(x)^2$ (bình phương khoảng
cách tới tâm gần nhất đã chọn); bản cài đặt lấy vài ứng viên mỗi bước và giữ ứng viên làm giảm tổng $D^2$ nhiều nhất.
Thuật toán chạy `n_init = 10` lần và giữ lần có inertia nhỏ nhất; dừng khi nhãn không đổi hoặc độ dịch chuyển của
các tâm nhỏ hơn ngưỡng tương đối theo phương sai dữ liệu. Cụm rỗng được xử lý bằng cách lấy điểm xa tâm của nó nhất
làm tâm mới. Khoảng cách được tính vector hoá qua $\lVert x-c\rVert^2 = \lVert x\rVert^2 - 2x\cdot c + \lVert c\rVert^2$.

**Mô hình hỗn hợp Gauss (GMM)** mô hình hoá dữ liệu bằng
$p(x) = \sum_{j=1}^{k} \pi_j\, \mathcal{N}(x \mid \mu_j, \operatorname{diag}(\sigma_j^2))$. Tham số được ước lượng bằng
thuật toán EM (Dempster, Laird & Rubin, 1977):
- *E-step:* trách nhiệm $r_{ij} = \pi_j \mathcal{N}(x_i\mid\cdot) \big/ \sum_l \pi_l \mathcal{N}(x_i\mid\cdot)$. Với số chiều lớn
  các mật độ rất nhỏ và gây underflow, nên $\log r_{ij}$ được tính trong miền log bằng **log-sum-exp**
  (trừ giá trị lớn nhất trước khi lấy exp).
- *M-step:* $N_j=\sum_i r_{ij}$, $\pi_j=N_j/N$, $\mu_j=\sum_i r_{ij}x_i/N_j$,
  $\sigma_{jt}^2=\sum_i r_{ij}x_{it}^2/N_j-\mu_{jt}^2+\varepsilon$, trong đó $\varepsilon$ (`reg_covar`) giữ phương sai
  dương. Trong thí nghiệm, $\varepsilon$ được đặt bằng $10^{-3}$ lần phương sai trung bình của đặc trưng
  (trong mã: `reg_covar = 1e-3 * F.var(axis=0).mean()`).
- Khởi tạo bằng nhãn K-Means (responsibility cứng); dừng khi log-likelihood trung bình thay đổi nhỏ hơn $10^{-4}$.
  Nhãn cụm là $\arg\max_j$ của $\log \pi_j + \log \mathcal{N}_j$.

Chọn **hiệp phương sai chéo** vì với ảnh khuôn mặt $N$ (hàng trăm) nhỏ hơn nhiều so với $d$ (hàng nghìn): ma trận đầy đủ
có $O(kd^2)$ tham số và suy biến, còn dạng chéo chỉ có $O(kd)$.

**Các độ đo** (đều tự cài, đối chiếu với scikit-learn trong `tests/test_clustering.py`):
- *Silhouette* (Rousseeuw, 1987): $s(i)=\dfrac{b(i)-a(i)}{\max(a(i),b(i))}$, với $a$ là khoảng cách trung bình tới các điểm
  cùng cụm và $b$ là khoảng cách trung bình nhỏ nhất tới một cụm khác; cụm một phần tử có $s=0$. Là độ đo **nội
  tại** (không cần nhãn thật) và chỉ so sánh được trong cùng một không gian đặc trưng.
- Các độ đo **ngoại** so với nhãn thật dùng bảng tiếp liên $n_{ij}$ (số ảnh của người $i$ nằm trong cụm $j$):
  *Rand Index* (Rand, 1971) là tỉ lệ cặp ảnh được xếp nhất quán $=\dfrac{TP+TN}{\binom{N}{2}}$, tính từ
  $\sum_{ij}\binom{n_{ij}}{2}$ và các tổng hàng/cột, không duyệt từng cặp;
  *ARI* (Hubert & Arabie, 1985) hiệu chỉnh RI theo kỳ vọng ngẫu nhiên
  $\mathrm{ARI}=\dfrac{\sum_{ij}\binom{n_{ij}}{2}-E}{\tfrac12\big(\sum_i\binom{a_i}{2}+\sum_j\binom{b_j}{2}\big)-E}$,
  $E=\sum_i\binom{a_i}{2}\sum_j\binom{b_j}{2}\big/\binom N2$, bằng 0 với phân cụm ngẫu nhiên và 1 với phân cụm hoàn hảo;
  *purity* $=\frac1N\sum_j\max_i n_{ij}$.
  Với 40 lớp, hầu hết các cặp ảnh thuộc hai người khác nhau nên RI luôn cao ngay cả khi phân cụm kém; vì vậy báo cáo
  chủ yếu dựa trên **ARI và purity**.

---

## 6.3 Thí nghiệm – Phân cụm

**Thiết lập.** Dữ liệu Olivetti (400 ảnh, 40 người, 64×64), tiền xử lý bằng cân bằng histogram (không căn chỉnh), số cụm
$k=40$. Mỗi cấu hình chạy 5 lần với `random_state` = 0…4 và báo cáo trung bình ± độ lệch chuẩn. Các không gian đặc
trưng: ảnh làm phẳng (Pixel, 4096 chiều), LBP (uniform, lưới 7×7, 2891 chiều), PCA(50), LBP+PCA(50) và LDA* (PCA 50 chiều rồi LDA, tối đa 39 chiều). Silhouette được tính trong chính không gian đặc trưng nên chỉ so sánh được trong cùng một không gian; các độ đo
RI, ARI, purity so sánh được giữa các không gian.

**Bảng 6.3a. Kết quả phân cụm trên Olivetti, $k=40$** (nguồn: `outputs/clustering_results.csv`)

| Đặc trưng | Phương pháp | Silhouette | RI | ARI | Purity |
|---|---|---|---|---|---|
| Pixel (4096) | K-Means | 0,127 ± 0,002 | 0,968 ± 0,003 | 0,383 ± 0,037 | 0,609 ± 0,031 |
| Pixel (4096) | GMM | 0,127 ± 0,002 | 0,968 ± 0,003 | 0,384 ± 0,036 | 0,609 ± 0,031 |
| LBP (2891) | K-Means | 0,106 ± 0,002 | 0,979 ± 0,001 | 0,575 ± 0,014 | 0,736 ± 0,011 |
| LBP (2891) | GMM | 0,106 ± 0,002 | 0,979 ± 0,001 | 0,575 ± 0,014 | 0,736 ± 0,011 |
| PCA (50) | K-Means | 0,195 ± 0,003 | 0,970 ± 0,001 | 0,412 ± 0,010 | 0,626 ± 0,010 |
| PCA (50) | GMM | 0,194 ± 0,005 | 0,971 ± 0,001 | 0,440 ± 0,019 | 0,638 ± 0,015 |
| LBP+PCA (50) | K-Means | 0,235 ± 0,005 | 0,982 ± 0,001 | 0,622 ± 0,010 | 0,758 ± 0,005 |
| LBP+PCA (50) | GMM | 0,236 ± 0,006 | 0,982 ± 0,001 | 0,639 ± 0,014 | 0,767 ± 0,011 |
| LDA* (PCA 50 → LDA) | K-Means | 0,348 ± 0,005 | 0,996 ± 0,001 | 0,913 ± 0,025 | 0,944 ± 0,014 |
| LDA* (PCA 50 → LDA) | GMM | 0,348 ± 0,005 | 0,996 ± 0,001 | 0,913 ± 0,025 | 0,944 ± 0,014 |

\* LDA được học bằng nhãn của chính tập đang đánh giá nên chỉ là cận trên lạc quan, không dùng để so sánh với các đặc trưng
khác (so sánh công bằng ở phần "Kiểm tra rò rỉ nhãn" bên dưới).

> [Ghi chú cho bạn, xoá khi hoàn thiện: mọi hàng của bảng lấy từ `outputs/clustering_results.csv` của bạn (bản chạy mới).]

**Nhận xét (phần đã có số liệu).**
- *LBP phân cụm tốt hơn ảnh làm phẳng:* ARI 0,575 so với 0,383 và purity 0,736 so với 0,609. Một cách giải thích hợp lý
  là khoảng cách Euclid trên pixel nhạy với thay đổi ánh sáng và dịch chuyển nhỏ, còn histogram LBP theo ô ít nhạy
  hơn; đây là giả thuyết, chưa được kiểm chứng riêng.
- *GMM trùng K-Means ở không gian rất nhiều chiều nhưng khác ở không gian 50 chiều.* Ở Pixel (4096 chiều) và LBP (2891
  chiều) hai phương pháp cho cùng kết quả; ở PCA(50) và LBP+PCA(50), GMM nhỉnh hơn (ARI 0,440 so với 0,412 và 0,639 so với
  0,622). Chênh lệch này cùng cỡ độ lệch chuẩn giữa các lần chạy (0,01–0,02) nên chưa kết luận chắc là GMM tốt hơn.
  Một giải thích hợp lý là ở hàng nghìn chiều mật độ Gauss của mỗi điểm tập trung vào một thành phần (responsibility gần 0
  hoặc 1) nên EM khởi tạo từ K-Means ít đổi nhãn. Kiểm chứng (cell "Kiểm chứng: vì sao GMM gần như trùng K-Means" của notebook, seed 0):
  [ĐIỀN: bảng Pixel, LBP, PCA, LBP+PCA, LDA* với tỉ lệ điểm có responsibility cực đại > 0,99 và tỉ lệ điểm GMM gán
  khác nhãn K-Means.]
- *Giảm chiều bằng PCA giúp LBP:* LBP+PCA đạt ARI 0,622 (K-Means) và 0,639 (GMM), cao hơn LBP 0,575, còn purity tăng từ
  0,736 lên 0,758 và 0,767. Trên ảnh làm phẳng, PCA(50) chỉ nhỉnh hơn Pixel (ARI 0,412 so với 0,383). Giả thuyết: vector LBP
  2891 chiều có nhiều chiều thừa và nhiễu mà PCA loại bớt; chưa kiểm chứng riêng.
- *LDA\* đạt ARI 0,913 và purity 0,944 trên chính tập đã dùng để học nên cao nhất bảng, nhưng đây chỉ là cận trên:* LDA được
  học bằng nhãn thật của cùng các ảnh đang phân cụm. Mức tổng quát hoá thật sự phải xem ở bảng "người mới" bên dưới.
- *RI cao nhưng ARI thấp.* Với 40 người, đa số cặp ảnh thuộc hai người khác nhau, nên một cách chia gần như ngẫu nhiên đã
  có RI khoảng 0,95; ARI loại bỏ phần ngẫu nhiên này nên phản ánh chất lượng tốt hơn. Vì vậy báo cáo dựa vào ARI và purity.
- *Silhouette thấp* (khoảng 0,1) ở số chiều rất lớn là điều thường gặp vì khoảng cách giữa các điểm trở nên gần nhau.

**Về cách dùng LDA.** Nếu để LDA tự giảm PCA xuống $N-C$ chiều (N số ảnh, C số lớp) thì ma trận phân tán trong lớp $S_W$
gần suy biến, LDA ép ảnh của mỗi người về gần một điểm và phân cụm trên chính tập huấn luyện cho ARI = 1,000. Đây là kết
quả quá khớp, không phản ánh khả năng tổng quát hoá nên không đưa vào bảng. Chúng tôi dùng PCA 50 chiều rồi LDA
(`pca_first=False`), và đánh giá công bằng bằng cách học trên "người cũ" rồi phân cụm "người mới".

**Ảnh hưởng của số chiều PCA** (hình `cluster_dim_pca.png`; PCA học và phân cụm trên toàn bộ dữ liệu, mỗi điểm là trung
bình 3 lần chạy). ARI và purity tăng nhanh khi số chiều đi từ 5 lên khoảng 30 (K-Means: ARI khoảng 0,24 → 0,41, purity
khoảng 0,45 → 0,62), rồi gần như đi ngang tới 150 chiều (ARI khoảng 0,38–0,44, purity khoảng 0,61–0,64). Các dao động nhỏ
sau 30 chiều (kể cả điểm trũng nhẹ ở 100 chiều) nằm trong phạm vi độ lệch chuẩn giữa các lần chạy nên không nên diễn giải
là có số chiều "tối ưu" chính xác; nên nói là kết quả bão hoà từ khoảng 30 chiều. GMM nhỉnh hơn hoặc ngang K-Means ở hầu hết
các điểm. Giải thích hợp lý: với quá ít chiều (5) PCA giữ không đủ thông tin phân biệt 40 người; các thành phần sau đó chủ yếu
mang phương sai nhỏ (chi tiết, nhiễu) nên không cải thiện thêm.

**Ảnh hưởng của số chiều LDA** (hình `cluster_dim_lda.png`; LDA học trên 30 người cũ, phân cụm 10 người mới). Chất lượng tăng
gần như đơn điệu theo số chiều: với K-Means, ARI khoảng 0,35 ở 2 chiều, 0,50 ở 5, 0,63 ở 10, 0,77 ở 20 và 0,80 ở 29 chiều (tối
đa, bằng số người cũ trừ 1), còn purity tăng từ khoảng 0,60 lên khoảng 0,90. Không thấy dấu hiệu quá khớp ở số chiều tối đa:
thêm các hướng phân biệt vẫn giúp phân cụm người mới. GMM tương tự K-Means, chỉ nhỉnh hơn rõ ở 5 chiều (ARI khoảng 0,57 so
với 0,50); với 100 ảnh, khác biệt nhỏ như vậy chưa đáng tin. Giá trị đọc từ hình, chỉ mang tính xấp xỉ.

**Chọn số cụm** (hình `cluster_elbow.png`, `cluster_silhouette_k.png`; K-Means trên PCA(50), đường nét đứt là $k=40$). Inertia
giảm đều từ khoảng 47 600 ($k=5$) xuống khoảng 14 000 ($k=80$), không có khuỷu rõ rệt quanh $k=40$. Silhouette tăng gần như
liên tục từ khoảng 0,09 ($k=5$) tới khoảng 0,25 ở $k=75$ rồi giảm nhẹ ở $k=80$, không đạt cực đại tại $k=40$ (khoảng 0,195).
Vậy cả hai tiêu chí đều không khôi phục được số người thật trong không gian này. Một giải thích hợp lý là ảnh của nhiều người
chồng lấn (ARI chỉ 0,41) nên các cụm nhỏ và gọn hơn luôn làm silhouette tăng; ở đây $k=40$ được biết từ nhãn chứ không suy
ra từ dữ liệu.

**Trực quan hoá** (hình `tsne_grid.png`; hàng trên tô theo nhãn thật, hàng dưới theo cụm K-Means). Trong không gian
LBP+PCA các nhóm của từng người gọn và tách rõ hơn so với Pixel và PCA, nơi ảnh của nhiều người chồng lấn ở vùng giữa; điều
này khớp với ARI cao hơn của LBP+PCA. Trong không gian LDA\* các nhóm rất gọn và tách bạch, cụm K-Means gần trùng nhãn thật,
điều dễ hiểu vì LDA\* được học bằng nhãn. Ảnh đại diện của các cụm K-Means trên PCA (`cluster_representatives.png`, tiêu đề
mỗi ảnh ghi số ảnh $n$ và purity $p$ của cụm): theo hình, 20 trong 40 cụm có $p=1{,}00$ và thường nhỏ (4–10 ảnh), nhiều cụm
trong số đó chứa người đeo kính hoặc có đặc điểm nổi bật (đây là quan sát từ hình, chưa kiểm chứng định lượng). Ngược lại các cụm
lớn nhất (16–23 ảnh, $p$ chỉ khoảng 0,19–0,47, ví dụ cụm #12, #2, #39, #27, #6, #26, #7, #32) gom ảnh của nhiều người. Một cụm
thuần nhưng chỉ có 4–9 ảnh cho thấy ảnh còn lại của người đó rơi sang cụm khác, tức một người bị cắt thành nhiều cụm. t-SNE (van
der Maaten & Hinton, 2008) chỉ dùng để vẽ, không tham gia tính điểm.

**Kiểm tra rò rỉ nhãn (mục 5.5 của `main.ipynb`).** LDA được huấn luyện bằng nhãn nên phân cụm trên tập đã dùng để học
LDA là lạc quan. Chúng tôi chọn ngẫu nhiên 10 người làm "người mới", học PCA/LDA chỉ trên 30 người còn lại, rồi phân cụm
100 ảnh của người mới với $k=10$.

| Không gian (người mới, $k=10$) | Phương pháp | ARI | Purity |
|---|---|---|---|
| LBP (không cần học) | K-Means | 0,662 ± 0,068 | 0,788 ± 0,039 |
| LBP (không cần học) | GMM | 0,662 ± 0,068 | 0,788 ± 0,039 |
| PCA (học trên người cũ) | K-Means | 0,434 ± 0,063 | 0,652 ± 0,050 |
| PCA (học trên người cũ) | GMM | 0,497 ± 0,076 | 0,672 ± 0,051 |
| LBP+PCA (PCA học trên người cũ) | K-Means | 0,384 ± 0,020 | 0,592 ± 0,021 |
| LBP+PCA (PCA học trên người cũ) | GMM | 0,406 ± 0,035 | 0,608 ± 0,034 |
| LDA (PCA 50 → LDA, học trên người cũ) | K-Means | 0,790 ± 0,051 | 0,890 ± 0,032 |
| LDA (PCA 50 → LDA, học trên người cũ) | GMM | 0,791 ± 0,051 | 0,890 ± 0,032 |
| LDA\* (đã thấy nhãn người mới) | K-Means = GMM | 1,000 ± 0,000 | 1,000 ± 0,000 |

Khi chỉ học trên người cũ, LDA vẫn là không gian phân cụm tốt nhất cho người mới (ARI 0,79, purity 0,89), cao hơn LBP
(0,66 và 0,79), PCA (0,43–0,50) và LBP+PCA (0,38–0,41). Như vậy LDA học được các hướng phân biệt khuôn mặt tổng quát hoá
cho người chưa từng thấy, chứ không chỉ ghi nhớ nhãn. Ngược lại, khi LDA đã thấy nhãn của chính nhóm đang phân cụm (LDA\*)
thì ARI đạt 1,000, là một ví dụ rõ về rò rỉ nhãn làm điểm tăng ảo. Hai kết quả này cho thấy việc đánh giá LDA trên tập đã
dùng để học (ARI 0,913 ở Bảng 6.3a) lạc quan hơn khả năng thực tế.

Khi so với Bảng 6.3a cần lưu ý: (i) $k=10$ và chỉ 100 ảnh nên độ lệch chuẩn lớn (0,02–0,08), các chênh lệch nhỏ (như giữa
K-Means và GMM) không đáng tin; (ii) ở Bảng 6.3a, PCA được học trên chính các ảnh cần phân cụm (không dùng nhãn nhưng dùng
cùng ảnh), còn ở đây PCA chỉ học trên người cũ. Có thể vì vậy thứ hạng của LBP+PCA đảo ngược: tốt hơn LBP ở Bảng 6.3a (ARI
0,622 so với 0,575) nhưng kém hơn nhiều ở đây (0,384 so với 0,662); PCA học trên người cũ giữ các hướng phương sai của người
cũ, không chắc phù hợp để tách người mới. Đây là giả thuyết, chưa kiểm chứng riêng. Lưu ý $k=10$ khác $k=40$ nên các số này không so
sánh trực tiếp với Bảng 6.3a.

---

## Tài liệu tham khảo (phần của TV3: mục 4, 5.4, 6.3)

- Arthur, D., Vassilvitskii, S. (2007). k-means++: The advantages of careful seeding. *SODA '07*, 1027–1035.
- Dempster, A. P., Laird, N. M., Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm.
  *J. Royal Statistical Society B*, 39(1), 1–38.
- Hubert, L., Arabie, P. (1985). Comparing partitions. *Journal of Classification*, 2(1), 193–218.
- Lloyd, S. P. (1982). Least squares quantization in PCM. *IEEE Trans. Information Theory*, 28(2), 129–137.
- Rand, W. M. (1971). Objective criteria for the evaluation of clustering methods. *JASA*, 66(336), 846–850.
- Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster analysis.
  *J. Computational and Applied Mathematics*, 20, 53–65.
- van der Maaten, L., Hinton, G. (2008). Visualizing data using t-SNE. *JMLR*, 9, 2579–2605.
