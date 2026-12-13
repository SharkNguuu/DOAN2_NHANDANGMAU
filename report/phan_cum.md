# Phần báo cáo của TV3 – Thiên: mục 4, 5.4, 6.3 (để ghép vào báo cáo chung)

> Trạng thái: mục 4 và 5.4 đã đủ nội dung; mục 6.3 đã có số liệu Pixel và LBP, các chỗ `[ĐIỀN]` chờ PCA/LDA của TV2.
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
  dương. Trong thí nghiệm, $\varepsilon$ được đặt bằng $10^{-3}$ lần phương sai trung bình của đặc trưng. [ĐIỀN: xác nhận
  giá trị bạn dùng khi chạy.]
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
trưng: ảnh làm phẳng (Pixel, 4096 chiều), LBP (uniform, lưới 7×7, 2891 chiều), PCA(50), LBP+PCA(50), LDA (tối đa 39
chiều). Silhouette được tính trong chính không gian đặc trưng nên chỉ so sánh được trong cùng một không gian; các độ đo
RI, ARI, purity so sánh được giữa các không gian.

**Bảng 6.3a. Kết quả phân cụm trên Olivetti, $k=40$** (nguồn: `outputs/clustering_results.csv`)

| Đặc trưng | Phương pháp | Silhouette | RI | ARI | Purity |
|---|---|---|---|---|---|
| Pixel (4096) | K-Means | 0,127 ± 0,002 | 0,968 ± 0,003 | 0,383 ± 0,037 | 0,609 ± 0,031 |
| Pixel (4096) | GMM | 0,127 ± 0,002 | 0,968 ± 0,003 | 0,384 ± 0,036 | 0,609 ± 0,031 |
| LBP (2891) | K-Means | 0,106 ± 0,002 | 0,979 ± 0,001 | 0,575 ± 0,014 | 0,736 ± 0,011 |
| LBP (2891) | GMM | 0,106 ± 0,002 | 0,979 ± 0,001 | 0,575 ± 0,014 | 0,736 ± 0,011 |
| PCA (50) | K-Means / GMM | [ĐIỀN] | [ĐIỀN] | [ĐIỀN] | [ĐIỀN] |
| LBP+PCA (50) | K-Means / GMM | [ĐIỀN] | [ĐIỀN] | [ĐIỀN] | [ĐIỀN] |
| LDA | K-Means / GMM | [ĐIỀN] | [ĐIỀN] | [ĐIỀN] | [ĐIỀN] |

**Nhận xét (phần đã có số liệu).**
- *LBP phân cụm tốt hơn ảnh làm phẳng:* ARI 0,575 so với 0,383 và purity 0,736 so với 0,609. Một cách giải thích hợp lý
  là khoảng cách Euclid trên pixel nhạy với thay đổi ánh sáng và dịch chuyển nhỏ, còn histogram LBP theo ô ít nhạy
  hơn; đây là giả thuyết, chưa được kiểm chứng riêng. [ĐIỀN: nếu có thí nghiệm kiểm chứng thì ghi ở đây.]
- *GMM gần như trùng K-Means* ở Pixel và LBP. Với hàng nghìn chiều, mật độ Gauss của mỗi điểm hầu như tập trung vào một
  thành phần (responsibility gần 0 hoặc 1), nên EM khởi tạo từ K-Means ít đổi nhãn.
- *RI cao nhưng ARI thấp.* Với 40 người, đa số cặp ảnh thuộc hai người khác nhau, nên một cách chia gần như ngẫu nhiên đã
  có RI khoảng 0,95; ARI loại bỏ phần ngẫu nhiên này nên phản ánh chất lượng tốt hơn. Vì vậy báo cáo dựa vào ARI và purity.
- *Silhouette thấp* (khoảng 0,1) ở số chiều rất lớn là điều thường gặp vì khoảng cách giữa các điểm trở nên gần nhau.

**Ảnh hưởng của số chiều PCA/LDA.** [ĐIỀN: hình `cluster_dim_pca.png`, `cluster_dim_lda.png`; số chiều tối ưu; vì sao
điểm giảm khi quá ít hoặc quá nhiều chiều. Cần PCA/LDA của TV2.]

**Chọn số cụm.** [ĐIỀN: hình `cluster_elbow.png`, `cluster_silhouette_k.png`; $k$ chọn được có trùng 40 không.]

**Trực quan hoá.** [ĐIỀN: `tsne_grid.png` (hàng trên theo nhãn thật, hàng dưới theo cụm K-Means) và
`cluster_representatives.png`. Nhận xét: không gian nào các nhóm tách rõ hơn; cụm nào lẫn nhiều người và vì sao. Hãy mô
tả theo đúng hình của bạn.] t-SNE (van der Maaten & Hinton, 2008) chỉ dùng để vẽ, không tham gia tính điểm.

**Kiểm tra rò rỉ nhãn của LDA (mục 5.5 của `main.ipynb`).** LDA được huấn luyện bằng nhãn nên phân cụm trên tập đã dùng
để học LDA là lạc quan. Chúng tôi chọn ngẫu nhiên 10 người làm "người mới", học PCA/LDA chỉ trên 30 người còn lại, rồi
phân cụm 100 ảnh của người mới với $k=10$. Với LBP (không cần học): ARI 0,662 ± 0,068, purity 0,788 ± 0,039 cho cả K-Means
lẫn GMM. [ĐIỀN: PCA, LDA học trên người cũ, và LDA đã thấy nhãn.] Lưu ý $k=10$ khác $k=40$ nên các số này không so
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