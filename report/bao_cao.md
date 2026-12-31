<section class="cover">
<p class="uni">ĐẠI HỌC QUỐC GIA THÀNH PHỐ HỒ CHÍ MINH<br>TRƯỜNG ĐẠI HỌC KHOA HỌC TỰ NHIÊN</p>
<p class="course">Môn Nhận dạng · Đồ án 2 (cuối kỳ)</p>
<h1 class="title">Nhận dạng khuôn mặt kết hợp trích đặc trưng, giảm chiều và phân cụm</h1>
<p class="sub">Xây dựng hệ thống nhận dạng và nhóm khuôn mặt bằng LBP, PCA, LDA, K‑Means và GMM</p>
<table class="team">
<tr><th>Thành viên</th><th>MSSV</th></tr>
<tr><td>Trần Ngọc Thông</td><td>24110249</td></tr>
<tr><td>Đồng Thanh Tuấn</td><td>24110270</td></tr>
<tr><td>Lương Trọng Thiên</td><td>24110243</td></tr>
</table>
<p class="date">Tháng 12 năm 2026</p>
</section>

<section class="abstract">

**Tóm tắt.** Đồ án xây dựng một hệ thống nhận dạng và phân cụm khuôn mặt trong đó mọi thuật toán lõi đều được tự cài đặt: LBP, PCA, LDA, k-NN, Softmax Regression, K-Means và GMM. Trên tập Olivetti (400 ảnh, 40 người) với kiểm định chéo 5 fold, luồng LBP + PCA + Softmax đạt accuracy 99,75%. Khi phân cụm 10 người chưa từng thấy, LDA học trên 30 người khác cho ARI 0,79, cao nhất trong các đặc trưng. Hai thí nghiệm mở rộng cho thấy đặc trưng cục bộ bền hơn hẳn đặc trưng toàn cục: khi đeo khẩu trang giả lập, LBP chỉ mất 0,5 điểm accuracy còn PCA và LDA mất 52 và 58 điểm; trên ảnh ngoài đời LFW, LBP hơn PCA 34 điểm. Hệ thống được đóng gói thành một demo webcam biết từ chối người lạ.

</section>

# 1. Giới thiệu

Nhận dạng khuôn mặt gồm hai câu hỏi khác nhau. Khi đã có ảnh gán nhãn, câu hỏi là *đây là ai*: bài toán phân lớp có giám sát. Khi chỉ có một tập ảnh không nhãn, câu hỏi là *những ảnh nào là cùng một người*: bài toán phân cụm. Cả hai đều phụ thuộc vào cách biểu diễn khuôn mặt, vì hai ảnh của cùng một người dưới hai điều kiện sáng có thể khác nhau nhiều hơn ảnh của hai người dưới cùng điều kiện.

Đồ án so sánh hai họ đặc trưng cổ điển trên cả hai bài toán: đặc trưng **cục bộ** (LBP) và đặc trưng **toàn cục** (PCA, LDA). Mục tiêu cụ thể:

1. Tự cài đặt và kiểm chứng LBP, PCA, LDA, k-NN, Softmax Regression, K-Means, GMM cùng các độ đo.
2. So sánh bốn luồng đặc trưng (LBP, PCA, LDA, LBP + PCA) với hai bộ phân lớp (k-NN, Softmax).
3. Phân cụm khuôn mặt bằng K-Means và GMM, đánh giá bằng silhouette, Rand Index, ARI và purity.
4. Khảo sát ảnh hưởng của số chiều PCA/LDA lên cả phân lớp lẫn phân cụm.
5. Kiểm tra giới hạn của từng đặc trưng trên ảnh bị lệch, ảnh bị che khuất và ảnh ngoài đời, rồi đưa hệ thống vào demo webcam.

Ngoài các yêu cầu bắt buộc, báo cáo có ba kết quả đáng chú ý: một phép đo định lượng tác dụng của căn chỉnh khuôn mặt (mục 6.2), phân tích vì sao LDA hỏng khi số chiều PCA đứng trước quá lớn và hệ quả của nó ở ba thí nghiệm khác nhau (mục 7), và cách đánh giá phân cụm bằng LDA mà không rò rỉ nhãn (mục 6.4).

# 2. Các phương pháp liên quan

**Hướng toàn cục.** Eigenfaces [@turk] coi ảnh là một vector, trừ ảnh trung bình rồi giữ các hướng có phương sai lớn nhất; mỗi khuôn mặt được biểu diễn bằng các hệ số chiếu. Cách học này không cần nhãn, nhưng hướng có phương sai lớn có thể mô tả ánh sáng hay tư thế thay vì danh tính. Fisherfaces [@belhumeur] dùng nhãn để chọn hướng làm tăng độ phân tán giữa các người so với độ phân tán trong cùng một người. Vì ma trận phân tán trong lớp suy biến khi số điểm ảnh lớn hơn số ảnh, Fisherfaces giảm chiều bằng PCA trước LDA. Ở cả hai phương pháp, mỗi toạ độ phụ thuộc vào mọi điểm ảnh, nên một thay đổi cục bộ như che miệng tác động đến nhiều hệ số cùng lúc.

**Hướng cục bộ.** LBP ra đời cho bài toán phân loại kết cấu: so sánh 8 lân cận với điểm trung tâm để được một mã 8 bit, rồi mô tả vùng ảnh bằng histogram các mã [@ojala96]. Bản tổng quát [@ojala02] lấy $P$ điểm trên đường tròn bán kính $R$, đưa ra mẫu đồng nhất (uniform) để giảm số bin và phép lấy min theo xoay vòng bit để bất biến với phép xoay. Ahonen và cộng sự [@ahonen04; @ahonen06] đưa LBP vào nhận dạng khuôn mặt bằng cách chia ảnh thành lưới ô, nối histogram của từng ô và so khớp bằng khoảng cách chi bình phương. Phương pháp không cần huấn luyện bộ trích đặc trưng và là một baseline phổ biến trước giai đoạn học sâu.

**Hướng học sâu.** FaceNet [@facenet] học trực tiếp một không gian nhúng trong đó khoảng cách Euclid phản ánh độ giống nhau của khuôn mặt; ArcFace [@arcface] thêm biên góc vào hàm mất mát softmax để các lớp tách rõ hơn. Các mô hình này cần hàng trăm nghìn tới hàng triệu ảnh huấn luyện. Đồ án tập trung vào các phương pháp tự cài đặt được từ đầu nên chỉ nhắc tới chúng như bối cảnh, không chạy so sánh.

**Phân cụm.** K-Means [@lloyd] với khởi tạo k-means++ [@arthur] và mô hình hỗn hợp Gauss huấn luyện bằng EM [@dempster] là hai phương pháp được dùng trong đồ án. Chất lượng phân cụm được đo bằng silhouette [@rousseeuw], Rand Index [@rand], ARI [@hubert] và purity.

Đồ án đi theo khung của Ahonen cho LBP và của Belhumeur cho LDA, rồi mở rộng ở ba điểm: so sánh đủ bốn biến thể LBP với nhiều cấu hình $(P, R)$, kết hợp LBP với PCA, và đo độ bền của cả hai họ đặc trưng trong cùng một thiết kế thí nghiệm.

# 3. Dữ liệu và tiền xử lý

## 3.1 Tập dữ liệu

**Olivetti (tập chính)** là bản 64×64 của tập ORL/AT&T [@orl]: 400 ảnh xám của 40 người, mỗi người 10 ảnh, thay đổi về ánh sáng, biểu cảm, kính và góc nghiêng nhẹ. Tập được chọn vì mã tự tải được (qua scikit-learn [@sklearn]), nên kết quả tái lập được ngay. Ảnh đã được cắt sát và căn giữa từ khi thu thập. Độ sáng trung bình mỗi ảnh trải từ 0,38 đến 0,72, cho thấy điều kiện sáng khác nhau đáng kể (@fig:eda).

<figure id="fig:samples"><img src="figures/lbp/samples.png" style="width:78%"><figcaption>Olivetti: một ảnh của mỗi người trong 16 người đầu tiên.</figcaption></figure>

<figure id="fig:eda"><img src="figures/lbp/eda.png" style="width:82%"><figcaption>Ảnh trung bình, độ lệch chuẩn theo điểm ảnh và phân bố độ sáng trung bình của Olivetti. Mắt, mũi, miệng rõ nét trên ảnh trung bình cho thấy các ảnh đã được căn giữa.</figcaption></figure>

**LFW (tập kiểm chứng phụ)** [@lfw] gồm ảnh người nổi tiếng lấy từ báo chí, với ánh sáng, góc mặt và biểu cảm thay đổi tự nhiên. Nhóm dùng bản *funneled* [@funnel], giữ người có ít nhất 20 ảnh và lấy tối đa 50 ảnh mỗi người: 62 người, 2 063 ảnh 62×47. Mọi bảng chính dùng Olivetti; LFW chỉ dùng để kiểm tra kết luận có giữ được trên ảnh thật hay không (mục 6.3).

## 3.2 Chuyển xám và cân bằng histogram

Ảnh màu được chuyển xám theo $Y = 0{,}299R + 0{,}587G + 0{,}114B$. Độ tương phản được kéo giãn bằng cân bằng histogram [@gonzalez]: với ảnh $N$ điểm ảnh và $h(k)$ là số điểm ảnh có mức xám $k$,

$$
\mathrm{cdf}(k) = \sum_{j \le k} h(j), \qquad T(k) = \frac{\mathrm{cdf}(k) - \mathrm{cdf}_{\min}}{N - \mathrm{cdf}_{\min}}.
$$

Hàm được tự cài bằng NumPy và lệch tối đa một mức xám so với OpenCV.

<figure id="fig:equalize"><img src="figures/lbp/equalize_hist.png" style="width:88%"><figcaption>Ảnh tối nhất trong tập trước và sau cân bằng histogram.</figcaption></figure>

## 3.3 Căn chỉnh khuôn mặt theo hai mắt

Căn chỉnh đưa hai mắt của mọi ảnh về cùng một vị trí bằng phép biến đổi đồng dạng:

1. Dò mắt bằng Haar cascade [@viola] trong 60% phía trên khuôn mặt, sau khi phóng vùng tìm tới bề rộng khoảng 200 px.
2. Chọn cặp ứng viên cách nhau ngang ít nhất 20% bề rộng, lệch dọc không quá 15% chiều cao, có tổng diện tích lớn nhất.
3. Lấy vị trí mắt chuẩn là trung vị của tập dữ liệu: tâm $(c_x^*, c_y^*)$ và khoảng cách $d$ (tính theo tỉ lệ kích thước ảnh).
4. Giữ nguyên ảnh có cặp mắt bất thường: nghiêng quá 20°, khoảng cách lệch quá 25%, hoặc tâm lệch quá 12% kích thước ảnh.

Với mắt trái $L$, mắt phải $R$, ảnh rộng $W$ và cao $H$, góc xoay, tỉ lệ và tâm là

$$
\theta = \operatorname{atan2}(y_R - y_L,\ x_R - x_L), \qquad s = \frac{d\,W}{\lVert R - L \rVert}, \qquad c = \tfrac{1}{2}(L + R),
$$

và ma trận biến đổi do nhóm tự tính (OpenCV chỉ thực hiện nội suy) là

$$
M = \begin{bmatrix} s\cos\theta & s\sin\theta & c_x^{*}W - s\,(c_x\cos\theta + c_y\sin\theta) \\ -s\sin\theta & s\cos\theta & c_y^{*}H + s\,(c_x\sin\theta - c_y\cos\theta) \end{bmatrix}.
$$

Phóng to vùng tìm là bước quyết định: dò trực tiếp trên ảnh 64×64 chỉ thấy mắt ở 267/400 ảnh, sau khi phóng to là 400/400. Trong đó 380 ảnh được căn chỉnh, 20 ảnh bị loại ở bước 4. Mục 6.2 cho thấy căn chỉnh rất có ích với ảnh bị lệch nhưng không cần cho Olivetti gốc, nên các bảng kết quả trên Olivetti **tắt** căn chỉnh, còn demo webcam **bật** căn chỉnh.

# 4. Thiết kế hệ thống

<figure id="fig:pipeline">
<div class="flow">
<div class="box">Ảnh khuôn mặt</div><div class="arr">→</div>
<div class="box"><b>Tiền xử lý</b><br>xám, căn chỉnh,<br>cân bằng histogram</div><div class="arr">→</div>
<div class="box"><b>Đặc trưng</b><br>LBP · PCA<br>LDA · LBP + PCA</div><div class="arr">→</div>
<div class="col">
<div class="box"><b>Phân lớp</b> (k-NN, Softmax)<br>accuracy, F1, confusion matrix</div>
<div class="box"><b>Phân cụm</b> (K-Means, GMM)<br>silhouette, RI, ARI, purity, t-SNE</div>
<div class="box"><b>Demo webcam</b><br>1-NN + ngưỡng Unknown</div>
</div>
</div>
<figcaption>Luồng xử lý của hệ thống. Ba nhánh cuối dùng chung tiền xử lý và đặc trưng.</figcaption></figure>

Mã nguồn chia theo từng bước (@tab:modules). Ảnh luôn là mảng `(N, H, W)` kiểu `float32` trong [0, 1], và mọi bộ trích đặc trưng có giao diện `fit` / `transform`, nên bốn luồng đặc trưng ghép được với mọi bộ phân lớp mà không đổi mã.

<table-caption id="tab:modules">Các mô-đun chính trong <code>src/</code>.</table-caption>

| Mô-đun | Nội dung |
| --- | --- |
| `data.py`, `metrics.py`, `viz.py` | đọc dữ liệu, k-fold phân tầng; accuracy, F1, confusion matrix; vẽ hình |
| `preprocess.py`, `occlusion.py` | chuyển xám, cân bằng histogram, căn chỉnh; che khuất giả lập |
| `lbp.py`, `pca_lda.py` | LBP bốn biến thể và LBP tròn; PCA, LDA |
| `classifiers.py`, `pipelines.py` | khoảng cách, k-NN, Softmax; ghép luồng và kiểm định chéo |
| `clustering.py` | K-Means, GMM, silhouette, RI, ARI, purity |
| `kernel_pca.py` | Kernel PCA với nhân tuyến tính, đa thức và RBF |

Ba nguyên tắc được giữ trong toàn bộ thí nghiệm:

- **Tự cài phần lõi.** scikit-learn chỉ dùng để tải dữ liệu, đối chiếu kết quả và vẽ t-SNE. SciPy được dùng để giải bài toán trị riêng tổng quát của LDA, OpenCV để dò mặt/mắt và nội suy ảnh.
- **Không rò rỉ dữ liệu.** PCA, LDA và phép chuẩn hoá của Softmax chỉ học trên phần huấn luyện của từng fold.
- **Tái lập được.** Mọi bước ngẫu nhiên có seed cố định; 64 kiểm thử tự động kiểm tra giao diện, các tính chất toán học và đối chiếu với scikit-learn trên dữ liệu nhỏ.

# 5. Phương pháp

## 5.1 Local Binary Patterns

**LBP cơ bản.** Với điểm trung tâm có mức xám $g_c$ và 8 lân cận $g_0,\dots,g_7$ trong cửa sổ 3×3:

$$
\mathrm{LBP}(x_c, y_c) = \sum_{p=0}^{7} s(g_p - g_c)\, 2^{p}, \qquad s(z) = \begin{cases} 1 & z \ge 0 \\ 0 & z < 0 \end{cases}
$$

Vì chỉ dùng dấu của hiệu, mã LBP không đổi dưới mọi biến đổi độ sáng đơn điệu tăng. Cài đặt được vector hoá: với mỗi lân cận, cắt ảnh dịch tương ứng và cộng dồn kết quả so sánh cho cả ảnh một lần.

**Các biến thể.** Gọi $U$ là số lần chuyển 0↔1 khi đi vòng quanh $P$ bit. Mẫu có $U \le 2$ gọi là đồng nhất, ứng với cạnh, góc và điểm sáng/tối; chúng chiếm 86,9% số mã trên Olivetti, nên gộp các mã còn lại vào một bin giảm số chiều hơn 4 lần mà giữ gần đủ thông tin.

<table-caption id="tab:variants">Bốn biến thể LBP và số bin của mỗi histogram.</table-caption>

| Biến thể | Ánh xạ mã | P = 8 | P tổng quát |
| --- | --- | --- | --- |
| basic | giữ nguyên mã | 256 | $2^P$ |
| uniform (u2) | mỗi mã có $U \le 2$ một bin; còn lại chung 1 bin | 59 | $P(P-1)+3$ |
| rotation-invariant (ri) | min của mã qua mọi phép xoay vòng bit | 36 | – |
| riu2 | $U \le 2$: số bit 1; còn lại: $P+1$ | 10 | $P+2$ |

**LBP tròn $(P, R)$** lấy $P$ điểm cách đều trên đường tròn bán kính $R$, dùng nội suy song tuyến cho điểm không trùng lưới. Bán kính lớn mô tả cấu trúc ở thang lớn hơn.

<figure id="fig:maps"><img src="figures/lbp/lbp_maps.png" style="width:92%"><figcaption>Ảnh sau tiền xử lý và ảnh mã LBP của các biến thể.</figcaption></figure>

**Histogram theo lưới.** Ảnh mã được chia thành $g \times g$ ô; histogram của mỗi ô được chuẩn hoá tổng bằng 1 rồi nối lại. Uniform với lưới 7×7 cho vector $49 \times 59 = 2891$ chiều. Chia lưới giữ thông tin vị trí: vùng mắt chỉ được so với vùng mắt.

<figure id="fig:grid"><img src="figures/lbp/lbp_grid_histogram.png" style="width:88%"><figcaption>Ảnh mã uniform chia lưới 7×7 và vector đặc trưng 2891 chiều.</figcaption></figure>

```
LBPExtractor(X, method, g, P, R):
  lut ← bảng tra mã → bin của biến thể (tính một lần)
  với mỗi ảnh I trong X:
      C ← LBP cơ bản của I nếu (P, R) = (8, 1), ngược lại LBP tròn (P, R)
      C ← lut[C]
      với mỗi ô của lưới g × g trên C:  h ← bincount(ô);  nối h / tổng(h) vào vector của I
  trả về ma trận N × (g² · số_bin)
```

## 5.2 PCA và LDA

**PCA (Eigenfaces).** Cho $X \in \mathbb{R}^{N \times D}$, mỗi hàng là một ảnh làm phẳng. Sau khi trừ ảnh trung bình $\mu$, dùng phân rã giá trị kỳ dị dạng mỏng thay vì tạo ma trận hiệp phương sai $D \times D$:

$$
X_c = X - \mathbf{1}\mu^T = U\Sigma V^T, \qquad \lambda_j = \frac{\sigma_j^2}{N-1}, \qquad z = (x-\mu)V_k, \qquad \hat{x} = zV_k^T + \mu .
$$

Các cột của $V$ là eigenface, $\lambda_j$ là phương sai theo hướng thứ $j$. Dấu của vector riêng là bất định nên được quy ước để hệ số có trị tuyệt đối lớn nhất mang dấu dương. Cài đặt được kiểm tra bằng tính chất: sai số tái tạo trung bình trên tập huấn luyện phải bằng $\frac{N-1}{N}\sum_{j>k}\lambda_j$; hai vế lệch nhau không quá $6 \times 10^{-14}$.

**LDA (Fisherfaces).** Với $C$ lớp, trung bình lớp $m_c$ và trung bình chung $m$:

$$
S_W=\sum_{c=1}^{C}\sum_{x_i\in c}(x_i-m_c)(x_i-m_c)^T, \qquad S_B=\sum_{c=1}^{C}N_c(m_c-m)(m_c-m)^T .
$$

LDA tìm hướng làm lớn nhất tỉ số Fisher $J(w) = \dfrac{w^TS_Bw}{w^TS_Ww}$, tức nghiệm của $S_B w = \lambda S_W w$. Hạng của $S_B$ không quá $C-1$ nên có tối đa 39 hướng với 40 người. Với ảnh làm phẳng $S_W$ suy biến, vì vậy cần PCA trước. Về lý thuyết PCA có thể giữ tới $N-C$ chiều, nhưng mục 6.1 cho thấy nên giữ ít hơn nhiều; đồ án dùng 100 chiều cho phân lớp và 50 chiều cho phân cụm.

```
PCA.fit(X, k):  μ ← mean(X);  U, σ, Vt ← thin_svd(X − μ);  λ ← σ² / (N − 1);  giữ k hàng đầu của Vt
LDA.fit(X, y):  P ← PCA(min(100, D, N − C)).fit(X);  Z ← (X − μ) Pᵀ
                tính S_W, S_B trên Z;  giải eigh(S_B, S_W + ridge·I)
                lấy tối đa C − 1 vector riêng có λ lớn nhất, chiếu ngược về không gian ảnh
```

<figure id="fig:faces"><div class="row"><img src="figures/pca_lda/eigenfaces.png" style="width:41%"><img src="figures/pca_lda/fisherfaces.png" style="width:41%"></div><figcaption>16 eigenface đầu (trái) và 16 fisherface đầu (phải), học trên phần huấn luyện của fold 0. Eigenface giống khuôn mặt mờ và mô tả sáng tối, hình dạng, kính; fisherface giống nhiễu tần số cao vì tập trung vào các chi tiết phân biệt người.</figcaption></figure>

<figure id="fig:pcavar"><div class="row"><img src="figures/pca_lda/pca_cumulative_variance.png" style="width:50%"><img src="figures/pca_lda/pca_reconstruction.png" style="width:30%"></div><figcaption>Phương sai tích luỹ của PCA (trái) và tái tạo ảnh kiểm thử với 10, 50, 100 thành phần (phải). Ở fold 0, 50 thành phần giữ 84,2% và 100 thành phần giữ 92,4% phương sai.</figcaption></figure>

## 5.3 k-NN và Softmax Regression

**k-NN** [@bishop] lấy $k$ ảnh huấn luyện gần nhất rồi bỏ phiếu; khi hoà, chọn lớp có tổng khoảng cách nhỏ hơn. Toạ độ PCA/LDA dùng khoảng cách Euclid, histogram LBP dùng khoảng cách chi bình phương:

$$
d_{\chi^2}(a,b)=\frac{1}{2}\sum_j\frac{(a_j-b_j)^2}{a_j+b_j}.
$$

Mẫu số làm sai khác ở bin nhỏ có trọng số lớn hơn so với Euclid, phù hợp với dữ liệu đếm tần suất.

**Softmax Regression** mô hình hoá $p_{ic} \propto \exp(x_i^Tw_c+b_c)$ và cực tiểu hoá cross-entropy có phạt L2:

$$
L(W,b)=-\frac{1}{N}\sum_i\log p_{i,y_i}+\frac{\lambda}{2}\lVert W\rVert_F^2, \qquad \nabla_W L=\frac{X^T(P-Y)}{N}+\lambda W, \qquad \nabla_b L=\frac{1}{N}\sum_i(P_i-Y_i).
$$

Trước khi lấy hàm mũ, score lớn nhất mỗi hàng được trừ đi để tránh tràn số. Đặc trưng được chuẩn hoá z-score bằng thống kê của tập huấn luyện. Gradient được kiểm tra bằng sai phân hữu hạn.

## 5.4 K-Means, GMM, Kernel PCA và các độ đo phân cụm

**K-Means** cực tiểu hoá $J = \sum_i \lVert x_i - \mu_{c(i)} \rVert^2$ bằng cách lặp hai bước gán nhãn và cập nhật tâm. Thuật toán chỉ hội tụ tới cực tiểu địa phương nên được khởi tạo bằng k-means++ (tâm sau chọn với xác suất tỉ lệ bình phương khoảng cách tới tâm gần nhất; mỗi bước rút vài ứng viên rồi giữ ứng viên làm giảm $J$ nhiều nhất), chạy 10 lần và giữ lần có $J$ nhỏ nhất. Cụm rỗng nhận điểm xa tâm của nó nhất làm tâm mới.

**GMM** mô hình hoá $p(x) = \sum_{j} \pi_j\, \mathcal{N}(x \mid \mu_j, \operatorname{diag}(\sigma_j^2))$ và ước lượng tham số bằng EM:

$$
r_{ij} = \frac{\pi_j \mathcal{N}(x_i\mid\mu_j,\sigma_j^2)}{\sum_l \pi_l \mathcal{N}(x_i\mid\mu_l,\sigma_l^2)}, \qquad \pi_j=\frac{N_j}{N}, \quad \mu_j=\frac{\sum_i r_{ij}x_i}{N_j}, \quad \sigma_{j}^2=\frac{\sum_i r_{ij}x_{i}^2}{N_j}-\mu_{j}^2+\varepsilon,
$$

với $N_j = \sum_i r_{ij}$. Bước E tính trong miền log bằng log-sum-exp để tránh underflow. Hiệp phương sai chéo được chọn vì ma trận đầy đủ suy biến khi số ảnh nhỏ hơn số chiều; $\varepsilon$ bằng $10^{-3}$ lần phương sai trung bình của đặc trưng. GMM khởi tạo từ nhãn K-Means.

**Kernel PCA** [@scholkopf] là PCA tuyến tính trong một không gian đặc trưng ngầm định, chỉ cần ma trận nhân $K_{ij}=k(x_i,x_j)$. Đồ án dùng nhân RBF $k(x,y)=e^{-\gamma\lVert x-y\rVert^2}$. Ma trận nhân được căn giữa:

$$
K_c = K - 1_N K - K 1_N + 1_N K 1_N .
$$

Thuật toán giải $K_c a=\lambda a$, giữ 50 vector riêng lớn nhất và chuẩn hoá $a/\sqrt{\lambda}$; ảnh mới được chiếu bằng $z=K_c(x,X)\,a/\sqrt{\lambda}$, trong đó $K_c(x,X)$ căn giữa theo thống kê của tập huấn luyện. Tham số $\gamma$ đặt bằng nghịch đảo trung vị bình phương khoảng cách giữa các cặp ảnh (median heuristic, không dùng nhãn), được 0,00261 trên Olivetti. Cài đặt tự viết bằng NumPy và được đối chiếu với scikit-learn cho cả ba nhân (tuyến tính, đa thức, RBF) trong `tests/test_kernel_pca.py`.

**Độ đo.** Với $n_{ij}$ là số ảnh của người $i$ nằm trong cụm $j$, $a_i$ và $b_j$ là tổng hàng và tổng cột:

- *Silhouette* $s(i)=\frac{b(i)-a(i)}{\max(a(i),b(i))}$, với $a(i)$, $b(i)$ là khoảng cách trung bình tới cùng cụm và tới cụm gần nhất khác. Không cần nhãn thật, nhưng chỉ so sánh được trong cùng một không gian đặc trưng.
- *Rand Index* là tỉ lệ cặp ảnh được xếp nhất quán với nhãn thật. Với 40 người, hầu hết các cặp là khác người nên RI luôn cao.
- *Purity* $=\frac1N\sum_j\max_i n_{ij}$ là tỉ lệ ảnh thuộc về người chiếm đa số trong cụm của nó.
- *ARI* hiệu chỉnh RI theo kỳ vọng ngẫu nhiên $E$, có kỳ vọng bằng 0 với phân cụm ngẫu nhiên và bằng 1 khi hoàn hảo:

$$
\mathrm{ARI}=\frac{\sum_{ij}\binom{n_{ij}}{2}-E}{\frac12\left(\sum_i\binom{a_i}{2}+\sum_j\binom{b_j}{2}\right)-E}, \qquad E=\frac{\sum_i\binom{a_i}{2}\sum_j\binom{b_j}{2}}{\binom N2}.
$$

Vì RI ít phân biệt ở 40 lớp, phần phân tích chủ yếu dựa vào ARI và purity.

# 6. Thí nghiệm và kết quả

Trừ khi ghi khác, mọi thí nghiệm nhận dạng dùng Olivetti, cân bằng histogram, không căn chỉnh, 5-fold phân tầng với seed 0 (320 ảnh huấn luyện, 80 ảnh kiểm thử mỗi fold). Giá trị sau dấu ± là độ lệch chuẩn giữa các fold.

## 6.1 Nhận dạng có giám sát

**Bốn luồng đặc trưng × hai bộ phân lớp.** LBP dùng uniform lưới 7×7; PCA giữ 50 chiều; LDA dùng PCA 100 chiều rồi 39 hướng Fisher; LBP + PCA nén histogram còn 100 chiều. k-NN dùng $k = 1$; Softmax dùng tốc độ học 0,2, 250 vòng lặp, $\lambda = 10^{-4}$.

<table-caption id="tab:cv">Kết quả nhận dạng trên Olivetti (5-fold). Thời gian đo trên cùng một máy, chỉ để so sánh tương đối.</table-caption>

| Đặc trưng | Bộ phân lớp | Accuracy | F1 macro | Huấn luyện (s/fold) | Dự đoán (s/fold) |
| --- | --- | --- | --- | --- | --- |
| LBP | k-NN (chi2) | 98,00% ± 1,00 | 0,975 | 0,16 | 0,98 |
| LBP | Softmax | 99,50% ± 0,61 | 0,995 | 1,32 | 0,03 |
| PCA | k-NN | 91,75% ± 2,57 | 0,908 | 0,26 | 0,01 |
| PCA | Softmax | 96,00% ± 2,00 | 0,956 | 0,34 | < 0,01 |
| LDA | k-NN | 96,75% ± 1,27 | 0,965 | 0,26 | 0,01 |
| LDA | Softmax | 96,00% ± 0,94 | 0,956 | 0,31 | < 0,01 |
| LBP + PCA | k-NN | 96,50% ± 1,46 | 0,961 | 0,27 | 0,04 |
| LBP + PCA | Softmax | **99,75% ± 0,50** | **0,997** | 0,38 | 0,03 |

Ba nhận xét:

- **Đặc trưng cục bộ tốt hơn.** Hai luồng dùng LBP với Softmax đứng đầu. LBP + PCA sai đúng 1 ảnh trong 400 (@fig:confusion), LBP trực tiếp sai 2 ảnh; chênh lệch một ảnh không đủ để nói luồng nào tốt hơn, nhưng PCA giảm vector từ 2891 xuống 100 chiều và rút thời gian huấn luyện Softmax hơn 3 lần.
- **Nhãn giúp k-NN nhiều hơn giúp Softmax.** Từ PCA sang LDA, k-NN tăng 5 điểm còn Softmax không đổi: LDA học một không gian tách lớp, còn Softmax vốn đã tự học trọng số từ nhãn.
- **LBP + PCA kém LBP khi dùng k-NN** (96,50% so với 98,00%). Sau PCA, khoảng cách chi bình phương được thay bằng Euclid, nên mất đi cách so khớp phù hợp với histogram.

**Độ ổn định khi đổi cách chia fold.** Bảng trên dùng một cách chia, cũng là cách chia đã dùng để chọn siêu tham số. Giữ nguyên siêu tham số và lặp lại với 10 cách chia khác (± là độ lệch chuẩn giữa các cách chia), LBP + PCA + Softmax đạt 99,67% ± 0,11 và LBP + Softmax 99,62% ± 0,13, đều chỉ sai 1–2 ảnh mỗi lần. Các luồng còn lại đạt từ 91,40% ± 0,36 (PCA + k-NN) tới 98,50% ± 0,40 (LBP + k-NN). Hai luồng đầu bảng vì vậy ngang nhau, còn khoảng cách tới các luồng khác là ổn định.

<figure id="fig:confusion"><img src="figures/pca_lda/confusion_matrix.png" style="width:38%"><figcaption>Confusion matrix gộp 5 fold của LBP + PCA + Softmax: lỗi duy nhất là một ảnh của người s10 bị đoán thành s8.</figcaption></figure>

**Đối chiếu với scikit-learn.** Không gian con PCA và LDA trùng với scikit-learn (cosine nhỏ nhất làm tròn bằng 1,0000). 1-NN cho dự đoán trùng 100%. Với $k = 3$, 14/80 dự đoán khác nhau và cả 14 đều là trường hợp hoà phiếu, do hai bên phá hoà khác quy ước. Softmax đạt cùng accuracy với `LogisticRegression` trên tập kiểm thử giữ riêng.

**Số chiều PCA.** Accuracy của k-NN tăng từ 63,0% (5 chiều) lên 91,8% (50 chiều) rồi đi ngang ở 92,0% tới 200 chiều; Softmax đạt cao nhất 96,0% ở 50 chiều. Các thành phần sau khoảng 50 vẫn giữ thêm phương sai nhưng không giúp phân biệt người. Bỏ ba thành phần đầu, cách thường được gợi ý để giảm ảnh hưởng ánh sáng, không cải thiện nhất quán (ở 50 chiều: k-NN 91,8% → 92,0%, Softmax 96,0% → 94,5%). Sau cân bằng histogram, ba thành phần này không chỉ mô tả độ sáng: tương quan tuyệt đối của chúng với độ sáng trung bình của ảnh là 0,06, 0,36 và 0,52, nên bỏ cả ba cũng mất luôn thông tin phân biệt người.

**Số chiều LDA.** k-NN đạt 93,0% chỉ với 10 hướng và 97,0% với 30 hướng, sau đó không tăng tới mức tối đa 39. LDA cần ít chiều hơn PCA để đạt cùng accuracy.

<figure id="fig:dims"><div class="row"><img src="figures/pca_lda/pca_dimension_sweep.png" style="width:42%"><img src="figures/pca_lda/lda_dimension_sweep.png" style="width:42%"></div><figcaption>Accuracy theo số chiều PCA (trái) và số chiều LDA (phải).</figcaption></figure>

**Số chiều PCA trước LDA** là lựa chọn quan trọng nhất. 1-NN đạt 96,5%, 96,8%, 96,3% và 95,8% khi PCA giữ 60, 100, 150 và 200 chiều, nhưng rơi xuống **52,0% ± 8,4** ở mức tối đa $N - C = 280$. Nguyên nhân là điều kiện số của $S_W$: khoảng $5 \times 10^2$ ở 100 chiều nhưng $10^8$ ở 280 chiều. Các hướng có phương sai trong lớp gần 0 bị khuếch đại, và khoảng cách Euclid bị chi phối bởi nhiễu. Mục 7 bàn thêm về hệ quả của hiện tượng này.

<figure id="fig:prepca"><img src="figures/pca_lda/lda_pre_pca_sweep.png" style="width:42%"><figcaption>Accuracy của LDA + 1-NN theo số chiều PCA đứng trước.</figcaption></figure>

**Siêu tham số bộ phân lớp.** Trên PCA 50 chiều, $k = 1$ tốt nhất (91,8%) và accuracy giảm đều tới 79,0% ở $k = 11$, vì mỗi người chỉ có 8 ảnh huấn luyện. Với Softmax, tốc độ học 0,2 cho kết quả tốt nhất (96,0%); với 0,01 mô hình chưa hội tụ sau 250 vòng (92,8%).

## 6.2 Khảo sát LBP và căn chỉnh

**Biến thể và kích thước lưới** (1-NN, chi bình phương). Uniform lưới 5×5 đạt 98,5%, bằng basic nhưng chỉ cần 1 475 chiều thay vì 6 400. Hai biến thể bất biến xoay kém ở lưới thô (85,0% với ri và 86,8% với riu2 ở lưới 3×3) vì mất thông tin hướng của cạnh; lưới mịn bù lại một phần bằng thông tin vị trí, đưa riu2 lên 97,8% với chỉ 1 000 chiều.

**LBP tròn** (basic, lưới 5×5): accuracy tăng nhẹ theo bán kính, từ 98,5% ở (8, 1) lên 98,8% ở (8, 2) và 99,2% ở (8, 3), còn tăng số điểm lấy mẫu ở cùng bán kính không giúp thêm. Mức tăng 0,7 điểm nằm trong độ lệch chuẩn giữa các fold nên chỉ coi là xu hướng.

<figure id="fig:lbpgrid"><div class="row"><img src="figures/lbp/lbp_variant_grid.png" style="width:43%"><img src="figures/lbp/lfw_variant_grid.png" style="width:43%"></div><figcaption>Accuracy theo kích thước lưới của bốn biến thể LBP trên Olivetti (trái) và LFW (phải).</figcaption></figure>

**Căn chỉnh.** Để đo riêng tác dụng của căn chỉnh, mỗi ảnh Olivetti được xoay ngẫu nhiên trong ±12°, co giãn ±10% và dịch ±6% kích thước ảnh, rồi so sánh ba điều kiện trên cùng cách chia fold.

<table-caption id="tab:align">Tác dụng của căn chỉnh theo hai mắt trên ảnh bị làm lệch.</table-caption>

| Đặc trưng (1-NN) | Ảnh gốc | Ảnh lệch | Lệch + căn chỉnh |
| --- | --- | --- | --- |
| LBP uniform 5×5 | 98,5% ± 1,2 | 78,8% ± 2,1 | **93,5% ± 2,8** |
| Pixel thô | 92,0% ± 2,4 | 49,0% ± 4,1 | **82,3% ± 3,8** |

<figure id="fig:perturbed"><img src="figures/lbp/alignment_perturbed_examples.png" style="width:56%"><figcaption>Sáu ảnh bị xoay nhiều nhất: ảnh gốc, sau khi làm lệch, và sau căn chỉnh.</figcaption></figure>

Cả hai đặc trưng đều so sánh theo vị trí nên mất 20–43 điểm khi mặt bị lệch; căn chỉnh khôi phục 14,7 điểm cho LBP và 33,3 điểm cho pixel thô. Phần còn thiếu đến từ 36 ảnh không căn chỉnh được, sai số dò mắt và vùng viền phải điền. Ngược lại, trên Olivetti gốc, căn chỉnh làm LBP uniform giảm từ 98,5% xuống 96,8%: ảnh vốn đã căn giữa, nên sai số dò mắt vài điểm ảnh và nội suy chỉ thêm nhiễu. Kết luận thực tế là bật căn chỉnh cho ảnh chụp tự do, tắt cho dữ liệu đã căn sẵn.

## 6.3 Độ bền: ảnh ngoài đời và che khuất

**LFW.** Với 62 người, đoán ngẫu nhiên đạt 1,6%. Thí nghiệm dùng 1-NN và ba cỡ lưới 4×4, 7×7, 10×10.

<table-caption id="tab:lfw">Accuracy 1-NN trên Olivetti và LFW.</table-caption>

| Đặc trưng | Olivetti | LFW | LFW, có căn chỉnh |
| --- | --- | --- | --- |
| LBP uniform, lưới tốt nhất | 98,5% (5×5) | **64,4%** (10×10) | **61,2%** (10×10) |
| LBP riu2, lưới 10×10 | 97,8% | 48,0% | 47,7% |
| Pixel thô | 92,0% | 34,6% | 33,3% |
| PCA 50 chiều | 91,8% | 30,1% | 30,0% |
| LDA (PCA 100 chiều trước) | 96,8% | 46,8% | 50,4% |

Khoảng cách giữa các đặc trưng giãn ra rõ rệt: trên Olivetti, LBP chỉ hơn LDA 1,7 điểm, trên LFW là 17,6 điểm. PCA còn kém pixel thô, phù hợp với việc các hướng phương sai lớn trên ảnh ngoài đời chủ yếu mô tả ánh sáng và tư thế. Căn chỉnh nhìn chung không giúp vì bản funneled đã được căn chỉnh sẵn; riêng LDA tăng 3,6 điểm. Dùng LBP tròn (8, 2) với lưới 10×10 đạt 65,4%, cao nhất trên LFW không căn chỉnh.

**Che khuất.** Mô hình học trên ảnh sạch và kiểm thử trên ảnh bị che bằng ba kiểu giả lập: kính đen (khoảng 10% diện tích), khẩu trang (khoảng 30%) và khối nhiễu ở vị trí ngẫu nhiên (20%).

<figure id="fig:occex"><img src="figures/lbp/occlusion_examples.png" style="width:88%"><figcaption>Hai người ở dạng sạch và với ba kiểu che khuất.</figcaption></figure>

<table-caption id="tab:occ">Accuracy 1-NN khi kiểm thử trên ảnh bị che. LBP dùng basic 5×5 trên Olivetti và uniform 10×10 trên LFW.</table-caption>

| Tập | Đặc trưng | Sạch | Kính đen | Khẩu trang | Khối nhiễu |
| --- | --- | --- | --- | --- | --- |
| Olivetti | LBP | **98,5%** | **98,3%** | **98,0%** | **97,3%** |
| | Pixel thô | 92,0% | 82,3% | 48,0% | 90,3% |
| | PCA 50 | 91,8% | 81,0% | 39,5% | 89,0% |
| | LDA | 96,8% | 74,3% | 38,5% | 89,3% |
| LFW | LBP | **64,4%** | **61,6%** | **61,1%** | **56,2%** |
| | Pixel thô | 34,6% | 23,1% | 12,0% | 31,3% |
| | PCA 50 | 30,1% | 20,3% | 8,3% | 25,8% |
| | LDA | 46,8% | 26,4% | 24,7% | 33,2% |

LBP gần như không bị ảnh hưởng trên Olivetti: vùng bị che chỉ làm lệch histogram của vài ô, và lệch gần như nhau với mọi ảnh huấn luyện, nên thứ tự láng giềng ít thay đổi. Với PCA và LDA, mỗi toạ độ là tổ hợp của mọi điểm ảnh nên một vùng che lớn làm lệch mọi toạ độ cùng lúc. LDA tốt nhất trong nhóm toàn cục trên ảnh sạch nhưng mất nhiều nhất khi bị che (58 điểm với khẩu trang; với kính đen còn thấp hơn pixel thô), có thể vì các hướng Fisher dựa nhiều vào chi tiết ở mắt và miệng.

## 6.4 Phân cụm khuôn mặt

**Trên toàn bộ Olivetti, $k = 40$.** Mỗi cấu hình chạy 5 lần với seed khác nhau; ± là độ lệch chuẩn giữa các lần chạy.

<table-caption id="tab:cluster">Phân cụm 400 ảnh Olivetti. LDA* học bằng nhãn của chính các ảnh đang phân cụm nên chỉ là cận trên lạc quan.</table-caption>

| Đặc trưng (số chiều) | Phương pháp | Silhouette | RI | ARI | Purity |
| --- | --- | --- | --- | --- | --- |
| Pixel (4096) | K-Means | 0,127 | 0,968 | 0,383 ± 0,037 | 0,609 ± 0,031 |
| | GMM | 0,127 | 0,968 | 0,384 ± 0,036 | 0,609 ± 0,031 |
| PCA (50) | K-Means | 0,195 | 0,970 | 0,412 ± 0,010 | 0,626 ± 0,010 |
| | GMM | 0,194 | 0,971 | 0,440 ± 0,019 | 0,638 ± 0,015 |
| LBP (2891) | K-Means | 0,106 | 0,979 | 0,575 ± 0,014 | 0,736 ± 0,011 |
| | GMM | 0,106 | 0,979 | 0,575 ± 0,014 | 0,736 ± 0,011 |
| LBP + PCA (50) | K-Means | 0,235 | 0,982 | 0,622 ± 0,010 | 0,758 ± 0,005 |
| | GMM | 0,236 | 0,982 | **0,639 ± 0,014** | **0,767 ± 0,011** |
| LDA* (39) | K-Means | 0,348 | 0,996 | 0,913 ± 0,025 | 0,944 ± 0,014 |
| | GMM | 0,348 | 0,996 | 0,913 ± 0,025 | 0,944 ± 0,014 |

- **LBP vẫn hơn pixel và PCA**, và PCA giúp thêm cho LBP: LBP + PCA là không gian không dùng nhãn tốt nhất.
- **GMM trùng K-Means ở hàng nghìn chiều.** Với Pixel và LBP, mọi ảnh đều có xác suất thuộc một cụm trên 0,99, nên EM khởi tạo từ K-Means chỉ đổi nhãn 0,7% và 0% số ảnh. Ở 50 chiều, GMM đổi 4,5% (PCA) và 2,0% (LBP + PCA), và ARI nhỉnh hơn 0,02–0,03, cùng cỡ với độ lệch chuẩn.
- **RI gây hiểu nhầm**: mọi cấu hình đều trên 0,96 trong khi ARI trải từ 0,38 đến 0,91.

<table-caption id="tab:kpca">Kernel PCA (RBF, 50 chiều) so với PCA tuyến tính và Pixel, <i>k</i> = 40.</table-caption>

| Đặc trưng | Phương pháp | ARI | Purity |
| --- | --- | --- | --- |
| Kernel PCA (RBF, 50) | K-Means | 0,445 ± 0,008 | 0,640 ± 0,002 |
| | GMM | 0,462 ± 0,009 | 0,649 ± 0,011 |
| PCA (50) | K-Means | 0,412 ± 0,010 | 0,626 ± 0,010 |
| | GMM | 0,440 ± 0,019 | 0,638 ± 0,015 |
| Pixel (4096) | K-Means | 0,383 ± 0,037 | 0,609 ± 0,031 |
| | GMM | 0,384 ± 0,036 | 0,609 ± 0,031 |

Kernel PCA với nhân RBF phân cụm tốt hơn PCA tuyến tính cùng số chiều: ARI 0,445 so với 0,412 với K-Means và 0,462 so với 0,440 với GMM, purity tăng khoảng 0,01. Cải thiện nhỏ nhưng nhất quán ở cả hai phương pháp và cả hai độ đo; riêng với GMM, chênh lệch ARI 0,022 chỉ xấp xỉ một độ lệch chuẩn kết hợp giữa hai cấu hình ($\sqrt{0{,}009^2+0{,}019^2}\approx0{,}021$), nên mức tăng này cần được diễn giải thận trọng. Kernel PCA cao hơn Pixel khoảng 0,06–0,08 ARI, nhưng vẫn thấp hơn LBP (0,575) và LBP + PCA (0,62–0,64). Có thể hiểu là phi tuyến hoá các pixel thô chưa khắc phục được điểm yếu của pixel (nhạy với ánh sáng và độ lệch vị trí); đây là giả thuyết, chưa kiểm chứng riêng.

<figure id="fig:kpcagamma"><img src="figures/clustering/cluster_kernel_pca_gamma.png" style="width:42%"><figcaption>Ảnh hưởng của γ (nhân với median heuristic) lên phân cụm K-Means trên Kernel PCA; mỗi điểm là một lần chạy với seed 0.</figcaption></figure>

Về độ nhạy theo $\gamma$ (@fig:kpcagamma): ARI của K-Means khoảng 0,38 ở 0,25 lần giá trị median heuristic, 0,445 ở 1 lần, khoảng 0,48 ở 2 lần, rồi tụt xuống khoảng 0,35 ở 4 lần (giá trị đọc từ hình). Về lý thuyết, khi $\gamma$ rất nhỏ, nhân RBF xấp xỉ nhân tuyến tính nên kết quả gần PCA thường; khi $\gamma$ quá lớn, ma trận nhân gần với ma trận đơn vị (mỗi ảnh chỉ giống chính nó) nên các thành phần mất cấu trúc. Vì chọn $\gamma$ theo ARI là dùng nhãn, báo cáo lấy kết quả ở median heuristic (không dùng nhãn) làm kết quả chính, còn đường cong chỉ dùng để xem độ nhạy.

<figure id="fig:tsne"><img src="figures/clustering/tsne_grid.png" style="width:100%"><figcaption>t-SNE của năm không gian đặc trưng: hàng trên tô theo người thật, hàng dưới theo cụm K-Means. t-SNE [@tsne] chỉ dùng để vẽ.</figcaption></figure>

@fig:tsne khớp với bảng: ở Pixel và PCA, ảnh của nhiều người chồng lấn ở vùng giữa; ở LBP + PCA các nhóm gọn hơn; ở LDA* các nhóm tách hẳn. Xem từng cụm K-Means trên PCA (@fig:reps), 20/40 cụm chỉ chứa ảnh của một người nhưng thường nhỏ (4–10 ảnh), trong khi các cụm lớn nhất (16–23 ảnh) gom nhiều người với purity chỉ 0,19–0,47. Nói cách khác, lỗi gồm cả hai loại: một người bị tách thành nhiều cụm, và nhiều người bị gộp vào một cụm.

<figure id="fig:reps"><img src="figures/clustering/cluster_representatives.png" style="width:84%"><figcaption>Ảnh gần tâm nhất của 40 cụm K-Means trên PCA; n là số ảnh, p là purity của cụm.</figcaption></figure>

**Trên người chưa từng thấy.** LDA cần nhãn, nên phân cụm trên chính tập đã dùng để học là rò rỉ nhãn. Để đánh giá công bằng, nhóm chọn ngẫu nhiên 10 người làm người mới, học PCA/LDA trên 30 người còn lại, rồi phân cụm 100 ảnh của 10 người mới với $k = 10$.

<table-caption id="tab:newpeople">Phân cụm 10 người mới; PCA và LDA chỉ học trên 30 người cũ.</table-caption>

| Đặc trưng | K-Means: ARI | K-Means: purity | GMM: ARI | GMM: purity |
| --- | --- | --- | --- | --- |
| LDA (PCA 50 chiều trước) | **0,790 ± 0,051** | **0,890 ± 0,032** | **0,791 ± 0,051** | **0,890 ± 0,032** |
| LBP | 0,662 ± 0,068 | 0,788 ± 0,039 | 0,662 ± 0,068 | 0,788 ± 0,039 |
| PCA | 0,434 ± 0,063 | 0,652 ± 0,050 | 0,497 ± 0,076 | 0,672 ± 0,051 |
| LBP + PCA | 0,384 ± 0,020 | 0,592 ± 0,021 | 0,406 ± 0,035 | 0,608 ± 0,034 |

LDA vẫn tốt nhất dù chưa từng thấy những người này: các hướng phân biệt học từ 30 người dùng lại được cho người khác. LBP + PCA đảo từ hạng nhất xuống hạng cuối; một giải thích hợp lý là PCA học trên người cũ giữ các hướng biến thiên của người cũ, nhưng nhóm chưa kiểm chứng riêng. Vì $k$ khác nhau, các số này không so trực tiếp với @tab:cluster.

**Số chiều.** Với PCA, ARI tăng từ khoảng 0,24 ở 5 chiều lên 0,41 ở 30 chiều rồi đi ngang tới 150 chiều, cùng điểm bão hoà với bài toán phân lớp. Với LDA trên người mới, ARI tăng đều từ 0,35 ở 2 chiều lên 0,63 ở 10 chiều và 0,80 ở mức tối đa 29 chiều.

<figure id="fig:cludims"><div class="row"><img src="figures/clustering/cluster_dim_pca.png" style="width:40%"><img src="figures/clustering/cluster_dim_lda.png" style="width:40%"></div><figcaption>Chất lượng phân cụm theo số chiều PCA (trái, toàn bộ 40 người) và số chiều LDA (phải, 10 người mới).</figcaption></figure>

**Số cụm.** Trên PCA 50 chiều, inertia giảm đều, không có khuỷu rõ quanh $k = 40$; silhouette tăng từ 0,09 ở $k = 5$ tới 0,25 ở $k = 75$. Cả hai tiêu chí đều không tìm lại được số người thật (@fig:elbow), nên $k = 40$ trong thí nghiệm là thông tin lấy từ nhãn.

<figure id="fig:elbow"><div class="row"><img src="figures/clustering/cluster_elbow.png" style="width:40%"><img src="figures/clustering/cluster_silhouette_k.png" style="width:40%"></div><figcaption>Inertia và silhouette theo số cụm, K-Means trên PCA 50 chiều.</figcaption></figure>

## 6.5 Demo nhận dạng qua webcam

Demo tìm mọi khuôn mặt trong khung hình bằng Haar cascade, căn chỉnh theo hai mắt, cân bằng histogram, trích LBP uniform lưới 7×7 rồi phân lớp 1-NN. Nhãn của khuôn mặt chính được bỏ phiếu trên 5 khung gần nhất để không nhấp nháy.

Khác với các thí nghiệm trên, trước camera có thể là một người **chưa đăng ký**. Khuôn mặt được gán *Unknown* khi khoảng cách tới láng giềng gần nhất vượt ngưỡng $t$. Ngưỡng được chọn chỉ từ tập huấn luyện bằng leave-one-out: lấy khoảng cách của mỗi ảnh tới ảnh gần nhất cùng người và tới ảnh gần nhất của người khác, rồi chọn $t$ làm nhỏ nhất tổng tỉ lệ từ chối nhầm và chấp nhận nhầm. Có thể nhân $t$ với một hệ số để nghiêng về một phía.

<table-caption id="tab:demo">Đánh giá demo trên Olivetti: 30 người đã đăng ký (5 ảnh mỗi người), 10 người lạ, lặp 10 lần.</table-caption>

| Hệ số ngưỡng | Nhận đúng người đã đăng ký | Người đã đăng ký bị báo Unknown | Người lạ bị nhận nhầm |
| --- | --- | --- | --- |
| 0,9 | 71,7% | 28,3% | 0,0% |
| 1,0 | 86,0% | 13,5% | 5,4% |
| 1,1 | 94,1% | 4,3% | 37,1% |
| 1,2 | 96,8% | 0,9% | 78,0% |

Nếu luôn chọn người gần nhất, accuracy trên người đã đăng ký là 97,5%; phần chênh lệch là cái giá của việc phải từ chối người lạ. Ở hệ số 1,0, LBP tốt hơn ba đặc trưng còn lại về cả hai loại lỗi: PCA, LDA và LBP + PCA nhận nhầm 17,5%, 16,4% và 32,5% người lạ.

**Trên ảnh của nhóm.** Ba thành viên chụp 61 ảnh bằng webcam (20–21 ảnh mỗi người), cộng 10 người Olivetti (cũng căn chỉnh theo mắt) làm người lạ khi huấn luyện. Ảnh chụp liên tiếp gần như giống nhau nên tập được chia theo thứ tự chụp: học trên nửa đầu, kiểm thử trên nửa sau rồi đổi vai. Để mô phỏng người lạ trước cùng một camera, lần lượt bỏ một thành viên khỏi tập huấn luyện.

<table-caption id="tab:teamdemo">Demo trên ảnh webcam của ba thành viên.</table-caption>

| Hệ số ngưỡng | Nhận đúng thành viên | Bị báo Unknown | Thành viên bị bỏ ra nhưng vẫn bị nhận nhầm (từng người) |
| --- | --- | --- | --- |
| 0,9 | 95,1% | 4,9% | 0%, 0%, 0% |
| 1,0 | 95,1% | 4,9% | 0%, 0%, 0% |
| 1,1 | 98,4% | 1,6% | 60%, 62%, 45% |

Không lần nào một thành viên bị nhận thành người khác. Hệ số 0,9 và 1,0 cho cùng kết quả trên tập nhỏ này; demo dùng 0,9 vì trên Olivetti đó là mức không nhận nhầm người lạ nào (@tab:demo). Các số này lạc quan vì chỉ có ba người, chụp trong một buổi với cùng ánh sáng.

# 7. Thảo luận

**Cục bộ và toàn cục.** Trên Olivetti, chênh lệch giữa các đặc trưng là nhỏ và có thể khiến ta kết luận rằng chọn đặc trưng nào cũng được. Các thí nghiệm ở mục 6.3 cho thấy điều đó chỉ đúng khi ảnh sạch và đã căn giữa. Khi ảnh bị che hoặc chụp ngoài đời, LBP giảm ít hơn hẳn vì mỗi ô lưới đóng góp độc lập vào khoảng cách, còn phép chiếu toàn cục trộn vùng hỏng vào mọi toạ độ. Cái giá của LBP là vector dài và dự đoán 1-NN chậm hơn khoảng 150 lần so với PCA; LBP + PCA + Softmax giải quyết phần lớn vấn đề này.

**Một nguyên nhân, ba biểu hiện.** Khi số chiều PCA đứng trước LDA tiến gần $N - C$, $S_W$ gần suy biến và LDA tìm được những hướng mà ảnh huấn luyện của mỗi người gần như co về một điểm. Nhóm gặp hiện tượng này ba lần, ở ba dạng khác nhau:

- *Phân lớp:* 1-NN rơi từ 96,8% xuống 52,0% (mục 6.1).
- *Phân cụm:* LDA học và phân cụm trên cùng tập cho ARI = 1,000. Trông như hoàn hảo, nhưng trên người mới ARI chỉ khoảng 0,2 với K-Means; giảm PCA xuống 50 chiều đưa con số này lên 0,79.
- *Demo:* ngưỡng Unknown tính từ khoảng cách giữa các ảnh huấn luyện quá nhỏ, khiến 88% người đã đăng ký bị từ chối. Cách sửa là học phép chiếu trên $k-1$ fold rồi đo khoảng cách trên fold còn lại, chuẩn hoá thang khoảng cách và giới hạn số chiều PCA.

Bài học chung là một kết quả quá đẹp trên dữ liệu huấn luyện của phương pháp có giám sát cần được kiểm tra trên người chưa thấy trước khi tin.

**Vai trò của nhãn.** LDA là đặc trưng phân cụm tốt nhất cho người mới nhưng cần một tập người khác có nhãn để học. Khi không có nhãn nào, LBP là lựa chọn an toàn hơn: LBP + PCA tốt nhất khi PCA học được trên chính các ảnh cần phân cụm, nhưng kém nhất khi PCA học trên người khác.

**Tập đóng và tập mở.** Accuracy 97,5% ở bài toán chọn một trong số người đã biết không chuyển thành một hệ thống dùng được ngay: khi phải từ chối người lạ, chỉ 86,0% người quen được nhận đúng ở ngưỡng tự hiệu chỉnh. Với ứng dụng thật, đường cong đánh đổi giữa hai loại lỗi quan trọng hơn accuracy.

**Hạn chế.**

- Olivetti nhỏ và dễ: một ảnh tương đương 0,25 điểm accuracy, nên các khác biệt dưới khoảng 1 điểm không có ý nghĩa chắc chắn.
- Lưới LBP, số chiều và siêu tham số được chọn bằng chính 5 fold dùng để báo cáo, không có kiểm định chéo lồng nhau. Lặp lại với 10 cách chia khác cho kết quả gần như cũ (mục 6.1), nhưng vẫn trên cùng 400 ảnh, nên kết quả của cấu hình tốt nhất có thể hơi lạc quan.
- Che khuất là giả lập, chưa có bóng đổ hay biến dạng của kính và khẩu trang thật.
- Ảnh của nhóm chỉ có ba người trong một buổi chụp.
- Đồ án chưa so sánh với đặc trưng học sâu như FaceNet hay ArcFace.

# 8. Kết luận

Nhóm đã tự cài đặt và kiểm chứng đầy đủ các thành phần của một hệ thống nhận dạng và phân cụm khuôn mặt. Trên Olivetti, LBP + PCA + Softmax đạt 99,75% accuracy; với phân cụm, LBP + PCA tốt nhất khi không dùng nhãn (ARI 0,64) và LDA tốt nhất cho người mới khi có một tập người khác để học (ARI 0,79). LBP bền hơn hẳn PCA và LDA khi khuôn mặt bị che và trên ảnh ngoài đời. Căn chỉnh theo hai mắt khôi phục khoảng 15 điểm cho LBP khi ảnh bị lệch.

Hai hướng phát triển tiếp theo có giá trị nhất là so sánh với một mô hình nhúng học sâu trên cùng các thí nghiệm che khuất và LFW, và thu thập dữ liệu webcam nhiều người, nhiều buổi để đánh giá phần từ chối người lạ trong điều kiện thật.

# Phân công công việc

<table-caption id="tab:work">Phân công và tỉ lệ đóng góp.</table-caption>

| Thành viên | Công việc | Đóng góp |
| --- | --- | --- |
| Trần Ngọc Thông | Dữ liệu, tiền xử lý, căn chỉnh, LBP, thí nghiệm LFW và che khuất, demo webcam, ghép báo cáo | 35% |
| Đồng Thanh Tuấn | PCA, LDA, k-NN, Softmax, thí nghiệm nhận dạng có giám sát, khảo sát số chiều và siêu tham số | 35% |
| Lương Trọng Thiên | K-Means, GMM, Kernel PCA, độ đo phân cụm, t-SNE, thí nghiệm phân cụm, ghép notebook, slide | 30% |

# Khai báo sử dụng AI

Nhóm có dùng trợ lý AI trong đồ án, ở các việc sau:

- **Khung chung và phần của Thông:** Claude hỗ trợ dựng khung mã, cài đặt và kiểm thử tiền xử lý, LBP, che khuất và demo webcam, soạn bản nháp báo cáo.
- **Phần của Tuấn:** AI hỗ trợ diễn giải công thức PCA, LDA và Softmax, đề xuất kiểm tra biên và gradient, xây dựng pipeline thí nghiệm, soạn bản nháp báo cáo và slide.
- **Phần của Thiên:** Claude hỗ trợ cài đặt `src/clustering.py` và `src/kernel_pca.py`, soạn notebook phân cụm và bản nháp báo cáo, slide.
- **Bản báo cáo này:** Claude hỗ trợ rà soát chéo mã nguồn giữa các thành viên, ghép và biên tập ba phần, soạn bản nháp mục 1, 7 và 8.

Mọi số liệu trong báo cáo được sinh từ mã chạy thật trên dữ liệu nêu ở mục 3. Nhóm đã kiểm tra và chịu trách nhiệm về toàn bộ mã nguồn và nội dung nộp.

Mã nguồn: https://github.com/SharkNguuu/DOAN2_NHANDANGMAU

# Tài liệu tham khảo

<references>

- ojala96: T. Ojala, M. Pietikäinen, D. Harwood. A comparative study of texture measures with classification based on featured distributions. *Pattern Recognition*, 29(1):51–59, 1996.
- ojala02: T. Ojala, M. Pietikäinen, T. Mäenpää. Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. *IEEE TPAMI*, 24(7):971–987, 2002.
- ahonen04: T. Ahonen, A. Hadid, M. Pietikäinen. Face recognition with local binary patterns. *ECCV*, LNCS 3021, pp. 469–481, 2004.
- ahonen06: T. Ahonen, A. Hadid, M. Pietikäinen. Face description with local binary patterns: Application to face recognition. *IEEE TPAMI*, 28(12):2037–2041, 2006.
- turk: M. Turk, A. Pentland. Eigenfaces for recognition. *Journal of Cognitive Neuroscience*, 3(1):71–86, 1991.
- belhumeur: P. N. Belhumeur, J. P. Hespanha, D. J. Kriegman. Eigenfaces vs. Fisherfaces: Recognition using class specific linear projection. *IEEE TPAMI*, 19(7):711–720, 1997.
- facenet: F. Schroff, D. Kalenichenko, J. Philbin. FaceNet: A unified embedding for face recognition and clustering. *CVPR*, pp. 815–823, 2015.
- arcface: J. Deng, J. Guo, N. Xue, S. Zafeiriou. ArcFace: Additive angular margin loss for deep face recognition. *CVPR*, pp. 4690–4699, 2019.
- lloyd: S. P. Lloyd. Least squares quantization in PCM. *IEEE Transactions on Information Theory*, 28(2):129–137, 1982.
- arthur: D. Arthur, S. Vassilvitskii. k-means++: The advantages of careful seeding. *SODA*, pp. 1027–1035, 2007.
- dempster: A. P. Dempster, N. M. Laird, D. B. Rubin. Maximum likelihood from incomplete data via the EM algorithm. *Journal of the Royal Statistical Society B*, 39(1):1–38, 1977.
- rousseeuw: P. J. Rousseeuw. Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20:53–65, 1987.
- rand: W. M. Rand. Objective criteria for the evaluation of clustering methods. *Journal of the American Statistical Association*, 66(336):846–850, 1971.
- hubert: L. Hubert, P. Arabie. Comparing partitions. *Journal of Classification*, 2(1):193–218, 1985.
- orl: F. Samaria, A. Harter. Parameterisation of a stochastic model for human face identification. *2nd IEEE Workshop on Applications of Computer Vision*, pp. 138–142, 1994.
- sklearn: F. Pedregosa và cộng sự. Scikit-learn: Machine learning in Python. *JMLR*, 12:2825–2830, 2011.
- lfw: G. B. Huang, M. Ramesh, T. Berg, E. Learned-Miller. Labeled Faces in the Wild: A database for studying face recognition in unconstrained environments. Technical Report 07-49, University of Massachusetts, Amherst, 2007.
- funnel: G. B. Huang, V. Jain, E. Learned-Miller. Unsupervised joint alignment of complex images. *ICCV*, pp. 1–8, 2007.
- gonzalez: R. C. Gonzalez, R. E. Woods. *Digital Image Processing*, 4th ed. Pearson, 2018.
- viola: P. Viola, M. Jones. Rapid object detection using a boosted cascade of simple features. *CVPR*, vol. 1, pp. 511–518, 2001.
- bishop: C. M. Bishop. *Pattern Recognition and Machine Learning*. Springer, 2006.
- tsne: L. van der Maaten, G. Hinton. Visualizing data using t-SNE. *JMLR*, 9:2579–2605, 2008.
- scholkopf: B. Schölkopf, A. Smola, K.-R. Müller. Nonlinear component analysis as a kernel eigenvalue problem. *Neural Computation*, 10(5):1299–1319, 1998.

</references>
