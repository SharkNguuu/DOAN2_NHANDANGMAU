# TV2 — PCA/LDA và nhận dạng có giám sát

## Thiết lập thí nghiệm

Thí nghiệm dùng Olivetti Faces, bản 64×64 của ORL, gồm 400 ảnh xám của 40 người, mỗi người 10 ảnh. Repo không có thư mục `data/raw/orl/` chứa ảnh 92×112, vì vậy kết quả dưới đây là trên bản Olivetti đã tải vào `data/raw/` theo hướng dẫn trong repo. Trước khi nộp báo cáo nhóm, cần chạy lại trên đúng bộ 92×112 nếu nhóm yêu cầu bộ ảnh gốc.

Ảnh được cân bằng histogram theo từng ảnh, không căn chỉnh bằng Haar. Seed là 0. Bài toán nhận dạng dùng 5-fold stratified CV; mỗi fold có 320 ảnh train và 80 ảnh test. Pipeline tạo reducer mới trong từng fold. PCA/LDA chỉ fit trên train, sau đó transform train và test; Softmax tính trung bình và độ lệch chuẩn từ train fold. LBP là phép biến đổi xác định, không ước lượng tham số từ tập dữ liệu.

Số chiều mặc định trong bảng: PCA 50; luồng LDA có PCA tiền xử lý 100 chiều rồi tối đa 39 chiều phân biệt (`C−1`); LBP histogram dùng uniform LBP trên lưới 7×7; LBP+PCA giảm histogram còn 100 chiều. k-NN dùng `k=1`, metric chi-square cho LBP và Euclidean cho các không gian khác. Softmax dùng `lr=0.2`, 250 vòng lặp, `l2=10⁻⁴`. Các giá trị này được cố định để tái lập.

## 5.2 PCA (Eigenfaces) và LDA (Fisherfaces)

### PCA

Cho tập mẫu `X ∈ R^(N×D)`, trong đó mỗi ảnh được làm phẳng thành một vector D chiều. Ảnh trung bình và dữ liệu đã căn tâm là

\[
\mu = \frac{1}{N}\sum_{i=1}^{N}x_i, \qquad X_c = X - \mathbf{1}\mu^T.
\]

PCA tìm các hướng có phương sai lớn nhất. Ma trận hiệp phương sai mẫu có thể viết `S = X_cᵀX_c/(N−1)`. Không cần tạo ma trận `D×D`: dùng phân rã giá trị kỳ dị dạng mỏng

\[
X_c = U\Sigma V^T.
\]

Các hàng của `Vᵀ` là các thành phần chính trực chuẩn; trị riêng tương ứng là `λ_j = σ_j²/(N−1)`. Khi `D ≫ N`, đây là cách tính hiệu quả cho ảnh khuôn mặt. Tương đương, có thể giải bài toán trong không gian `N×N` qua `X_cX_cᵀ`; với trị riêng dương `λ_j`, eigenface trong không gian ảnh là `v_j = X_cᵀu_j/√((N−1)λ_j)`. Trong mã, thin SVD trả trực tiếp các eigenfaces và giữ chi phí bộ nhớ thấp.

Với `k` thành phần, phép chiếu và tái tạo là

\[
z=(x-\mu)V_k, \qquad \hat{x}=zV_k^T+\mu.
\]

Tỉ lệ phương sai giải thích của thành phần `j` bằng `λ_j/Σ_l λ_l`; số chiều theo ngưỡng `q` là số nhỏ nhất `k` sao cho `Σ_(j≤k) λ_j/Σ_l λ_l ≥ q`. Dấu của từng vector riêng là bất định, nên implementation quy ước hệ số có trị tuyệt đối lớn nhất là dương. Điều này giữ hình và kiểm thử tái lập mà không làm đổi không gian con.

Pixel được căn tâm bằng trung bình của tập train; không z-score từng pixel trước PCA vì việc chia mỗi pixel cho độ lệch chuẩn sẽ đổi metric và phương sai mà PCA đang tối ưu. Trong CV, cả trung bình lẫn các thành phần riêng đều được học lại riêng trên train fold; test chỉ được căn tâm bằng trung bình train rồi chiếu lên các thành phần đó. Softmax có chuẩn hóa riêng trên tọa độ đầu vào của nó, cũng chỉ fit thống kê trên train fold.

**Pseudocode PCA**

```text
fit(X, k hoặc ngưỡng q):
    μ ← mean theo từng đặc trưng
    Xc ← X − μ
    U, σ, Vt ← thin_svd(Xc)
    λ ← σ² / (N − 1)
    chọn k theo số nguyên hoặc phương sai tích lũy q
    components ← k hàng đầu của Vt; cố định dấu từng hàng
    lưu μ, components, λ và tỉ lệ phương sai
transform(X):       return (X − μ) @ components.T
inverse_transform(Z): return Z @ components + μ
```

### LDA

Với `C` lớp, `m_c` là trung bình lớp `c`, `N_c` là số ảnh lớp đó và `m` là trung bình toàn bộ. Scatter trong lớp và giữa lớp là

\[
S_W=\sum_{c=1}^{C}\sum_{x_i\in c}(x_i-m_c)(x_i-m_c)^T,
\qquad
S_B=\sum_{c=1}^{C}N_c(m_c-m)(m_c-m)^T.
\]

LDA chọn hướng làm lớn tỉ số Fisher

\[
J(w)=\frac{w^TS_Bw}{w^TS_Ww}.
\]

Các hướng phân biệt là nghiệm của `S_B w = λ S_W w`, sắp theo trị riêng giảm dần. Với dữ liệu ảnh, `S_W` suy biến khi số đặc trưng lớn so với số mẫu. Fisherfaces xử lý bằng PCA trước: giữ nhiều nhất `N−C` thành phần, tính `S_W` và `S_B` trong tọa độ PCA, cộng ridge nhỏ theo tỉ lệ dữ liệu vào `S_W`, rồi giải generalized eigenproblem bằng `scipy.linalg.eigh`. Vì hạng của `S_B` không quá `C−1`, LDA có tối đa `C−1` thành phần.

`S_W`/`S_B` được lưu trong không gian PCA giảm chiều (`scatter_space_="pca_reduced"`); `components_` được chiếu ngược về D đặc trưng gốc để transform và vẽ Fisherfaces. Nếu đầu vào là histogram LBP, LDA vẫn chạy nhưng vector chiếu ngược không phải ảnh khuôn mặt để diễn giải trực quan.

**Pseudocode Fisherfaces**

```text
fit(X, y):
    μ ← mean(X); C ← số lớp
    P ← PCA(min(D, N − C)).fit(X).components
    Z ← (X − μ) @ P.T
    tính S_W và S_B từ các mẫu Z và nhãn y
    λ, W ← generalized_eigh(S_B, S_W + ridge·I)
    lấy tối đa C − 1 vector ứng với λ lớn nhất
    components ← W.T @ P; cố định dấu từng hàng
transform(X): return (X − μ) @ components.T
```

*Hỗ trợ AI cho mục này: diễn giải công thức PCA/LDA, gợi ý xử lý suy biến bằng PCA trước LDA và rà soát các kiểm tra trị riêng/không gian con.*

Trong thí nghiệm Olivetti, PCA giữ được 55.96% phương sai ở 10 chiều, 83.27% ở 50 chiều, 91.31% ở 100 chiều và 97.13% ở 200 chiều. Các ảnh trung bình, 16 Eigenfaces, 16 Fisherfaces, đường phương sai tích lũy và tái tạo `k=10/50/100` được lưu trong `outputs/`.

Trên 5 train fold (320 ảnh mỗi fold), chọn ngưỡng phương sai 90% cần 81–82 thành phần; ngưỡng 95% cần 132–134. Hình tái tạo dùng fold 0: PCA chỉ fit trên 320 ảnh train và tái tạo ảnh test bằng `k=10/50/100`. Với trị riêng mẫu `λ_j=σ_j²/(N_train−1)`, kiểm tra trên ảnh train cho

\[
\frac{1}{N_{train}}\sum_i\lVert x_i-\hat{x}_i\rVert_2^2
=\frac{N_{train}-1}{N_{train}}\sum_{j>k}\lambda_j,
\qquad \mathrm{MSE}_{pixel}=\frac{1}{D}\frac{N_{train}-1}{N_{train}}\sum_{j>k}\lambda_j.
\]

Nếu dùng trị riêng hiệp phương sai tổng thể `λ_j^(pop)=(N_train−1)λ_j/N_train`, sai số bình phương theo ảnh đúng bằng tổng các trị riêng bị bỏ `Σ_(j>k) λ_j^(pop)`. Sai khác lớn nhất giữa hai vế đo được qua mọi fold và `k=10/50/100` là `5.68×10⁻¹⁴`. Bảng fold-level lưu ở `outputs/pca_reconstruction_diagnostics.csv`.

![Eigenfaces](../outputs/pca_eigenfaces.png)

![Fisherfaces](../outputs/lda_fisherfaces.png)

## 5.3 k-NN và Softmax Regression

### Khoảng cách và k-NN

Với hai vector đặc trưng `a,b`, dùng Euclidean cho tọa độ PCA/LDA:

\[
d_E(a,b)=\sqrt{\sum_j(a_j-b_j)^2}.
\]

Khoảng cách cosine là

\[
d_C(a,b)=1-\frac{a^Tb}{\|a\|_2\|b\|_2},
\]

và khoảng cách chi-square cho histogram LBP đã chuẩn hóa là

\[
d_{\chi^2}(a,b)=\frac{1}{2}\sum_j\frac{(a_j-b_j)^2}{a_j+b_j+\epsilon}.
\]

Khoảng cách giữa hai tập vector được tính theo ma trận và theo khối chiều đặc trưng, không dùng vòng lặp Python trên từng cặp ảnh. k-NN lấy `k` lân cận gần nhất rồi bỏ phiếu đồng đều hoặc theo nghịch đảo khoảng cách. Khi bằng phiếu, implementation ưu tiên lớp có tổng khoảng cách nhỏ hơn; nếu vẫn hòa thì chọn nhãn nhỏ nhất theo thứ tự lớp đã sắp xếp. Quy tắc này xác định, nhưng có thể khác quy ước của scikit-learn ở ca hòa.

### Softmax Regression

Softmax chuẩn hóa score lớp `c` thành

\[
p_{ic}=\frac{\exp(x_i^Tw_c+b_c)}{\sum_{r=1}^{C}\exp(x_i^Tw_r+b_r)}.
\]

Để ổn định số học, trừ score lớn nhất trong mỗi hàng trước khi lấy hàm mũ. Hàm mất mát cross-entropy có L2 trên trọng số (không regularize bias) là

\[
L(W,b)=-\frac{1}{N}\sum_i\log p_{i,y_i}+\frac{\lambda}{2}\|W\|_F^2.
\]

Với `Y` là ma trận one-hot và `P` là xác suất dự đoán, gradient là

\[
\nabla_W L=\frac{X^T(P-Y)}{N}+\lambda W,
\qquad
\nabla_b L=\frac{1}{N}\sum_i(P_i-Y_i).
\]

Đặc trưng được z-score bằng trung bình/độ lệch chuẩn chỉ fit trên dữ liệu truyền vào `fit`; do đó khi dùng trong CV, scaler không rò rỉ thông tin test. Seed được cố định cho thứ tự mini-batch nếu có.

```text
khởi tạo W, b = 0; lưu mean/std từ X_train
lặp qua n_iter:
    chuẩn hóa batch từ thống kê train
    logits ← X @ W + b; trừ max theo hàng
    P ← softmax(logits)
    tính cross-entropy + L2 và gradient dW, db
    W ← W − lr·dW; b ← b − lr·db
    thêm loss vào loss_history_
```

*Hỗ trợ AI cho mục này: viết bản nháp công thức khoảng cách, gradient Softmax và đề xuất kiểm tra gradient bằng sai phân hữu hạn.*

## 6.1 Kết quả nhận dạng

Bảng báo cáo trung bình accuracy và F1 macro qua 5 fold; `±` là độ lệch chuẩn accuracy giữa các fold. Thời gian là trung bình giây trên mỗi fold, đo trên cùng máy và chỉ nên dùng để so sánh tương đối ở lần chạy này.

| Đặc trưng | Bộ phân lớp | Accuracy mean ± std | F1 macro | Train (s/fold) | Predict (s/fold) |
|---|---|---:|---:|---:|---:|
| LBP | Softmax | 0.9950 ± 0.0061 | 0.9947 | 1.3568 | 0.0341 |
| LBP | k-NN | 0.9800 ± 0.0100 | 0.9753 | 0.1410 | 1.0493 |
| LBP+PCA | Softmax | **0.9975 ± 0.0050** | **0.9973** | 0.3920 | 0.0335 |
| LBP+PCA | k-NN | 0.9650 ± 0.0146 | 0.9610 | 0.2792 | 0.0365 |
| LDA (PCA 100) | Softmax | 0.9600 ± 0.0094 | 0.9560 | 0.3390 | 0.0038 |
| LDA (PCA 100) | k-NN | 0.9675 ± 0.0127 | 0.9653 | 0.2727 | 0.0066 |
| PCA | Softmax | 0.9600 ± 0.0200 | 0.9560 | 0.3801 | 0.0037 |
| PCA | k-NN | 0.9175 ± 0.0257 | 0.9075 | 0.2826 | 0.0063 |

LBP+PCA + Softmax là cấu hình tốt nhất trên thiết lập này, với 399/400 dự đoán đúng trong confusion matrix gộp. Lỗi còn lại là ảnh người `s10` bị đoán thành `s8`. LBP giữ thông tin cấu trúc cục bộ theo vùng, còn PCA nén vector histogram trước khi phân lớp; trong kết quả này việc nén vừa giảm thời gian Softmax so với LBP trực tiếp, vừa cho accuracy nhỉnh hơn. LBP trực tiếp cũng rất tốt, nhưng dự đoán k-NN chậm hơn nhiều do so sánh histogram 2891 chiều. k-NN PCA cho kết quả khá tốt với `k=1`; khi số chiều đã thấp, dự đoán rất nhanh.

Kết quả ban đầu của LDA + 1-NN giảm mạnh khi PCA giữ đủ `N−C=280` chiều. Sweep riêng cho thấy giảm PCA tiền xử lý xuống 100 chiều đưa 1-NN lên 0.9675 ± 0.0127; cấu hình 8 luồng dùng chính PCA 100. Vì vậy nguyên nhân không phải LDA vốn không hợp với k-NN: khi gần như giữ toàn bộ hạng within-class, các hướng phương sai nhỏ/nhiễu làm láng giềng Euclidean thiếu ổn định. Giảm chiều trước LDA cải thiện rõ rệt trên cùng quy trình CV.

Kiểm tra scatter trên fold train đầu tiên làm rõ điều kiện số: ma trận `S_W` không regularize có condition number khoảng `5.05×10²` ở PCA 100, nhưng khoảng `1.07×10⁸` ở PCA 280 (trị riêng nhỏ nhất xấp xỉ `5.4×10⁻⁵`, lớn nhất `5.8×10³`). Vì vậy hướng có within-class variance rất nhỏ bị khuếch đại trong bài toán trị riêng tổng quát; ridge có mặt để ổn định nhưng không thay thế việc chọn dimension phù hợp.

![Confusion matrix tốt nhất](../outputs/confusion_best.png)

### Đối chiếu scikit-learn

PCA và LDA so không gian con bằng cosine giữa các cơ sở trực chuẩn hóa. Với LDA, hai thuật toán được fit trong cùng PCA `N−C` projection; so trực tiếp Fisherfaces có PCA trước với sklearn LDA chạy trên ảnh gốc sẽ là so sánh hai bài toán khác nhau.

| So sánh | Kết quả |
|---|---:|
| PCA top-10: cosine trung bình / nhỏ nhất | 1.000000 / 1.000000 |
| LDA top-10 cùng PCA projection: cosine trung bình / nhỏ nhất | 1.000000 / 0.999998 |
| k-NN, k=3 holdout: accuracy của mình / sklearn | 0.7375 / 0.6625 |
| k-NN, k=3: dự đoán trùng | 82.50% |
| k-NN, k=1 holdout: accuracy của mình / sklearn | 0.7500 / 0.7500 |
| k-NN, k=1: dự đoán trùng | 100.00% |
| Softmax / LogisticRegression holdout: accuracy của mình / sklearn | 0.8375 / 0.8375 |
| Softmax / LogisticRegression: dự đoán trùng | 93.75% |

Phép đối chiếu bộ phân lớp dùng cùng split phân tầng seed 0 và PCA 10 chiều. Với k=3, có 18/80 trường hợp hòa phiếu; cả 14 dự đoán khác nhau giữa hai cài đặt đều nằm trong nhóm hòa, không có khác biệt ngoài hòa phiếu. Cài đặt TV2 phá hòa bằng tổng khoảng cách nhỏ nhất; sklearn chọn theo thứ tự lớp nhỏ nhất. Với k=1, dự đoán trùng 100%. Softmax dùng `lr=0.5`, 1000 vòng lặp trong phép đối chiếu; sklearn LogisticRegression dùng đặc trưng được z-score trên train và `C=1/(N_train·l2)`. Hai mô hình đạt cùng accuracy trên holdout.

Ảnh kết quả bạn gửi có thêm holdout PCA→LDA→1-NN: PCA trước LDA 60/100/150/200/280 chiều lần lượt đạt 0.9625/0.9875/0.9875/0.9625/0.7375; sklearn LDA + 1-NN trên holdout đó đạt 0.725 so với 0.7375 của TV2 ở chiều 280. Đây là kết quả holdout được cung cấp riêng, không gộp vào bảng 5-fold bên trên. Trong lần chạy hiện tại trên Olivetti 64×64, sweep 5-fold cho các giá trị tương ứng là 0.9650/0.9675/0.9625/0.9575/0.5200; cần chạy lại cùng ảnh ORL 92×112 và cùng split trước khi dùng chung một bảng báo cáo.

### Rà soát rò rỉ và kết quả cao

Accuracy tốt nhất 99.75% cao nhưng dưới ngưỡng 99.9%. Pipeline tạo transformer mới trên mỗi fold; test bổ sung xác nhận transformer nhận đúng 64/80 mẫu train trong từng fold của fixture. LBP không học thống kê từ toàn tập; extractor biến đổi từng ảnh độc lập. Confusion matrix tổng có 400 dự đoán, tương ứng mọi ảnh xuất hiện đúng một lần ở test. Vì vậy kết quả không xuất phát từ việc PCA/LDA fit trên toàn bộ dữ liệu. Tuy nhiên, đây vẫn là bản Olivetti 64×64 và cần đối chiếu thêm trên ảnh ORL 92×112 trước khi kết luận cho bộ dữ liệu cuối của nhóm.

*Hỗ trợ AI cho mục này: tổng hợp bảng và confusion matrix từ kết quả chạy, rà soát fold split và giúp phân tích chênh lệch giữa các bộ phân lớp.*

## 6.2 Khảo sát số chiều và siêu tham số

Trong PCA, 5→50 chiều làm accuracy k-NN tăng từ 0.6300 lên 0.9175, sau đó gần bão hòa: 100 chiều đạt 0.9200 và 200 chiều vẫn 0.9200. Softmax đạt 0.9575 ở 50, 100 và 150 chiều; 200 chiều giảm nhẹ còn 0.9550. Điểm gối thực dụng nằm khoảng 30–50 chiều: tăng thêm thành phần vẫn giữ phương sai nhưng hầu như không tăng accuracy. Các hướng phương sai thấp có thể chứa nhiễu, nên thêm chiều không đảm bảo phân biệt tốt hơn.

| PCA dims | 5 | 10 | 20 | 30 | 50 | 75 | 100 | 150 | 200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| k-NN accuracy | .6300 | .8250 | .8875 | .9125 | .9175 | .9175 | .9200 | .9200 | .9200 |
| Softmax accuracy | .4100 | .7200 | .9025 | .9300 | .9575 | .9500 | .9575 | .9575 | .9550 |

### Thử bỏ PC1–PC3

Theo gợi ý trên slide, mình chạy thêm ablation giữ cùng số tọa độ `k`, so PC1…PCk với PC4…PC(k+3). PCA vẫn được fit riêng trên train của từng fold, không chuẩn hóa z-score pixel. Bỏ ba PC đầu không cải thiện nhất quán: ở `k=50`, k-NN gần như giữ nguyên còn Softmax giảm nhẹ; ở `k=100`, k-NN tăng 1 điểm phần trăm và Softmax giữ cùng accuracy trung bình.

| k | PC1…PCk: k-NN | PC4…PC(k+3): k-NN | PC1…PCk: Softmax | PC4…PC(k+3): Softmax |
|---:|---:|---:|---:|---:|
| 50 | 0.9175 ± 0.0257 | 0.9200 ± 0.0150 | 0.9600 ± 0.0200 | 0.9450 ± 0.0127 |
| 100 | 0.9200 ± 0.0292 | 0.9300 ± 0.0203 | 0.9575 ± 0.0061 | 0.9575 ± 0.0150 |

Để kiểm tra diễn giải “các PC đầu chủ yếu là độ sáng”, mình tính tương quan tuyệt đối giữa score của từng PC và độ sáng trung bình mỗi ảnh sau cân bằng histogram. Trung bình qua các fold: PC1 `0.057`, PC2 `0.361`, PC3 `0.523`. Trên pipeline này, số liệu không ủng hộ việc mặc định bỏ cả ba PC; giữ chúng làm lựa chọn mặc định và chỉ bỏ khi ablation trên dữ liệu mục tiêu cho thấy có lợi. Chi tiết ở `outputs/pca_component_ablation.csv` và `outputs/pca_brightness_correlation.csv`.

LDA chỉ có tối đa 39 chiều vì có 40 lớp. Với PCA tiền xử lý 100 chiều, k-NN tăng lên 0.9625 ở 24 chiều và đạt 0.9700 ở 30 chiều; Softmax đạt 0.9675 ở 30 chiều rồi dao động đến `C−1`. Sweep PCA trước LDA cho 1-NN đạt 0.9650 ± 0.0215 ở 60 chiều, cao nhất 0.9675 ± 0.0127 ở 100 chiều, rồi giảm nhẹ ở 150–200; giữ 280 chiều làm accuracy tụt còn 0.5200 ± 0.0839. Khuyến nghị PCA tiền xử lý 100 chiều, sau đó chọn khoảng 30 chiều LDA nếu ưu tiên giảm kích thước. Dù toán học cho phép tối đa `C−1`, accuracy không nhất thiết tăng đơn điệu đến chiều cuối.

| PCA trước LDA | 60 | 100 | 150 | 200 | 280 (`N−C`) |
|---|---:|---:|---:|---:|---:|
| 1-NN accuracy mean | .9650 | **.9675** | .9625 | .9575 | .5200 |
| 1-NN accuracy std | .0215 | **.0127** | .0237 | .0257 | .0839 |

![Sweep PCA](../outputs/dim_sweep_pca.png)

![Sweep số chiều LDA](../outputs/dim_sweep_lda.png)

![PCA tiền xử lý trước LDA](../outputs/lda_pre_pca_sweep.png)

Với PCA 50 chiều, k-NN đạt tốt nhất ở `k=1` (0.9175); accuracy giảm dần khi k tăng: `k=3` là 0.9000, `k=5` là 0.8675 và `k=11` là 0.7900. Trong sweep learning rate Softmax 250 vòng lặp, loss cuối giảm từ 2.4463 (`lr=0.01`) xuống 0.5721 (`0.05`), 0.2381 (`0.1`) và 0.1047 (`0.2`). Learning rate cao hơn hội tụ nhanh hơn trong dải khảo sát này; cần tiếp tục theo dõi loss và kiểm tra phân kỳ nếu mở rộng dải.

![Sweep k-NN](../outputs/knn_k_sweep.png)

![Learning rate Softmax](../outputs/softmax_learning_rates.png)

Dữ liệu CV được lưu ở `outputs/dim_sweep_results.csv`, sweep PCA trước LDA ở `outputs/lda_pre_pca_sweep.csv`; k-NN và loss được lưu ở `outputs/knn_k_sweep.csv`, `outputs/softmax_lr_sweep.csv`. File `outputs/tv2_embeddings_for_tv3.npz` chứa nhãn và các embedding PCA/LDA fit trên toàn bộ dữ liệu với cùng trục số chiều; LDA embedding dùng PCA tiền xử lý 100 chiều. TV3 có thể dùng file này cho phân cụm; đây là embedding exploratory toàn tập, không phải output train/test của CV.

*Hỗ trợ AI cho mục này: thiết kế sweep tái sử dụng reducer fit trong từng fold, xuất embedding cho TV3 và viết mã vẽ error bar.*

## Phần công việc của TV2

TV2 tự cài PCA/Eigenfaces, LDA/Fisherfaces, khoảng cách Euclidean/cosine/chi-square, k-NN và Softmax; tích hợp bốn luồng đặc trưng với hai bộ phân lớp qua 5-fold CV; kiểm tra rò rỉ; khảo sát số chiều và siêu tham số; đối chiếu sklearn; sinh hình, bảng và embedding cho TV3.

## Khai báo sử dụng AI

AI hỗ trợ giải thích và hiện thực hóa các công thức PCA/LDA và Softmax, đề xuất kiểm tra biên/gradient, xây dựng pipeline thí nghiệm tái lập và soạn bản nháp nội dung báo cáo/slide. Mã được kiểm thử và số liệu được chạy trên Olivetti; nhóm chịu trách nhiệm rà soát, xác nhận kết quả trên bộ dữ liệu chính thức và hoàn thiện báo cáo.
