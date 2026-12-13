# Báo cáo phần TV1: Dữ liệu, tiền xử lý và đặc trưng LBP

Người viết: Trần Ngọc Thông (TV1) · Cập nhật: 11/12/2026

Phần này gồm nháp phần LBP của mục 2, các mục 3, 5.1, nửa LBP của 6.2 và nửa che khuất của 6.4 trong báo cáo nhóm (xem [outline.md](outline.md)); Thiên (TV3) ghép vào bản cuối.
Mã nguồn: `src/preprocess.py`, `src/lbp.py`, `src/occlusion.py`, `experiments/lbp_experiments.py`, `experiments/alignment_experiment.py`, `experiments/lbp_make_figures.py`.

> **Lưu ý trước khi nộp**
> - Mọi số liệu LBP (Olivetti, Olivetti căn chỉnh, LFW, LFW căn chỉnh, thí nghiệm nhiễu căn chỉnh) đã chạy lại bằng `KNNClassifier` tự cài của TV2 (13/12). Accuracy và F1 trùng hoàn toàn với lượt chạy bằng 1-NN tạm trước đó; chỉ cột thời gian thay đổi. Bảng che khuất có thêm dòng PCA và LDA.
> - Demo webcam (`demo/webcam_demo.py`) đã gọi `preprocess.align_face` cho mọi khung hình, khớp với câu "demo webcam bật căn chỉnh" ở mục 3 và 6.2.3.
> - Khung mã và bản nháp này được soạn với sự hỗ trợ của trợ lý AI (Claude); cần ghi vào mục khai báo sử dụng AI.
> - Hình trong `figures/lbp/` sinh lại bằng `python experiments/lbp_make_figures.py`.

---

## 2. Khảo sát ngắn (nháp phần LBP)

> Nháp phần đặc trưng cục bộ của mục 2. Cả nhóm bổ sung đặc trưng học sâu (FaceNet/ArcFace) khi ghép.

Các phương pháp nhận dạng khuôn mặt cổ điển chia thành hai hướng. Hướng **toàn cục** coi cả ảnh là một vector và chiếu xuống không gian ít chiều: Eigenfaces dùng PCA [9], Fisherfaces dùng LDA để tối đa độ tách giữa các lớp [10]. Vì mỗi toạ độ sau khi chiếu phụ thuộc vào mọi điểm ảnh, các phương pháp này nhạy với thay đổi ánh sáng, lệch vị trí và che khuất cục bộ. Hướng **cục bộ** mô tả khuôn mặt bằng thống kê của các mẫu nhỏ quanh từng điểm ảnh, và LBP là đại diện tiêu biểu.

Với Eigenfaces, PCA trừ ảnh trung bình rồi giữ các hướng có phương sai lớn nhất; mỗi khuôn mặt được biểu diễn bằng các hệ số chiếu lên những eigenface này [9]. Cách học không cần nhãn danh tính, nhưng các biến thiên chiếu sáng hoặc căn chỉnh có thể chiếm phương sai lớn dù không giúp phân biệt người. Fisherfaces dùng nhãn để chọn hướng làm tăng độ phân tán giữa các danh tính so với độ phân tán trong cùng danh tính [10]. Vì ma trận phân tán trong lớp thường suy biến khi số pixel lớn hơn số ảnh, quy trình Fisherfaces giảm chiều bằng PCA trước LDA; số chiều phân biệt tối đa là số lớp trừ một. Hai phương pháp vẫn là phép chiếu toàn cục nên một thay đổi cục bộ như che mắt hoặc miệng có thể tác động đến nhiều hệ số.

LBP ra đời cho bài toán phân loại kết cấu. Ojala và cộng sự [1] đề xuất toán tử trên cửa sổ 3×3: so sánh 8 lân cận với điểm trung tâm để được một mã 8 bit, rồi mô tả vùng ảnh bằng histogram các mã và so khớp các phân phối này. Nghiên cứu sau [2] tổng quát hoá thành LBP tròn $(P, R)$ với $P$ điểm lấy mẫu trên đường tròn bán kính $R$ có nội suy, cho phép mô tả kết cấu ở nhiều thang. Bài báo này cũng đưa ra hai ý quan trọng: **mẫu đồng nhất** (uniform, tối đa 2 lần chuyển bit) chiếm phần lớn mã trên ảnh tự nhiên nên có thể gộp các mã còn lại vào một bin mà ít mất thông tin; và phép lấy **min theo xoay vòng bit** tạo đặc trưng bất biến với phép xoay. Vì chỉ dùng dấu của hiệu mức xám, mọi biến thể LBP bất biến với biến đổi độ sáng đơn điệu.

Ahonen và cộng sự [13], [3] là những người đầu tiên đưa LBP vào nhận dạng khuôn mặt. Ảnh mặt được chia thành lưới các vùng; mỗi vùng cho một histogram LBP uniform, và các histogram được nối thành một vector đặc trưng vừa mang thông tin kết cấu, vừa giữ thông tin vị trí. Hai ảnh được so bằng khoảng cách chi bình phương với bộ phân lớp láng giềng gần nhất. Phương pháp này đơn giản, không cần huấn luyện bộ trích đặc trưng, tính nhanh, và cho kết quả tốt hơn các phương pháp đối chứng trên tập FERET, nhất là khi điều kiện chụp thay đổi; nhờ đó nó trở thành một baseline phổ biến cho nhận dạng khuôn mặt trước giai đoạn học sâu.

Đồ án đi theo khung của Ahonen (histogram uniform theo lưới, chi bình phương, 1-NN) và mở rộng ở ba điểm: so sánh đủ bốn biến thể basic, uniform, ri, riu2 cùng nhiều cấu hình $(P, R)$ (mục 6.2); kết hợp LBP với PCA để giảm chiều (mục 6.1); và kiểm tra độ bền của LBP so với các đặc trưng toàn cục khi khuôn mặt bị che (mục 6.4) và trên ảnh ngoài đời của LFW [11] (mục 6.2.4).

---

## 3. Dữ liệu và tiền xử lý

Nhóm dùng tập Olivetti (bản 64×64 của ORL/AT&T): 400 ảnh của 40 người. Pipeline tiền xử lý gồm 3 bước, theo thứ tự:

1. **Chuyển xám** (mục 3.2).
2. **Căn chỉnh theo 2 mắt và chuẩn hoá kích thước** (mục 3.3): dò mắt, đưa 2 mắt về vị trí chuẩn bằng phép biến đổi đồng dạng.
3. **Cân bằng histogram** (mục 3.2).

Bước căn chỉnh được kiểm chứng bằng hai thí nghiệm (mục 6.2.3). Trên ảnh bị lệch vị trí và góc, căn chỉnh khôi phục accuracy của LBP từ 78,8% lên 93,5%. Trên Olivetti gốc, ảnh đã được căn giữa sẵn từ khi thu thập nên căn chỉnh không còn gì để sửa và làm giảm nhẹ accuracy (98,5% → 96,8%). Vì vậy các bảng kết quả trên Olivetti dùng chế độ tắt căn chỉnh (`align=False`), còn ảnh chụp tự do như demo webcam bật căn chỉnh.

### 3.1 Tập dữ liệu

| Thuộc tính | Giá trị |
| --- | --- |
| Nguồn | AT&T Laboratories Cambridge (ORL) [4], bản Olivetti của scikit-learn [7] |
| Số người × ảnh/người | 40 × 10 = 400 ảnh |
| Kích thước | 64×64, ảnh xám, giá trị chuẩn hoá về [0, 1] (bản gốc ORL: 92×112) |
| Biến đổi trong tập | ánh sáng, biểu cảm (mở/nhắm mắt, cười), có/không đeo kính, nghiêng đầu nhẹ |
| Chia tập | 5-fold phân tầng: mỗi fold 8 ảnh/người để huấn luyện, 2 ảnh/người để kiểm thử |

Olivetti được chọn thay cho ORL gốc vì mã tự tải tập này (`data.load_olivetti()`, khoảng 1,4 MB), nên người chấm chạy lại được ngay mà không cần tải tay. Ảnh đã được cắt sát và căn giữa: mắt của mọi ảnh nằm quanh 26% chiều cao, và khuôn mặt gần như lấp đầy khung.

![Ảnh mẫu: 1 ảnh của mỗi người trong 16 người đầu](figures/lbp/samples.png)

*Hình 3.1. Một ảnh của mỗi người trong 16 người đầu tiên.*

![10 ảnh của cùng một người](figures/lbp/one_person.png)

*Hình 3.2. 10 ảnh của cùng một người: thay đổi biểu cảm, hướng nhìn và góc nghiêng.*

![Ảnh trung bình, độ lệch chuẩn và phân bố độ sáng](figures/lbp/eda.png)

*Hình 3.3. Ảnh trung bình (mắt, mũi, miệng vẫn rõ nét cho thấy các ảnh đã được căn giữa), độ lệch chuẩn theo điểm ảnh (lớn nhất ở hai mép ảnh, nơi có nền và tóc, và ở lông mày, vùng mũi–miệng; nhỏ ở má và hốc mắt) và phân bố độ sáng trung bình mỗi ảnh (từ 0,38 đến 0,72, cho thấy điều kiện sáng khác nhau đáng kể).*

**Tập kiểm chứng phụ: LFW.** Olivetti chụp trong phòng, cùng nền, ánh sáng ổn định, nên kết luận rút ra có thể không giữ được trên ảnh thật. Nhóm dùng thêm LFW (Labeled Faces in the Wild) [11]: ảnh người nổi tiếng lấy từ báo chí, ánh sáng, góc mặt, biểu cảm và độ phân giải thay đổi tự nhiên. Mã tự tải bản *funneled* qua `data.load_lfw()` (khoảng 200 MB), giữ người có ít nhất 20 ảnh và lấy ngẫu nhiên tối đa 50 ảnh mỗi người (seed cố định) để các lớp không quá lệch: 62 người, 2 063 ảnh xám 62×47. Mọi bảng chính vẫn dùng Olivetti; LFW chỉ dùng ở mục 6.2.4.

![Ảnh mẫu LFW](figures/lbp/lfw_samples.png)

*Hình 3.4. LFW: 8 người đầu. Hàng trên ảnh gốc, hàng giữa sau cân bằng histogram, hàng dưới sau căn chỉnh theo 2 mắt.*

### 3.2 Chuyển xám và cân bằng histogram

Ảnh màu (nếu có, như ảnh webcam) được chuyển xám theo độ chói:

$$Y = 0.299R + 0.587G + 0.114B$$

Cân bằng histogram kéo giãn độ tương phản để giảm ảnh hưởng của ánh sáng [6]. Với ảnh $N$ điểm ảnh, lượng tử về $L = 256$ mức, $h(k)$ là số điểm ảnh có mức $k$:

$$\mathrm{cdf}(k) = \sum_{j \le k} h(j), \qquad T(k) = \frac{\mathrm{cdf}(k) - \mathrm{cdf}_{\min}}{N - \mathrm{cdf}_{\min}}$$

trong đó $\mathrm{cdf}_{\min}$ là giá trị cdf tại mức xám nhỏ nhất có xuất hiện. Hàm `equalize_hist` được tự cài bằng NumPy và cho kết quả lệch tối đa 1 mức xám so với `cv2.equalizeHist` (có test kiểm chứng).

![Ảnh và histogram trước, sau cân bằng](figures/lbp/equalize_hist.png)

*Hình 3.5. Ảnh tối nhất trong tập trước và sau cân bằng histogram: histogram được trải gần đều trên [0, 1].*

### 3.3 Căn chỉnh khuôn mặt theo 2 mắt

Căn chỉnh đưa 2 mắt của mọi ảnh về cùng một vị trí bằng một phép biến đổi đồng dạng (xoay, co giãn, tịnh tiến). Quy trình trong `align_dataset`:

1. Dò mắt bằng Haar cascade của OpenCV (Viola–Jones [5]) trong 60% phía trên khuôn mặt. Vùng tìm được phóng to tới bề rộng khoảng 200 px trước khi dò, vì cascade mắt kém với ảnh nhỏ.
2. Trong các ứng viên, chọn cặp cách nhau ngang ít nhất 20% bề rộng, lệch dọc không quá 15% chiều cao, có tổng diện tích lớn nhất.
3. Lấy vị trí mắt chuẩn là trung vị của tập dữ liệu: tâm 2 mắt $(c_x^*, c_y^*)$ và khoảng cách $d$. Như vậy căn chỉnh chỉ chỉnh nhỏ quanh vị trí điển hình, không kéo ảnh ra mép.
4. Loại cặp mắt bất thường: nghiêng quá 20°, khoảng cách lệch quá 25% so với $d$, hoặc tâm lệch quá 12% kích thước ảnh. Ảnh bị loại được giữ nguyên.
5. Biến đổi ảnh còn lại về vị trí chuẩn.

Với mắt trái $L = (x_L, y_L)$ và mắt phải $R = (x_R, y_R)$, ảnh ra rộng $W$, cao $H$:

$$\theta = \operatorname{atan2}(y_R - y_L,\ x_R - x_L), \qquad s = \frac{d \cdot W}{\lVert R - L \rVert}, \qquad c = \tfrac{1}{2}(L + R)$$

$$M = \begin{bmatrix} s\cos\theta & s\sin\theta & (1 - s\cos\theta)\,c_x - s\sin\theta\,c_y + (c_x^{*} W - c_x) \\ -s\sin\theta & s\cos\theta & s\sin\theta\,c_x + (1 - s\cos\theta)\,c_y + (c_y^{*} H - c_y) \end{bmatrix}$$

Ma trận $M$ do nhóm tự tính; OpenCV chỉ thực hiện `warpAffine` với nội suy song tuyến.

Kết quả trên Olivetti:

- Lần thử đầu (dò mặt rồi mới dò mắt, không phóng to): chỉ dò được mặt ở 2/400 ảnh vì ảnh đã cắt sát mặt, và mắt ở 267/400 ảnh.
- Sau khi phóng to vùng tìm: dò được mắt ở 400/400 ảnh. 380 ảnh được căn chỉnh, 20 ảnh bị loại ở bước 4 và giữ nguyên.
- Vị trí mắt chuẩn: $c^* = (0{,}49;\ 0{,}26)$, khoảng cách $d = 0{,}48$ bề rộng ảnh.

![Điểm mắt dò được](figures/lbp/eye_detection.png)

*Hình 3.6. Cặp mắt do Haar cascade dò được (dấu + đỏ) trên 8 người.*

![Ảnh trước và sau căn chỉnh](figures/lbp/alignment.png)

*Hình 3.7. Hàng trên: ảnh gốc; hàng dưới: sau căn chỉnh. Ảnh bị loại ở bước 4 ghi "giữ nguyên".*

Trên Olivetti gốc, thay đổi sau căn chỉnh rất nhỏ (Hình 3.7) vì mắt vốn đã gần vị trí chuẩn. Tác dụng của căn chỉnh thấy rõ khi ảnh bị lệch: Hình 6.2 cho thấy các ảnh bị xoay ±12° được đưa về thẳng, và mục 6.2.3 định lượng mức cải thiện.

---

## 5.1 Đặc trưng Local Binary Patterns (LBP)

LBP mô tả vân cục bộ của ảnh: mỗi điểm ảnh được mã hoá bằng cách so sánh với các lân cận, rồi khuôn mặt được biểu diễn bằng histogram các mã này trên từng ô của một lưới [3]. Nhóm tự cài 4 biến thể và LBP tròn $(P, R)$ bằng NumPy, không dùng thư viện LBP dựng sẵn.

### 5.1.1 LBP cơ bản

Với điểm trung tâm có mức xám $g_c$ và 8 lân cận $g_0, \dots, g_7$ trong cửa sổ 3×3 (đánh số theo chiều kim đồng hồ từ góc trên-trái) [1]:

$$\mathrm{LBP}(x_c, y_c) = \sum_{p=0}^{7} s(g_p - g_c)\, 2^{p}, \qquad s(z) = \begin{cases} 1 & z \ge 0 \\ 0 & z < 0 \end{cases}$$

Mã nhận giá trị 0–255. Vì chỉ dùng dấu của hiệu, LBP bất biến với mọi biến đổi độ sáng đơn điệu tăng (có test kiểm chứng). Cài đặt được vector hoá: với mỗi lân cận $p$, cắt ảnh dịch tương ứng và cộng dồn `(lân_cận >= tâm) << p` cho cả ảnh một lần, không lặp từng điểm ảnh.

### 5.1.2 Các biến thể

Độ đo đồng nhất $U$ đếm số lần chuyển 0↔1 khi đi vòng quanh $P$ bit [2]:

$$U = \sum_{p=0}^{P-1} \left| s(g_{p} - g_c) - s(g_{(p+1) \bmod P} - g_c) \right|$$

| Biến thể | Ánh xạ mã | Số bin (P = 8) | Số bin (P tổng quát) |
| --- | --- | --- | --- |
| basic | giữ nguyên mã | 256 | $2^P$ |
| uniform (u2) | mỗi mã có $U \le 2$ một bin riêng; mọi mã còn lại chung 1 bin | 59 | $P(P-1) + 3$ |
| rotation-invariant (ri) | min của mã qua mọi phép xoay vòng bit | 36 | (P = 16: 4116) |
| riu2 | mã có $U \le 2$ → số bit 1 (0…P); còn lại → $P + 1$ | 10 | $P + 2$ |

Mã uniform tương ứng với các cấu trúc cơ bản như cạnh, góc, điểm sáng/tối, và chiếm 86,9% số mã trên ảnh Olivetti sau cân bằng histogram (đo với cả (8, 1) và (8, 2)). Vì vậy u2 giảm số chiều 4 lần mà giữ gần đủ thông tin. Biến thể ri và riu2 bất biến với phép xoay ảnh 90° (có test kiểm chứng), nhưng mất thông tin về hướng của cạnh.

![Ảnh mã LBP của các biến thể](figures/lbp/lbp_maps.png)

*Hình 5.1. Ảnh sau tiền xử lý và ảnh mã của các biến thể. Ảnh mã ri, riu2 làm nổi cạnh nhưng không phân biệt hướng; (8, 3) cho cấu trúc ở thang lớn hơn.*

### 5.1.3 LBP tròn (P, R)

LBP tròn lấy $P$ điểm cách đều trên đường tròn bán kính $R$ quanh tâm [2]. Điểm thứ $p$ nằm ở góc $\theta_p$, bắt đầu từ góc trên-trái và đi theo chiều kim đồng hồ để cùng thứ tự với LBP cơ bản:

$$\theta_p = \frac{3\pi}{4} - \frac{2\pi p}{P}, \qquad (y_p, x_p) = \left(y_c - R\sin\theta_p,\ x_c + R\cos\theta_p\right)$$

Điểm không trùng lưới được lấy giá trị bằng nội suy song tuyến từ 4 điểm ảnh gần nhất. Với $P = 8, R = 1$, bốn điểm trên trục trùng lưới nên 4 bit tương ứng khớp hoàn toàn với LBP cơ bản (có test kiểm chứng). Cài đặt hỗ trợ $P \le 16$ vì bảng tra có $2^P$ phần tử.

### 5.1.4 Histogram theo lưới ô

Ảnh mã được chia thành lưới $g \times g$ ô gần đều nhau. Mỗi ô cho một histogram $B$ bin, chuẩn hoá L1 (tổng bằng 1); vector đặc trưng là các histogram nối lại, dài $g^2 \times B$. Ví dụ uniform với lưới 7×7 cho vector 49 × 59 = 2891 chiều. Chia lưới giữ được thông tin vị trí: histogram vùng mắt và vùng miệng được so riêng [3].

![Lưới 7×7 và vector đặc trưng](figures/lbp/lbp_grid_histogram.png)

*Hình 5.2. Ảnh mã uniform chia lưới 7×7 và vector đặc trưng 2891 chiều tạo từ 49 histogram nối lại.*

Hai vector histogram được so bằng khoảng cách chi bình phương (chi2), phù hợp với dữ liệu dạng histogram hơn khoảng cách Euclid:

$$\chi^2(a, b) = \sum_{i} \frac{(a_i - b_i)^2}{a_i + b_i}$$

### 5.1.5 Pseudocode

```
THUẬT TOÁN LBPExtractor(X, method, grid = (g, g), P, R)
  lut ← BẢNG_TRA(method, P)              // tính một lần, có cache
  với mỗi ảnh I trong X:
      nếu P = 8 và R = 1:  C ← LBP_CƠ_BẢN(I)       // vector hoá 8 phép so sánh
      ngược lại:            C ← LBP_TRÒN(I, P, R)   // nội suy song tuyến
      C ← lut[C]                                       // basic: bỏ qua bước này
      F ← []
      với mỗi ô (i, j) của lưới g × g trên C:
          h ← bincount(ô, số_bin)
          F ← F nối (h / tổng(h))
      thêm F vào kết quả
  trả về ma trận N × (g² · số_bin)
```

---

## 6.2 Khảo sát đặc trưng LBP

LBP uniform với lưới 5×5 đạt 98,5% accuracy, bằng LBP basic nhưng chỉ cần 1 475 chiều thay vì 6 400. LBP tròn với bán kính lớn hơn tăng thêm lên 99,2%. Căn chỉnh theo 2 mắt khôi phục 15 điểm accuracy trên ảnh bị lệch, nhưng giảm 1–2 điểm trên Olivetti gốc vốn đã căn giữa. Mọi số liệu: 5-fold CV phân tầng, 1-NN khoảng cách chi2 [8], cân bằng histogram; trung bình ± độ lệch chuẩn qua 5 fold.

### 6.2.1 Biến thể và kích thước lưới

![Accuracy theo kích thước lưới cho 4 biến thể](figures/lbp/lbp_variant_grid.png)

*Hình 6.1. Accuracy theo kích thước lưới ô cho 4 biến thể LBP (Olivetti, không căn chỉnh). Số liệu: `outputs/lbp/lbp_variant_grid.csv`.*

Basic và uniform gần như trùng nhau ở mọi cỡ lưới, nên uniform là lựa chọn mặc định: nhỏ hơn 4 lần và dự đoán nhanh hơn khoảng 5 lần (0,12 s so với 0,62 s mỗi fold ở lưới 5×5). Cả hai giảm nhẹ khi lưới mịn hơn 7×7, vì mỗi ô trên ảnh 64×64 chỉ còn khoảng 6×6 điểm ảnh và histogram trở nên thưa. Ngược lại, ri và riu2 kém ở lưới thô (85,0% và 86,8% ở lưới 3×3) vì đã bỏ thông tin hướng của cạnh; lưới mịn bù lại một phần bằng thông tin vị trí, đưa riu2 lên 97,8% ở lưới 10×10 với chỉ 1 000 chiều.

### 6.2.2 Bán kính LBP tròn (P, R)

Biến thể basic, lưới 5×5:

| (P, R) | Accuracy | F1 macro |
| --- | --- | --- |
| (8, 1) | 98,5% ± 0,9 | 0,984 |
| (8, 2) | 98,8% ± 1,1 | 0,985 |
| (12, 2) | 98,8% ± 0,8 | 0,987 |
| (16, 2) | 98,8% ± 1,1 | 0,987 |
| (8, 3) | **99,2% ± 0,6** | **0,992** |

Tăng bán kính giúp nhiều hơn tăng số điểm lấy mẫu: $R$ lớn hơn bắt được cấu trúc ở thang lớn hơn (mắt, mũi), ít nhạy với nhiễu điểm ảnh. Mức tăng 0,7 điểm nằm trong độ lệch chuẩn giữa các fold, nên chỉ coi là xu hướng.

### 6.2.3 Ảnh hưởng của căn chỉnh

Căn chỉnh được đánh giá trong hai tình huống: ảnh đã căn giữa sẵn (Olivetti gốc) và ảnh bị lệch vị trí, góc như khi chụp tự do.

**(a) Ảnh bị lệch.** Mỗi ảnh Olivetti được biến đổi ngẫu nhiên (seed cố định): xoay đều trong ±12°, co giãn trong ±10%, dịch trong ±6% kích thước ảnh; viền điền bằng giá trị mép. Sau đó so sánh 3 điều kiện với cùng cách chia 5-fold: ảnh gốc, ảnh lệch không căn chỉnh, ảnh lệch có căn chỉnh (`experiments/alignment_experiment.py`).

| Đặc trưng | Gốc | Lệch | Lệch + căn chỉnh |
| --- | --- | --- | --- |
| LBP uniform 5×5, 1-NN chi2 | 98,5% ± 1,2 | 78,8% ± 2,1 | **93,5% ± 2,8** |
| Pixel thô, 1-NN Euclid | 92,0% ± 2,4 | 49,0% ± 4,1 | **82,3% ± 3,8** |

![Ảnh lệch và sau căn chỉnh](figures/lbp/alignment_perturbed_examples.png)

*Hình 6.2. Sáu ảnh bị xoay nhiều nhất: hàng trên ảnh gốc, hàng giữa sau khi làm lệch, hàng dưới sau căn chỉnh.*

![Accuracy theo điều kiện căn chỉnh](figures/lbp/alignment_perturbed.png)

*Hình 6.3. Accuracy trên ảnh gốc, ảnh lệch và ảnh lệch đã căn chỉnh. Số liệu: `outputs/lbp/alignment_perturbed.csv`.*

Làm lệch ảnh làm LBP mất gần 20 điểm và pixel thô mất 43 điểm, vì cả hai đều so sánh theo vị trí: LBP so histogram từng ô của lưới, pixel so từng điểm ảnh. Khi mặt bị xoay hay dịch, mắt và miệng rơi sang ô khác. Căn chỉnh dò được mắt ở 400/400 ảnh lệch, đưa 364 ảnh về vị trí chuẩn (36 ảnh bị loại ở bước kiểm tra và giữ nguyên), và khôi phục 14,7 điểm cho LBP, 33,3 điểm cho pixel thô. Phần còn thiếu so với ảnh gốc đến từ 36 ảnh không căn chỉnh được, sai số dò mắt, và vùng viền bị điền sau khi biến đổi.

**(b) Olivetti gốc.**

| Cấu hình | Không căn chỉnh | Có căn chỉnh |
| --- | --- | --- |
| LBP basic, lưới tốt nhất | 98,5% (5×5) | 96,7% (4×4) |
| LBP uniform, lưới tốt nhất | 98,5% (5×5) | 96,8% (6×6) |
| LBP tròn tốt nhất | 99,2% (8, 3) | 98,2% (8, 3) |
| Pixel thô, 1-NN Euclid | 92,0% | 89,7% |

Trên Olivetti gốc, căn chỉnh làm giảm accuracy ở mọi cấu hình. Ba nguyên nhân: Olivetti đã được căn giữa sẵn nên không còn nhiều sai lệch để sửa; điểm mắt do Haar cascade dò trên ảnh 64×64 lệch vài điểm ảnh, nhất là với người đeo kính, nên phép biến đổi thêm sai lệch thay vì bớt; và nội suy làm ảnh mờ nhẹ, mất bớt chi tiết vân mà LBP dựa vào.

**Kết luận.** Căn chỉnh là bước cần thiết khi vị trí, góc mặt thay đổi (ảnh chụp tự do, webcam) và được bật trong các trường hợp đó. Với tập đã căn giữa sẵn như Olivetti, nó không đem lại lợi ích nên các bảng kết quả chính dùng chế độ tắt căn chỉnh.

### 6.2.4 Kiểm chứng trên ảnh ngoài đời (LFW)

Các thí nghiệm của mục 6.2 và 6.4 được chạy lại trên LFW (62 người, 2 063 ảnh; cấu hình rút gọn `--quick`: lưới 4×4, 7×7, 10×10). Mức đoán ngẫu nhiên là 1/62 ≈ 1,6%.

| Cấu hình (1-NN) | Olivetti | LFW, không căn chỉnh | LFW, có căn chỉnh |
| --- | --- | --- | --- |
| LBP uniform, lưới tốt nhất | 98,5% (5×5) | 64,4% (10×10) | 61,2% (10×10) |
| LBP basic, lưới tốt nhất | 98,5% (5×5) | 64,2% (7×7) | 60,4% (10×10) |
| LBP riu2, lưới 10×10 | 97,8% | 48,0% | 47,7% |
| LBP tròn uniform (8, 2), lưới 10×10 | – | **65,4%** | **65,6%** |
| Pixel thô, Euclid | 92,0% | 34,6% | 33,3% |
| PCA 50 chiều (Eigenfaces), Euclid | 91,8% | 30,1% | 30,0% |
| LDA (PCA 100 chiều trước), Euclid | 96,8% | 46,8% | 50,4% |

![Accuracy theo lưới ô trên LFW](figures/lbp/lfw_variant_grid.png)

*Hình 6.4. LFW: accuracy theo kích thước lưới cho 4 biến thể LBP (không căn chỉnh). Số liệu: `outputs/lbp_lfw/lbp_variant_grid.csv`.*

Bốn nhận xét:

1. **Bài toán khó hơn nhiều, nhưng LBP giữ khoảng cách lớn với các đặc trưng toàn cục.** Trên Olivetti LBP hơn pixel 6,5 điểm; trên LFW hơn 30 điểm (64,4% so với 34,6%). Histogram cục bộ ít nhạy với ánh sáng và lệch vị trí nhỏ hơn hẳn so sánh từng điểm ảnh. PCA 50 chiều còn kém pixel thô (30,1%), vì các thành phần phương sai lớn nhất trên ảnh ngoài đời chủ yếu mã hóa ánh sáng và tư thế chứ không phải danh tính. LDA tốt nhất trong nhóm toàn cục (46,8%, lên 50,4% khi căn chỉnh) nhưng vẫn kém LBP khoảng 15 điểm, trong khi trên Olivetti hai phương pháp chỉ cách nhau 1,7 điểm.
2. **Uniform vẫn tương đương basic** với số chiều nhỏ hơn 4 lần; **ri và riu2 kém hẳn** (dưới 50%). Bỏ thông tin hướng cạnh gây hại nhiều hơn trên ảnh thật, nơi các khuôn mặt khác nhau ở chi tiết nhỏ.
3. **Lưới mịn hơn có lợi** (10×10 tốt nhất, khác với 5×5 ở Olivetti) và **bán kính lớn vẫn giúp**: (8, 2) tăng 1 điểm so với (8, 1).
4. **Căn chỉnh vẫn không giúp**, vì bản funneled của LFW đã được căn chỉnh sẵn bằng phương pháp *congealing* [12]. Haar cascade dò được mắt ở 1 976/2 063 ảnh nhưng 541 ảnh bị loại ở bước kiểm tra (nhiều hơn hẳn Olivetti do mặt nghiêng, kính râm, tóc che), và với ảnh đã thẳng sẵn thì phép biến đổi chỉ thêm nhiễu. Riêng LBP tròn (8, 2) gần như không đổi (65,4% → 65,6%), cho thấy bán kính lớn bù được sai lệch nhỏ do căn chỉnh. Kết quả này khớp với mục 6.2.3: căn chỉnh chỉ có ích khi ảnh đầu vào chưa được căn, như ảnh webcam.

**Che khuất trên LFW.** Cùng thiết kế như mục 6.4:

| Đặc trưng | Sạch | Kính đen | Khẩu trang | Khối nhiễu 20% |
| --- | --- | --- | --- | --- |
| LBP uniform 10×10, chi2 | 64,4% | 61,6% | 61,1% | 56,2% |
| Pixel thô, Euclid | 34,6% | 23,1% | 12,0% | 31,3% |
| PCA 50 chiều, Euclid | 30,1% | 20,3% | 8,3% | 25,8% |
| LDA (PCA 100 chiều trước), Euclid | 46,8% | 26,4% | 24,7% | 33,2% |

![Che khuất trên LFW](figures/lbp/lfw_occlusion.png)

*Hình 6.5. LFW: accuracy khi kiểm thử trên ảnh bị che. Số liệu: `outputs/lbp_lfw/occlusion.csv`.*

LBP mất 3–8 điểm, pixel thô mất tới 2/3 accuracy khi đeo khẩu trang (34,6% → 12,0%), PCA chỉ còn 8,3% và LDA mất gần một nửa (46,8% → 24,7–26,4% với kính và khẩu trang). Kết luận về độ bền với che khuất ở mục 6.4 giữ nguyên trên ảnh thật.

---

## 6.4 Độ bền với che khuất (nâng cao)

LBP gần như không bị ảnh hưởng khi khuôn mặt bị che: accuracy chỉ giảm tối đa 1,3 điểm. Các đặc trưng toàn cục thì sụp mạnh khi đeo khẩu trang: pixel thô mất 44 điểm, PCA mất 52 điểm và LDA mất 58 điểm.

### 6.4.1 Thiết kế thí nghiệm

Mô hình được huấn luyện trên ảnh sạch và kiểm thử trên ảnh bị che, cùng cách chia 5-fold như mục 6.2. Ba kiểu che khuất được giả lập trong `src/occlusion.py`:

| Kiểu | Cách tạo | Diện tích bị che |
| --- | --- | --- |
| Kính đen | 2 tròng chữ nhật màu tối đặt tại vị trí mắt + gọng nối | khoảng 10% |
| Khẩu trang | vùng sáng hình thang từ dưới mũi (mắt + 0,30 chiều cao) tới cằm | khoảng 30% |
| Khối nhiễu | hình vuông nhiễu đều, vị trí ngẫu nhiên (seed cố định) | 20% |

Vị trí kính và khẩu trang được đặt theo vị trí mắt điển hình mà Haar cascade dò được trên tập dữ liệu (mục 3.3), không đặt cố định: ở lần chạy đầu, kính đặt ở 40% chiều cao đã rơi vào mũi thay vì mắt.

![Ảnh minh hoạ các kiểu che khuất](figures/lbp/occlusion_examples.png)

*Hình 6.6. Hai người ở dạng sạch và với 3 kiểu che khuất.*

### 6.4.2 Kết quả

| Đặc trưng | Sạch | Kính đen | Khẩu trang | Khối nhiễu 20% |
| --- | --- | --- | --- | --- |
| LBP basic 5×5, 1-NN chi2 | 98,5% | 98,3% | 98,0% | 97,3% |
| Pixel thô, 1-NN Euclid | 92,0% | 82,3% | 48,0% | 90,3% |
| PCA 50 chiều (Eigenfaces), 1-NN Euclid | 91,8% | 81,0% | 39,5% | 89,0% |
| LDA (PCA 100 chiều trước), 1-NN Euclid | 96,8% | 74,3% | 38,5% | 89,3% |

![Accuracy khi kiểm thử trên ảnh bị che](figures/lbp/occlusion.png)

*Hình 6.7. Accuracy khi huấn luyện trên ảnh sạch, kiểm thử trên ảnh bị che. Số liệu: `outputs/lbp/occlusion.csv`.*

LBP bền vì đặc trưng là histogram cục bộ theo từng ô: vùng bị che chỉ làm lệch histogram của vài ô, và độ lệch này gần như như nhau với mọi ảnh huấn luyện, nên không đổi thứ tự láng giềng gần nhất. Các ô không bị che vẫn quyết định kết quả. Pixel thô thì so toàn ảnh bằng khoảng cách Euclid: khẩu trang sáng phủ 30% ảnh tạo ra một sai khác lớn át hẳn khác biệt giữa các người, nên accuracy rơi xuống 48,0%. Kính đen nhỏ hơn nhưng che đúng vùng mắt giàu thông tin, kéo pixel thô xuống 82,3%.

PCA và LDA (cài đặt ở mục 5.2, cùng cấu hình với mục 6.1) còn kém bền hơn pixel thô khi đeo khẩu trang: 39,5% và 38,5%. Eigenfaces [9] và Fisherfaces [10] đều là phép chiếu tuyến tính toàn cục: mỗi toạ độ là tổ hợp của mọi điểm ảnh, nên một vùng bị che lớn làm lệch mọi toạ độ cùng lúc, thay vì chỉ vài ô như LBP. LDA sụp mạnh nhất dù tốt nhất trên ảnh sạch (96,8%). Các hướng Fisher được chọn để tách người trên ảnh sạch, nên dựa nhiều vào những chi tiết nhỏ ở vùng mắt và miệng; khi đúng các vùng này bị che, các hướng đó mất tác dụng (kính đen kéo LDA xuống 74,3%, thấp hơn cả pixel thô). Ngược lại, với khối nhiễu ở vị trí ngẫu nhiên, cả ba đặc trưng toàn cục chỉ giảm 1,7–7,5 điểm, vì khối thường rơi vào vùng ít thông tin hơn.

### 6.4.3 Demo nhận dạng trực tiếp qua webcam

> Nháp: thay số trong bảng bằng số chạy trên ảnh của nhóm khi đã chụp đủ, thêm ảnh chụp màn hình demo.

Demo (`demo/webcam_demo.py`) nhận dạng các thành viên trước camera theo đúng luồng ở mục 3: Haar cascade tìm mọi khuôn mặt trong khung hình, cắt vùng mặt có lề, căn chỉnh theo hai mắt (`align_face`), cân bằng histogram, trích LBP uniform lưới 7×7 trên ảnh 64×64 rồi phân lớp 1-NN với khoảng cách chi bình phương. Căn chỉnh luôn được bật vì khuôn mặt trong khung webcam lệch vị trí và góc nhiều hơn hẳn ảnh Olivetti. Để kết quả không nhấp nháy giữa các khung hình, nhãn của khuôn mặt chính được bỏ phiếu trên 5 khung gần nhất.

Khác với thí nghiệm ở mục 6.1–6.2, trước camera có thể là một người **chưa đăng ký**, nên demo phải biết từ chối. Khuôn mặt được gán *Unknown* khi khoảng cách tới láng giềng gần nhất vượt ngưỡng $t$. Ngưỡng được hiệu chỉnh chỉ trên tập huấn luyện bằng leave-one-out: với mỗi ảnh huấn luyện, lấy khoảng cách tới ảnh gần nhất cùng người (genuine) và tới ảnh gần nhất của người khác (đóng vai người lạ), rồi chọn $t$ làm nhỏ nhất tổng tỉ lệ genuine bị từ chối và tỉ lệ người khác bị chấp nhận. Có thể nhân $t$ với một hệ số để nghiêng về phía ít báo nhầm hoặc ít từ chối nhầm.

Đánh giá trên Olivetti theo kịch bản của demo: mỗi lần chọn ngẫu nhiên 30 người làm người đã đăng ký (5 ảnh huấn luyện mỗi người, 5 ảnh kiểm thử) và 10 người còn lại làm người lạ (mọi ảnh dùng để kiểm thử), lặp 10 lần. Ảnh Olivetti đã được cắt sẵn nên không căn chỉnh lại (mục 6.2.3).

| Hệ số ngưỡng | Nhận đúng người đã đăng ký | Người đã đăng ký bị báo Unknown | Người lạ bị nhận nhầm |
| --- | --- | --- | --- |
| 0,9 | 71,7% | 28,3% | 0,0% |
| 1,0 (tự hiệu chỉnh) | 86,0% | 13,5% | 5,4% |
| 1,1 | 94,1% | 4,3% | 37,1% |
| 1,2 | 96,8% | 0,9% | 78,0% |

Nếu bỏ ngưỡng và luôn chọn người gần nhất, accuracy trên người đã đăng ký là 97,5%. Bảng cho thấy cái giá của việc phải từ chối người lạ: với 5 ảnh mỗi người, khoảng cách giữa hai ảnh của cùng một người và giữa hai người khác nhau chồng lấn đáng kể, nên mọi ngưỡng đều đánh đổi giữa hai loại lỗi. Ngưỡng tự hiệu chỉnh cân bằng tương đối tốt (5,4% người lạ lọt qua, 13,5% người quen bị từ chối). Trong demo, hệ số 1,0–1,1 phù hợp; chụp nhiều ảnh hơn cho mỗi người, ở nhiều góc và điều kiện sáng, sẽ thu hẹp vùng chồng lấn. Lệnh tái tạo: `python demo/webcam_demo.py --evaluate --data olivetti --threshold-scale 1.0`.

Cùng kịch bản, so sánh bốn đặc trưng ở ngưỡng tự hiệu chỉnh (`--feature lbp|pca|lda|lbp+pca`):

| Đặc trưng | Chọn đúng người gần nhất (bỏ ngưỡng) | Nhận đúng người đã đăng ký | Người đã đăng ký bị báo Unknown | Người lạ bị nhận nhầm |
| --- | --- | --- | --- | --- |
| LBP uniform 7×7, chi2 | **97,5%** | **86,0%** | **13,5%** | **5,4%** |
| PCA 50, Euclid | 87,4% | 71,1% | 25,2% | 17,5% |
| LDA (PCA 54 chiều trước), Euclid | 93,7% | 78,5% | 19,9% | 16,4% |
| LBP + PCA 100, Euclid | 95,0% | 84,8% | 14,5% | 32,5% |

LBP vừa chọn đúng người nhiều nhất vừa tách người lạ tốt nhất, nên được dùng mặc định trong demo. Với PCA và LDA, ngưỡng không thể hiệu chỉnh bằng leave-one-out như LBP: phép chiếu học từ chính tập huấn luyện nên các ảnh huấn luyện cùng người nằm sát nhau hơn hẳn một ảnh mới, nhất là với LDA. Ngưỡng tính theo cách đó quá nhỏ, khiến 88% người đã đăng ký bị báo Unknown. Demo vì vậy hiệu chỉnh theo k fold: học phép chiếu trên k−1 fold, đo khoảng cách của fold còn lại. Hai chi tiết là cần thiết để ngưỡng chuyển được sang mô hình học trên toàn bộ dữ liệu. Thứ nhất, khoảng cách được chia cho độ trải của tập huấn luyện, vì thang tọa độ LDA phụ thuộc số ảnh (ma trận phân tán trong lớp là một tổng). Thứ hai, số chiều PCA trước LDA được giữ cố định ở mức không quá nửa $N - C$ của fold nhỏ nhất: nếu sát $N - C$ thì ma trận phân tán trong lớp gần suy biến và LDA kéo giãn mạnh, cùng hiện tượng làm Fisherfaces với PCA N − C chiều chỉ đạt 52% trong khảo sát PCA trước LDA ở mục 6.2.

---

## Tài liệu tham khảo (phần TV1)

Đã đối chiếu với DBLP, IEEE Xplore, Springer, JMLR và trang của tác giả (11/12/2026).

1. T. Ojala, M. Pietikäinen, D. Harwood. A comparative study of texture measures with classification based on featured distributions. *Pattern Recognition*, 29(1):51–59, 1996. doi:10.1016/0031-3203(95)00067-4
2. T. Ojala, M. Pietikäinen, T. Mäenpää. Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 24(7):971–987, 2002. doi:10.1109/TPAMI.2002.1017623
3. T. Ahonen, A. Hadid, M. Pietikäinen. Face description with local binary patterns: Application to face recognition. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 28(12):2037–2041, 2006. doi:10.1109/TPAMI.2006.244
4. F. Samaria, A. Harter. Parameterisation of a stochastic model for human face identification. *Proc. 2nd IEEE Workshop on Applications of Computer Vision*, Sarasota, FL, pp. 138–142, 1994. doi:10.1109/ACV.1994.341300 (tập ORL/AT&T)
5. P. Viola, M. Jones. Rapid object detection using a boosted cascade of simple features. *Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, vol. 1, pp. I-511–I-518, 2001. (Haar cascade dùng để dò mắt)
6. R. C. Gonzalez, R. E. Woods. *Digital Image Processing*, 4th ed. Pearson, 2018. ISBN 978-0-13-335672-4. (cân bằng histogram)
7. F. Pedregosa và cộng sự. Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12:2825–2830, 2011. (tải Olivetti và LFW, đối chiếu kết quả)
8. C. M. Bishop. *Pattern Recognition and Machine Learning*. Springer, 2006. (giáo trình chính của môn; k-NN mục 2.5.2, kiểm định chéo mục 1.3, PCA chương 12)
9. M. Turk, A. Pentland. Eigenfaces for recognition. *Journal of Cognitive Neuroscience*, 3(1):71–86, 1991. doi:10.1162/jocn.1991.3.1.71
10. P. N. Belhumeur, J. P. Hespanha, D. J. Kriegman. Eigenfaces vs. Fisherfaces: Recognition using class specific linear projection. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 19(7):711–720, 1997. doi:10.1109/34.598228
11. G. B. Huang, M. Ramesh, T. Berg, E. Learned-Miller. Labeled Faces in the Wild: A database for studying face recognition in unconstrained environments. Technical Report 07-49, University of Massachusetts, Amherst, October 2007.
12. G. B. Huang, V. Jain, E. Learned-Miller. Unsupervised joint alignment of complex images. *Proc. IEEE International Conference on Computer Vision (ICCV)*, pp. 1–8, 2007. doi:10.1109/ICCV.2007.4408858 (bản funneled của LFW)
13. T. Ahonen, A. Hadid, M. Pietikäinen. Face recognition with local binary patterns. *Proc. European Conference on Computer Vision (ECCV)*, LNCS 3021, pp. 469–481, Springer, 2004. doi:10.1007/978-3-540-24670-1_36
