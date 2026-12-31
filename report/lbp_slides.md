# Slide TV1 — Dữ liệu, tiền xử lý, LBP, độ bền và demo

Sáu slide (slide đầu giới thiệu chung cả nhóm), nói khoảng 4 phút, còn lại khoảng 1 phút chiếu demo. Gạch đầu dòng là chữ đặt trên slide; phần **Nói** là lời thuyết trình, không đưa lên slide.
Đường dẫn hình tính từ thư mục `report/`.

## Slide 1 — Bài toán và hệ thống (khoảng 25 giây)

| Bước | Phương pháp | Trình bày |
| --- | --- | --- |
| Tiền xử lý | Căn chỉnh, LBP | Thông |
| Giảm chiều | PCA, LDA | Tuấn |
| Phân lớp | k-NN, Softmax | Tuấn |
| Phân cụm | K-Means, GMM | Thiên |

- **Nhận dạng:** ảnh này là ai? (có nhãn)
- **Phân cụm:** những ảnh nào là cùng một người? (không nhãn)
- Câu hỏi chính: đặc trưng cục bộ (LBP) hay toàn cục (PCA, LDA) tốt hơn, và khi nào?
- Mọi thuật toán chính đều tự cài đặt
- Thêm: ảnh bị che, ảnh ngoài đời và demo webcam

**Nói:** Đồ án trả lời hai câu hỏi: ảnh này là ai, và những ảnh nào là cùng một người. Nhóm em so sánh hai họ đặc trưng trên cả hai bài toán: LBP mô tả từng vùng nhỏ của khuôn mặt, còn PCA và LDA mô tả cả khuôn mặt một lần. Các thuật toán chính đều tự cài đặt. Em trình bày dữ liệu, LBP và demo, sau đó Tuấn nói về PCA, LDA và nhận dạng, cuối cùng Thiên nói về phân cụm.

## Slide 2 — Dữ liệu và tiền xử lý (khoảng 40 giây)

- Olivetti (tập chính): 400 ảnh, 40 người, 64×64
- LFW (kiểm chứng phụ): 2 063 ảnh, 62 người, ảnh ngoài đời
- Tiền xử lý: chuyển xám → căn chỉnh theo hai mắt → cân bằng histogram
- Làm lệch ảnh Olivetti rồi căn chỉnh lại: LBP 78,8% → **93,5%**

**Hình:** `figures/lbp/alignment_perturbed_examples.png` (hình chính), `figures/lbp/samples.png` (nhỏ).

**Nói:** Nhóm em dùng hai tập dữ liệu. Olivetti là tập chính, ảnh sạch và đã căn giữa. LFW là ảnh ngoài đời, dùng để xem kết luận có còn đúng không. Bước đáng chú ý nhất của tiền xử lý là căn chỉnh: em dò hai mắt, rồi xoay, co giãn và dịch ảnh để mắt luôn nằm cùng một chỗ. Để đo tác dụng, em cố tình làm lệch ảnh Olivetti. Accuracy của LBP rơi từ 98,5 xuống 78,8%, căn chỉnh xong lên lại 93,5%. Với Olivetti gốc thì ảnh đã thẳng sẵn nên em tắt bước này, còn demo webcam thì bật.

## Slide 3 — LBP hoạt động thế nào (khoảng 45 giây)

- So 8 điểm lân cận với điểm giữa → mã 8 bit (0–255)
- Chỉ dùng dấu của hiệu → không đổi khi ánh sáng tăng giảm đơn điệu
- Chia lưới g × g, mỗi ô một histogram, nối lại thành vector
- Bốn biến thể: basic (256 bin), uniform (59), ri (36), riu2 (10)

**Hình:** `figures/lbp/lbp_grid_histogram.png` (hình chính), `figures/lbp/lbp_maps.png`. Nên vẽ thêm một ô 3×3 có số để minh hoạ cách tính mã.

**Nói:** Với mỗi điểm ảnh, LBP so 8 điểm xung quanh với điểm ở giữa: lớn hơn hoặc bằng thì ghi 1, nhỏ hơn thì ghi 0, được một mã 8 bit. Vì chỉ quan tâm lớn hơn hay nhỏ hơn nên cả ảnh sáng lên đều thì mã vẫn giữ nguyên. Sau đó em chia ảnh thành lưới và đếm histogram từng ô. Nhờ chia lưới, vùng mắt chỉ được so với vùng mắt. Uniform chỉ giữ riêng những mã có tối đa hai lần chuyển 0–1; các mã này chiếm khoảng 87% số điểm ảnh, nên histogram giảm từ 256 còn 59 bin mà gần như không mất thông tin.

## Slide 4 — Chọn biến thể và kích thước lưới (khoảng 40 giây)

- 1-NN, khoảng cách chi bình phương, 5-fold
- Uniform 5×5: **98,5%**, bằng basic nhưng 1 475 chiều thay vì 6 400
- ri và riu2 kém ở lưới thô (85,0% và 86,8% ở 3×3) vì mất hướng của cạnh
- Bán kính 1 → 3: 98,5% → 99,2%, nằm trong độ lệch chuẩn

**Hình:** `figures/lbp/lbp_variant_grid.png`.

**Nói:** Em khảo sát bốn biến thể với nhiều cỡ lưới. Uniform lưới 5×5 đạt 98,5%, bằng LBP cơ bản nhưng số chiều chưa bằng một phần tư. Hai biến thể bất biến xoay kém rõ ở lưới thô: chúng bỏ thông tin hướng, trong khi khuôn mặt luôn thẳng đứng nên hướng của cạnh lại có ích. Tăng bán kính thì accuracy nhích lên 99,2%, nhưng mức tăng này còn nhỏ hơn dao động giữa các fold, nên em chỉ coi là xu hướng.

## Slide 5 — Độ bền khi bị che và trên ảnh ngoài đời (khoảng 45 giây, điểm nhấn)

| 1-NN | Sạch | Kính đen | Khẩu trang | LFW |
| --- | --- | --- | --- | --- |
| **LBP** | **98,5%** | **98,3%** | **98,0%** | **64,4%** |
| Pixel thô | 92,0% | 82,3% | 48,0% | 34,6% |
| PCA | 91,8% | 81,0% | 39,5% | 30,1% |
| LDA | 96,8% | 74,3% | 38,5% | 46,8% |

- Ba cột đầu là Olivetti; mô hình học trên ảnh sạch, kiểm thử trên ảnh bị che
- LBP dùng basic 5×5 trên Olivetti, uniform 10×10 trên LFW
- LBP: vùng che chỉ làm hỏng vài ô
- PCA, LDA: vùng che làm lệch mọi toạ độ

**Hình:** `figures/lbp/occlusion_examples.png` (đặt dưới bảng).

**Nói:** Đây là kết quả em thấy đáng chú ý nhất. Trên ảnh sạch, các đặc trưng chênh nhau không nhiều. Nhưng khi thử với ảnh bị che bằng khẩu trang giả lập, LBP vẫn được 98%, còn PCA và LDA rơi xuống dưới 40%. Lý do là LBP tính riêng từng ô, nên vùng bị che chỉ làm hỏng vài ô. Với PCA và LDA, mỗi toạ độ là tổ hợp của mọi điểm ảnh, nên che một vùng lớn là lệch hết. Trên LFW cũng vậy: LBP đạt 64,4%, LDA 46,8%, trong khi đoán ngẫu nhiên chỉ được 1,6%.

## Slide 6 — Demo webcam và người lạ (khoảng 45 giây, sau đó chiếu demo)

| Hệ số ngưỡng (Olivetti) | Nhận đúng | Nhận nhầm người lạ |
| --- | --- | --- |
| **0,9 (demo)** | **71,7%** | **0,0%** |
| 1,0 | 86,0% | 5,4% |
| 1,1 | 94,1% | 37,1% |
| 1,2 | 96,8% | 78,0% |

- Dò mặt → căn chỉnh → LBP uniform 7×7 → 1-NN → so với ngưỡng
- Khoảng cách vượt ngưỡng → **Unknown**; ngưỡng tự tính từ tập huấn luyện
- Ba thành viên, 61 ảnh: nhận đúng **95,1%**, không nhận nhầm người lạ (hệ số 0,9)
- Olivetti (30 người quen, 10 người lạ): ngưỡng chặt thì ít nhận nhầm nhưng hay từ chối người quen
- Hạn chế: chỉ ba người, chụp trong một buổi; che khuất là giả lập

**Hình:** một ảnh chụp màn hình demo có khung tên và khung Unknown (chưa có, chụp lúc quay video).

**Nói:** Demo dùng đúng các bước vừa trình bày. Khác với thí nghiệm, trước camera có thể là một người chưa đăng ký, nên hệ thống phải biết từ chối. Nếu khoảng cách tới ảnh gần nhất vượt ngưỡng thì em báo Unknown. Ngưỡng càng chặt thì càng ít nhận nhầm người lạ, nhưng người quen cũng dễ bị từ chối hơn. Với ảnh của nhóm, em chọn hệ số 0,9: nhận đúng 95,1% và không nhận nhầm người lạ nào. Con số này còn lạc quan vì chỉ có ba người chụp trong một buổi. Trên Olivetti với nhiều người hơn, bảng cho thấy cái giá phải trả: ở hệ số 0,9 không nhận nhầm ai nhưng chỉ nhận đúng khoảng 72%, còn ở 1,0 là 86%. Sau đây là phần demo.

## Câu hỏi có thể bị hỏi

- **Vì sao đeo khẩu trang mà LBP gần như không giảm?** Vùng bị che giống nhau ở mọi ảnh kiểm thử, nên nó cộng thêm vào khoảng cách tới các ảnh huấn luyện một lượng gần bằng nhau; thứ tự gần xa ít thay đổi. Khẩu trang ở đây là giả lập, khẩu trang thật có thể làm kết quả giảm nhiều hơn.
- **Vì sao dùng chi bình phương mà không dùng Euclid?** Đặc trưng là histogram. Chi bình phương chia hiệu cho tổng hai bin, nên khác biệt ở các bin nhỏ vẫn có trọng lượng, không bị vài bin lớn lấn át.
- **Vì sao khảo sát chọn 5×5 mà bảng chung và demo dùng 7×7?** 7×7 là cấu hình mặc định chung của nhóm, đạt 98,0% so với 98,5% của 5×5. Chênh 0,5 điểm là 2 ảnh trên 400, nhỏ hơn độ lệch chuẩn giữa các fold.
- **Căn chỉnh tốt vậy sao lại tắt trên Olivetti?** Ảnh đã căn giữa sẵn. Dò mắt luôn sai vài điểm ảnh, nên bật lên lại giảm từ 98,5% xuống 96,8%.
- **Phần nào tự cài, phần nào dùng thư viện?** LBP, histogram lưới, cân bằng histogram và ma trận căn chỉnh tự cài bằng NumPy. OpenCV dùng để dò mặt, dò mắt và nội suy khi biến đổi ảnh. Nội dung này nằm ở `src/lbp.py` và `src/preprocess.py`.
- **Hệ số 0,9 chọn thế nào?** Ngưỡng gốc tính bằng leave-one-out trên tập huấn luyện. Trên Olivetti, 0,9 là mức không nhận nhầm người lạ nào. Trên ảnh của nhóm, 0,9 và 1,0 cho cùng kết quả (95,1%), còn 1,1 thì nhận nhầm 45–62% số ảnh của người bị bỏ ra.

## Khai báo hỗ trợ AI

AI (Claude) hỗ trợ cài đặt và kiểm thử tiền xử lý, LBP, che khuất và demo webcam, soạn bản nháp báo cáo và slide. Số liệu trên được chạy thật trên Olivetti, LFW và ảnh của nhóm; thành viên TV1 kiểm tra lại và chịu trách nhiệm phần này.
