# Dữ liệu

## Olivetti (mặc định)
- Bản 64×64 của chính tập ORL/AT&T: 40 người × 10 ảnh, giá trị [0, 1].
- Tự tải về `data/raw/` lần đầu gọi `src.data.load_dataset("olivetti")` (khoảng 1,4 MB, qua scikit-learn). Không cần tải tay.
- Mọi kết quả trong báo cáo dùng tập này.

## LFW – tập kiểm chứng phụ
- Labeled Faces in the Wild: ảnh người nổi tiếng chụp ngoài đời (ánh sáng, góc mặt, biểu cảm thay đổi thật).
- Tự tải về `data/raw/lfw_home/` lần đầu gọi `src.data.load_dataset("lfw")` (tải khoảng 200 MB, chiếm khoảng 290 MB, mất 1–2 phút).
- `load_lfw()` mặc định: người có ≥ 20 ảnh (62 người), tối đa 50 ảnh/người lấy ngẫu nhiên với seed cố định → 2 063 ảnh 62×47.
- Dùng để kiểm tra kết luận rút từ Olivetti có giữ được trên ảnh thật không; bảng kết quả chính vẫn là Olivetti.

## ORL / AT&T gốc (tuỳ chọn)
- 40 người × 10 ảnh, ảnh xám 92×112, định dạng `.pgm`.
- Tải từ Kaggle (tìm "AT&T Database of Faces" / "ORL faces") hoặc nguồn khác của AT&T Cambridge.
- Giải nén sao cho có cấu trúc:

```
data/raw/orl/
├── s1/  1.pgm ... 10.pgm
├── s2/
└── ... s40/
```

## Tự thu thập (cho demo webcam)
Demo nhận dạng trực tiếp cần ảnh của chính các thành viên. Cùng cấu trúc "mỗi người một thư mục" (khoảng 20 ảnh/người; nhóm đã chụp 3 thành viên, 61 ảnh), ảnh `.jpg/.png/.pgm`:

```
data/raw/custom/
├── nguyen_van_a/ img001.jpg ...
└── ...
```

Cách nhanh nhất là chụp bằng chính demo (mỗi người tự chạy trên máy có webcam, tên không dấu):

```powershell
python demo/webcam_demo.py --capture thong
```

SPACE chụp một ảnh, A bật/tắt tự chụp 2 ảnh/giây, Q thoát. Demo chỉ lưu khi dò được 2 mắt; ảnh lưu là vùng mặt có lề, 200×200, xám. Nên chụp khoảng 20 ảnh mỗi người: đổi góc mặt, biểu cảm, ánh sáng, có và không đeo kính. Ảnh chụp bằng điện thoại cũng dùng được: chép vào `data/raw/custom/<tên>/`, demo tự dò mặt khi huấn luyện.

Thư mục này nằm trong `.gitignore`: **không đưa ảnh mặt lên git**, gửi nhau qua kênh riêng của nhóm.
Đọc bằng `src.data.load_folder_dataset("data/raw/custom", size=(200, 200))`.

## Dữ liệu mẫu
`src.data.make_synthetic_faces()` sinh một tập giả nhỏ để chạy thử test/notebook khi chưa tải dữ liệu thật.
