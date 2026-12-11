# Dữ liệu

## Olivetti (mặc định)
- Bản 64×64 của chính tập ORL/AT&T: 40 người × 10 ảnh, giá trị [0, 1].
- Tự tải về `data/raw/` lần đầu gọi `src.data.load_dataset("olivetti")` (khoảng 1,4 MB, qua scikit-learn). Không cần tải tay.
- Mọi kết quả trong báo cáo dùng tập này.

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
Demo nhận dạng trực tiếp cần ảnh của chính các thành viên. Cùng cấu trúc "mỗi người một thư mục" (≥ 10 người, ≥ 20 ảnh/người), ảnh `.jpg/.png/.pgm`:

```
data/raw/custom/
├── nguyen_van_a/ img001.jpg ...
└── ...
```

Đọc bằng `src.data.load_folder_dataset("data/raw/custom")`.

## Dữ liệu mẫu
`src.data.make_synthetic_faces()` sinh một tập giả nhỏ để chạy thử test/notebook khi chưa tải dữ liệu thật.
