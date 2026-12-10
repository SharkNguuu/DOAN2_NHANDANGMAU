# Dữ liệu

## ORL / AT&T Face Database (mặc định)
- 40 người × 10 ảnh, ảnh xám 92×112, định dạng `.pgm`.
- Tải từ Kaggle (tìm "AT&T Database of Faces" / "ORL faces") hoặc nguồn khác của AT&T Cambridge.
- Giải nén sao cho có cấu trúc:

```
data/raw/orl/
├── s1/  1.pgm ... 10.pgm
├── s2/
└── ... s40/
```

## Tự thu thập (tuỳ chọn)
Cùng cấu trúc "mỗi người một thư mục" (≥ 10 người, ≥ 20 ảnh/người), ảnh `.jpg/.png/.pgm`:

```
data/raw/custom/
├── nguyen_van_a/ img001.jpg ...
└── ...
```

Đọc bằng `src.data.load_folder_dataset("data/raw/custom")`.

## Dữ liệu mẫu
`src.data.make_synthetic_faces()` sinh một tập giả nhỏ để chạy thử test/notebook khi chưa tải dữ liệu thật.
