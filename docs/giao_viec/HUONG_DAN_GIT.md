# Hướng dẫn lấy code và làm việc với repo nhóm

Repo: **https://github.com/SharkNguuu/DOAN2_NHANDANGMAU** (private, chỉ thành viên được mời mới xem được)

## 1. Nhận lời mời (làm 1 lần)
- Mở email GitHub gửi tới (tiêu đề *"SharkNguuu invited you to SharkNguuu/DOAN2_NHANDANGMAU"*) và bấm **View invitation → Accept invitation**,
  hoặc vào thẳng: https://github.com/SharkNguuu/DOAN2_NHANDANGMAU/invitations (phải đăng nhập GitHub).
- Lời mời hết hạn sau 7 ngày, hết hạn thì nhắn Thông mời lại.

## 2. Cài công cụ (làm 1 lần)
- Git: https://git-scm.com/download/win (cài mặc định là được)
- Python 3.10+ (khi cài nhớ tick **Add Python to PATH**)
- Kiểm tra trong PowerShell:
```powershell
git --version
python --version
```
- Khai báo tên và email cho git (dùng email gắn với tài khoản GitHub của bạn):
```powershell
git config --global user.name "Họ Tên Của Bạn"
git config --global user.email "email-github-cua-ban@gmail.com"
```

## 3. Clone repo về máy (làm 1 lần)
```powershell
cd D:\              # hoặc thư mục bạn muốn để code
git clone https://github.com/SharkNguuu/DOAN2_NHANDANGMAU.git
cd DOAN2_NHANDANGMAU
```
Lần đầu clone sẽ hiện cửa sổ đăng nhập GitHub → chọn **Sign in with your browser** → Authorize.

## 4. Cài môi trường Python
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest tests -v -rs      # phần chưa ai cài sẽ hiện skipped, không được có failed
```
- PowerShell báo *"running scripts is disabled"*: chạy `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` một lần rồi kích hoạt lại.
- Dấu nhắc có `(.venv)` ở đầu là đã vào môi trường. Mỗi lần mở terminal mới phải chạy lại dòng `Activate.ps1`.
- Cài mất khoảng 10 phút (chủ yếu do `jupyter`).
- VS Code: chọn interpreter `.venv\Scripts\python.exe`; notebook chọn kernel `.venv`.

Dữ liệu Olivetti tự tải về `data/raw/` lần đầu chạy (khoảng 1,4 MB). Dữ liệu không đưa lên git.

## 5. Làm việc hằng ngày trên nhánh riêng
Mỗi người một nhánh, **không commit thẳng vào `main`**:

| Thành viên | Nhánh |
|---|---|
| Thông (TV1) | `tv1-lbp` |
| Tuấn (TV2) | `tv2-pca-lda` |
| Thiên (TV3) | `tv3-clustering` |

```powershell
git switch -c tv2-pca-lda          # lần đầu: tạo nhánh (đổi tên theo bảng trên)
# ... sửa code ...
git add -A
git commit -m "PCA: cai dat fit/transform bang SVD"
git push -u origin tv2-pca-lda     # lần đầu; các lần sau chỉ cần: git push
```

Khi một phần đã chạy được và test pass: vào trang repo → **Compare & pull request** → tạo pull request vào `main` → báo nhóm xem rồi **Merge**.

Lấy code mới nhất của người khác (ví dụ khi Thông đã gộp LBP vào `main`):
```powershell
git switch main
git pull
git switch tv2-pca-lda
git merge main
```

## Lưu ý
- Mỗi người chỉ sửa file của mình (xem `README.md` → Cấu trúc thư mục) để không bị xung đột.
- Cần sửa file chung (`src/data.py`, `src/metrics.py`, `src/viz.py`, `src/pipelines.py`, notebook) thì báo nhóm trước.
- Không commit dữ liệu ảnh, file `.venv`, hay hình kết quả lớn.
