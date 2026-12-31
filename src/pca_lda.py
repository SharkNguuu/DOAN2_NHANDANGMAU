"""[TV2] PCA (Eigenfaces) và LDA (Fisherfaces) – tự cài đặt bằng eigen-decomposition / SVD.

Rubric 3 (1.5đ): cài đúng PCA/LDA; trực quan Eigenfaces/Fisherfaces; khảo sát số chiều.
Đầu vào: X (N, d) – đã làm phẳng (dùng src.data.flatten) hoặc vector đặc trưng LBP.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.linalg import eigh as generalized_eigh


class PCA:
    """Principal Component Analysis (Eigenfaces), tự cài đặt bằng SVD.

    fit:
      - mean_ = trung bình theo cột; Xc = X - mean_
      - Nếu d > N (ảnh mặt): dùng SVD rút gọn của Xc (hoặc mẹo ma trận N×N: eig(Xc Xc^T))
      - components_ (k, d): các vector riêng trực chuẩn, sắp giảm dần theo trị riêng
      - explained_variance_ (k,), explained_variance_ratio_ (k,)
      - Quy ước dấu: đổi dấu sao cho phần tử có |giá trị| lớn nhất của mỗi component là dương
        (để so khớp với sklearn trong test)
    transform: (X - mean_) @ components_.T
    inverse_transform: Z @ components_ + mean_
    n_components: int, hoặc float trong (0,1) = tỉ lệ phương sai giữ lại, hoặc None = min(N, d)
    """

    def __init__(self, n_components: int | float | None = None, whiten: bool = False) -> None:
        self.n_components = n_components
        self.whiten = whiten

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> PCA:
        """Ước lượng không gian PCA từ ma trận mẫu ``(n_samples, n_features)``."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X phải là ma trận 2 chiều (n_samples, n_features)")
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X phải có ít nhất một mẫu và một đặc trưng")
        if not np.isfinite(X).all():
            raise ValueError("X chứa NaN hoặc vô cực")

        n_samples, n_features = X.shape
        self.mean_ = X.mean(axis=0)
        X_centered = X - self.mean_

        # Thin SVD giữ chi phí phù hợp cho khuôn mặt (D lớn hơn N), đồng thời
        # cho các singular vectors trực chuẩn trực tiếp.
        _, singular_values, vh = np.linalg.svd(X_centered, full_matrices=False)
        variances = singular_values ** 2 / max(n_samples - 1, 1)
        total = float(np.sum(singular_values ** 2))
        ratios = singular_values ** 2 / total if total > 0 else np.zeros_like(singular_values)

        max_components = min(n_samples, n_features)
        requested = self.n_components
        if requested is None:
            n_components = max_components
        elif isinstance(requested, (float, np.floating)):
            if not 0.0 < float(requested) < 1.0:
                raise ValueError("float n_components phải nằm trong khoảng (0, 1)")
            cumulative = np.cumsum(ratios)
            n_components = min(int(np.searchsorted(cumulative, requested, side="left") + 1),
                               max_components)
        elif isinstance(requested, (int, np.integer)) and not isinstance(requested, (bool, np.bool_)):
            n_components = int(requested)
            if n_components < 1 or n_components > max_components:
                raise ValueError(
                    f"n_components phải trong [1, {max_components}], nhận {n_components}"
                )
        else:
            raise TypeError("n_components phải là int, float trong (0,1), hoặc None")

        components = vh[:n_components].copy()
        # Dấu vector riêng không xác định. Chốt dấu theo hệ số lớn nhất để
        # eigenfaces tái lập được và dễ đối chiếu với thư viện tham chiếu.
        for row in components:
            pivot = int(np.argmax(np.abs(row)))
            if row[pivot] < 0:
                row *= -1

        self.components_ = components
        self.explained_variance_ = variances[:n_components]
        self.explained_variance_ratio_ = ratios[:n_components]
        self.n_components_ = n_components
        self.n_features_in_ = n_features
        self.n_samples_seen_ = n_samples
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Chiếu mẫu vào không gian thành phần chính đã học."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"X phải có shape (n_samples, {self.n_features_in_})")
        Z = (X - self.mean_) @ self.components_.T
        if self.whiten:
            scales = np.sqrt(np.maximum(self.explained_variance_, 0.0))
            scales = np.where(scales > np.finfo(float).eps, scales, 1.0)
            Z = Z / scales
        return Z

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        """Tái tạo dữ liệu từ tọa độ PCA."""
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim != 2 or Z.shape[1] != self.n_components_:
            raise ValueError(f"Z phải có shape (n_samples, {self.n_components_})")
        if self.whiten:
            scales = np.sqrt(np.maximum(self.explained_variance_, 0.0))
            scales = np.where(scales > np.finfo(float).eps, scales, 1.0)
            Z = Z * scales
        return Z @ self.components_ + self.mean_

    def fit_transform(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class LDA:
    """Linear Discriminant Analysis (Fisherfaces) tự cài đặt.

    fit(X, y):
      - C lớp, số chiều tối đa = C - 1
      - S_W = sum_c sum_{x in c} (x - m_c)(x - m_c)^T ; S_B = sum_c N_c (m_c - m)(m_c - m)^T
      - Giải bài toán trị riêng tổng quát S_B w = λ S_W w (scipy.linalg.eigh(S_B, S_W + reg*I))
      - Khi d > N - C (ảnh mặt), S_W suy biến -> dùng pca_first=True: PCA xuống N - C chiều trước
        (Fisherfaces chuẩn), sau đó LDA; components_ được chiếu ngược về không gian gốc để vẽ.
      - components_ (k, d), mean_ (d,)
    transform: (X - mean_) @ components_.T
    """

    def __init__(self, n_components: int | None = None, pca_first: bool = True,
                 reg: float = 1e-6) -> None:
        self.n_components = n_components
        self.pca_first = pca_first
        self.reg = reg

    def fit(self, X: np.ndarray, y: np.ndarray) -> LDA:
        """Học không gian phân biệt; PCA trước LDA dùng tối đa ``N - C`` chiều."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError("X phải là ma trận 2 chiều (n_samples, n_features)")
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y phải là vector nhãn có cùng số phần tử với X")
        if len(X) == 0 or X.shape[1] == 0 or not np.isfinite(X).all():
            raise ValueError("X phải không rỗng và chỉ chứa giá trị hữu hạn")
        if not np.isfinite(self.reg) or self.reg < 0:
            raise ValueError("reg phải là số hữu hạn không âm")

        classes, y_idx, counts = np.unique(y, return_inverse=True, return_counts=True)
        n_samples, n_features = X.shape
        n_classes = len(classes)
        if n_classes < 2:
            raise ValueError("LDA cần ít nhất hai lớp")
        max_components = n_classes - 1
        if self.n_components is None:
            n_components = max_components
        elif isinstance(self.n_components, (int, np.integer)) and not isinstance(
                self.n_components, (bool, np.bool_)):
            n_components = int(self.n_components)
            if not 1 <= n_components <= max_components:
                raise ValueError(f"n_components phải trong [1, {max_components}]")
        else:
            raise TypeError("n_components của LDA phải là số nguyên hoặc None")

        self.mean_ = X.mean(axis=0)
        X_centered = X - self.mean_
        if self.pca_first:
            pca_dim = min(n_features, n_samples - n_classes)
            if pca_dim < 1:
                raise ValueError("PCA trước LDA cần N > C")
            self._pca = PCA(pca_dim).fit(X)
            self.pca_mean_ = self._pca.mean_.copy()
            self.pca_components_ = self._pca.components_.copy()
            X_reduced = X_centered @ self.pca_components_.T
        else:
            self._pca = None
            self.pca_mean_ = self.mean_.copy()
            self.pca_components_ = np.eye(n_features, dtype=np.float64)
            X_reduced = X_centered

        reduced_dim = X_reduced.shape[1]
        overall_mean = X_reduced.mean(axis=0)
        S_W = np.zeros((reduced_dim, reduced_dim), dtype=np.float64)
        S_B = np.zeros_like(S_W)
        for class_index, class_label in enumerate(classes):
            X_class = X_reduced[y_idx == class_index]
            class_mean = X_class.mean(axis=0)
            centered_class = X_class - class_mean
            S_W += centered_class.T @ centered_class
            mean_delta = (class_mean - overall_mean).reshape(-1, 1)
            S_B += counts[class_index] * (mean_delta @ mean_delta.T)

        # Eigh expects symmetric matrices. The scale-relative ridge keeps the
        # within-class matrix positive definite without depending on pixel units.
        S_W = 0.5 * (S_W + S_W.T)
        S_B = 0.5 * (S_B + S_B.T)
        scale = float(np.trace(S_W) / max(reduced_dim, 1))
        ridge = self.reg * max(scale, np.finfo(float).eps)
        regularized_S_W = S_W + ridge * np.eye(reduced_dim)
        eigenvalues, eigenvectors = generalized_eigh(S_B, regularized_S_W,
                                                       check_finite=False)
        order = np.argsort(eigenvalues)[::-1]
        selected = order[:n_components]
        eigenvalues = np.maximum(eigenvalues[selected], 0.0)
        W_lda = eigenvectors[:, selected]
        components = W_lda.T @ self.pca_components_

        # Fix arbitrary eigenvector signs for stable visualizations and comparisons.
        for row in components:
            pivot = int(np.argmax(np.abs(row)))
            if row[pivot] < 0:
                row *= -1

        eigenvalue_sum = float(eigenvalues.sum())
        self.components_ = components
        self.explained_variance_ = eigenvalues
        self.explained_variance_ratio_ = (eigenvalues / eigenvalue_sum if eigenvalue_sum > 0
                                          else np.zeros_like(eigenvalues))
        self.classes_ = classes
        self.n_components_ = n_components
        self.n_features_in_ = n_features
        self.pca_dim_ = reduced_dim
        self.S_W_ = S_W
        self.S_B_ = S_B
        self.regularization_ = ridge
        self.within_class_scatter_ = S_W
        self.between_class_scatter_ = S_B
        # Scatter matrices are represented in the optional PCA-reduced basis.
        self.scatter_space_ = "pca_reduced" if self.pca_first else "input"

        # Normalized, sparse row-wise vectors with a stable sum are a useful
        # signal that input may be an LBP histogram rather than raw pixels.
        if np.all(X >= 0) and n_features > 128:
            row_sums = X.sum(axis=1)
            relative_spread = np.ptp(row_sums) / max(float(np.mean(row_sums)), 1e-12)
            sparsity = float(np.mean(X == 0))
            if relative_spread < 1e-3 and sparsity > 0.25:
                warnings.warn(
                    "Đầu vào có dạng histogram không âm; LDA vẫn dùng được, nhưng "
                    "Fisherfaces chỉ có ý nghĩa trực quan khi đầu vào là ảnh đã làm phẳng.",
                    UserWarning, stacklevel=2,
                )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Chiếu mẫu vào không gian LDA đã học."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"X phải có shape (n_samples, {self.n_features_in_})")
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.fit(X, y).transform(X)


def components_as_images(components: np.ndarray,
                         shape: tuple[int, int]) -> list[np.ndarray]:
    """Chuyển các component (k, H*W) thành ảnh (H, W) chuẩn hoá về [0,1] để vẽ Eigenfaces/Fisherfaces."""
    imgs = []
    for c in components:
        im = c.reshape(shape)
        imgs.append((im - im.min()) / (np.ptp(im) + 1e-12))
    return imgs
