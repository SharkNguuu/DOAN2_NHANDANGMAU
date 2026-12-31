"""[TV3] Phân cụm khuôn mặt (không giám sát) và độ đo – tự cài đặt.

Rubric 5 (1.5đ): ≥ 2 phương pháp (K-Means + GMM), đánh giá bằng silhouette, Rand Index, purity;
khảo sát số chiều PCA/LDA; so sánh trực quan (t-SNE / scatter 2D, ảnh đại diện mỗi cụm).
"""
from __future__ import annotations

import numpy as np


# ----------------------------- Hàm phụ (nội bộ) -----------------------------

def _sq_dists(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Bình phương khoảng cách Euclid giữa mọi cặp (điểm X[i], tâm C[j]) -> (N, k).

    Dùng ||x - c||^2 = ||x||^2 - 2 x.c + ||c||^2 để tránh vòng lặp (nhanh với nhiều chiều).
    Sai số làm tròn có thể cho giá trị âm rất nhỏ nên cắt về 0.
    """
    d2 = (X ** 2).sum(1)[:, None] - 2.0 * X @ C.T + (C ** 2).sum(1)[None, :]
    return np.maximum(d2, 0.0)


def _logsumexp(a: np.ndarray, axis: int = 1) -> np.ndarray:
    """log(sum(exp(a))) ổn định số: trừ max trước khi lấy exp để không bị tràn/underflow."""
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def _contingency(labels_true, labels_pred) -> np.ndarray:
    """Bảng tiếp liên: cm[i, j] = số điểm có lớp thật i và cụm dự đoán j."""
    t = np.asarray(labels_true).ravel()
    p = np.asarray(labels_pred).ravel()
    if t.shape != p.shape:
        raise ValueError("labels_true và labels_pred phải cùng độ dài")
    _, ti = np.unique(t, return_inverse=True)
    _, pi = np.unique(p, return_inverse=True)
    cm = np.zeros((ti.max() + 1, pi.max() + 1), dtype=np.float64)
    np.add.at(cm, (ti, pi), 1.0)
    return cm


def _comb2(n: np.ndarray) -> np.ndarray:
    """C(n, 2) = n(n-1)/2, tính trên mảng."""
    return n * (n - 1.0) / 2.0


class KMeans:
    """K-Means với khởi tạo k-means++, chạy n_init lần, giữ kết quả inertia nhỏ nhất.

    Thuộc tính sau fit: cluster_centers_ (k, d), labels_ (N,), inertia_, n_iter_.
    """

    def __init__(self, n_clusters: int, n_init: int = 10, max_iter: int = 300,
                 tol: float = 1e-4, random_state: int = 0):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    # --- k-means++: chọn tâm đầu ngẫu nhiên, các tâm sau chọn với xác suất ~ D(x)^2 ---
    # Bản "greedy" (như scikit-learn): mỗi bước lấy vài ứng viên theo xác suất D(x)^2 rồi giữ ứng viên
    # làm tổng D^2 còn lại nhỏ nhất -> các tâm ban đầu tốt hơn, ít kẹt ở cực tiểu địa phương xấu.
    def _init_centers(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = X.shape[0]
        n_trials = 2 + int(np.log(self.n_clusters))
        centers = np.empty((self.n_clusters, X.shape[1]))
        centers[0] = X[rng.integers(n)]
        d2 = _sq_dists(X, centers[:1])[:, 0]          # D(x)^2 tới tâm gần nhất đã chọn
        for j in range(1, self.n_clusters):
            total = d2.sum()
            if total <= 0:                             # mọi điểm trùng tâm đã chọn -> chọn ngẫu nhiên
                idx = rng.integers(n)
                d2_new = np.minimum(d2, _sq_dists(X, X[idx:idx + 1])[:, 0])
            else:
                cand = rng.choice(n, size=n_trials, p=d2 / total)
                cand_d2 = np.minimum(d2[None, :], _sq_dists(X, X[cand]).T)   # (n_trials, N)
                best = cand_d2.sum(1).argmin()
                idx, d2_new = cand[best], cand_d2[best]
            centers[j] = X[idx]
            d2 = d2_new
        return centers

    # --- một lần chạy thuật toán Lloyd từ một bộ tâm khởi tạo ---
    def _single_run(self, X: np.ndarray, rng: np.random.Generator):
        k = self.n_clusters
        centers = self._init_centers(X, rng)
        tol_abs = self.tol * X.var(axis=0).mean()      # ngưỡng dừng tương đối theo độ phân tán dữ liệu
        n_iter = 0
        prev_labels = None
        for n_iter in range(1, self.max_iter + 1):
            d2 = _sq_dists(X, centers)
            labels = d2.argmin(1)                       # bước gán
            has_empty = len(np.unique(labels)) < k
            if not has_empty and prev_labels is not None and np.array_equal(labels, prev_labels):
                break                                   # nhãn không đổi -> đã hội tụ hoàn toàn
            prev_labels = labels.copy()
            new_centers = centers.copy()
            to_center = d2[np.arange(len(X)), labels]   # khoảng cách mỗi điểm tới tâm của nó
            for j in range(k):                          # bước cập nhật: tâm = trung bình cụm
                members = labels == j
                if members.any():
                    new_centers[j] = X[members].mean(0)
                else:                                   # cụm rỗng: lấy điểm xa tâm hiện tại nhất làm tâm mới
                    far = to_center.argmax()
                    new_centers[j] = X[far]
                    labels[far] = j
                    to_center[far] = -1.0               # nhiều cụm rỗng cùng lúc: mỗi cụm một điểm khác nhau
            shift = ((new_centers - centers) ** 2).sum()
            centers = new_centers
            if shift <= tol_abs:
                break
        # gán lại lần cuối theo tâm cuối cùng để labels_ và inertia_ nhất quán với cluster_centers_
        d2 = _sq_dists(X, centers)
        labels = d2.argmin(1)
        inertia = d2[np.arange(len(X)), labels].sum()
        return centers, labels, inertia, n_iter

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X phải có dạng (N, d)")
        if self.n_clusters < 1 or self.n_clusters > X.shape[0]:
            raise ValueError("n_clusters phải nằm trong [1, N]")
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            res = self._single_run(X, rng)
            if best is None or res[2] < best[2]:        # giữ lần chạy có inertia nhỏ nhất
                best = res
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = best
        return self

    def predict(self, X):
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("Hãy gọi fit trước khi predict")
        X = np.asarray(X, dtype=np.float64)
        return _sq_dists(X, self.cluster_centers_).argmin(1)

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_


class GaussianMixture:
    """GMM huấn luyện bằng EM, hiệp phương sai "diag" (ổn định với dữ liệu ít mẫu, nhiều chiều).

    - Khởi tạo bằng KMeans
    - E-step: tính log-responsibility bằng log-sum-exp (tránh underflow)
    - M-step: cập nhật weights_, means_, covariances_ (+ reg_covar)
    - Dừng khi log-likelihood tăng < tol. Thuộc tính: labels_, lower_bound_.

    covariances_ có dạng (k, d): phương sai từng chiều của từng thành phần.
    """

    def __init__(self, n_components: int, covariance_type: str = "diag", max_iter: int = 200,
                 tol: float = 1e-4, reg_covar: float = 1e-6, random_state: int = 0):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.random_state = random_state

    # log[ pi_k * N(x | mu_k, diag(var_k)) ] cho mọi (điểm, thành phần) -> (N, k)
    def _weighted_log_prob(self, X: np.ndarray) -> np.ndarray:
        d = X.shape[1]
        inv = 1.0 / self.covariances_                                   # (k, d)
        # sum_d (x - mu)^2 / var = x^2 . (1/var) - 2 x . (mu/var) + sum(mu^2 / var)
        maha = (X ** 2) @ inv.T - 2.0 * X @ (self.means_ * inv).T + (self.means_ ** 2 * inv).sum(1)
        log_det = np.log(self.covariances_).sum(1)
        log_gauss = -0.5 * (d * np.log(2.0 * np.pi) + log_det + maha)
        return log_gauss + np.log(self.weights_)

    def _e_step(self, X: np.ndarray):
        wlp = self._weighted_log_prob(X)
        log_norm = _logsumexp(wlp, axis=1)                              # log p(x_i)
        return log_norm.mean(), wlp - log_norm[:, None]                 # (lower bound, log-responsibility)

    def _m_step(self, X: np.ndarray, resp: np.ndarray):
        nk = resp.sum(0) + 10 * np.finfo(np.float64).eps                # số điểm "hiệu dụng" mỗi thành phần
        self.weights_ = nk / X.shape[0]
        self.means_ = (resp.T @ X) / nk[:, None]
        ex2 = (resp.T @ (X ** 2)) / nk[:, None]                         # E[x^2]
        self.covariances_ = np.maximum(ex2 - self.means_ ** 2, 0.0) + self.reg_covar

    def fit(self, X, y=None):
        if self.covariance_type != "diag":
            raise ValueError("Chỉ hỗ trợ covariance_type='diag'")
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]
        k = self.n_components
        # khởi tạo bằng K-Means (chạy nhiều lần cho ổn định): responsibility cứng (one-hot) từ nhãn K-Means
        km = KMeans(k, n_init=10, random_state=self.random_state).fit(X)
        resp = np.zeros((n, k))
        resp[np.arange(n), km.labels_] = 1.0
        self._m_step(X, resp)

        lower_bound = -np.inf
        self.converged_ = False
        self.n_iter_ = 0
        for it in range(1, self.max_iter + 1):
            prev = lower_bound
            lower_bound, log_resp = self._e_step(X)
            self._m_step(X, np.exp(log_resp))
            self.n_iter_ = it
            if abs(lower_bound - prev) < self.tol:                      # log-likelihood gần như không đổi
                self.converged_ = True
                break
        # E-step cuối cùng với tham số đã cập nhật để labels_ / lower_bound_ khớp với tham số cuối
        self.lower_bound_, _ = self._e_step(X)
        self.labels_ = self._weighted_log_prob(X).argmax(1)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.exp(self._e_step(X)[1])

    def predict(self, X):
        if not hasattr(self, "means_"):
            raise RuntimeError("Hãy gọi fit trước khi predict")
        X = np.asarray(X, dtype=np.float64)
        return self._weighted_log_prob(X).argmax(1)

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_


# ----------------------------- Độ đo phân cụm -----------------------------

def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """s(i) = (b - a) / max(a, b); a = khoảng cách TB tới cùng cụm, b = min khoảng cách TB tới cụm khác.
    Điểm thuộc cụm 1 phần tử có s = 0. Trả về trung bình.
    """
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels).ravel()
    _, li = np.unique(labels, return_inverse=True)
    k, n = li.max() + 1, len(li)
    if not 2 <= k <= n - 1:
        raise ValueError("silhouette cần 2 <= số cụm <= N - 1")
    D = np.sqrt(_sq_dists(X, X))                                       # ma trận khoảng cách (N, N)
    onehot = np.zeros((n, k))
    onehot[np.arange(n), li] = 1.0
    sizes = onehot.sum(0)
    sums = D @ onehot                                                   # sums[i, c] = tổng khoảng cách từ i tới cụm c
    own = sizes[li]
    a = sums[np.arange(n), li] / np.maximum(own - 1.0, 1.0)             # TB tới cùng cụm (không tính chính nó, d=0)
    mean_other = sums / sizes[None, :]
    mean_other[np.arange(n), li] = np.inf                               # loại cụm của chính điểm i
    b = mean_other.min(1)
    denom = np.maximum(a, b)
    s = np.where(denom > 0, (b - a) / np.where(denom > 0, denom, 1.0), 0.0)
    s[own == 1] = 0.0                                                   # cụm 1 phần tử -> s = 0
    return float(s.mean())


def rand_index(labels_true, labels_pred) -> float:
    """RI = (TP + TN) / C(N, 2), tính qua bảng tiếp liên (contingency) thay vì duyệt từng cặp."""
    cm = _contingency(labels_true, labels_pred)
    n = cm.sum()
    total = _comb2(n)
    sum_n = _comb2(cm).sum()                                            # cặp cùng lớp thật & cùng cụm (TP)
    sum_a = _comb2(cm.sum(1)).sum()                                     # cặp cùng lớp thật
    sum_b = _comb2(cm.sum(0)).sum()                                     # cặp cùng cụm
    # TN = total - sum_a - sum_b + sum_n  =>  RI = (TP + TN) / total
    return float((total + 2.0 * sum_n - sum_a - sum_b) / total)


def adjusted_rand_index(labels_true, labels_pred) -> float:
    """ARI (Hubert & Arabie) – khuyến khích báo cáo thêm vì RI bị lệch khi nhiều cụm."""
    cm = _contingency(labels_true, labels_pred)
    total = _comb2(cm.sum())
    sum_n = _comb2(cm).sum()
    sum_a = _comb2(cm.sum(1)).sum()
    sum_b = _comb2(cm.sum(0)).sum()
    expected = sum_a * sum_b / total                                    # kỳ vọng của sum_n nếu gán ngẫu nhiên
    max_index = 0.5 * (sum_a + sum_b)
    if max_index == expected:                                           # trường hợp suy biến (vd. cả hai chỉ 1 cụm)
        return 1.0
    return float((sum_n - expected) / (max_index - expected))


def purity(labels_true, labels_pred) -> float:
    """purity = (1/N) * sum_k max_j |cụm_k ∩ lớp_j|."""
    cm = _contingency(labels_true, labels_pred)                         # hàng = lớp thật, cột = cụm
    return float(cm.max(axis=0).sum() / cm.sum())


def clustering_summary(X, labels_true, labels_pred) -> dict:
    return {"silhouette": silhouette_score(X, labels_pred),
            "rand_index": rand_index(labels_true, labels_pred),
            "ari": adjusted_rand_index(labels_true, labels_pred),
            "purity": purity(labels_true, labels_pred)}
