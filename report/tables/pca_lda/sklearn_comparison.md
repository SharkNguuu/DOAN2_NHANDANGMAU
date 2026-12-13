| Đối chiếu | Mean cosine | Min cosine | Accuracy mình | Accuracy sklearn | Agreement | Ties | Sai trong ties | Sai ngoài ties |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PCA subspace | 1.0000 | 1.0000 |  |  |  |  |  |  |
| LDA subspace | 1.0000 | 1.0000 |  |  |  |  |  |  |
| k-NN k=1 |  |  | 0.7500 | 0.7500 | 1.0000 | 0 | 0 | 0 |
| k-NN k=3 |  |  | 0.7375 | 0.6625 | 0.8250 | 18 | 14 | 0 |
| Softmax / LogisticRegression |  |  | 0.8375 | 0.8375 | 0.9375 |  |  |  |
