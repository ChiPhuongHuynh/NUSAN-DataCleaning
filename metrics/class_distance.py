import numpy as np
from sklearn.metrics import silhouette_score


def class_stats(z, y):
    z0 = z[y == 0]
    z1 = z[y == 1]

    mu0 = z0.mean(axis=0)
    mu1 = z1.mean(axis=0)

    cov0 = np.cov(z0, rowvar=False)
    cov1 = np.cov(z1, rowvar=False)

    return z0, z1, mu0, mu1, cov0, cov1


def fisher_ratio(z, y, eps=1e-6):
    _, _, mu0, mu1, cov0, cov1 = class_stats(z, y)
    num = np.sum((mu1 - mu0) ** 2)
    denom = np.trace(cov0 + cov1) + eps
    return float(num / denom)


def mahalanobis_distance(z, y, eps=1e-6):
    _, _, mu0, mu1, cov0, cov1 = class_stats(z, y)
    cov = cov0 + cov1 + eps * np.eye(cov0.shape[0])
    inv = np.linalg.pinv(cov)
    d = mu1 - mu0
    return float(d.T @ inv @ d)


def centroid_gap(z, y):
    _, _, mu0, mu1, _, _ = class_stats(z, y)
    return float(np.linalg.norm(mu1 - mu0))


def silhouette_label_score(z, y):
    # requires >1 sample per class
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(silhouette_score(z, y))
