"""sklearn'in KNNImputer'ının ekran kartında çalışan hali. Büyük veride saatler yerine dakikalar sürüyor."""
import numpy as np
import torch


class GpuKNNImputer:
    """Boş hücreyi, o sütunu dolu olan en yakın k satırın ortalamasıyla doldurur.

    Mesafe KNNImputer'daki gibi: iki satırda da dolu olan sütunlardaki
    farkların kareleri toplanıyor, kaç sütun karşılaştırılabildiyse ona göre
    büyütülüyor.
    """

    def __init__(self, n_neighbors=5, chunk=512):
        self.n_neighbors = n_neighbors
        self.chunk = chunk

    def fit(self, X):
        self.Y_ = np.asarray(X, dtype=np.float32)
        return self

    def transform(self, X):
        X = np.array(X, dtype=np.float64)
        rows = np.flatnonzero(np.isnan(X).any(axis=1))
        donors = torch.tensor(self.Y_, device="cuda")
        donor_ok = ~donors.isnan()
        donors = donors.nan_to_num(0.0)
        ok_t, donors_t, squares_t = donor_ok.float().T, donors.T, (donors ** 2).T

        # Hep birlikte boş olan sütunların komşuları da aynı, bir kez arıyoruz
        groups = {}
        for col in np.flatnonzero(np.isnan(X).any(axis=0)):
            key = (np.isnan(self.Y_[:, col]).tobytes(), np.isnan(X[:, col]).tobytes())
            groups.setdefault(key, []).append(int(col))

        for start in range(0, len(rows), self.chunk):
            part = rows[start:start + self.chunk]
            query = torch.tensor(X[part], dtype=torch.float32, device="cuda")
            query_ok = ~query.isnan()
            query = query.nan_to_num(0.0)
            shared = query_ok.float() @ ok_t
            dist = (query ** 2) @ ok_t + query_ok.float() @ squares_t - 2 * query @ donors_t
            dist = torch.where(shared > 0, dist.clamp(min=0) / shared.clamp(min=1), torch.inf)
            for cols in groups.values():
                need = torch.nonzero(~query_ok[:, cols[0]]).squeeze(1)
                if len(need) == 0:
                    continue
                allowed = dist[need].masked_fill(~donor_ok[:, cols[0]], torch.inf)
                nearest = allowed.topk(self.n_neighbors, largest=False).indices
                means = donors[:, cols][nearest].mean(dim=1)
                X[np.ix_(part[need.cpu().numpy()], cols)] = means.cpu().numpy()
        return X
