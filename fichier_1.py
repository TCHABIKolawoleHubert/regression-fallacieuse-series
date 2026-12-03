import numpy as np

rng = np.random.default_rng(42)
n, essais = 250, 1000
r2_niveaux, r2_variations = [], []

for _ in range(essais):
    x = np.cumsum(rng.normal(size=n))   # marche aléatoire 1
    y = np.cumsum(rng.normal(size=n))   # marche aléatoire 2, indépendante
    r2_niveaux.append(np.corrcoef(x, y)[0, 1] ** 2)
    r2_variations.append(np.corrcoef(np.diff(x), np.diff(y))[0, 1] ** 2)

print("R² moyen sur les niveaux    :", np.mean(r2_niveaux))
print("R² moyen sur les variations :", np.mean(r2_variations))