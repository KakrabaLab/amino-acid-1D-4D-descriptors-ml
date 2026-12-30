"""revision_analysis.py - core functions for the revised unsupervised analysis (same settings and seeds as the original workflow)."""
import itertools, numpy as np, pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, cophenet, fcluster, leaves_list
from scipy.stats import kruskal, false_discovery_control, spearmanr, rankdata, chi2
from sklearn import metrics as M
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, SpectralClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.manifold import TSNE
from sklearn.ensemble import RandomForestClassifier
L1 = list("ARNDCEQGHILKMFPSTWYV"); AR, IX = "FWY", {l: i for i, l in enumerate(L1)}
CL = {**dict.fromkeys("GAVLIMP","NP"),**dict.fromkeys("STCNQ","PU"),**dict.fromkeys("FYW","AR"),**dict.fromkeys("KRH","POS"),**dict.fromkeys("DE","NEG")}
Y = np.array([CL[l] for l in L1])
def z(X):
    s = X.std(0); k = s > 1e-9*np.maximum(np.abs(X).max(0), 1e-300); return (X[:, k]-X[:, k].mean(0))/s[k]
def show(lab, l=L1): return " | ".join(sorted(("".join(sorted(l[i] for i in np.where(lab == g)[0])) for g in set(lab)), key=lambda s: (len(s), s)))
def dist(X, w=None):
    """Manhattan distance on z-scored columns; w = per-column weights"""
    s = X.std(0); k = s > 1e-9*np.maximum(np.abs(X).max(0), 1e-300); Z = (X[:, k]-X[:, k].mean(0))/s[k]
    return pdist(Z if w is None else Z*w[k], "cityblock")
def hc(X, k=2, w=None):
    D = dist(X, w); L = linkage(D, "average"); return fcluster(L, k, "maxclust"), cophenet(L, D)[0], L, D
def consensus(X, k=2, B=100, w=None, seed=42):
    rng = np.random.RandomState(seed); S = np.zeros((20, 20)); C = S.copy()
    for _ in range(B):
        i = np.sort(rng.choice(20, 16, replace=False)); lab = hc(X[i], k, w)[0]
        S[np.ix_(i, i)] += lab[:, None] == lab[None]; C[np.ix_(i, i)] += 1
    return S/np.maximum(C, 1)
def pm(K, a, b=None):
    p = [K[IX[u], IX[v]] for u, v in (itertools.combinations(a, 2) if b is None else itertools.product(a, b))]; return np.mean(p), np.std(p), np.min(p), np.max(p)
def summ(X, w=None, B=500):
    l2, c, _, D = hc(X, 2, w); l3 = hc(X, 3, w)[0]; l5 = hc(X, 5, w)[0]; K = consensus(X, 2, B, w); big = "GAVLIMPSTCNQDE"
    return dict(p=int((np.ptp(X, 0) > 0).sum()), coph=c, ARI2=M.adjusted_rand_score(Y, l2), ARI3=M.adjusted_rand_score(Y, l3), ARI5=M.adjusted_rand_score(Y, l5),
                k2=show(l2), k3=show(l3), aro=pm(K, AR)[0], R_aro=pm(K, "R", AR)[0], K_aro=pm(K, "K", AR)[0], H_aro=pm(K, "H", AR)[0], RK=K[IX["R"], IX["K"]], K_big=pm(K, "K", big)[0], R_big=pm(K, "R", big)[0], H_big=pm(K, "H", big)[0])
def core(X):
    """reproduces Tables 1-5 inputs, PCA, permutation test, consensus, Kruskal-Wallis screen"""
    Z = z(X); R = {}
    R["t1"] = {n: cophenet(linkage(Z, "ward") if m == "ward" else linkage(pdist(Z, d), m), pdist(Z, d))[0] for n, m, d in [("Ward (Euclidean)","ward","euclidean"),("Average (Manhattan)","average","cityblock"),("Average (Euclidean)","average","euclidean"),("Complete (Manhattan)","complete","cityblock"),("Single (Manhattan)","single","cityblock")]}
    I = lambda Z, l: dict(sil=M.silhouette_score(Z, l, metric="cityblock"), silE=M.silhouette_score(Z, l), CH=M.calinski_harabasz_score(Z, l), DB=M.davies_bouldin_score(Z, l))
    H = {k: hc(X, k)[0] for k in range(2, 9)}; R["H"] = H
    R["t2"] = {k: {**I(Z, H[k]), "ARI": M.adjusted_rand_score(Y, H[k]), "part": show(H[k])} for k in range(2, 6)}
    P = PCA(n_components=19, random_state=42).fit_transform(Z)
    A = {"Hierarchical (k = 2)": H[2], "Hierarchical (k = 3)": H[3], "Hierarchical (k = 5)": H[5], "k-means": KMeans(2, random_state=42, n_init=10).fit_predict(P), "Gaussian mixture": GaussianMixture(2, covariance_type="diag", n_init=10, random_state=42).fit(P).predict(P), "Spectral": SpectralClustering(2, affinity="nearest_neighbors", n_neighbors=10, random_state=42).fit_predict(P)}
    R["t3"] = {n: {**I(Z, l), "part": show(l)} for n, l in A.items()}
    R["t4"] = {n: dict(ARI=M.adjusted_rand_score(Y, l), NMI=M.normalized_mutual_info_score(Y, l), AMI=M.adjusted_mutual_info_score(Y, l), V=M.v_measure_score(Y, l), Hom=M.homogeneity_score(Y, l), Com=M.completeness_score(Y, l), FM=M.fowlkes_mallows_score(Y, l)) for n, l in A.items()}
    g = []
    for e in range(20, 161, 4):
        l = DBSCAN(eps=float(e), min_samples=2).fit_predict(Z); m = l != -1; n = len(set(l[m])); r = dict(eps=e, clusters=n, noise=int((~m).sum()))
        if n >= 2 and m.sum() > n: r.update(I(Z[m], l[m]), part=show(l[m], [L1[i] for i in np.where(m)[0]]))
        g.append(r)
    R["dbscan"] = pd.DataFrame(g)
    R["perm"] = {}
    for k in (2, 3, 5):
        rng = np.random.RandomState(42); o = M.adjusted_rand_score(Y, H[k]); nul = np.array([M.adjusted_rand_score(rng.permutation(Y), H[k]) for _ in range(2000)]); R["perm"][k] = (o, nul.mean(), np.percentile(nul, 95), (1+(nul >= o).sum())/2001)
    R["K"] = consensus(X)
    pc = PCA().fit(Z); R["evr"] = pc.explained_variance_ratio_[:19]; R["pcs"] = pc.transform(Z)[:, :19]
    R["tsne"] = TSNE(n_components=2, perplexity=5, random_state=42, init="pca").fit_transform(Z)
    return R
def kw_perm(X, B=2000, seed=42):
    """rank-based KW statistics for observed and permuted labels (vectorised, tie-corrected)"""
    Rk = np.apply_along_axis(rankdata, 0, X); n = len(X); tie = np.array([1-((np.unique(X[:, j], return_counts=True)[1]**3 - np.unique(X[:, j], return_counts=True)[1]).sum())/(n**3-n) for j in range(X.shape[1])])
    def H(y):
        s = 0
        for g in np.unique(Y): m = y == g; s = s + Rk[m].sum(0)**2/m.sum()
        return (12/(n*(n+1))*s - 3*(n+1))/tie
    rng = np.random.RandomState(seed); obs = H(Y); c = chi2.isf(.05, 4); num = []; mx = []
    for _ in range(B): h = H(rng.permutation(Y)); num.append((h > c).sum()); mx.append(h.max())
    return obs, np.array(num), np.array(mx)
