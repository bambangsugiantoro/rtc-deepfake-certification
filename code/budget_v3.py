r"""Analisis v3 -- penguatan kebaruan.

N2  Region-Targeted Certification (RTC). Label tidak diambil seragam dari seluruh target,
    tetapi seragam dari region kandidat rilis R yang ditentukan TANPA label:
      RTC-src : R = singleton conformal sumber (SCP-src) -> "sumber mengusulkan, label target mengaudit"
      RTC-q20 / RTC-q40 : R = 20% / 40% gambar target paling yakin (kuantil confidence, tanpa label)
    Di dalam R, uji fixed-sequence (LTT) atas ambang bersarang; tiap uji Clopper-Pearson di alpha penuh.
    Sampel seragam dari R yang dibatasi ke sub-region tetap seragam di sub-region, jadi
    P(wrong share di region yang dilepas > delta) <= alpha.
    Pembanding: Cert-LTT dengan label seragam (dari v2) pada n yang sama.
N3  Diagnostik tanpa label: AUC domain classifier (A_cal vs target, 5-fold) dan ESS ternormalisasi
    bobot importance; dikorelasikan dengan kegagalan SCP-src/WCP (wrong_share - delta).
"""
import argparse, os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import budget_v2 as V

G = {}
BUD = [25, 50, 100, 200, 300]


def ltt_region(cS, wS, d, c_pool, n):
    return V.cert_ltt(cS, wS, d, c_pool, n)          # urutan uji tetap dari X pool region


def one(args):
    model, target, seed, R = args
    d = G["data"][model]; cal, tgt = d["A_cal"], d[target]
    rng = np.random.default_rng(1000 * seed + 7)          # split identik dengan v2
    y = tgt["y"]; p = tgt["p"]; lab, evl = [], []
    for c in (0, 1):
        ii = rng.permutation(np.where(y == c)[0]); h = len(ii) // 2; lab += list(ii[:h]); evl += list(ii[h:])
    lab, evl = np.array(lab), np.array(evl)
    c_all = V.conf(p); wrong = (p >= .5).astype(int) != y
    ys, ps = cal["y"], cal["p"]; s = 1 - np.where(ys == 1, ps, 1 - ps); q = V.qhat(s, V.ALPHA)
    regions = {"Cert-LTT-unif": np.ones(len(y), bool), "RTC-src": ((1 - p) <= q) ^ (p <= q)}
    for qq in (0.2, 0.4):
        thr = np.quantile(c_all[evl], 1 - qq); regions[f"RTC-q{int(qq*100)}"] = c_all >= thr
    out = []
    for name, reg in regions.items():
        L = lab[reg[lab]]; Emask = reg[evl]
        for n in BUD:
            if n > len(lab) // 3: continue
            res = {dl: [] for dl in V.DELTAS}
            for _ in range(R):
                S = rng.choice(L, min(n, len(L)), replace=False) if len(L) else np.array([], int)
                for dl in V.DELTAS:
                    g = ltt_region(c_all[S], wrong[S], dl, c_all[evl][Emask], len(S)) if len(S) else None
                    rel = Emask & (c_all[evl] >= g) if g is not None else np.zeros(len(evl), bool)
                    res[dl].append(V.ev(rel, wrong[evl]))
            for dl, v in res.items():
                v = np.array(v, float); rel, wr, a = v[:, 0], v[:, 1], v[:, 2].astype(bool)
                out.append(dict(model=model, target=target, split=seed, rule=name, n=n, delta=dl,
                                region_mass=float(reg[evl].mean()), release=rel.mean(),
                                wrong_share=wr[a].mean() if a.any() else 0.0, validity_all=(wr <= dl).mean(),
                                p_release=a.mean(), validity_cond=(wr[a] <= dl).mean() if a.any() else np.nan))
    return out


def diag(args):
    from sklearn.linear_model import LogisticRegression
    from sklearn.decomposition import PCA
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import roc_auc_score
    model, target = args
    d = G["data"][model]; Fs, Ft = d["A_cal"]["F"], d[target]["F"]
    if Fs is None or Ft is None: return None
    X = np.vstack([Fs, Ft]); X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    Z = PCA(n_components=min(50, X.shape[1]), random_state=0).fit_transform(X)
    yy = np.r_[np.zeros(len(Fs)), np.ones(len(Ft))]
    pr = cross_val_predict(LogisticRegression(C=0.1, max_iter=2000), Z, yy, cv=5, method="predict_proba")[:, 1]
    pr = np.clip(pr, 1e-4, 1 - 1e-4); w = (pr / (1 - pr))[:len(Fs)]
    ess = w.sum() ** 2 / (w ** 2).sum() / len(w)
    return dict(model=model, target=target, domain_auc=roc_auc_score(yy, pr), ess_norm=ess)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--targets", default="B,B_c,B_jpg,B_rs,C2,C2_c,D,D_c,E,E_c")
    ap.add_argument("--splits", type=int, default=20); ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--workers", type=int, default=40)
    a = ap.parse_args(); T = a.targets.split(",")
    G["data"] = V.load(a.out, ["resnet50", "efficientnet_b0", "clip"], T)
    pairs = [(m, t) for m in G["data"] for t in T if t in G["data"][m]]
    jobs = [(m, t, s, a.draws) for m, t in pairs for s in range(a.splits)]
    print(len(jobs), "job RTC", flush=True)
    with Pool(a.workers) as pool:
        rows = [r for rs in pool.imap_unordered(one, jobs) for r in rs]
        dg = [r for r in pool.map(diag, pairs) if r]
    df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out, "budget_v3_splits.csv"), index=False)
    agg = df.groupby(["model", "target", "rule", "n", "delta"]).agg(
        region_mass=("region_mass", "mean"), release=("release", "mean"),
        release_lo=("release", lambda x: np.quantile(x, .025)), release_hi=("release", lambda x: np.quantile(x, .975)),
        wrong_share=("wrong_share", "mean"), validity_all=("validity_all", "mean"),
        p_release=("p_release", "mean"), validity_cond=("validity_cond", "mean")).reset_index()
    agg.to_csv(os.path.join(a.out, "budget_v3_summary.csv"), index=False)
    dg = pd.DataFrame(dg); dg.to_csv(os.path.join(a.out, "shift_diag.csv"), index=False)
    pd.set_option("display.width", 200)
    print(dg.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    for (m, t), g in agg[agg.delta == 0.05].groupby(["model", "target"]):
        print(f"\n### {m} -> {t}"); print(g[["rule", "n", "region_mass", "release", "wrong_share", "validity_all"]]
                                         .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("selesai")


if __name__ == "__main__":
    main()
