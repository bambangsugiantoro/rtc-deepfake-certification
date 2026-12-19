r"""Analisis anggaran label v2 -- menjawab concern reviewer M2-M6.

Per (detektor, target): S split acak pool-label/pool-evaluasi (50/50 per kelas);
per split R undian label sebanyak n (n <= pool/3).
Aturan:
  SCP-src       split conformal di A_cal; singleton dilepas
  Mondrian-src  conformal per kelas di A_cal
  WCP           weighted conformal (Tibshirani et al. 2019); bobot dari domain classifier
                (A_cal vs pool evaluasi tanpa label) pada fitur penultimate detektor
  Recal-tgt     temperature scaling pada n label, lepas bila prob >= 1-delta (tanpa jaminan)
  Cert-Bonf     ambang tersertifikasi Clopper-Pearson, Bonferroni atas grid (versi v1)
  Cert-LTT      Learn-then-Test fixed-sequence: uji dari ambang paling ketat ke longgar,
                tiap uji pada alpha penuh, berhenti di kegagalan pertama (FWER <= alpha)
  Adapt+LTT     (CLIP saja) n/2 label melatih ulang probe (warm start dari probe sumber),
                n/2 label mensertifikasi dengan LTT
Metrik per sel: release, wrong_share, validity_all, p_release (undian yang melepas >0),
validity_cond (validity di antara undian yang melepas), wrong_q95.
Ringkasan antar split: rata-rata + persentil 2.5/97.5 dari rata-rata per split.
"""
import argparse, os, json
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.stats import beta
from scipy.optimize import minimize_scalar

ALPHA, EPS = 0.05, 1e-12
GRID = np.linspace(0, 8, 33)
DELTAS = [0.02, 0.05, 0.10]
BUDGETS = [25, 50, 100, 200, 300, 400, 600]
G = {}   # data global untuk worker


def conf(p):
    m = np.maximum(p, 1 - p); return np.clip(-np.log10(np.clip(1 - m, 1e-8, 1)), 0, 8)


def logit(p):
    p = np.clip(p, EPS, 1 - EPS); return np.log(p) - np.log(1 - p)


def qhat(s, a):
    n = len(s); k = int(np.ceil((n + 1) * (1 - a))); return np.sort(s)[min(k, n) - 1]


def cp_up(k, m, a):
    if m == 0: return 1.0
    return 1.0 if k == m else float(beta.ppf(1 - a, k + 1, m - k))


def fit_temp(p, y):
    z = logit(p)
    f = lambda t: -np.mean(y * np.log(np.clip(1 / (1 + np.exp(-z / t)), EPS, 1)) +
                           (1 - y) * np.log(np.clip(1 - 1 / (1 + np.exp(-z / t)), EPS, 1)))
    return minimize_scalar(f, bounds=(0.05, 50), method="bounded").x


def cert_bonf(c, w, d):
    for g in GRID:
        m = c >= g
        if cp_up(int(w[m].sum()), int(m.sum()), ALPHA / len(GRID)) <= d: return g
    return None


def m_min(d):
    return int(np.ceil(np.log(ALPHA) / np.log(1 - d)))


def cert_ltt(c, w, d, c_pool, n):
    """Fixed-sequence LTT. Urutan uji ditetapkan SEBELUM label diambil: ambang g dilewati bila
    jumlah harapan sampel berlabel di {c>=g}, n * frac_pool(c>=g), < m_min(d). c_pool = confidence
    pool TANPA LABEL yang independen dari pool pelabelan (pool evaluasi; hanya X). Tiap uji Clopper-Pearson pada alpha penuh; berhenti di kegagalan pertama."""
    best = None; mm = m_min(d); cp = np.asarray(c_pool)
    for g in GRID[::-1]:                      # paling ketat dulu
        if n * (cp >= g).mean() < mm: continue
        m = c >= g
        if cp_up(int(w[m].sum()), int(m.sum()), ALPHA) <= d: best = g
        else: break
    return best


def weighted_singletons(cal_s, w_cal, w_test, p_test):
    """Weighted split conformal (LAC score). Kembalikan mask singleton untuk titik uji."""
    o = np.argsort(cal_s); s, wc = cal_s[o], w_cal[o]; cw = np.cumsum(wc); W = cw[-1]
    need = (1 - ALPHA) * (W + w_test)        # massa yang harus dicapai
    k = np.searchsorted(cw, need)            # indeks pertama dengan cumsum >= need
    q = np.where(k < len(s), s[np.minimum(k, len(s) - 1)], np.inf)
    in_f = (1 - p_test) <= q; in_r = p_test <= q
    return in_f ^ in_r


def domain_weights(F_src, F_tgt):
    from sklearn.linear_model import LogisticRegression
    from sklearn.decomposition import PCA
    X = np.vstack([F_src, F_tgt]).astype(np.float32)
    Z = PCA(n_components=min(50, X.shape[1]), random_state=0).fit_transform((X - X.mean(0)) / (X.std(0) + 1e-6))
    y = np.r_[np.zeros(len(F_src)), np.ones(len(F_tgt))]
    clf = LogisticRegression(C=0.1, max_iter=2000).fit(Z, y)
    pt = np.clip(clf.predict_proba(Z)[:, 1], 1e-4, 1 - 1e-4)
    w = pt / (1 - pt) * (len(F_src) / len(F_tgt))
    return w[:len(F_src)], w[len(F_src):]


def ev(rel, wrong):
    return float(rel.mean()), (float(wrong[rel].mean()) if rel.any() else 0.0), bool(rel.any())


def one_split(args):
    model, target, split_seed, R = args
    d = G["data"][model]; cal = d["A_cal"]; tgt = d[target]
    rng = np.random.default_rng(1000 * split_seed + 7)
    y = tgt["y"]; lab, evl = [], []
    for c in (0, 1):
        ii = rng.permutation(np.where(y == c)[0]); h = len(ii) // 2; lab += list(ii[:h]); evl += list(ii[h:])
    lab, evl = np.array(lab), np.array(evl)
    yE, pE = y[evl], tgt["p"][evl]; yhE = (pE >= .5).astype(int); wE = yhE != yE; cE = conf(pE)
    ys, ps = cal["y"], cal["p"]; s = 1 - np.where(ys == 1, ps, 1 - ps)
    out = []
    def add(rule, n, dl, vals):
        v = np.array(vals, dtype=float)
        rel, wr, any_ = v[:, 0], v[:, 1], v[:, 2].astype(bool)
        out.append(dict(model=model, target=target, split=split_seed, rule=rule, n=n, delta=dl,
                        release=rel.mean(), wrong_share=wr[any_].mean() if any_.any() else 0.0,
                        validity_all=(wr <= dl).mean(), p_release=any_.mean(),
                        validity_cond=(wr[any_] <= dl).mean() if any_.any() else np.nan,
                        wrong_q95=np.quantile(wr[any_], .95) if any_.any() else np.nan))
    # aturan sumber (tidak bergantung undian)
    q = qhat(s, ALPHA); qf, qr = qhat(s[ys == 1], ALPHA), qhat(s[ys == 0], ALPHA)
    src = {"SCP-src": ((1 - pE) <= q) ^ (pE <= q), "Mondrian-src": ((1 - pE) <= qf) ^ (pE <= qr)}
    if cal.get("F") is not None:
        wc, wt = domain_weights(cal["F"], tgt["F"][evl])
        src["WCP"] = weighted_singletons(s, wc, wt, pE)
    for name, rel in src.items():
        for dl in DELTAS: add(name, 0, dl, [ev(rel, wE)])
    pool = len(lab)
    clip_adapt = model == "clip" and "Xtr" in G
    for n in [b for b in BUDGETS if b <= pool // 3]:
        acc = {(r, dl): [] for r in ("Recal-tgt", "Cert-Bonf", "Cert-LTT") + (("Adapt+LTT",) if clip_adapt else ()) for dl in DELTAS}
        for _ in range(R):
            S = rng.choice(lab, n, replace=False)
            yS, pS = y[S], tgt["p"][S]; wS = ((pS >= .5).astype(int)) != yS; cS = conf(pS)
            t = fit_temp(pS, yS); pr = 1 / (1 + np.exp(-logit(pE) / t)); mr = np.maximum(pr, 1 - pr)
            if clip_adapt:
                h = n // 2; S1, S2 = S[:h], S[h:]
                G["lab_cur"] = lab; pA = adapt_predict(tgt["F"], S1, y, evl, S2)
            for dl in DELTAS:
                acc[("Recal-tgt", dl)].append(ev(mr >= 1 - dl, wE))
                g = cert_bonf(cS, wS, dl); acc[("Cert-Bonf", dl)].append(ev(cE >= g if g is not None else np.zeros(len(evl), bool), wE))
                g = cert_ltt(cS, wS, dl, cE, n); acc[("Cert-LTT", dl)].append(ev(cE >= g if g is not None else np.zeros(len(evl), bool), wE))
                if clip_adapt:
                    pE2, pS2, pL2 = pA
                    wE2 = ((pE2 >= .5).astype(int)) != yE; wS2 = ((pS2 >= .5).astype(int)) != y[S2]
                    g = cert_ltt(conf(pS2), wS2, dl, conf(pE2), len(S2))
                    acc[("Adapt+LTT", dl)].append(ev(conf(pE2) >= g if g is not None else np.zeros(len(evl), bool), wE2))
        for (r, dl), v in acc.items(): add(r, n, dl, v)
    return out


def adapt_predict(F, S1, y, evl, S2):
    """Latih ulang probe: data A_train (sampel) + label target S1 (bobot seimbang), warm start."""
    from sklearn.linear_model import LogisticRegression
    Xa, ya = G["Xtr"], G["ytr"]
    Xt, yt = F[S1].astype(np.float32), y[S1]
    X = np.vstack([Xa, Xt]); Y = np.r_[ya, yt]
    w = np.r_[np.full(len(ya), 1.0), np.full(len(yt), len(ya) / max(len(yt), 1))]
    clf = LogisticRegression(C=G["C"], max_iter=300, warm_start=True)
    clf.coef_ = G["coef"].copy(); clf.intercept_ = G["icpt"].copy(); clf.classes_ = np.array([0, 1])
    clf.fit(X, Y, sample_weight=w)
    pr = lambda I: clf.predict_proba(F[I].astype(np.float32))[:, 1]
    return pr(evl), pr(S2), pr(G["lab_cur"])


def load(out, models, targets):
    data = {}
    for m in models:
        f = os.path.join(out, f"per_image_{m}.csv")
        if not os.path.exists(f): continue
        df = pd.read_csv(f); data[m] = {}
        for sname in ["A_cal"] + targets:
            sub = df[df.split == sname]
            if sub.empty: continue
            ent = {"y": sub.y.values.astype(int), "p": sub.p_fake.values.astype(float), "F": None}
            npz = os.path.join(out, "feats", m, f"{sname}.npz")
            if os.path.exists(npz):
                z = np.load(npz, allow_pickle=True)
                if len(z["y"]) == len(sub): ent["F"] = z["feat"].astype(np.float32)
            data[m][sname] = ent
    return data


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--targets", default="B,B_c,B_jpg,B_rs,C2,C2_c,D,D_c,E,E_c")
    ap.add_argument("--splits", type=int, default=20); ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    targets = [t for t in a.targets.split(",") if t]
    G["data"] = load(a.out, ["resnet50", "efficientnet_b0", "clip"], targets)
    # probe sumber untuk Adapt+LTT
    pinfo = json.load(open(os.path.join(a.out, "summary.json"))).get("clip_probe", {})
    z = np.load(os.path.join(a.out, "feats", "clip", "A_train.npz"), allow_pickle=True)
    rng = np.random.default_rng(0); idx = rng.choice(len(z["y"]), min(4000, len(z["y"])), replace=False)
    from sklearn.linear_model import LogisticRegression
    G["Xtr"], G["ytr"] = z["feat"][idx].astype(np.float32), z["y"][idx].astype(int)
    G["C"] = float(pinfo.get("C", 10.0))
    base = LogisticRegression(C=G["C"], max_iter=5000).fit(z["feat"].astype(np.float32), z["y"])
    G["coef"], G["icpt"] = base.coef_, base.intercept_
    jobs = [(m, t, s, a.draws) for m in G["data"] for t in targets if t in G["data"][m] for s in range(a.splits)]
    print(f"{len(jobs)} job (detektor x target x split)", flush=True)
    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(one_split, jobs), 1):
            rows += r
            if i % 20 == 0: print(f"  {i}/{len(jobs)}", flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out, "budget_v2_splits.csv"), index=False)
    keys = ["model", "target", "rule", "n", "delta"]
    agg = df.groupby(keys).agg(
        release=("release", "mean"), release_lo=("release", lambda x: np.quantile(x, .025)),
        release_hi=("release", lambda x: np.quantile(x, .975)),
        wrong_share=("wrong_share", "mean"), validity_all=("validity_all", "mean"),
        p_release=("p_release", "mean"), validity_cond=("validity_cond", "mean"),
        wrong_q95=("wrong_q95", "mean")).reset_index()
    agg.to_csv(os.path.join(a.out, "budget_v2_summary.csv"), index=False)
    pd.set_option("display.width", 200)
    for (m, t), g in agg[agg.delta == 0.05].groupby(["model", "target"]):
        print(f"\n### {m} -> {t} (delta=0.05)")
        print(g[["rule", "n", "release", "release_lo", "release_hi", "wrong_share", "p_release", "validity_cond"]]
              .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nselesai")


if __name__ == "__main__":
    main()
