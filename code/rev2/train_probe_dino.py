r"""Linear probe on DINOv2 embeddings (trained on A_train, C chosen on A_val; targets never used)
and export of per_image_dinov2.csv."""
import argparse, json, os
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
CS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
d = os.path.join(a.out, "feats", "dinov2")
L = lambda s: (lambda z: (z["path"], z["y"], z["feat"].astype(np.float32)))(np.load(os.path.join(d, f"{s}.npz"), allow_pickle=True))
_, ytr, Xtr = L("A_train"); _, yva, Xva = L("A_val"); best = None
for c in CS:
    clf = LogisticRegression(C=c, max_iter=5000).fit(Xtr, ytr); acc = float((clf.predict(Xva) == yva).mean()); print(f"C={c}: val acc {acc:.4f}", flush=True)
    if best is None or acc > best[0]: best = (acc, c, clf)
clf = best[2]; col = list(clf.classes_).index(1); rows = []; info = {"dinov2_probe": dict(C=best[1], val_acc=best[0], n_train=int(len(ytr)))}
for fn in sorted(os.listdir(d)):
    s = fn[:-4]; p, y, X = L(s); pf = clf.predict_proba(X)[:, col]
    rows += [dict(split=s, y=int(yi), p_fake=float(pi), path=str(pp)) for yi, pi, pp in zip(y, pf, p)]
    info.setdefault("acc", {})[s] = dict(n=int(len(y)), acc=float(((pf >= .5).astype(int) == y).mean()), fake_recall=float((pf[y == 1] >= .5).mean()), auc=None)
from sklearn.metrics import roc_auc_score
df = pd.DataFrame(rows)
for s, g in df.groupby("split"): info["acc"][s]["auc"] = float(roc_auc_score(g.y, g.p_fake))
df.to_csv(os.path.join(a.out, "per_image_dinov2.csv"), index=False)
json.dump(info, open(os.path.join(a.out, "summary_dino.json"), "w"), indent=1)
for s, v in info["acc"].items(): print(s, {k: round(x, 3) if isinstance(x, float) else x for k, v2 in [(0, 0)] for k, x in v.items()})
