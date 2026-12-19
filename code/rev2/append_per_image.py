r"""Append the new (WebP/AVIF) sets to per_image_{resnet50,efficientnet_b0,clip}.csv (originals backed up by the caller).
CLIP probe: logistic regression refit on A_train with the C stored in summary.json (same data and solver as before)."""
import argparse, json, os
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--sets", required=True); a = ap.parse_args()
S = a.sets.split(","); Z = lambda m, s: np.load(os.path.join(a.out, "feats", m, f"{s}.npz"), allow_pickle=True)
C = float(json.load(open(os.path.join(a.out, "summary.json")))["clip_probe"]["C"])
z = Z("clip", "A_train"); clf = LogisticRegression(C=C, max_iter=5000).fit(z["feat"].astype(np.float32), z["y"]); col = list(clf.classes_).index(1)
chk = Z("clip", "B"); old = pd.read_csv(os.path.join(a.out, "per_image_clip.csv")); o = old[old.split == "B"].p_fake.values
print("CLIP probe check on B: max |p_new - p_old| =", float(np.abs(clf.predict_proba(chk["feat"].astype(np.float32))[:, col] - o).max()))
for m in ("resnet50", "efficientnet_b0", "clip"):
    f = os.path.join(a.out, f"per_image_{m}.csv"); df = pd.read_csv(f); df = df[~df.split.isin(S)]; rows = []
    for s in S:
        zz = Z(m, s); pf = clf.predict_proba(zz["feat"].astype(np.float32))[:, col] if m == "clip" else zz["p_fake"]
        rows += [dict(split=s, y=int(y), p_fake=float(p), path=str(pp)) for y, p, pp in zip(zz["y"], pf, zz["path"])]
    pd.concat([df, pd.DataFrame(rows)]).to_csv(f, index=False); print(m, "appended", len(rows))
