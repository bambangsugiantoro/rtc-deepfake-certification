r"""Langkah 3 -- linear probe di atas fitur CLIP dan ekspor per-image CSV untuk semua detektor.

  * Probe: regresi logistik pada embedding CLIP set A_train; C dipilih dengan akurasi A_val.
    Data target (role=target) TIDAK dipakai sama sekali di sini.
  * Ekspor: OUT\per_image_<model>.csv dengan kolom split, y, p_fake, path
    (format sama dengan per_image.csv lama, jadi skrip analisis lama tetap bisa dipakai).

Pakai:
  python train_probe.py --out C:\deepfake\mtap_out
"""
import argparse, json, os
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression

CS = [0.01, 0.1, 1.0, 10.0]


def load(od, s):
    z = np.load(os.path.join(od, f"{s}.npz"), allow_pickle=True)
    return z["path"], z["y"], z["p_fake"], z["feat"].astype(np.float32)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--train", default="A_train"); ap.add_argument("--val", default="A_val")
    a = ap.parse_args()
    info = {}
    cd = os.path.join(a.out, "feats", "clip")
    if os.path.isdir(cd):
        _, ytr, _, Xtr = load(cd, a.train); _, yva, _, Xva = load(cd, a.val)
        best = None
        for c in CS:
            clf = LogisticRegression(C=c, max_iter=5000).fit(Xtr, ytr)
            acc = (clf.predict(Xva) == yva).mean(); print(f"C={c}: val acc {acc:.4f}")
            if best is None or acc > best[0]: best = (acc, c, clf)
        info["clip_probe"] = dict(C=best[1], val_acc=float(best[0]), n_train=int(len(ytr)))
        clf = best[2]; fake_col = list(clf.classes_).index(1)
        rows = []
        for fn in sorted(os.listdir(cd)):
            s = fn[:-4]; p, y, _, X = load(cd, s)
            pf = clf.predict_proba(X)[:, fake_col]
            rows += [dict(split=s, y=int(yi), p_fake=float(pi), path=str(pp)) for yi, pi, pp in zip(y, pf, p)]
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "per_image_clip.csv"), index=False)
        print("tulis per_image_clip.csv", len(rows))
    for m in ("resnet50", "efficientnet_b0"):
        md = os.path.join(a.out, "feats", m)
        if not os.path.isdir(md): continue
        rows = []
        for fn in sorted(os.listdir(md)):
            s = fn[:-4]; p, y, pf, _ = load(md, s)
            rows += [dict(split=s, y=int(yi), p_fake=float(pi), path=str(pp)) for yi, pi, pp in zip(y, pf, p)]
        pd.DataFrame(rows).to_csv(os.path.join(a.out, f"per_image_{m}.csv"), index=False)
        print(f"tulis per_image_{m}.csv", len(rows))
    # ringkasan cepat akurasi per set, supaya bisa langsung dilihat
    for m in ("resnet50", "efficientnet_b0", "clip"):
        f = os.path.join(a.out, f"per_image_{m}.csv")
        if not os.path.exists(f): continue
        d = pd.read_csv(f); d["ok"] = (d.p_fake >= .5).astype(int) == d.y
        g = d.groupby("split").apply(lambda t: pd.Series(dict(
            n=len(t), acc=t.ok.mean(), real_acc=t[t.y == 0].ok.mean(), fake_recall=t[t.y == 1].ok.mean())))
        info[m] = g.round(4).to_dict(orient="index")
        print(f"\n== {m}\n{g.round(3)}")
    json.dump(info, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print("\nringkasan -> summary.json")


if __name__ == "__main__":
    main()
