r"""Create WebP and AVIF versions of the four target families and write manifest_linux.csv
(all sets, Linux paths). The codec is applied to the harmonised image (256x256, JPEG Q95): WebP quality 75,
AVIF quality 50. Simulations of recompression, not transmissions through a platform."""
import argparse, csv, os
from multiprocessing import Pool
from PIL import Image

BASE = ["B", "C2", "D", "E"]; CODECS = {"webp": ("webp", dict(quality=75, method=4)), "avif": ("avif", dict(quality=50, speed=6))}


def lin(out, p):
    rel = p.replace("\\", "/").split("images/")[-1]
    return os.path.join(out, "images", rel)


def conv(a):
    src, dst, fmt, kw = a
    if os.path.exists(dst): return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    Image.open(src).convert("RGB").save(dst, fmt.upper(), **kw)
    return dst


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(a.out, "manifest.csv"), encoding="utf-8")))
    new, jobs = [], []
    for r in rows:
        r = dict(r); r["path"] = lin(a.out, r["path"]); new.append(r)
        if r["set"] in BASE:
            for cname, (ext, kw) in CODECS.items():
                nset = f'{r["set"]}_{cname}'
                dst = os.path.join(a.out, "images", nset, "fake" if r["y"] == "1" else "real", os.path.splitext(os.path.basename(r["path"]))[0] + "." + ext)
                jobs.append((r["path"], dst, ext if ext != "webp" else "WEBP", kw))
                n = dict(r); n["set"] = nset; n["path"] = dst; new.append(n)
    with Pool(a.workers) as P: P.map(conv, jobs, chunksize=64)
    with open(os.path.join(a.out, "manifest_linux.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(new)
    print("sets:", sorted({r["set"] for r in new})); print("converted", len(jobs))


if __name__ == "__main__":
    main()
