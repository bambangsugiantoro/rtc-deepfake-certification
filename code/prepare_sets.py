r"""Langkah 1 -- siapkan set gambar yang seragam (harmonised) untuk semua generator.

Untuk setiap baris di sets.csv:
  * ambil gambar dari real_dir dan fake_dir (max_per_class > 0 -> sampel acak berseed),
  * potong tengah menjadi persegi, resize ke 256x256 (bicubic), simpan JPEG kualitas 95.
    Ini menyamakan resolusi, rasio aspek dan riwayat kompresi kelas real dan fake
    (pada set C, fake 512x512 dan real 400x711 -> sebelumnya bisa membocorkan label).
  * untuk role=target juga dibuat versi "_c" lewat rantai kompresi aplikasi pesan
    (resize ke 192 px -> JPEG Q75 -> JPEG Q60), simulasi, bukan transmisi nyata.
  * hitung average-hash 64-bit tiap gambar; laporkan gambar REAL target yang identik
    dengan gambar real di set train/val/source (mis. FFHQ yang dipakai A dan B).

Keluaran:
  OUT\images\<nama_set>\{real,fake}\*.jpg
  OUT\manifest.csv   (set, y, path, src_path, ahash, dup_of_source)
  OUT\duplicates_report.txt

Pakai:
  python prepare_sets.py --sets sets.csv --out C:\deepfake\mtap_out [--drop-dups]
"""
import argparse, csv, io, os, random, sys
from PIL import Image

EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
SIZE, Q_HARM = 256, 95


def list_images(d):
    if not d or not os.path.isdir(d):
        sys.exit(f"Folder tidak ditemukan: {d}")
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(EXT))


def harmonise(im):
    im = im.convert("RGB"); w, h = im.size; s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return im.resize((SIZE, SIZE), Image.BICUBIC)


def jpeg(im, q):
    b = io.BytesIO(); im.save(b, "JPEG", quality=q); b.seek(0)
    return Image.open(b).convert("RGB")


def platform_chain(im):
    im = im.resize((192, 192), Image.BICUBIC)
    return jpeg(jpeg(im, 75), 60)


def ahash(im):
    g = im.convert("L").resize((8, 8), Image.BILINEAR); px = list(g.tobytes()); m = sum(px) / 64
    return "".join("1" if p > m else "0" for p in px)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop-dups", action="store_true", help="buang gambar real target yang identik dengan real sumber")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.sets, encoding="utf-8-sig")))
    rnd = random.Random(a.seed)
    manifest, src_hashes, dropped = [], set(), []
    # proses set non-target dulu agar hash sumber tersedia saat memeriksa target
    rows.sort(key=lambda r: r["role"] == "target")
    for r in rows:
        name, role, kmax = r["name"].strip(), r["role"].strip(), int(r["max_per_class"] or 0)
        variants = [name] + ([name + "_c"] if role == "target" else [])
        for y, d in ((0, r["real_dir"]), (1, r["fake_dir"])):
            files = list_images(d.strip())
            if kmax and len(files) > kmax:
                files = sorted(rnd.sample(files, kmax))
            cls = "fake" if y else "real"
            for v in variants:
                os.makedirs(os.path.join(a.out, "images", v, cls), exist_ok=True)
            n_dup = 0
            for i, fp in enumerate(files, 1):
                try:
                    im = harmonise(Image.open(fp))
                except Exception as e:
                    print("  lewati (gagal dibuka):", fp, e); continue
                h = ahash(im)
                dup = role == "target" and y == 0 and h in src_hashes
                if role != "target" and y == 0:
                    src_hashes.add(h)
                if dup:
                    n_dup += 1
                    if a.drop_dups:
                        dropped.append((name, fp)); continue
                base = os.path.splitext(os.path.basename(fp))[0] + ".jpg"
                for v in variants:
                    out = os.path.join(a.out, "images", v, cls, base)
                    if not os.path.exists(out):
                        (platform_chain(im) if v.endswith("_c") else im).save(out, "JPEG", quality=Q_HARM)
                    manifest.append(dict(set=v, role=role, y=y, path=out, src_path=fp, ahash=h, dup_of_source=int(dup)))
                if i % 500 == 0:
                    print(f"  [{name}/{cls}] {i}/{len(files)}", flush=True)
            print(f"{name}/{cls}: {len(files)} gambar" + (f", {n_dup} identik dengan real sumber" if role == "target" and y == 0 else ""), flush=True)
    with open(os.path.join(a.out, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0])); w.writeheader(); w.writerows(manifest)
    dups = [(m["set"], m["src_path"]) for m in manifest if m["dup_of_source"] and not m["set"].endswith("_c")] + dropped
    with open(os.path.join(a.out, "duplicates_report.txt"), "w", encoding="utf-8") as f:
        f.write(f"Gambar real target yang hash-nya identik dengan real train/val/source: {len(dups)}\n")
        f.write("(dibuang)\n" if a.drop_dups else "(TIDAK dibuang; jalankan ulang dengan --drop-dups bila perlu)\n")
        for st, sp in dups:
            f.write(f"{st}\t{sp}\n")
    print(f"selesai: {len(manifest)} baris manifest; duplikat real target = {len(dups)}")


if __name__ == "__main__":
    main()
