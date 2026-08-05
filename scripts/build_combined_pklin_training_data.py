"""Build the combined pklin training set: original w0wa run + boundary top-up.

Two problems this solves.

1. ORDERING. scripts/train_emulator.py reads f["cls"][:ntrain], i.e. the FIRST ntrain
   rows. A plain concatenation would park the entire top-up beyond ntrain=200000 and the
   trainer would never see it. So the two sets are interleaved proportionally along the
   whole file: every output block carries the same original:topup ratio, which makes any
   prefix — and the reserved tail — a representative mix.

   Both inputs are already random in parameter space (each is a contiguous slice of a
   Latin hypercube), so proportional block interleaving is sufficient mixing; no global
   random permutation is needed, and avoiding one keeps the reads sequential. A random
   gather across a 63000-wide dataset would be punishingly slow on Lustre.

2. MEMORY. cls is stored as float32 here, not float64. The network trains in float32
   regardless, and train_emulator.py holds ~3 simultaneous copies of the (ntrain x 63000)
   block (load, log-transform, StandardScaler/PCA), so halving the element size doubles
   the rows that fit a given request: at 40 x 8192 MB = 320 GB the ceiling goes from
   ~200k rows to ~423k. Precision is a non-issue — float32 carries ~6e-8 relative, four
   orders below the ~1e-3 accuracy the emulator is aiming at, and P_lin's minimum
   (~1e-20) is far above the float32 denormal limit.

Row layout of the output:
    [0, NTRAIN)        -> passed to keras (which takes its last 20% as validation)
    [NTRAIN, N_total)  -> TRUE hold-out, never seen by fit(). The first pklin emulator
                          had none: ntrain=200000 < 386154 left a real hold-out by luck,
                          but hz/cmb at ntrain=1e6 had only the validation split.
"""
import h5py
import hdf5plugin  # noqa: F401  registers the zstd filter
import numpy as np

WORK = ("/cluster/work/refregier/alexree/multiprobe_framework/combined_probes_data/"
        "emu_training_data_mgcamb")
ORIG = f"{WORK}/mgcamb_pklin_td_w0wa/total_data.h5"
TOP = "/cluster/scratch/areeves/mgcamb_pklin_td_w0wa_topup/total_data.h5"
OUT = f"{WORK}/mgcamb_pklin_td_w0wa_combined/total_data.h5"

BLOCK = 4000          # output rows per write; 4000 x 63000 x 4 B = 1.0 GB
NTRAIN_TARGET = 400_000   # what the retrain will pass as --ntrain


def main():
    import os
    os.makedirs(os.path.dirname(OUT), exist_ok=True)

    with h5py.File(ORIG, "r") as fo, h5py.File(TOP, "r") as ft:
        n_o, n_cols = fo["cls"].shape
        n_t = ft["cls"].shape[0]
        assert ft["cls"].shape[1] == n_cols, (fo["cls"].shape, ft["cls"].shape)
        assert fo["params"].dtype == ft["params"].dtype, "param dtypes differ"
        assert np.allclose(fo["z_grid"][:], ft["z_grid"][:]), "z grids differ"
        assert np.allclose(fo["k_grid"][:], ft["k_grid"][:]), "k grids differ"
        n_tot = n_o + n_t
        frac_t = n_t / n_tot
        print(f"original : {n_o:>7d} rows")
        print(f"top-up   : {n_t:>7d} rows  ({100*frac_t:.1f}% of combined)")
        print(f"combined : {n_tot:>7d} rows x {n_cols} cols, float32 "
              f"-> {n_tot*n_cols*4/2**30:.1f} GiB")

        # per-block quotas, accumulated so rounding never drifts
        with h5py.File(OUT, "w") as fw:
            dc = fw.create_dataset("cls", shape=(n_tot, n_cols), dtype=np.float32,
                                   chunks=(min(64, n_tot), n_cols), **hdf5plugin.Zstd())
            dp = fw.create_dataset("params", shape=(n_tot,), dtype=fo["params"].dtype)
            fw.create_dataset("z_grid", data=fo["z_grid"][:])
            fw.create_dataset("k_grid", data=fo["k_grid"][:])

            io = it = w = 0
            blk = 0
            while w < n_tot:
                n_this = min(BLOCK, n_tot - w)
                # how many top-up rows this block should carry to hold the global ratio
                want_t = int(round((w + n_this) * frac_t)) - it
                want_t = max(0, min(want_t, n_this, n_t - it))
                want_o = n_this - want_t
                if want_o > n_o - io:                 # original exhausted
                    want_o = n_o - io
                    want_t = min(n_this - want_o, n_t - it)

                parts_c, parts_p = [], []
                if want_o:
                    parts_c.append(fo["cls"][io:io + want_o, :].astype(np.float32))
                    parts_p.append(fo["params"][io:io + want_o])
                if want_t:
                    parts_c.append(ft["cls"][it:it + want_t, :].astype(np.float32))
                    parts_p.append(ft["params"][it:it + want_t])

                c = np.concatenate(parts_c, axis=0)
                p = np.concatenate(parts_p, axis=0)
                # shuffle within the block so the two sources are not locally segregated
                perm = np.random.default_rng(blk).permutation(len(c))
                dc[w:w + len(c)] = c[perm]
                dp[w:w + len(p)] = p[perm]

                io += want_o
                it += want_t
                w += len(c)
                blk += 1
                if blk % 25 == 0:
                    print(f"  {w:>7d}/{n_tot} rows  (orig {io}, topup {it})", flush=True)

            assert io == n_o and it == n_t and w == n_tot, (io, n_o, it, n_t, w, n_tot)
            fw.attrs["n_original"] = n_o
            fw.attrs["n_topup"] = n_t
            fw.attrs["ntrain_intended"] = NTRAIN_TARGET
            fw.attrs["source_original"] = ORIG
            fw.attrs["source_topup"] = TOP

    print(f"\nwrote {OUT}")
    verify(n_o, n_t, n_tot)


def verify(n_o, n_t, n_tot):
    """Confirm the boundary enrichment landed and the prefix/tail are representative."""
    with h5py.File(OUT, "r") as f:
        p = f["params"][:]
        s = p["w0"] + p["wa"]
        print(f"\ncombined: {f['cls'].shape} {f['cls'].dtype}")
        print("\nw0+wa shell density (the whole point of the top-up):")
        for lo in (-0.3, -0.6, -1.0):
            print(f"  w0+wa > {lo:4.1f}: {100*np.mean(s > lo):5.2f}% of combined")
        print("\nuniformity along the file (each prefix/tail must be representative):")
        for lab, sl in [("first 100k", slice(0, 100_000)),
                        ("first 400k (train)", slice(0, 400_000)),
                        ("tail 400k+ (hold-out)", slice(400_000, n_tot))]:
            ss = s[sl]
            print(f"  {lab:24s} n={len(ss):>7d}  w0+wa>-0.6: {100*np.mean(ss > -0.6):5.2f}%")
        # spot-check a row survived the float32 round trip
        with h5py.File(ORIG, "r") as fo:
            print(f"\nvalue sanity: combined P range [{f['cls'][0].min():.3e}, "
                  f"{f['cls'][0].max():.3e}] vs original "
                  f"[{fo['cls'][0].min():.3e}, {fo['cls'][0].max():.3e}]")


if __name__ == "__main__":
    main()
