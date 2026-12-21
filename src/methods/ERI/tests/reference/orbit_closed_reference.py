#!/usr/bin/env python3
"""Dense numpy reference of pivot_selection = "orbit_closed" on a unit-test fixture (golden lists of test_thc.cpp).

    python orbit_closed_reference.py <fixture dir (with pwscf.coqui.h5, pwscf.save)> <n0> <n1> <n2> <thresh> [<nprot> [notail]]

Dense numpy reference of thc::orbit_closed_pivots (test_thc.cpp golden lists), nspin = 1, all bands. It imports the
grid and orbit helpers pivot_closure and relabel_thc_orbits from ~/ceph/eph_diagrammatics/dev_scgw_accel (not in this repo). With w_ka = 1 for
a < nprot and w_ka = (E_k,nprot-1 - mu)/(E_ka - mu) above (mu = midgap between the last occupied band, nocc = nelec/2,
and the first empty one over the IBZ k), n_eff = sum_{k in IBZ} W_k sum_a w_ka^2 / nk, and no weights (n_eff = nb) if nprot is absent:
  P_k(r,r')  = sum_a w_ka^2 conj(u_ka(r)) u_ka(r'),  P_k^tail = the same sum over a >= nprot (dropped with "notail"),
  M0(r,r') = 1/(n_eff^2 nk) sum_{k in IBZ} W_k [ |P_k|^2 - |P_k^tail|^2 ],  M = 1/|G| sum_g M0(g r, g r'),
  while max D > thresh: take the orbit of argmax D, visit its members in increasing grid index, D(u) > thresh -> vector,
  else pivot without a vector.  Output orbit by orbit (orbits by smallest index).  Prints the list and the margins:
  minimum relative gap of the chosen orbit's residual to the best other orbit, and min |D(u)/thresh - 1| over the visited members.
"""
import sys
import h5py
import numpy as np
sys.path[:0] = ["/mnt/home/jlihm/ceph/eph_diagrammatics/dev_scgw_accel/s_p0_pivot_closure",
                "/mnt/home/jlihm/ceph/eph_diagrammatics/dev_scgw_accel/cpiv"]
from pivot_closure import grid_maps, orbit_labels, read_symmetries
from relabel_thc_orbits import orbit_order


def star_weights(f):
    rot, ft = read_symmetries(f)
    recv = f["System/reciprocal_vectors"][()]
    kpts_cart = f["System/BZ/kpoints"][()]
    nk_full = int(f["System/BZ"].attrs["number_of_kpoints"])
    kp_grid = f["System/BZ/kp_grid"][()].astype(int)
    kc = kpts_cart @ np.linalg.inv(recv)
    Rinv = np.linalg.inv(rot)
    w = np.empty(len(kc), dtype=np.int64)
    for ik, k in enumerate(kc):
        star = set()
        for s in (1, -1):
            for R in Rinv:
                star.add(tuple(np.rint(s * (k @ R) * kp_grid).astype(int) % kp_grid))
        w[ik] = len(star)
    assert w.sum() == nk_full, (w.sum(), nk_full)
    return w, nk_full


def orbitals(save, nk, N, nb):
    nnr = int(np.prod(N))
    psi = np.empty((nk, nb, nnr), dtype=np.complex128)
    for k in range(nk):
        with h5py.File(f"{save}/wfc{k + 1}.hdf5", "r") as fw:
            miller = fw["MillerIndices"][()].astype(np.int64)
            assert np.all(np.abs(miller) <= N // 2), "wfc sphere does not fit the mesh"
            c = fw["evc"][:nb].view(np.complex128)
        buf = np.zeros((nb, nnr), dtype=np.complex128)
        idx = np.mod(miller, N)
        buf[:, (idx[:, 0] * N[1] + idx[:, 1]) * N[2] + idx[:, 2]] = c
        psi[k] = np.fft.ifftn(buf.reshape(nb, *N), axes=(1, 2, 3)).reshape(nb, nnr) * nnr
    return psi


def main():
    fix, thresh = sys.argv[1], float(sys.argv[5])
    nprot = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    tail = nprot > 0 and not (len(sys.argv) > 7 and sys.argv[7] == "notail")
    N = np.array([int(x) for x in sys.argv[2:5]])
    with h5py.File(f"{fix}/pwscf.coqui.h5", "r") as f:
        rot, _ = read_symmetries(f)
        w, nk_full = star_weights(f)
        eig = f["Orbitals/eigval"][0]
        nb = eig.shape[-1]
        nocc = int(round(float(f["System"].attrs["number_of_elec"]))) // 2
        mu = 0.5 * (eig[:, nocc - 1].max() + eig[:, nocc].min())
    maps, nonint = grid_maps(rot, N, "coqui")
    assert nonint < 1e-6
    psi = orbitals(f"{fix}/pwscf.save", len(w), N, nb)
    nnr = maps.shape[1]
    wb = np.ones((len(w), nb))
    if nprot > 0:
        for k in range(len(w)):
            wb[k, nprot:] = (eig[k, nprot - 1] - mu) / (eig[k, nprot:] - mu)
    n_eff = float(w @ (wb ** 2).sum(axis=1)) / nk_full
    M0 = np.zeros((nnr, nnr))
    for k in range(len(w)):
        P = psi[k].conj().T @ (psi[k] * (wb[k] ** 2)[:, None])
        M0 += w[k] * (P.real ** 2 + P.imag ** 2)
        if tail:
            Pt = psi[k][nprot:].conj().T @ (psi[k][nprot:] * (wb[k, nprot:] ** 2)[:, None])
            M0 -= w[k] * (Pt.real ** 2 + Pt.imag ** 2)
    M0 /= n_eff ** 2 * nk_full
    M = sum(M0[np.ix_(m, m)] for m in maps) / len(maps)
    label = orbit_labels(maps)
    members_of = {}
    for r, l in enumerate(label):
        members_of.setdefault(int(l), []).append(r)
    D = M.diagonal().copy()
    R = np.zeros((0, nnr))
    pts, nvec, gap, tmarg, nsteps = [], 0, np.inf, np.inf, 0
    while D.max() > thresh:
        r = int(np.argmax(D)); lab = int(label[r])
        other = D[label != lab].max() if (label != lab).any() else 0.0
        gap = min(gap, D[r] / max(other, 1e-300) - 1)
        for u in members_of[lab]:
            v = D[u]; tmarg = min(tmarg, abs(v / thresh - 1))
            if v > thresh:
                rn = (M[u] - R[:, u] @ R) / np.sqrt(v)
                R = np.vstack([R, rn]); D = D - rn ** 2; nvec += 1
        pts += members_of[lab]; nsteps += 1
    pts = np.sort(np.array(pts)); perm, sizes = orbit_order(pts, maps)
    lst = pts[perm]
    print(f"mesh {N.tolist()} nnr {nnr} nk_ibz {len(w)} nb {nb} n_eff {n_eff:.6f} |G| {len(maps)} thresh {thresh}")
    print(f"Np {len(lst)} orbits {nsteps} vectors {nvec} final_maxD {D.max():.3e}")
    print(f"min_orbit_choice_margin {gap:.3e} min_thresh_margin {tmarg:.3e}")
    print("list", ",".join(str(int(x)) for x in lst))


main()
