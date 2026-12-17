#ifndef COQUI_LITTLE_GROUP_BASIS_HPP
#define COQUI_LITTLE_GROUP_BASIS_HPP

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "nda/nda.hpp"
#include "nda/blas.hpp"
#include "nda/lapack.hpp"

#include "configuration.hpp"
#include "utilities/check.hpp"
#include "utilities/kpoint_utils.hpp"
#include "utilities/symmetry.hpp"
#include "methods/ERI/pivot_symmetry.hpp"

namespace methods {

/**
 * Representation D_g of the unitary little group H_x = {g : R_g^T x = x mod 1} of a q-point x (crystal coordinates) on
 * the THC pivots of a closed pivot set:
 *
 *   (D_g v)_P = theta_{g,x}(P) v_{pi_g P},   (D_g M D_g^H)_{PQ} = theta_P conj(theta_Q) M_{pi_g P, pi_g Q},
 *   theta_{g,x}(P) = exp(i x.r_P) / exp(i y.r_{pi_g P}),   y = R_g^T x (unwrapped: y = x + G, G a reciprocal lattice vector),
 *
 * i.e. the law (E5) of pair_orbit_maps_t with source slot = target slot. A matrix M(x) that carries the pivot index on
 * both sides (Pi(x), Z(x)) obeys M = D_g M D_g^H up to its little-group asymmetry. Built by make_little_group_rep, read by
 * make_little_group_basis.
 */
struct little_group_rep_t {
  std::vector<long> ops;                          // indices of H_x in symm_list
  std::vector<nda::array<long, 1>> perm;          // pi_g(P) = pivot_symmetry_t::op_perm(g, P), per element of H_x
  std::vector<nda::array<ComplexType, 1>> theta;  // theta_{g,x}(P), per element of H_x
  long size() const { return long(ops.size()); }
};

/**
 * little_group_rep_t of the point x_crys (crystal coordinates). With unwrapped_y = false the phase uses the stored
 * coordinate y = x instead of y = R_g^T x, which is not a representation at an umklapp element (only the test of
 * that statement sets it). Called by make_little_group_basis.
 */
inline little_group_rep_t make_little_group_rep(pivot_symmetry_t const& ps, std::vector<utils::symm_op> const& symm_list,
                                                nda::ArrayOfRank<1> auto const& x_crys, bool unwrapped_y = true) {
  long nsym = ps.op_perm.extent(0), Np = ps.op_perm.extent(1);
  utils::check(nsym == long(symm_list.size()), "make_little_group_rep: {} permutations for {} operations", nsym, symm_list.size());
  little_group_rep_t rep;
  nda::array<ComplexType, 1> ph_x(Np), ph_y(Np);
  nda::array<double, 1> x(3), y(3);
  for (int a = 0; a < 3; ++a) x(a) = x_crys(a);
  utils::rspace_phase_factor(x, ps.mesh, ps.pivots, ph_x);
  for (long g = 0; g < nsym; ++g) {
    // 1. y = R_g^T x; g is in H_x if y = x mod 1
    bool in_H = true;
    for (int a = 0; a < 3; ++a) {
      y(a) = symm_list[g].R(0, a) * x(0) + symm_list[g].R(1, a) * x(1) + symm_list[g].R(2, a) * x(2);
      double d = y(a) - x(a);
      if (std::abs(d - std::round(d)) > 1e-6) in_H = false;
    }
    if (not in_H) continue;
    // 2. theta_{g,x}(P) = exp(i x.r_P) / exp(i y.r_{pi_g P})
    if (not unwrapped_y) y = x;
    utils::rspace_phase_factor(y, ps.mesh, ps.pivots, ph_y);
    rep.ops.push_back(g);
    rep.perm.emplace_back(Np);
    rep.theta.emplace_back(Np);
    for (long P = 0; P < Np; ++P) {
      rep.perm.back()(P) = ps.op_perm(g, P);
      rep.theta.back()(P) = ph_x(P) / ph_y(ps.op_perm(g, P));
    }
  }
  return rep;
}

/// Largest deviation of {D_g} from a group (closure_defect) and the pair of elements (g, h) that attains it.
struct little_group_closure_t {
  double defect = 0.0;
  long g = 0, h = 0;
};

/**
 * Closure of {D_g} under products: for every pair (g, h) of H_x the product D_g D_h, (D_g D_h v)_P = theta_g(P)
 * theta_h(pi_g P) v_{pi_h pi_g P}, must equal some D_k of H_x. defect = max over (g, h) of the smallest max_P |phase of the
 * product - theta_k(P)| over the k with the same permutation (infinity if no k has it). A true (not projective)
 * representation has defect at round-off. Called by make_little_group_basis and its test.
 */
inline little_group_closure_t little_group_closure(little_group_rep_t const& rep) {
  long nH = rep.size();
  long Np = nH > 0 ? rep.perm[0].size() : 0;
  little_group_closure_t out;
  for (long g = 0; g < nH; ++g)
    for (long h = 0; h < nH; ++h) {
      double best = std::numeric_limits<double>::infinity();
      for (long k = 0; k < nH; ++k) {
        double d = 0.0;
        for (long P = 0; P < Np and d < best; ++P) {
          long Pg = rep.perm[g](P);
          if (rep.perm[h](Pg) != rep.perm[k](P)) { d = std::numeric_limits<double>::infinity(); break; }
          d = std::max(d, std::abs(rep.theta[g](P) * rep.theta[h](Pg) - rep.theta[k](P)));
        }
        best = std::min(best, d);
      }
      if (best > out.defect or (g == 0 and h == 0)) { out.defect = best; out.g = rep.ops[g]; out.h = rep.ops[h]; }
    }
  return out;
}

/**
 * Symmetry-adapted basis of the pivot index for a q-point x: columns F_{i,b,j} (irrep i of dimension d_i, row b < d_i,
 * copy j < m_i) of a unitary U, with every irrep occurring in m_i equal copies, so that a matrix M = D_g M D_g^H (all g of
 * H_x) is, in this basis, d_i copies of one m_i x m_i block per irrep i:
 *
 *   B_i = F_{i,0}^H M F_{i,0},   M = sum_{i,b} F_{i,b} B_i F_{i,b}^H.
 *
 * The columns are local to the H_x-orbits of the pivots (each orbit lies inside one closed pivot block) and are stored
 * sparse (CSC): columns of (i, b) are col0[i] + b m_i + [0, m_i), in the same copy order for every row b.
 * Built by make_little_group_basis (rank 0 of scr_coulomb_t, then broadcast_little_group_basis), read by to_irrep_block and
 * from_irrep_block_add. For H_x = {identity} (trivial()) U = I and the dense matrix is used as it is.
 */
struct little_group_basis_t {
  long Np = 0;
  long n_H = 0;                                 // |H_x|
  long n_orbits = 0, max_orbit = 0;             // H_x-orbits of the pivots, the size of the largest
  std::vector<long> irrep_dim, irrep_mult;      // d_i, m_i
  std::vector<long> col0;                       // first column of (i, b = 0)
  std::vector<long> z_block_offset;             // n_irrep + 1: offset of the m_i x m_i block of irrep i in a flat store
  std::vector<long> col_ptr;                    // Np + 1
  std::vector<long> row;                        // pivot of each stored entry
  std::vector<ComplexType> val;                 // value of each stored entry

  bool trivial() const { return n_H == 1; }
  long n_irrep() const { return long(irrep_dim.size()); }
  /// sum_i m_i^2: elements of all blocks of one matrix
  long block_elements() const { return z_block_offset.empty() ? 0 : z_block_offset.back(); }
  /// sum_i m_i^3 / Np^3: the cost of the block solve in units of one dense matrix
  double cost_ratio() const {
    double c = 0.0;
    for (long m : irrep_mult) c += double(m) * double(m) * double(m);
    return c / (double(Np) * double(Np) * double(Np));
  }
  long max_mult() const { return irrep_mult.empty() ? 0 : *std::max_element(irrep_mult.begin(), irrep_mult.end()); }
};

namespace detail {

using lg_cmat = std::vector<ComplexType>;   // column-major s x s

/// One H_x-orbit of the pivots with its local D_k (nH matrices) and the eigen-decomposition of the random element A.
struct lg_orbit_t {
  std::vector<long> piv;       // pivots of the orbit, increasing
  long s = 0;
  std::vector<lg_cmat> D;      // D_k local, (i, j) = D[k][i + j s] = theta_k(P_i) delta_{j, pos(pi_k P_i)}
  lg_cmat V;                   // eigenvectors of A, column j
  std::vector<double> w;       // eigenvalues of A
  std::vector<long> cl;        // cluster of each eigenvalue
};

inline lg_cmat lg_matmul(lg_cmat const& A, lg_cmat const& B, long s, bool conj_trans_A = false) {
  lg_cmat C(s * s, ComplexType(0));
  for (long j = 0; j < s; ++j)
    for (long l = 0; l < s; ++l) {
      ComplexType b = B[l + j * s];
      for (long i = 0; i < s; ++i) C[i + j * s] += (conj_trans_A ? std::conj(A[l + i * s]) : A[i + l * s]) * b;
    }
  return C;
}

/**
 * One attempt of make_little_group_basis with the random coefficients of `seed`. Returns an empty string and fills
 * `B` on success, else the reason (a cluster gap below 1e-7 of the spectrum, unequal copies, a failed check).
 * Steps: 1. per orbit A = sum_g c_g D_g + h.c. and its eigen-decomposition; 2. eigenvalue clusters over all orbits (one
 * per irrep row); 3. clusters coupled by R = sum_g r_g D_g form one irrep; 4. row 0: the eigenvectors of the first
 * cluster, row b: Proj_b R F_0, normalized, in the same copy order; 5. checks: U unitary, U^H D_g U equal blocks.
 */
inline std::string little_group_basis_attempt(little_group_rep_t const& rep, std::vector<std::vector<long>> const& orbits,
                                              long Np, long seed, little_group_basis_t& B) {
  long nH = rep.size(), n_orb = long(orbits.size());
  std::mt19937_64 gen(0x5eed0000ULL + 7919ULL * seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<ComplexType> cA(nH), cR(nH);
  for (long k = 0; k < nH; ++k) { cA[k] = ComplexType(nd(gen), nd(gen)); cR[k] = ComplexType(nd(gen), nd(gen)); }

  // 1. per orbit: D_k, A = sum c_k D_k + h.c., eigen-decomposition
  std::vector<lg_orbit_t> orb(n_orb);
  std::vector<long> pos(Np, -1);
  for (long o = 0; o < n_orb; ++o) {
    auto& O = orb[o];
    O.piv = orbits[o];
    O.s = long(O.piv.size());
    long s = O.s;
    for (long i = 0; i < s; ++i) pos[O.piv[i]] = i;
    O.D.assign(nH, lg_cmat(s * s, ComplexType(0)));
    lg_cmat A(s * s, ComplexType(0));
    for (long k = 0; k < nH; ++k)
      for (long i = 0; i < s; ++i) {
        long P = O.piv[i];
        long j = pos[rep.perm[k](P)];
        O.D[k][i + j * s] = rep.theta[k](P);
        A[i + j * s] += cA[k] * rep.theta[k](P);
      }
    for (long i = 0; i < s; ++i)
      for (long j = 0; j <= i; ++j) {
        ComplexType a = A[i + j * s] + std::conj(A[j + i * s]);
        A[i + j * s] = a;
        A[j + i * s] = std::conj(a);
      }
    for (long i = 0; i < s; ++i) pos[O.piv[i]] = -1;
    O.V = A;
    O.w.assign(s, 0.0);
    int lwork = -1, info = 0, n = int(s);
    ComplexType wq;
    std::vector<double> rwork(std::max(1L, 3 * s - 2));
    nda::lapack::f77::heev('V', 'U', n, O.V.data(), n, O.w.data(), &wq, lwork, rwork.data(), info);
    lwork = int(wq.real());
    std::vector<ComplexType> work(std::max(1, lwork));
    nda::lapack::f77::heev('V', 'U', n, O.V.data(), n, O.w.data(), work.data(), lwork, rwork.data(), info);
    if (info != 0) return "heev failed (info " + std::to_string(info) + ")";
    O.cl.assign(s, -1);
  }

  // 2. clusters of the eigenvalues of all orbits: cut where the sorted spectrum has a gap above 1e-7 of its scale; a
  //    cluster must be tighter than 1e-9 of the scale (the gap and the spread must be separated)
  std::vector<std::tuple<double, long, long>> ev;
  double scale = 0.0;
  for (long o = 0; o < n_orb; ++o)
    for (long j = 0; j < orb[o].s; ++j) { ev.emplace_back(orb[o].w[j], o, j); scale = std::max(scale, std::abs(orb[o].w[j])); }
  if (not(scale > 0.0)) return "A has a zero spectrum";
  std::sort(ev.begin(), ev.end());
  long ncl = 0;
  double cl_lo = std::get<0>(ev[0]);
  for (size_t e = 0; e < ev.size(); ++e) {
    if (e > 0 and std::get<0>(ev[e]) - std::get<0>(ev[e - 1]) > 1e-7 * scale) { ++ncl; cl_lo = std::get<0>(ev[e]); }
    if (std::get<0>(ev[e]) - cl_lo > 1e-9 * scale) return "an eigenvalue cluster is wider than 1e-9 of the spectrum";
    orb[std::get<1>(ev[e])].cl[std::get<2>(ev[e])] = ncl;
  }
  ++ncl;
  std::vector<long> cl_mult(ncl, 0);
  for (auto const& e : ev) ++cl_mult[orb[std::get<1>(e)].cl[std::get<2>(e)]];

  // 3. clusters coupled by R = sum_g r_g D_g (some orbit has a matrix element above 1e-8) form one irrep
  std::vector<long> par(ncl);
  std::iota(par.begin(), par.end(), 0L);
  auto find = [&](long a) { while (par[a] != a) { par[a] = par[par[a]]; a = par[a]; } return a; };
  std::vector<lg_cmat> Rsum(n_orb);
  for (long o = 0; o < n_orb; ++o) {
    long s = orb[o].s;
    Rsum[o].assign(s * s, ComplexType(0));
    for (long k = 0; k < nH; ++k)
      for (long e = 0; e < s * s; ++e) Rsum[o][e] += cR[k] * orb[o].D[k][e];
    auto T = lg_matmul(Rsum[o], orb[o].V, s);
    auto W = lg_matmul(orb[o].V, T, s, true);    // V^H R V
    std::map<std::pair<long, long>, double> nrm2;
    for (long a = 0; a < s; ++a)
      for (long b = 0; b < s; ++b)
        if (orb[o].cl[a] != orb[o].cl[b]) nrm2[{orb[o].cl[a], orb[o].cl[b]}] += std::norm(W[a + b * s]);
    for (auto const& [ab, v] : nrm2)
      if (std::sqrt(v) > 1e-8) par[find(ab.first)] = find(ab.second);
  }
  std::vector<long> irrep_of_root(ncl, -1);
  std::vector<std::vector<long>> irr_clusters;   // clusters of each irrep, in increasing cluster index
  for (long c = 0; c < ncl; ++c) {
    long r = find(c);
    if (irrep_of_root[r] < 0) { irrep_of_root[r] = long(irr_clusters.size()); irr_clusters.emplace_back(); }
    irr_clusters[irrep_of_root[r]].push_back(c);
  }
  long n_irrep = long(irr_clusters.size());
  B = little_group_basis_t{};
  B.Np = Np;
  B.n_H = nH;
  B.n_orbits = n_orb;
  for (auto const& o : orbits) B.max_orbit = std::max(B.max_orbit, long(o.size()));
  long col_total = 0;
  for (long i = 0; i < n_irrep; ++i) {
    long d = long(irr_clusters[i].size()), m = cl_mult[irr_clusters[i][0]];
    for (long c : irr_clusters[i])
      if (cl_mult[c] != m) return "the rows of an irrep have unequal multiplicity";
    B.irrep_dim.push_back(d);
    B.irrep_mult.push_back(m);
    B.col0.push_back(col_total);
    B.z_block_offset.push_back(i == 0 ? 0 : B.z_block_offset.back() + B.irrep_mult[i - 1] * B.irrep_mult[i - 1]);
    col_total += d * m;
  }
  B.z_block_offset.push_back(B.z_block_offset.back() + B.irrep_mult.back() * B.irrep_mult.back());
  if (col_total != Np) return "the columns do not span the pivot space";

  // 4. columns: row 0 = eigenvectors of the first cluster of the irrep; row b = Proj_b R F_0, normalized per column
  struct col_t { long o; lg_cmat v; };
  std::vector<std::vector<col_t>> cols(Np);    // indexed by global column, one entry each
  for (long i = 0; i < n_irrep; ++i) {
    long d = B.irrep_dim[i], m = B.irrep_mult[i];
    long c0 = irr_clusters[i][0];
    for (long b = 0; b < d; ++b) {
      long j = 0;
      for (long o = 0; o < n_orb; ++o) {
        long s = orb[o].s;
        std::vector<long> idx0, idxb;
        for (long a = 0; a < s; ++a) {
          if (orb[o].cl[a] == c0) idx0.push_back(a);
          if (orb[o].cl[a] == irr_clusters[i][b]) idxb.push_back(a);
        }
        if (idx0.size() != idxb.size()) return "an orbit holds unequal numbers of the rows of an irrep";
        for (long a0 : idx0) {
          lg_cmat f(s);
          for (long p = 0; p < s; ++p) f[p] = orb[o].V[p + a0 * s];
          if (b > 0) {
            // Proj_b R f = sum_e E_e (E_e^H R f), E_e the eigenvectors of cluster b
            lg_cmat Rf(s, ComplexType(0)), g(s, ComplexType(0));
            for (long p = 0; p < s; ++p)
              for (long q = 0; q < s; ++q) Rf[p] += Rsum[o][p + q * s] * f[q];
            for (long e : idxb) {
              ComplexType ov = 0.0;
              for (long p = 0; p < s; ++p) ov += std::conj(orb[o].V[p + e * s]) * Rf[p];
              for (long p = 0; p < s; ++p) g[p] += orb[o].V[p + e * s] * ov;
            }
            f = g;
          }
          double nrm = 0.0;
          for (auto const& x : f) nrm += std::norm(x);
          nrm = std::sqrt(nrm);
          if (not(nrm > 1e-6)) return "a rotated basis vector vanishes";
          for (auto& x : f) x /= nrm;
          if (j >= m) return "the copy count of an irrep exceeds its multiplicity";
          cols[B.col0[i] + b * m + j].push_back({o, f});
          ++j;
        }
      }
      if (j != m) return "the copy count of an irrep differs from its multiplicity";
    }
  }
  // (the unit-norm columns of row b > 0 are Proj_b R F_0 divided by their own norm; the norms of all columns of a row
  // are equal by construction when the copies are consistent, which the block check below verifies)

  // 5. checks per orbit: U_o unitary and U_o^H D_k U_o = rho_k(i)_{bb'} delta_{jj'} with rho_k(i) the same for every copy
  std::vector<std::vector<long>> orbit_cols(n_orb);
  std::vector<long> irr_of_col(Np), row_of_col(Np), copy_of_col(Np);
  for (long i = 0; i < n_irrep; ++i)
    for (long b = 0; b < B.irrep_dim[i]; ++b)
      for (long j = 0; j < B.irrep_mult[i]; ++j) {
        long c = B.col0[i] + b * B.irrep_mult[i] + j;
        if (cols[c].size() != 1) return "a column is missing";
        irr_of_col[c] = i; row_of_col[c] = b; copy_of_col[c] = j;
        orbit_cols[cols[c][0].o].push_back(c);
      }
  std::vector<std::vector<ComplexType>> rho(nH * n_irrep);   // reference d x d block of (k, i), set on first use
  double worst = 0.0;
  for (long o = 0; o < n_orb; ++o) {
    long s = orb[o].s;
    if (long(orbit_cols[o].size()) != s) return "an orbit does not hold as many columns as pivots";
    lg_cmat U(s * s);
    for (long a = 0; a < s; ++a)
      for (long p = 0; p < s; ++p) U[p + a * s] = cols[orbit_cols[o][a]][0].v[p];
    auto UU = lg_matmul(U, U, s, true);
    for (long a = 0; a < s; ++a) UU[a + a * s] -= 1.0;
    double u = 0.0;
    for (auto const& x : UU) u += std::norm(x);
    worst = std::max(worst, std::sqrt(u));
    for (long k = 0; k < nH; ++k) {
      auto DU = lg_matmul(orb[o].D[k], U, s);
      auto M = lg_matmul(U, DU, s, true);   // U^H D_k U
      for (long a = 0; a < s; ++a)
        for (long b2 = 0; b2 < s; ++b2) {
          long ca = orbit_cols[o][a], cb = orbit_cols[o][b2];
          ComplexType got = M[a + b2 * s];
          if (irr_of_col[ca] != irr_of_col[cb] or copy_of_col[ca] != copy_of_col[cb]) { worst = std::max(worst, std::abs(got)); continue; }
          long i = irr_of_col[ca], d = B.irrep_dim[i];
          auto& r = rho[k * n_irrep + i];
          if (r.empty()) r.assign(d * d, ComplexType(std::numeric_limits<double>::quiet_NaN()));
          ComplexType& ref = r[row_of_col[ca] + d * row_of_col[cb]];
          if (std::isnan(ref.real())) ref = got;
          worst = std::max(worst, std::abs(got - ref));
        }
    }
  }
  if (worst > 1e-12) return "unitarity or block structure of U^H D_g U off by " + std::to_string(worst);

  // CSC of U (entries below 1e-14 dropped)
  B.col_ptr.assign(Np + 1, 0);
  for (long c = 0; c < Np; ++c) {
    auto const& cc = cols[c][0];
    for (long p = 0; p < orb[cc.o].s; ++p)
      if (std::abs(cc.v[p]) > 1e-14) { B.row.push_back(orb[cc.o].piv[p]); B.val.push_back(cc.v[p]); }
    B.col_ptr[c + 1] = long(B.row.size());
  }
  return "";
}

} // namespace detail

/**
 * little_group_basis_t of the q-point x_crys (crystal coordinates) for the closed pivot set of ps: H_x and D_g
 * (make_little_group_rep), the closure of {D_g} (abort naming x and the pair of operations if it fails), the H_x-orbits
 * of the pivots, and the symmetry-adapted basis from a random element of the group algebra (retried with new random
 * coefficients if two irrep rows come out nearly degenerate or a check fails; aborts after 8 attempts).
 * Called once per run per IBZ q by scr_coulomb_t::dyson_W_in_place_irreps on rank 0.
 */
inline little_group_basis_t make_little_group_basis(pivot_symmetry_t const& ps, std::vector<utils::symm_op> const& symm_list,
                                                    nda::ArrayOfRank<1> auto const& x_crys) {
  auto rep = make_little_group_rep(ps, symm_list, x_crys);
  long nH = rep.size(), Np = ps.op_perm.extent(1);
  utils::check(nH >= 1, "make_little_group_basis: the identity is not in the little group of x = ({:.4f}, {:.4f}, {:.4f})",
               x_crys(0), x_crys(1), x_crys(2));
  // 1. {D_g} is a representation
  auto clo = little_group_closure(rep);
  utils::check(clo.defect <= 1e-10, "make_little_group_basis: x = ({:.4f}, {:.4f}, {:.4f}): D_{} D_{} is not an element of "
               "the little group representation (defect {:.3e}).", x_crys(0), x_crys(1), x_crys(2), clo.g, clo.h, clo.defect);
  // 2. orbits of the pivots under H_x (smallest pivot first)
  std::vector<long> parent(Np);
  std::iota(parent.begin(), parent.end(), 0L);
  auto find = [&](long a) { while (parent[a] != a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
  for (long k = 0; k < nH; ++k)
    for (long P = 0; P < Np; ++P) {
      long a = find(P), b = find(rep.perm[k](P));
      if (a != b) parent[std::max(a, b)] = std::min(a, b);
    }
  std::vector<std::vector<long>> orbits;
  std::vector<long> orbit_of_root(Np, -1);
  for (long P = 0; P < Np; ++P) {
    long r = find(P);
    if (orbit_of_root[r] < 0) { orbit_of_root[r] = long(orbits.size()); orbits.emplace_back(); }
    orbits[orbit_of_root[r]].push_back(P);
  }
  // 3. basis
  little_group_basis_t B;
  std::string why;
  for (long seed = 0; seed < 8; ++seed) {
    why = detail::little_group_basis_attempt(rep, orbits, Np, seed, B);
    if (why.empty()) return B;
  }
  utils::check(false, "make_little_group_basis: x = ({:.4f}, {:.4f}, {:.4f}), |H| = {}: no symmetry-adapted basis in 8 attempts: {}",
               x_crys(0), x_crys(1), x_crys(2), nH, why);
  return B;
}

/**
 * Broadcast of a little_group_basis_t built on rank 0 to the ranks of comm (collective). Called by scr_coulomb_t after
 * rank 0 built the bases of all IBZ q, so that every rank holds the same basis whatever its thread count.
 */
inline void broadcast_little_group_basis(auto& comm, little_group_basis_t& B) {
  std::array<long, 6> hdr = {B.Np, B.n_H, B.n_orbits, B.max_orbit, B.n_irrep(), long(B.row.size())};
  comm.broadcast_n(hdr.data(), 6, 0);
  B.Np = hdr[0]; B.n_H = hdr[1]; B.n_orbits = hdr[2]; B.max_orbit = hdr[3];
  long ni = hdr[4], nnz = hdr[5];
  B.irrep_dim.resize(ni); B.irrep_mult.resize(ni); B.col0.resize(ni); B.z_block_offset.resize(ni + 1);
  B.col_ptr.resize(B.Np + 1); B.row.resize(nnz); B.val.resize(nnz);
  comm.broadcast_n(B.irrep_dim.data(), ni, 0);
  comm.broadcast_n(B.irrep_mult.data(), ni, 0);
  comm.broadcast_n(B.col0.data(), ni, 0);
  comm.broadcast_n(B.z_block_offset.data(), ni + 1, 0);
  comm.broadcast_n(B.col_ptr.data(), B.Np + 1, 0);
  comm.broadcast_n(B.row.data(), nnz, 0);
  comm.broadcast_n(B.val.data(), nnz, 0);
}

/**
 * B_i = F_{i,0}^H M F_{i,0} of one irrep (m_i x m_i, into the C-ordered view Bi) from the whole Np x Np matrix M.
 * T is scratch of at least Np m_i elements. Steps: 1. T = M F on the rows F touches; 2. Bi = F^H T. Called by
 * solve_W_irrep_blocks for the polarizability of every matrix (and for Z once per run).
 */
inline void to_irrep_block(long i, nda::ArrayOfRank<2> auto const& M, little_group_basis_t const& b,
                           nda::ArrayOfRank<2> auto&& Bi, std::vector<ComplexType>& T) {
  long m = b.irrep_mult[i], c0 = b.col0[i];
  utils::check(Bi.extent(0) == m and Bi.extent(1) == m, "to_irrep_block: block of shape ({}, {}) for m = {}", Bi.extent(0), Bi.extent(1), m);
  T.resize(b.Np * m);
  std::vector<long> rows;
  {
    std::vector<char> mark(b.Np, 0);
    for (long e = b.col_ptr[c0]; e < b.col_ptr[c0 + m]; ++e) if (not mark[b.row[e]]) { mark[b.row[e]] = 1; rows.push_back(b.row[e]); }
  }
  // 1. T(p, j) = sum_e M(p, row_e) val_e over the entries of column j
  for (long p : rows)
    for (long j = 0; j < m; ++j) {
      ComplexType acc = 0.0;
      for (long e = b.col_ptr[c0 + j]; e < b.col_ptr[c0 + j + 1]; ++e) acc += M(p, b.row[e]) * b.val[e];
      T[p * m + j] = acc;
    }
  // 2. Bi(a, j) = sum_e conj(val_e) T(row_e, j) over the entries of column a
  for (long a = 0; a < m; ++a) {
    for (long j = 0; j < m; ++j) Bi(a, j) = 0.0;
    for (long e = b.col_ptr[c0 + a]; e < b.col_ptr[c0 + a + 1]; ++e) {
      ComplexType v = std::conj(b.val[e]);
      ComplexType const* Tp = T.data() + b.row[e] * m;
      for (long j = 0; j < m; ++j) Bi(a, j) += v * Tp[j];
    }
  }
}

/**
 * M += sum_b F_{i,b} B_i F_{i,b}^H of one irrep (the caller zeroes M once, then adds every irrep). Y is scratch of at
 * least Np m_i elements. Steps per row b: 1. Y = F_b B_i on the rows F_b touches; 2. M(p, r) += Y(p, j) conj(F_b(r, j)).
 * Called by solve_W_irrep_blocks for W of every matrix.
 */
inline void from_irrep_block_add(long i, nda::ArrayOfRank<2> auto const& Bi, little_group_basis_t const& b,
                                 nda::ArrayOfRank<2> auto&& M, std::vector<ComplexType>& Y) {
  long m = b.irrep_mult[i], d = b.irrep_dim[i];
  utils::check(Bi.extent(0) == m and Bi.extent(1) == m, "from_irrep_block_add: block of shape ({}, {}) for m = {}", Bi.extent(0), Bi.extent(1), m);
  Y.resize(b.Np * m);
  std::vector<long> rows;
  std::vector<char> mark(b.Np, 0);
  for (long r = 0; r < d; ++r) {
    long cb = b.col0[i] + r * m;
    rows.clear();
    std::fill(mark.begin(), mark.end(), 0);
    for (long e = b.col_ptr[cb]; e < b.col_ptr[cb + m]; ++e) if (not mark[b.row[e]]) { mark[b.row[e]] = 1; rows.push_back(b.row[e]); }
    for (long p : rows) std::fill(Y.begin() + p * m, Y.begin() + (p + 1) * m, ComplexType(0));
    // 1. Y(row_e, :) += val_e B(a, :) for the entries of column a
    for (long a = 0; a < m; ++a)
      for (long e = b.col_ptr[cb + a]; e < b.col_ptr[cb + a + 1]; ++e) {
        ComplexType v = b.val[e];
        ComplexType* Yp = Y.data() + b.row[e] * m;
        for (long j = 0; j < m; ++j) Yp[j] += v * Bi(a, j);
      }
    // 2. M(p, row_f) += Y(p, j) conj(val_f) for the entries f of column j
    for (long p : rows)
      for (long j = 0; j < m; ++j) {
        ComplexType y = Y[p * m + j];
        for (long f = b.col_ptr[cb + j]; f < b.col_ptr[cb + j + 1]; ++f) M(p, b.row[f]) += y * std::conj(b.val[f]);
      }
  }
}

/// B_i of every irrep (vector form of to_irrep_block)
inline void to_irrep_blocks(nda::ArrayOfRank<2> auto const& M, little_group_basis_t const& b,
                            std::vector<nda::array<ComplexType, 2>>& blocks) {
  blocks.resize(b.n_irrep());
  std::vector<ComplexType> T;
  for (long i = 0; i < b.n_irrep(); ++i) {
    blocks[i] = nda::array<ComplexType, 2>(b.irrep_mult[i], b.irrep_mult[i]);
    to_irrep_block(i, M, b, blocks[i], T);
  }
}

/// M = sum_{i,b} F_{i,b} B_i F_{i,b}^H (overwrites M; vector form of from_irrep_block_add)
inline void from_irrep_blocks(std::vector<nda::array<ComplexType, 2>> const& blocks, little_group_basis_t const& b,
                              nda::ArrayOfRank<2> auto&& M) {
  M = ComplexType(0);
  std::vector<ComplexType> Y;
  for (long i = 0; i < b.n_irrep(); ++i) from_irrep_block_add(i, blocks[i], b, M, Y);
}

/**
 * W_c = Z (I - Pi Z)^{-1} - Z of one matrix, in place over Pi, rank-local (the arithmetic of the Dyson step of
 * scr_coulomb_t::dyson_W_in_place on one rank): 1. A = I - Pi Z; 2. X = Z A^{-1} from the LU of A^T (the C-ordered A is
 * the Fortran-ordered A^T); 3. Pi = X - Z. A and X are scratch of the shape of Pi. Returns the LAPACK info.
 */
inline long dyson_W_serial(nda::ArrayOfRank<2> auto&& Pi, nda::ArrayOfRank<2> auto const& Z,
                           nda::ArrayOfRank<2> auto&& A, nda::ArrayOfRank<2> auto&& X) {
  long n = Pi.extent(0);
  // 1. A = I - Pi Z
  nda::blas::gemm(ComplexType(-1.0), Pi, Z, ComplexType(0.0), A);
  for (long p = 0; p < n; ++p) A(p, p) += 1.0;
  // 2. X = Z A^{-1}: A^T X^T = Z^T
  X = Z;
  nda::array<int, 1> ipiv(n);
  auto At = nda::transpose(A);
  auto Xt = nda::transpose(X);
  long info = nda::lapack::getrf(At, ipiv);
  if (info != 0) return info;
  info = nda::lapack::getrs(At, Xt, ipiv);
  // 3. W = X - Z
  Pi = X - Z;
  return info;
}

/// Scratch of solve_W_irrep_blocks, kept by the caller across matrices (grows to the largest matrix it sees).
struct w_irrep_workspace_t {
  std::vector<ComplexType> pi_blocks;   // all irrep blocks of Pi
  std::vector<ComplexType> A, X;        // Dyson scratch (largest block, or the whole matrix)
  std::vector<ComplexType> T;           // transform scratch
  double t_transform = 0.0, t_solve = 0.0;   // accumulated seconds
};

/**
 * W_c = Z (I - Pi Z)^{-1} - Z of one matrix on the irrep blocks of the basis b, in place over the whole Np x Np Pi:
 * 1. B_i = F_{i,0}^H Pi F_{i,0} for every irrep; 2. W_i = Z_i (I - B_i Z_i)^{-1} - Z_i per irrep (dyson_W_serial);
 * 3. Pi = sum_{i,b} F_{i,b} W_i F_{i,b}^H. Z_i are the blocks of Z in the same basis, in a flat store with the offsets
 * b.z_block_offset (the whole Z when b.trivial(), which skips the transforms). Returns the first nonzero LAPACK info.
 * Called per (w, q) matrix by scr_coulomb_t::dyson_W_in_place_irreps. `now` returns seconds (MPI_Wtime).
 */
inline long solve_W_irrep_blocks(little_group_basis_t const& b, ComplexType const* Z_blocks,
                                 nda::ArrayOfRank<2> auto&& Pi, w_irrep_workspace_t& ws, auto&& now) {
  long Np = b.Np, info = 0;
  using view_t = nda::array_view<ComplexType, 2>;
  auto Zv = [&](long m, ComplexType const* p) { return view_t({m, m}, const_cast<ComplexType*>(p)); };
  if (b.trivial()) {
    // Dense matrix: no transforms
    double t0 = now();
    ws.A.resize(Np * Np); ws.X.resize(Np * Np);
    view_t A({Np, Np}, ws.A.data()), X({Np, Np}, ws.X.data());
    info = dyson_W_serial(Pi, Zv(Np, Z_blocks), A, X);
    ws.t_solve += now() - t0;
    return info;
  }
  // 1. blocks of Pi
  double t0 = now();
  ws.pi_blocks.resize(b.block_elements());
  for (long i = 0; i < b.n_irrep(); ++i) {
    long m = b.irrep_mult[i];
    view_t Bi({m, m}, ws.pi_blocks.data() + b.z_block_offset[i]);
    to_irrep_block(i, Pi, b, Bi, ws.T);
  }
  double t1 = now();
  // 2. Dyson step per irrep
  long mmax = b.max_mult();
  ws.A.resize(mmax * mmax); ws.X.resize(mmax * mmax);
  for (long i = 0; i < b.n_irrep(); ++i) {
    long m = b.irrep_mult[i];
    view_t Bi({m, m}, ws.pi_blocks.data() + b.z_block_offset[i]), A({m, m}, ws.A.data()), X({m, m}, ws.X.data());
    long inf = dyson_W_serial(Bi, Zv(m, Z_blocks + b.z_block_offset[i]), A, X);
    if (inf != 0 and info == 0) info = inf;
  }
  double t2 = now();
  // 3. Pi = sum F_{i,b} W_i F_{i,b}^H
  Pi = ComplexType(0);
  for (long i = 0; i < b.n_irrep(); ++i) {
    long m = b.irrep_mult[i];
    view_t Bi({m, m}, ws.pi_blocks.data() + b.z_block_offset[i]);
    from_irrep_block_add(i, Bi, b, Pi, ws.T);
  }
  double t3 = now();
  ws.t_transform += (t1 - t0) + (t3 - t2);
  ws.t_solve += t2 - t1;
  return info;
}

} // namespace methods

#endif // COQUI_LITTLE_GROUP_BASIS_HPP
