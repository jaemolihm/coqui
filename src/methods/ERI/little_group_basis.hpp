#ifndef COQUI_LITTLE_GROUP_BASIS_HPP
#define COQUI_LITTLE_GROUP_BASIS_HPP

#include <algorithm>
#include <chrono>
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
 * both sides (Pi(x), Z(x), V(x)) obeys M = D_g M D_g^H up to its little-group asymmetry. Built by make_little_group_rep, read by
 * make_little_group_basis and magnetic_little_group_elements.
 */
struct little_group_rep_t {
  std::vector<long> ops;                          // indices of H_x in symm_list
  std::vector<nda::array<long, 1>> perm;          // pi_g(P) = pivot_symmetry_t::op_perm(g, P), per element of H_x
  std::vector<nda::array<ComplexType, 1>> theta;  // theta_{g,x}(P), per element of H_x
  long size() const { return long(ops.size()); }
  // antiunitary elements a = g T (R_g^T x = -x mod 1): their number and the first one, A_0 v = D_a conj(v) with
  // (D_a v)_P = theta_a(P) v_{pi_a P} (same law with y = R_g^T x unwrapped); a matrix M(x) obeys M = D_a conj(M) D_a^H
  long n_anti = 0;
  nda::array<long, 1> anti_perm;                  // pi_a(P)
  nda::array<ComplexType, 1> anti_theta;          // theta_a(P)
  // the phases of the products (translations t_g of the operations S_g = {R_g|t_g}): D_g D_h = product_phase(g, h) D_k
  // and A_0^2 = anti_square_phase D_k, D_k the element of the product of the operations; g, h run over ops
  nda::array<ComplexType, 2> product_phase;       // exp(-2 pi i G_g.t_h), G_g = R_g^T x - x
  ComplexType anti_square_phase = 1.0;            // exp(-2 pi i G_a.t_a), G_a = R_a^T x + x, a the first antiunitary element
};

/**
 * {number of operations of symm_list with R^T x = x mod 1, whether one maps x to -x mod 1 (an antiunitary element of the magnetic
 * little group, as in make_little_group_rep)} of the point x_crys. Called by the leg costs of lr_w_irrep_cache::frequency_buffer.
 */
inline std::pair<long,bool> magnetic_little_group_count(std::vector<utils::symm_op> const& symm_list,
                                                        nda::ArrayOfRank<1> auto const& x_crys) {
  long order = 0;
  bool has_anti = false;
  for (auto const& op : symm_list) {
    bool fixed = true, flipped = true;
    for (int a = 0; a < 3; ++a) {
      const double y = op.R(0,a)*x_crys(0) + op.R(1,a)*x_crys(1) + op.R(2,a)*x_crys(2);
      if (std::abs(y - x_crys(a) - std::round(y - x_crys(a))) > 1e-6) fixed = false;
      if (std::abs(y + x_crys(a) - std::round(y + x_crys(a))) > 1e-6) flipped = false;
    }
    if (fixed) ++order;
    if (flipped) has_anti = true;
  }
  return {order, has_anti};
}

/**
 * little_group_rep_t of the point x_crys (crystal coordinates). With umklapp = false only the operations with R_g^T x = x (unitary)
 * and R_g^T x = -x (antiunitary) exactly, not modulo a reciprocal lattice vector: the group of a vector that belongs to one
 * reciprocal lattice vector, as the G = 0 component of the interpolating vectors. Called by make_little_group_basis and by
 * thc::intvec_impl (isdf_pivot_symmetry; umklapp = false for the head vectors).
 */
inline little_group_rep_t make_little_group_rep(pivot_symmetry_t const& ps, std::vector<utils::symm_op> const& symm_list,
                                                nda::ArrayOfRank<1> auto const& x_crys, bool umklapp = true) {
  long nsym = ps.op_perm.extent(0), Np = ps.op_perm.extent(1);
  utils::check(nsym == long(symm_list.size()), "make_little_group_rep: {} permutations for {} operations", nsym, symm_list.size());
  little_group_rep_t rep;
  nda::array<ComplexType, 1> ph_x(Np), ph_y(Np);
  nda::array<double, 1> x(3), y(3);
  for (int a = 0; a < 3; ++a) x(a) = x_crys(a);
  utils::rspace_phase_factor(x, ps.mesh, ps.pivots, ph_x);
  // exp(-2 pi i G.t) with G = y - s x the reciprocal lattice vector of y = R_g^T x and t the translation of operation h
  auto translation_phase = [&](nda::array<double, 1> const& y_g, double s, long h) {
    auto const t = symm_list[h].translation();
    double Gt = 0.0;
    for (int a = 0; a < 3; ++a) Gt += std::round(y_g(a) - s * x(a)) * t(a);
    return std::exp(ComplexType(0.0, -2.0 * M_PI * Gt));
  };
  std::vector<nda::array<double, 1>> y_of_op;  // R_g^T x of the elements of H_x
  for (long g = 0; g < nsym; ++g) {
    // 1. y = R_g^T x; g is in H_x if y = x mod 1, and gT is antiunitary in the magnetic little group if y = -x mod 1
    //    (umklapp = false: y = x and y = -x)
    bool in_H = true, in_anti = true;
    for (int a = 0; a < 3; ++a) {
      y(a) = symm_list[g].R(0, a) * x(0) + symm_list[g].R(1, a) * x(1) + symm_list[g].R(2, a) * x(2);
      double d = y(a) - x(a), e = y(a) + x(a);
      if (std::abs(umklapp ? d - std::round(d) : d) > 1e-6) in_H = false;
      if (std::abs(umklapp ? e - std::round(e) : e) > 1e-6) in_anti = false;
    }
    if (not in_H and not in_anti) continue;
    // 2. theta_{g,x}(P) = exp(i x.r_P) / exp(i y.r_{pi_g P})
    utils::rspace_phase_factor(y, ps.mesh, ps.pivots, ph_y);
    if (in_anti) {
      if (rep.n_anti == 0) {
        rep.anti_square_phase = translation_phase(y, -1.0, g);
        rep.anti_perm = nda::array<long, 1>(Np);
        rep.anti_theta = nda::array<ComplexType, 1>(Np);
        for (long P = 0; P < Np; ++P) {
          rep.anti_perm(P) = ps.op_perm(g, P);
          rep.anti_theta(P) = ph_x(P) / ph_y(ps.op_perm(g, P));
        }
      }
      ++rep.n_anti;
    }
    if (not in_H) continue;
    rep.ops.push_back(g);
    y_of_op.push_back(y);
    rep.perm.emplace_back(Np);
    rep.theta.emplace_back(Np);
    for (long P = 0; P < Np; ++P) {
      rep.perm.back()(P) = ps.op_perm(g, P);
      rep.theta.back()(P) = ph_x(P) / ph_y(ps.op_perm(g, P));
    }
  }
  rep.product_phase = nda::array<ComplexType, 2>(rep.size(), rep.size());
  for (long g = 0; g < rep.size(); ++g)
    for (long h = 0; h < rep.size(); ++h) rep.product_phase(g, h) = translation_phase(y_of_op[g], 1.0, rep.ops[h]);
  return rep;
}

/// Element e of the magnetic little group on the pivots: (e v)_P = phase(P) v_{perm(P)}, with conj(v) if antiunitary.
struct magnetic_element_t {
  nda::array<long, 1> perm;
  nda::array<ComplexType, 1> phase;
  bool antiunitary;
};

/**
 * All elements of the magnetic little group of rep: D_g for g in H_x and, with antiunitary elements, the coset A_0 D_g,
 * (A_0 D_g v)_P = theta_a(P) conj(theta_g(pi_a P)) conj(v_{pi_g pi_a P}). Called by average_little_group_columns,
 * average_little_group_vector and scr_coulomb_t::add_pi_local_symmetrized.
 */
inline std::vector<magnetic_element_t> magnetic_little_group_elements(little_group_rep_t const& rep) {
  std::vector<magnetic_element_t> elements;
  for (long k = 0; k < rep.size(); ++k) elements.push_back({rep.perm[k], rep.theta[k], false});
  if (rep.n_anti > 0)
    for (long k = 0; k < rep.size(); ++k) {
      long Np = rep.anti_perm.size();
      magnetic_element_t e{nda::array<long, 1>(Np), nda::array<ComplexType, 1>(Np), true};
      for (long P = 0; P < Np; ++P) {
        long Pa = rep.anti_perm(P);
        e.perm(P) = rep.perm[k](Pa);
        e.phase(P) = rep.anti_theta(P) * std::conj(rep.theta[k](Pa));
      }
      elements.push_back(std::move(e));
    }
  return elements;
}

/**
 * Columns Q_range of the average of an exactly Hermitian matrix M over the magnetic little group,
 *   A_{PQ} = (1/n) sum_e phase_e(P) conj(phase_e(Q)) M_{perm_e P, perm_e Q}   (conj(M) for antiunitary e),
 * exactly Hermitian across the ranks that hold different columns: the element (P, Q) with P < Q is evaluated as conj of (Q, P).
 * Unlike the block transforms of little_group_basis_t it needs no symmetry-adapted basis and no second Np x Np matrix.
 * Called by thc::intvec_impl on V(q) (isdf_pivot_symmetry).
 * @param A - [OUTPUT] (Np, Q_range.size())
 * @return {sum |A - M|^2, sum |M|^2} over the columns
 */
inline std::pair<double, double> average_little_group_columns(little_group_rep_t const& rep, nda::ArrayOfRank<2> auto const& M,
                                                              nda::range Q_range, nda::ArrayOfRank<2> auto&& A) {
  long Np = M.extent(0), Q0 = Q_range.first(), NQ = Q_range.size();
  auto elements = magnetic_little_group_elements(rep);
  // 1. A_{PQ} = sum_e phase_e(P) conj(phase_e(Q)) M_{perm_e P, perm_e Q}
  A() = ComplexType(0.0);
  for (auto const& e : elements)
    for (long P = 0; P < Np; ++P) {
      long Pe = e.perm(P);
      for (long iQ = 0; iQ < NQ; ++iQ) {
        long Q = Q0 + iQ;
        ComplexType m = M(Pe, e.perm(Q));
        if (e.antiunitary) m = std::conj(m);
        A(P, iQ) += (P >= Q ? e.phase(P) * std::conj(e.phase(Q)) * m
                            : std::conj(e.phase(Q) * std::conj(e.phase(P)) * std::conj(m)));
      }
    }
  // 2. divide by the number of elements, real diagonal; |A - M|^2 and |M|^2
  double diff = 0.0, norm = 0.0;
  for (long P = 0; P < Np; ++P)
    for (long iQ = 0; iQ < NQ; ++iQ) {
      A(P, iQ) /= double(elements.size());
      if (P == Q0 + iQ) A(P, iQ) = ComplexType(A(P, iQ).real(), 0.0);
      diff += std::norm(A(P, iQ) - M(P, Q0 + iQ));
      norm += std::norm(M(P, Q0 + iQ));
    }
  return {diff, norm};
}

/**
 * Average of a vector over the magnetic little group, v_P <- (1/n) sum_e phase_e(P) v_{perm_e P} (conj(v) for antiunitary e): the
 * law of zeta(q, P, G = 0) for rep built with umklapp = false. Called by thc::intvec_impl on the head vectors.
 * @return ||v_new - v|| / ||v||
 */
inline double average_little_group_vector(little_group_rep_t const& rep, nda::array<ComplexType, 1>& v) {
  long Np = v.size();
  auto elements = magnetic_little_group_elements(rep);
  nda::array<ComplexType, 1> w = nda::zeros<ComplexType>(Np);
  for (auto const& e : elements)
    for (long P = 0; P < Np; ++P) w(P) += e.phase(P) * (e.antiunitary ? std::conj(v(e.perm(P))) : v(e.perm(P)));
  double diff = 0.0, norm = 0.0;
  for (long P = 0; P < Np; ++P) {
    w(P) /= double(elements.size());
    diff += std::norm(w(P) - v(P));
    norm += std::norm(v(P));
  }
  v = w;
  return std::sqrt(diff / norm);
}

/// Largest deviation of {D_g} from a true or projective representation and the pair of elements (g, h) that attains it.
struct little_group_closure_t {
  double defect = 0.0;
  long g = 0, h = 0;
};

/**
 * Smallest over the elements D_k of the little group of max_P |value(P) - c theta_k(P)|, among the k whose permutation is
 * P -> image(P) (infinity if no k has it): the distance of the monomial matrix v_P -> value(P) v_{image(P)} from c times
 * the group. Called by little_group_closure and little_group_antiunitary_square_defect.
 */
inline double little_group_phase_defect(little_group_rep_t const& rep, long Np, ComplexType c, auto&& image, auto&& value) {
  double best = std::numeric_limits<double>::infinity();
  for (long k = 0; k < rep.size(); ++k) {
    double d = 0.0;
    for (long P = 0; P < Np and d < best; ++P) {
      if (rep.perm[k](P) != image(P)) { d = std::numeric_limits<double>::infinity(); break; }
      d = std::max(d, std::abs(value(P) - c * rep.theta[k](P)));
    }
    best = std::min(best, d);
  }
  return best;
}

/**
 * Closure of {D_g} under products: for every pair (g, h) of H_x the product D_g D_h,
 * (D_g D_h v)_P = theta_g(P) theta_h(pi_g P) v_{pi_h pi_g P}, must equal c D_k for some D_k of H_x with the phase
 * c = rep.product_phase(g, h) = exp(-2 pi i G_g.t_h), G_g = R_g^T x - x: 1 for symmorphic operations and inside the zone
 * (a true representation), a root of unity at zone-boundary x with translations (projective representation). defect = max
 * over (g, h) of the smallest max_P |phase of the product - c theta_k(P)| over the k with the same permutation (infinity if
 * no k has it). Called by make_little_group_basis and its test.
 */
inline little_group_closure_t little_group_closure(little_group_rep_t const& rep) {
  long nH = rep.size();
  long Np = nH > 0 ? rep.perm[0].size() : 0;
  little_group_closure_t out;
  for (long g = 0; g < nH; ++g)
    for (long h = 0; h < nH; ++h) {
      double best = little_group_phase_defect(
          rep, Np, rep.product_phase(g, h), [&](long P) { return rep.perm[h](rep.perm[g](P)); },
          [&](long P) { return rep.theta[g](P) * rep.theta[h](rep.perm[g](P)); });
      if (best > out.defect or (g == 0 and h == 0)) { out.defect = best; out.g = rep.ops[g]; out.h = rep.ops[h]; }
    }
  return out;
}

/**
 * Defect of A_0^2 = D_a conj(D_a), (A_0^2 v)_P = theta_a(P) conj(theta_a(pi_a P)) v_{pi_a pi_a P}, being an element D_k of the
 * little group times c = rep.anti_square_phase = exp(-2 pi i G_a.t_a), G_a = R_a^T x + x (c = -1 is possible with
 * fractional translations). 0 without antiunitary elements; infinity if no k has the permutation pi_a pi_a. Called by
 * make_little_group_basis, which aborts above 1e-10.
 */
inline double little_group_antiunitary_square_defect(little_group_rep_t const& rep) {
  if (rep.n_anti == 0) return 0.0;
  return little_group_phase_defect(
      rep, rep.anti_perm.size(), rep.anti_square_phase, [&](long P) { return rep.anti_perm(rep.anti_perm(P)); },
      [&](long P) { return rep.anti_theta(P) * std::conj(rep.anti_theta(rep.anti_perm(P))); });
}

/**
 * Symmetry-adapted basis of the pivot index for a q-point x: columns F_{i,b,j} (irrep i of dimension d_i, row b < d_i,
 * copy j < m_i) of a unitary U, with every irrep occurring in m_i equal copies, so that a matrix M = D_g M D_g^H (all g of
 * H_x) is, in this basis, d_i copies of one m_i x m_i block per irrep i:
 *
 *   B_i = F_{i,0}^H M F_{i,0},   M = sum_{i,b} F_{i,b} B_i F_{i,b}^H.
 *
 * The columns are local to the H_x-orbits of the pivots (each orbit lies inside one closed pivot block; the columns of a real irrep
 * span the orbit pair {o, A_0 o}) and are stored
 * sparse (CSC): columns of (i, b) are col0[i] + b m_i + [0, m_i), in the same copy order for every row b.
 * Built by make_little_group_basis (on rank q mod nranks in scr_coulomb_t, then broadcast_little_group_basis), read by to_irrep_block and
 * from_irrep_block_add. For H_x = {identity} without antiunitary elements (trivial()) U = I and the dense matrix is used as is.
 *
 * Antiunitary elements. If R_g^T x = -x mod 1 for some g, A_0 = D_a K (K: complex conjugation, D_a as above with y = R_g^T x
 * unwrapped) commutes with every M that obeys M = D_a conj(M) D_a^H (Pi(x), Z(x) of time-reversal symmetric data). The columns
 * are then adapted to A_0 and every irrep i has a kind:
 *   lg_real       A_0 maps the irrep to itself with Dimmock indicator +1: the copy columns are A_0-invariant up to one common
 *                 phase, so the block B_i is real (real LU and GEMM);
 *   lg_pair_first A_0 maps the irrep to a different irrep i' (indicator 0): block solved as it is;
 *   lg_pair_conj  i' = irrep_partner: its columns are A_0 F_{i,b,j}, so B_{i'} = conj(B_i) and W_{i'} = conj(W_i), nothing solved;
 *   lg_complex    no antiunitary element, or indicator -1 (blocks complex, as without antiunitary elements).
 */
enum lg_kind : int { lg_complex = 0, lg_real = 1, lg_pair_first = 2, lg_pair_conj = 3 };

/**
 * Block structure of the basis U = (F_{i,b,j}) used by the dense irrep transforms (to_irrep_blocks_first_row_tile, from_irrep_blocks): the
 * connected components of the pivots under "two pivots in one column of U". U is block diagonal over the components ("blocks": an
 * H_x-orbit, or an orbit pair {o, A_0 o} of a real irrep), the dense s x s block F_g of block g holding its s columns. Built by
 * build_irrep_transform_plan from the sparse columns.
 */
struct irrep_transform_plan_t {
  std::vector<long> rows_ptr, rows;         // n_blocks + 1: pivots of each block, increasing
  std::vector<long> cols_ptr, cols;         // n_blocks + 1: columns (global index col0[i] + b m_i + j) of each block, increasing
  std::vector<long> col_irrep, col_row, col_j;   // irrep i, row b and copy j of every column
  std::vector<long> F_offset;               // n_blocks + 1: offset of F_g in F (row-major s x s: F(p, t) = F[F_offset[g] + p s + t], p the position in rows of the block)
  std::vector<ComplexType> F;
  std::vector<ComplexType> Fh;              // F_g^H at the offsets of F (row-major s x s: Fh(t, p) = conj(F(p, t)))
  long max_block = 0;                       // largest s
  long max_first_row_cols = 0;              // largest number of row-0 columns of a block
  long n_blocks() const { return rows_ptr.empty() ? 0 : long(rows_ptr.size()) - 1; }
};

struct little_group_basis_t {
  long Np = 0;
  long n_H = 0;                                 // |H_x|
  long n_orbits = 0;                            // H_x-orbits of the pivots
  std::vector<long> irrep_dim, irrep_mult;      // d_i, m_i
  std::vector<long> col0;                       // first column of (i, b = 0)
  std::vector<long> z_block_offset;             // n_irrep + 1: offset of the m_i x m_i block of irrep i in a flat store
  long n_anti = 0;                              // antiunitary elements of the magnetic little group
  std::vector<int> irrep_kind;                  // lg_complex / lg_real / lg_pair_first / lg_pair_conj per irrep
  std::vector<long> irrep_partner;              // conjugate irrep of a pair (else the irrep itself)
  std::vector<long> col_ptr;                    // Np + 1
  std::vector<long> row;                        // pivot of each stored entry
  std::vector<ComplexType> val;                 // value of each stored entry
  irrep_transform_plan_t plan;                  // block structure of the columns (build_irrep_transform_plan; empty when trivial())

  bool trivial() const { return n_H == 1 and n_anti == 0; }
  long n_irrep() const { return long(irrep_dim.size()); }
  /// sum_i m_i^2: elements of all blocks of one matrix
  long block_elements() const { return z_block_offset.empty() ? 0 : z_block_offset.back(); }
  /// sum_i w_i m_i^3 / Np^3 with w_i = 1 (complex block), 1/4 (real block), 0 (conjugate partner, not solved): the cost of the block
  /// solve in units of one dense matrix
  double cost_ratio() const {
    // a real block costs 1/4 of a complex one, the conjugate partner of a pair is not solved
    double c = 0.0;
    for (long i = 0; i < n_irrep(); ++i) {
      double m3 = double(irrep_mult[i]) * double(irrep_mult[i]) * double(irrep_mult[i]);
      c += irrep_kind[i] == lg_real ? 0.25 * m3 : (irrep_kind[i] == lg_pair_conj ? 0.0 : m3);
    }
    return c / (double(Np) * double(Np) * double(Np));
  }
  long max_mult() const { return irrep_mult.empty() ? 0 : *std::max_element(irrep_mult.begin(), irrep_mult.end()); }
};

/**
 * Fills B.plan from the sparse columns of B: 1. components of the pivots by union-find over the rows of every column; 2. per block the
 * pivots, the columns and the dense F_g (a block must hold as many columns as pivots, U being unitary). Called by make_little_group_basis
 * and broadcast_little_group_basis, so that every basis carries its plan; a trivial() basis gets none, its U being the identity, except
 * with trivial_too (lr_w_parent_blocks::image, whose identity carries the permutation and phases of an image).
 */
inline void build_irrep_transform_plan(little_group_basis_t& B, bool trivial_too = false) {
  auto& pl = B.plan;
  pl = irrep_transform_plan_t{};
  if (B.trivial() and not trivial_too) return;
  long Np = B.Np, ni = B.n_irrep();
  // 1. components
  std::vector<long> parent(Np);
  std::iota(parent.begin(), parent.end(), 0L);
  auto find = [&](long a) { while (parent[a] != a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
  pl.col_irrep.resize(Np); pl.col_row.resize(Np); pl.col_j.resize(Np);
  for (long i = 0; i < ni; ++i)
    for (long b = 0; b < B.irrep_dim[i]; ++b)
      for (long j = 0; j < B.irrep_mult[i]; ++j) {
        long c = B.col0[i] + b * B.irrep_mult[i] + j;
        pl.col_irrep[c] = i; pl.col_row[c] = b; pl.col_j[c] = j;
      }
  for (long c = 0; c < Np; ++c)
    for (long e = B.col_ptr[c] + 1; e < B.col_ptr[c + 1]; ++e) {
      long a = find(B.row[B.col_ptr[c]]), d = find(B.row[e]);
      if (a != d) parent[std::max(a, d)] = std::min(a, d);
    }
  // 2. blocks in order of their smallest pivot: pivots, columns, dense F_g
  std::vector<long> block_of_root(Np, -1), block_of_col(Np), pos(Np);
  long nb = 0;
  std::vector<long> size_rows, size_cols;
  for (long P = 0; P < Np; ++P) {
    long r = find(P);
    if (block_of_root[r] < 0) { block_of_root[r] = nb++; size_rows.push_back(0); size_cols.push_back(0); }
    pos[P] = size_rows[block_of_root[r]]++;
  }
  for (long c = 0; c < Np; ++c) { block_of_col[c] = block_of_root[find(B.row[B.col_ptr[c]])]; ++size_cols[block_of_col[c]]; }
  pl.rows_ptr.assign(nb + 1, 0); pl.cols_ptr.assign(nb + 1, 0); pl.F_offset.assign(nb + 1, 0);
  for (long g = 0; g < nb; ++g) {
    utils::check(size_rows[g] == size_cols[g], "build_irrep_transform_plan: block {} has {} pivots and {} columns.", g, size_rows[g], size_cols[g]);
    pl.rows_ptr[g + 1] = pl.rows_ptr[g] + size_rows[g];
    pl.cols_ptr[g + 1] = pl.cols_ptr[g] + size_cols[g];
    pl.F_offset[g + 1] = pl.F_offset[g] + size_rows[g] * size_rows[g];
    pl.max_block = std::max(pl.max_block, size_rows[g]);
  }
  pl.rows.resize(Np); pl.cols.resize(Np); pl.F.assign(pl.F_offset[nb], ComplexType(0));
  std::vector<long> nr(nb, 0), nc(nb, 0);
  for (long P = 0; P < Np; ++P) { long g = block_of_root[find(P)]; pl.rows[pl.rows_ptr[g] + nr[g]++] = P; }
  std::vector<long> first_row_cols(nb, 0);
  for (long c = 0; c < Np; ++c) {
    long g = block_of_col[c], t = nc[g]++;
    pl.cols[pl.cols_ptr[g] + t] = c;
    if (pl.col_row[c] == 0) ++first_row_cols[g];
    for (long e = B.col_ptr[c]; e < B.col_ptr[c + 1]; ++e) pl.F[pl.F_offset[g] + pos[B.row[e]] * size_rows[g] + t] = B.val[e];
  }
  for (long g = 0; g < nb; ++g) pl.max_first_row_cols = std::max(pl.max_first_row_cols, first_row_cols[g]);
  pl.Fh.resize(pl.F.size());
  for (long g = 0; g < nb; ++g) {
    long s = size_rows[g];
    for (long p = 0; p < s; ++p)
      for (long t = 0; t < s; ++t) pl.Fh[pl.F_offset[g] + t * s + p] = std::conj(pl.F[pl.F_offset[g] + p * s + t]);
  }
}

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

using lg_sparse_col = std::vector<std::pair<long, ComplexType>>;   // (pivot, value) of a column of U

/// A_0 c = D_a conj(c) of a sparse column: (A_0 v)_Q = theta_a(Q) conj(v_{pi_a Q}), so the entry at P lands on Q = pi_a^{-1} P.
inline lg_sparse_col lg_apply_A0(little_group_rep_t const& rep, std::vector<long> const& inv_perm, lg_sparse_col const& c) {
  lg_sparse_col out;
  out.reserve(c.size());
  for (auto const& [P, v] : c) {
    long Q = inv_perm[P];
    out.emplace_back(Q, rep.anti_theta(Q) * std::conj(v));
  }
  return out;
}

/// <col, w> = sum_P conj(col_P) w_P with w held in a dense vector.
inline ComplexType lg_dot(lg_sparse_col const& col, std::vector<ComplexType> const& w) {
  ComplexType acc = 0.0;
  for (auto const& [P, v] : col) acc += std::conj(v) * w[P];
  return acc;
}

/**
 * Omega (n x n, column-major) with Omega Omega^T = V for a symmetric unitary V = X + iY (X, Y real symmetric and commuting):
 * 1. a real orthogonal Q diagonalizes X + t Y (t from a fixed list, retried if Q^T V Q is not diagonal); 2. Omega = Q
 * diag(exp(i arg(d)/2)) Q^T with d the diagonal of Q^T V Q. Then Omega is symmetric unitary and Omega Omega = V. Called by
 * little_group_antiunitary_structure for the copies of a real irrep of one orbit group. Returns false if no t works.
 */
inline bool lg_takagi_sqrt(lg_cmat const& V, long n, lg_cmat& Om) {
  for (double t : {0.6180339887498949, 1.7320508075688772, 0.3141592653589793, 2.718281828459045, 0.0}) {
    std::vector<double> Q(n * n), w(n);
    for (long j = 0; j < n; ++j)
      for (long i = 0; i < n; ++i) Q[i + j * n] = V[i + j * n].real() + t * V[i + j * n].imag();
    int nn = int(n), info = 0, lwork = -1;
    double wq = 0.0;
    nda::lapack::f77::syev('V', 'U', nn, Q.data(), nn, w.data(), &wq, lwork, info);
    lwork = int(wq);
    std::vector<double> work(std::max(1, lwork));
    nda::lapack::f77::syev('V', 'U', nn, Q.data(), nn, w.data(), work.data(), lwork, info);
    if (info != 0) continue;
    // Vd = Q^T V Q
    lg_cmat T(n * n, ComplexType(0)), Vd(n * n, ComplexType(0));
    for (long j = 0; j < n; ++j)
      for (long l = 0; l < n; ++l)
        for (long i = 0; i < n; ++i) T[i + j * n] += V[i + l * n] * Q[l + j * n];
    for (long j = 0; j < n; ++j)
      for (long l = 0; l < n; ++l)
        for (long i = 0; i < n; ++i) Vd[i + j * n] += Q[l + i * n] * T[l + j * n];
    double off = 0.0;
    for (long j = 0; j < n; ++j)
      for (long i = 0; i < n; ++i)
        if (i != j) off = std::max(off, std::abs(Vd[i + j * n]));
    if (off > 1e-10) continue;
    Om.assign(n * n, ComplexType(0));
    for (long k = 0; k < n; ++k) {
      ComplexType ph = std::exp(ComplexType(0.0, 0.5 * std::arg(Vd[k + k * n])));
      for (long j = 0; j < n; ++j)
        for (long i = 0; i < n; ++i) Om[i + j * n] += Q[i + k * n] * ph * Q[j + k * n];
    }
    return true;
  }
  return false;
}

/**
 * Adapts the columns of U to the antiunitary element A_0 (the first antiunitary element of rep) and sets B.n_anti, B.irrep_kind, B.irrep_partner;
 * returns an empty string on success, else the reason. Called by little_group_basis_attempt on the unitary columns `scol`.
 * 1. The image A_0 f of the first column of each irrep lies in one irrep i' (the weights of its overlaps with all columns);
 * 2. i' != i: the columns of the higher irrep of the pair are replaced by A_0 F_{i,b,j} (kinds pair_first / pair_conj);
 * 3. i' = i: with T = <F_{i,r,j'}, A_0 F_{i,0,j}> = J_{r0} V_{j'j} (r: the row with the largest weight) V is a unitary on the copies,
 *    and V conj(V) = +1 (real: Dimmock +1) or -1 (indicator -1, the irrep stays complex);
 * 4. real: per group of orbits {o, A_0 o} the copies are rotated by Omega, Omega Omega^T = V, the same for every row b, which
 *    makes V proportional to 1: A_0 F_{b,j} is then a combination of the F_{b',j} of the same copy;
 * 5. checks: U^H U = 1 to 1e-11; V of the rotated copies is one common phase times 1 to 1e-8.
 */
inline std::string little_group_antiunitary_structure(little_group_rep_t const& rep, std::vector<std::vector<long>> const& orbits,
                                                      long Np, little_group_basis_t& B, std::vector<lg_sparse_col>& scol) {
  long n_irrep = B.n_irrep();
  B.n_anti = rep.n_anti;
  B.irrep_kind.assign(n_irrep, lg_complex);
  B.irrep_partner.resize(n_irrep);
  std::iota(B.irrep_partner.begin(), B.irrep_partner.end(), 0L);
  if (rep.n_anti == 0) return "";

  // 0. A_0 on the pivots and the orbits
  long n_orb = long(orbits.size());
  std::vector<long> inv_perm(Np), orbit_of(Np), orbit_img(n_orb);
  for (long P = 0; P < Np; ++P) inv_perm[rep.anti_perm(P)] = P;
  for (long o = 0; o < n_orb; ++o)
    for (long P : orbits[o]) orbit_of[P] = o;
  for (long o = 0; o < n_orb; ++o) orbit_img[o] = orbit_of[inv_perm[orbits[o][0]]];
  for (long o = 0; o < n_orb; ++o)
    if (orbit_img[orbit_img[o]] != o) return "A_0 does not map the H_x-orbits in pairs";
  auto column = [&](long i, long b, long j) { return B.col0[i] + b * B.irrep_mult[i] + j; };
  std::vector<ComplexType> dense(Np, ComplexType(0));
  auto scatter = [&](lg_sparse_col const& c) { for (auto const& [P, v] : c) dense[P] = v; };
  auto unscatter = [&](lg_sparse_col const& c) { for (auto const& [P, v] : c) dense[P] = 0.0; };

  // 1. irrep and row of the image of the first column of every irrep
  std::vector<long> partner(n_irrep), row_best(n_irrep, 0);
  for (long i = 0; i < n_irrep; ++i) {
    auto img = lg_apply_A0(rep, inv_perm, scol[column(i, 0, 0)]);
    scatter(img);
    std::vector<std::vector<double>> w(n_irrep);
    double wtot = 0.0;
    for (long i2 = 0; i2 < n_irrep; ++i2) {
      w[i2].assign(B.irrep_dim[i2], 0.0);
      for (long b2 = 0; b2 < B.irrep_dim[i2]; ++b2)
        for (long j2 = 0; j2 < B.irrep_mult[i2]; ++j2) w[i2][b2] += std::norm(lg_dot(scol[column(i2, b2, j2)], dense));
    }
    unscatter(img);
    double wbest = -1.0;
    for (long i2 = 0; i2 < n_irrep; ++i2) {
      double wi = std::accumulate(w[i2].begin(), w[i2].end(), 0.0);
      wtot += wi;
      if (wi > wbest) { wbest = wi; partner[i] = i2; }
    }
    if (wbest < 1.0 - 1e-6) return "A_0 maps an irrep into more than one irrep";
    row_best[i] = long(std::max_element(w[partner[i]].begin(), w[partner[i]].end()) - w[partner[i]].begin());
  }

  std::vector<char> done(n_irrep, 0);
  for (long i = 0; i < n_irrep; ++i) {
    if (done[i]) continue;
    long d = B.irrep_dim[i], m = B.irrep_mult[i], p = partner[i];
    if (p != i) {
      // 2. pair: the columns of irrep p are the A_0 images of those of irrep i
      if (p < i or B.irrep_dim[p] != d or B.irrep_mult[p] != m) return "the conjugate irreps of a pair differ in dimension or multiplicity";
      for (long b = 0; b < d; ++b)
        for (long j = 0; j < m; ++j) scol[column(p, b, j)] = lg_apply_A0(rep, inv_perm, scol[column(i, b, j)]);
      B.irrep_kind[i] = lg_pair_first; B.irrep_kind[p] = lg_pair_conj;
      B.irrep_partner[i] = p; B.irrep_partner[p] = i;
      done[i] = done[p] = 1;
      continue;
    }
    done[i] = 1;
    // 3. V on the copies, per group of orbits {o, A_0 o}
    long r = row_best[i];
    std::vector<long> group_of_copy(m);
    std::map<long, std::vector<long>> groups;   // group (smaller orbit index) -> copies
    for (long j = 0; j < m; ++j) {
      long o = orbit_of[scol[column(i, 0, j)][0].first];
      group_of_copy[j] = std::min(o, orbit_img[o]);
      groups[group_of_copy[j]].push_back(j);
    }
    std::vector<lg_cmat> Vg;
    std::vector<std::vector<long>> Jg;
    for (auto const& [g, J] : groups) {
      long n = long(J.size());
      lg_cmat V(n * n, ComplexType(0));
      for (long b = 0; b < n; ++b) {
        auto img = lg_apply_A0(rep, inv_perm, scol[column(i, 0, J[b])]);
        scatter(img);
        for (long a = 0; a < n; ++a) V[a + b * n] = lg_dot(scol[column(i, r, J[a])], dense);
        unscatter(img);
      }
      Vg.push_back(std::move(V));
      Jg.push_back(J);
    }
    double nrm = 0.0;
    for (long a = 0; a < long(Jg[0].size()); ++a) nrm += std::norm(Vg[0][a]);
    nrm = std::sqrt(nrm);
    if (not(nrm > 1e-6)) return "the image of an irrep has no weight on its largest row";
    int sign = 0;
    for (size_t g = 0; g < Vg.size(); ++g) {
      long n = long(Jg[g].size());
      for (auto& v : Vg[g]) v /= nrm;
      // V unitary, V conj(V) = sign * 1
      double unit = 0.0, sq_plus = 0.0, sq_minus = 0.0;
      for (long a = 0; a < n; ++a)
        for (long b = 0; b < n; ++b) {
          ComplexType vv = 0.0, sq = 0.0;
          for (long c = 0; c < n; ++c) { vv += std::conj(Vg[g][c + a * n]) * Vg[g][c + b * n]; sq += Vg[g][a + c * n] * std::conj(Vg[g][c + b * n]); }
          unit = std::max(unit, std::abs(vv - (a == b ? 1.0 : 0.0)));
          sq_plus = std::max(sq_plus, std::abs(sq - (a == b ? 1.0 : 0.0)));
          sq_minus = std::max(sq_minus, std::abs(sq + (a == b ? 1.0 : 0.0)));
        }
      if (unit > 1e-8) return "the A_0 image matrix of an irrep is not unitary on the copies of an orbit group";
      int sg = sq_plus <= 1e-8 ? 1 : (sq_minus <= 1e-8 ? -1 : 0);
      if (sg == 0 or (sign != 0 and sg != sign)) return "V conj(V) is not +1 or -1 on the copies of an irrep";
      sign = sg;
    }
    if (sign < 0) continue;   // Dimmock indicator -1: the blocks stay complex
    // 4. real irrep: rotate the copies of every group by Omega, the same for every row
    for (size_t g = 0; g < Vg.size(); ++g) {
      long n = long(Jg[g].size());
      lg_cmat Om;
      if (not lg_takagi_sqrt(Vg[g], n, Om)) return "no Takagi factor of V of an orbit group";
      for (long b = 0; b < d; ++b) {
        std::vector<lg_sparse_col> old(n);
        for (long a = 0; a < n; ++a) old[a] = scol[column(i, b, Jg[g][a])];
        for (long c = 0; c < n; ++c) {
          std::vector<long> touched;
          for (long a = 0; a < n; ++a)
            for (auto const& [P, v] : old[a]) {
              if (dense[P] == ComplexType(0)) touched.push_back(P);
              dense[P] += Om[a + c * n] * v;
            }
          lg_sparse_col nc;
          std::sort(touched.begin(), touched.end());
          touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
          for (long P : touched) { if (std::abs(dense[P]) > 1e-14) nc.emplace_back(P, dense[P]); dense[P] = 0.0; }
          scol[column(i, b, Jg[g][c])] = std::move(nc);
        }
      }
    }
    B.irrep_kind[i] = lg_real;
    // 5a. V of the rotated copies = 1
    for (size_t g = 0; g < Vg.size(); ++g) {
      long n = long(Jg[g].size());
      for (long b = 0; b < n; ++b) {
        auto img = lg_apply_A0(rep, inv_perm, scol[column(i, 0, Jg[g][b])]);
        scatter(img);
        for (long a = 0; a < n; ++a) {
          ComplexType v = lg_dot(scol[column(i, r, Jg[g][a])], dense) / nrm;
          if (a != b) { if (std::abs(v) > 1e-8) return "rotated copies of a real irrep are still coupled by A_0"; continue; }
          if (std::abs(v - 1.0) > 1e-8) return "the rotated copies of a real irrep are not mapped to themselves by A_0";
        }
        unscatter(img);
      }
    }
  }
  // 5b. U^H U = 1
  double worst = 0.0;
  for (long c = 0; c < Np; ++c) {
    scatter(scol[c]);
    for (long c2 = 0; c2 < Np; ++c2) worst = std::max(worst, std::abs(lg_dot(scol[c2], dense) - (c == c2 ? 1.0 : 0.0)));
    unscatter(scol[c]);
  }
  if (worst > 1e-11) return "U is not unitary after the antiunitary adaptation (off by " + std::to_string(worst) + ")";
  return "";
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

  // sparse columns of U (entries below 1e-14 dropped)
  std::vector<lg_sparse_col> scol(Np);
  for (long c = 0; c < Np; ++c) {
    auto const& cc = cols[c][0];
    for (long p = 0; p < orb[cc.o].s; ++p)
      if (std::abs(cc.v[p]) > 1e-14) scol[c].emplace_back(orb[cc.o].piv[p], cc.v[p]);
  }

  // 6. antiunitary elements: kinds of the irreps, columns adapted to A_0
  std::string why = little_group_antiunitary_structure(rep, orbits, Np, B, scol);
  if (not why.empty()) return why;

  // CSC of U
  B.col_ptr.assign(Np + 1, 0);
  for (long c = 0; c < Np; ++c) {
    for (auto const& [P, v] : scol[c]) { B.row.push_back(P); B.val.push_back(v); }
    B.col_ptr[c + 1] = long(B.row.size());
  }
  return "";
}

} // namespace detail

/**
 * little_group_basis_t of the q-point x_crys (crystal coordinates) for the closed pivot set of ps: H_x and D_g
 * (make_little_group_rep), the closure of {D_g} up to the phases of the translations (abort naming x and the pair of
 * operations if it fails), the H_x-orbits of the pivots, and the symmetry-adapted basis from a random element of the group algebra (retried with new random
 * coefficients if two irrep rows come out nearly degenerate or a check fails; aborts after 8 attempts).
 * Called once per run per IBZ q by scr_coulomb_t::build_w_irrep_cache on rank q mod nranks.
 */
inline little_group_basis_t make_little_group_basis(pivot_symmetry_t const& ps, std::vector<utils::symm_op> const& symm_list,
                                                    nda::ArrayOfRank<1> auto const& x_crys) {
  auto rep = make_little_group_rep(ps, symm_list, x_crys);
  long nH = rep.size(), Np = ps.op_perm.extent(1);
  utils::check(nH >= 1, "make_little_group_basis: the identity is not in the little group of x = ({:.4f}, {:.4f}, {:.4f})",
               x_crys(0), x_crys(1), x_crys(2));
  // 1. {D_g} is a true or projective representation
  auto clo = little_group_closure(rep);
  utils::check(clo.defect <= 1e-10, "make_little_group_basis: x = ({:.4f}, {:.4f}, {:.4f}): D_{} D_{} is not an element of "
               "the little group representation times exp(-2 pi i G_g.t_h) (defect {:.3e}).", x_crys(0), x_crys(1), x_crys(2), clo.g, clo.h, clo.defect);
  // 1b. A_0^2 is exp(-2 pi i G_a.t_a) times an element of the little group
  double sq = little_group_antiunitary_square_defect(rep);
  utils::check(sq <= 1e-10, "make_little_group_basis: x = ({:.4f}, {:.4f}, {:.4f}): the square of the antiunitary element is not an "
               "element of the little group representation times exp(-2 pi i G_a.t_a) (defect {:.3e}).", x_crys(0), x_crys(1), x_crys(2), sq);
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
    if (why.empty()) { build_irrep_transform_plan(B); return B; }
  }
  utils::check(false, "make_little_group_basis: x = ({:.4f}, {:.4f}, {:.4f}), |H| = {}: no symmetry-adapted basis in 8 attempts: {}",
               x_crys(0), x_crys(1), x_crys(2), nH, why);
  return B;
}

/**
 * Broadcast of a little_group_basis_t built on rank `root` to the ranks of comm (collective). Called by scr_coulomb_t after
 * the owner rank of each IBZ q built its basis, so that every rank holds the same basis whatever its thread count.
 */
inline void broadcast_little_group_basis(auto& comm, little_group_basis_t& B, int root = 0) {
  std::array<long, 6> hdr = {B.Np, B.n_H, B.n_orbits, B.n_irrep(), long(B.row.size()), B.n_anti};
  comm.broadcast_n(hdr.data(), 6, root);
  B.Np = hdr[0]; B.n_H = hdr[1]; B.n_orbits = hdr[2]; B.n_anti = hdr[5];
  long ni = hdr[3], nnz = hdr[4];
  B.irrep_kind.resize(ni); B.irrep_partner.resize(ni);
  B.irrep_dim.resize(ni); B.irrep_mult.resize(ni); B.col0.resize(ni); B.z_block_offset.resize(ni + 1);
  B.col_ptr.resize(B.Np + 1); B.row.resize(nnz); B.val.resize(nnz);
  comm.broadcast_n(B.irrep_dim.data(), ni, root);
  comm.broadcast_n(B.irrep_mult.data(), ni, root);
  comm.broadcast_n(B.irrep_kind.data(), ni, root);
  comm.broadcast_n(B.irrep_partner.data(), ni, root);
  comm.broadcast_n(B.col0.data(), ni, root);
  comm.broadcast_n(B.z_block_offset.data(), ni + 1, root);
  comm.broadcast_n(B.col_ptr.data(), B.Np + 1, root);
  comm.broadcast_n(B.row.data(), nnz, root);
  comm.broadcast_n(B.val.data(), nnz, root);
  build_irrep_transform_plan(B);
}

/**
 * B_{i,r} = F_{i,r}^H M F_{i,r} of one irrep row r (m_i x m_i, into the C-ordered view Bi) from the whole Np x Np
 * matrix M. For a matrix invariant under H_x every row gives the same block B_i. T is scratch of at least Np m_i
 * elements. Steps: 1. T = M F on the rows F touches; 2. Bi = F^H T. Called by to_irrep_block_average (the Z blocks, once per run) and
 * as the scalar reference of to_irrep_blocks_first_row_tile.
 */
inline void to_irrep_block(long i, nda::ArrayOfRank<2> auto const& M, little_group_basis_t const& b,
                           nda::ArrayOfRank<2> auto&& Bi, std::vector<ComplexType>& T, long r = 0) {
  long m = b.irrep_mult[i], c0 = b.col0[i] + r * m;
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
 * B_i = (1/d_i) sum_r F_{i,r}^H M F_{i,r} of one irrep: the block of the H_x-average P_H M of an M that is not exactly
 * H_x-invariant (Schur orthogonality; P_H M = sum_{i,r} F_{i,r} B_i F_{i,r}^H). Called once per run for every Z block by
 * scr_coulomb_t::build_w_irrep_cache, so that W is the dense W of the little-group-symmetrized Z.
 */
inline void to_irrep_block_average(long i, nda::ArrayOfRank<2> auto const& M, little_group_basis_t const& b,
                                   nda::ArrayOfRank<2> auto&& Bi, std::vector<ComplexType>& T) {
  long m = b.irrep_mult[i], d = b.irrep_dim[i];
  nda::array<ComplexType, 2> Br(m, m);
  Bi = ComplexType(0);
  for (long r = 0; r < d; ++r) {
    to_irrep_block(i, M, b, Br, T, r);
    Bi += Br / double(d);
  }
}

/**
 * Block B_i of irrep i of the magnetic-little-group average of M, into the complex m_i x m_i view Bi: with B_i^0 the block
 * of the H_x-average (average_rows: (1/d_i) sum_r F_r^H M F_r, as to_irrep_block_average) or of the first row only (r = 0):
 *   lg_complex: B_i^0;  lg_real: Re B_i^0 (A_0 maps the block to its complex conjugate);
 *   lg_pair_first: (B_i^0 + conj(B_{i'}^0)) / 2, i' the partner (A_0 maps the block of i' to conj of that of i);
 *   lg_pair_conj: 0 (never used: its block is conj of the partner's).
 * Called per matrix by the tau-side tile transforms (Pi, first row) and once per run for the Z blocks (average) by scr_coulomb_t.
 */
inline void to_irrep_block_magnetic(long i, nda::ArrayOfRank<2> auto const& M, little_group_basis_t const& b,
                                    nda::ArrayOfRank<2> auto&& Bi, std::vector<ComplexType>& T, bool average_rows) {
  long m = b.irrep_mult[i];
  auto block0 = [&](long i2, auto&& out) {
    if (average_rows) to_irrep_block_average(i2, M, b, out, T);
    else to_irrep_block(i2, M, b, out, T, 0);
  };
  int kind = b.irrep_kind[i];
  if (kind == lg_pair_conj) { Bi = ComplexType(0); return; }
  block0(i, Bi);
  if (kind == lg_real) {
    for (long a = 0; a < m; ++a)
      for (long c = 0; c < m; ++c) Bi(a, c) = ComplexType(Bi(a, c).real(), 0.0);
  } else if (kind == lg_pair_first) {
    nda::array<ComplexType, 2> Bp(m, m);
    block0(b.irrep_partner[i], Bp);
    for (long a = 0; a < m; ++a)
      for (long c = 0; c < m; ++c) Bi(a, c) = 0.5 * (Bi(a, c) + std::conj(Bp(a, c)));
  }
}

/**
 * M += sum_b F_{i,b} B_i F_{i,b}^H of one irrep (the caller zeroes M once, then adds every irrep). Y is scratch of at
 * least Np m_i elements. Steps per row b: 1. Y = F_b B_i on the rows F_b touches; 2. M(p, r) += Y(p, j) conj(F_b(r, j)).
 * The scalar reference of from_irrep_blocks (tests).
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

namespace detail {

/// Pointer to row p of a rank-2 array that is contiguous along its second index.
inline auto const* lg_row_ptr(nda::ArrayOfRank<2> auto const& M, long p) { return &M(p, 0); }
inline auto* lg_row_ptr(nda::ArrayOfRank<2> auto& M, long p) { return &M(p, 0); }

} // namespace detail

/**
 * B_i = F_{i,0}^H M F_{i,0} of every irrep (row 0) from the tile M = Pi(P0 : P0 + NP, Q0 : Q0 + NQ) of the Np x Np matrix, into the flat
 * store `blocks` (C-ordered m_i x m_i block of irrep i at b.z_block_offset[i]); only the entries (i, j, j') whose pivots of the columns
 * (i, 0, j) and (i, 0, j') lie in the rows P0 and the columns Q0 of the tile are written (the whole store for the whole matrix). The
 * blocks of the plan lie in one closed pivot block, so a tile cut at closed pivot blocks holds every pivot of its blocks. Per block g of
 * the plan in the rows of the tile (rows R_g, row-0 columns c, n_0 of them): 1. Mg = the s rows R_g of M (contiguous copies); 2. T = F_0^H Mg,
 * T_c(q) = sum_{p in R_g} conj(F_c(p)) M(p, q) (one GEMM, n_0 x s by s x NQ); 3. B_i(j(c), j') = sum_{f in col j' of irrep i} T_c(row_f - Q0)
 * F_{i,0,j'}(row_f) over the copies j' of the irrep of c in the columns of the tile. T is scratch of at least (max_first_row_cols + max_block)
 * NQ elements; M has row stride ld and is contiguous along its second index. Called per (t, q) tile of
 * W's tau layout, by scr_coulomb_t::dyson_W_tau_irreps.
 * With a selection (unordered pair orbits: M is Hermitian and only its selected block pairs hold data) only the entries (i, j, j') of
 * selected block pairs are written, from the columns of the tile in selected block pairs with the rows of the block (the other
 * entries of `blocks` are left as they are).
 */
inline void to_irrep_blocks_first_row_tile(ComplexType const* M, long ld, long P0, long NP, long Q0, long NQ, little_group_basis_t const& b,
                                           ComplexType* blocks, std::vector<ComplexType>& T,
                                           pair_orbit_selection_t const* selection = nullptr) {
  auto const& pl = b.plan;
  T.resize((pl.max_first_row_cols + pl.max_block) * NQ);
  std::vector<ComplexType> F0h(pl.max_first_row_cols * pl.max_block);
  std::vector<long> first_row_cols;
  using view_t = nda::array_view<ComplexType, 2>;
  for (long g = 0; g < pl.n_blocks(); ++g) {
    long s = pl.rows_ptr[g + 1] - pl.rows_ptr[g];
    long first = pl.rows[pl.rows_ptr[g]];
    if (first < P0 or first >= P0 + NP) continue;
    utils::check(pl.rows[pl.rows_ptr[g + 1] - 1] < P0 + NP, "to_irrep_blocks_first_row_tile: block {} is cut by the rows [{}, {}) of the tile", g, P0, P0 + NP);
    // Columns of the tile that take part: all, or the runs in selected block pairs with the closed block of the rows
    std::vector<std::array<long, 2>> runs = {{0, NQ}};
    if (selection) runs = selection->selected_column_runs(first, Q0, NQ);
    // 1. Mg = rows R_g of M
    ComplexType* Mg = T.data() + pl.max_first_row_cols * NQ;
    for (long a = 0; a < s; ++a)
      for (auto [c0, c1] : runs) std::copy_n(M + (pl.rows[pl.rows_ptr[g] + a] - P0) * ld + c0, c1 - c0, Mg + a * NQ + c0);
    // 2. T = F_0^H Mg, F_0^H(k, a) = conj(F(a, t_k)) over the row-0 columns t_k of the block
    first_row_cols.clear();
    for (long t = 0; t < s; ++t) if (pl.col_row[pl.cols[pl.cols_ptr[g] + t]] == 0) first_row_cols.push_back(t);
    long n0 = first_row_cols.size();
    if (n0 == 0) continue;
    ComplexType const* Fg = pl.F.data() + pl.F_offset[g];
    for (long k = 0; k < n0; ++k)
      for (long a = 0; a < s; ++a) F0h[k * s + a] = std::conj(Fg[a * s + first_row_cols[k]]);
    view_t F0h_v({n0, s}, F0h.data()), Mg_v({s, NQ}, Mg), T_v({n0, NQ}, T.data());
    for (auto [c0, c1] : runs)
      nda::blas::gemm(ComplexType(1.0), F0h_v, Mg_v(nda::range::all, nda::range(c0, c1)), ComplexType(0.0), T_v(nda::range::all, nda::range(c0, c1)));
    // 3. B_i(j(c), j') = sum_f T_c(row_f) val_f
    for (long k = 0; k < n0; ++k) {
      long c = pl.cols[pl.cols_ptr[g] + first_row_cols[k]];
      ComplexType const* Tc = T.data() + k * NQ;
      long i = pl.col_irrep[c], m = b.irrep_mult[i];
      ComplexType* Brow = blocks + b.z_block_offset[i] + pl.col_j[c] * m;
      for (long j = 0; j < m; ++j) {
        long cj = b.col0[i] + j;
        long r0 = b.row[b.col_ptr[cj]];
        if (r0 < Q0 or r0 >= Q0 + NQ) continue;
        if (selection and not (*selection)(first, r0)) continue;   // an entry of an unselected block pair: the conjugate of its transpose
        ComplexType acc = 0.0;
        for (long f = b.col_ptr[cj]; f < b.col_ptr[cj + 1]; ++f) acc += Tc[b.row[f] - Q0] * b.val[f];
        Brow[j] = acc;
      }
    }
  }
}

/**
 * The tile M = W(P0 : P0 + NP, Q0 : Q0 + NQ) of sum_{i,b} F_{i,b} B_i F_{i,b}^H over all irreps from the flat store `blocks` (as
 * to_irrep_blocks_first_row_tile; the entries (i, j, j') of the tile only are read), the tile overwritten. Per block g of the plan in the rows
 * of the tile (rows R_g, columns c = (i, b, j)): 1. Rv_c(q) = sum_k B_i(j, k) conj(F_{i,b,k}(q)) over the columns k of irrep i whose pivots lie
 * in the columns of the tile, row j of B_i F_{i,b}^H; 2. Mg = F_g Rv (one GEMM, s x s by s x NQ), Mg(p, :) = sum_c F_c(p) Rv_c; 3. the rows of Mg
 * are copied to the rows R_g of M. Rv is scratch of at least 2 max_block NQ elements; M has row stride ld and is contiguous along its second
 * index. Called by from_irrep_blocks and, per (t, q) tile of W's tau layout, by scr_coulomb_t::dyson_W_tau_irreps.
 * With a selection (unordered pair orbits) only the entries of selected block pairs are read and only the selected block pairs of
 * the tile are computed; the rest of the tile is set to zero.
 */
inline void from_irrep_blocks_tile(ComplexType const* blocks, little_group_basis_t const& b, ComplexType* M, long ld, long P0, long NP,
                                   long Q0, long NQ, std::vector<ComplexType>& Rv,
                                   pair_orbit_selection_t const* selection = nullptr) {
  auto const& pl = b.plan;
  Rv.resize(2 * pl.max_block * NQ);
  using view_t = nda::array_view<ComplexType, 2>;
  for (long g = 0; g < pl.n_blocks(); ++g) {
    long s = pl.rows_ptr[g + 1] - pl.rows_ptr[g], t0 = pl.cols_ptr[g];
    long first = pl.rows[pl.rows_ptr[g]];
    if (first < P0 or first >= P0 + NP) continue;
    utils::check(pl.rows[pl.rows_ptr[g + 1] - 1] < P0 + NP, "from_irrep_blocks_tile: block {} is cut by the rows [{}, {}) of the tile", g, P0, P0 + NP);
    ComplexType* Mg = Rv.data() + s * NQ;
    std::vector<std::array<long, 2>> runs = {{0, NQ}};   // columns of the tile that take part: all, or those in selected block pairs
    if (selection) runs = selection->selected_column_runs(first, Q0, NQ);
    // 1. Rv_c for the columns of the block
    std::fill(Rv.begin(), Rv.begin() + s * NQ, ComplexType(0));
    for (long t = 0; t < s; ++t) {
      long c = pl.cols[t0 + t], i = pl.col_irrep[c], m = b.irrep_mult[i], cb = b.col0[i] + pl.col_row[c] * m;
      ComplexType const* Bj = blocks + b.z_block_offset[i] + pl.col_j[c] * m;
      ComplexType* Rvt = Rv.data() + t * NQ;
      long Pc = b.row[b.col_ptr[b.col0[i] + pl.col_j[c]]];   // pivot of the column (i, 0, j) of the entry (i, j, k)
      for (long k = 0; k < m; ++k) {
        long r0 = b.row[b.col_ptr[cb + k]];
        if (r0 < Q0 or r0 >= Q0 + NQ) continue;
        if (selection and not (*selection)(Pc, r0)) continue;   // an entry of an unselected block pair
        for (long e = b.col_ptr[cb + k]; e < b.col_ptr[cb + k + 1]; ++e) Rvt[b.row[e] - Q0] += Bj[k] * std::conj(b.val[e]);
      }
    }
    // 2. Mg = F_g Rv
    view_t Fg_v({s, s}, const_cast<ComplexType*>(pl.F.data()) + pl.F_offset[g]), Rv_v({s, NQ}, Rv.data()), Mg_v({s, NQ}, Mg);
    if (selection) std::fill(Mg, Mg + s * NQ, ComplexType(0));   // the columns outside the runs stay zero
    for (auto [c0, c1] : runs)
      nda::blas::gemm(ComplexType(1.0), Fg_v, Rv_v(nda::range::all, nda::range(c0, c1)), ComplexType(0.0), Mg_v(nda::range::all, nda::range(c0, c1)));
    // 3. rows of M
    for (long a = 0; a < s; ++a) std::copy_n(Mg + a * NQ, NQ, M + (pl.rows[pl.rows_ptr[g] + a] - P0) * ld);
  }
}

/**
 * M = sum_{i,b} F_{i,b} B_i F_{i,b}^H over all irreps from the flat store `blocks` (as to_irrep_blocks_first_row_tile), M overwritten (the same
 * matrix as zeroing M and calling from_irrep_block_add for every irrep, in one pass over M, from_irrep_blocks_tile on the whole matrix).
 * Called by the LR W legs and dyson_W_tau_irreps.
 */
inline void from_irrep_blocks(ComplexType const* blocks, little_group_basis_t const& b, nda::ArrayOfRank<2> auto&& M,
                              std::vector<ComplexType>& Rv) {
  long Np = b.Np;
  utils::check(M.extent(0) == Np and M.extent(1) == Np and M.indexmap().strides()[1] == 1,
               "from_irrep_blocks: matrix of shape ({}, {}) with column stride {} for Np = {}", M.extent(0), M.extent(1),
               M.indexmap().strides()[1], Np);
  from_irrep_blocks_tile(blocks, b, &M(0, 0), M.indexmap().strides()[0], 0, Np, 0, Np, Rv);
}

/**
 * Entries of the irrep blocks of one matrix split over the tiles (P chunk, Q chunk) of its rows and columns: for every tile the positions
 * (in the flat store of the blocks, or p Np + q for the dense matrix of a trivial basis) of the entries the tile computes
 * (to_irrep_blocks_first_row_tile) and needs (from_irrep_blocks_tile), the entry (i, j, j') belonging to the tile of the pivots of the
 * columns (i, 0, j) and (i, 0, j'). tile_of(P, Q) is the index of the tile that holds the pivots (P, Q); the lists are in increasing position
 * within a tile. Called by scr_coulomb_t::dyson_W_tau_irreps once per q.
 */
inline std::vector<std::vector<int>> irrep_tile_entry_lists(little_group_basis_t const& b, long n_tiles, auto&& tile_of, auto&& entry_selected) {
  std::vector<std::vector<int>> lists(n_tiles);
  long Np = b.Np;
  utils::check(Np * Np < long(std::numeric_limits<int>::max()), "irrep_tile_entry_lists: Np = {} exceeds the int positions", Np);
  if (b.trivial()) {
    for (long p = 0; p < Np; ++p)
      for (long q = 0; q < Np; ++q)
        if (entry_selected(p, q)) lists[tile_of(p, q)].push_back(int(p * Np + q));
    return lists;
  }
  for (long i = 0; i < b.n_irrep(); ++i) {
    long m = b.irrep_mult[i];
    for (long j = 0; j < m; ++j) {
      long P = b.row[b.col_ptr[b.col0[i] + j]];
      for (long k = 0; k < m; ++k) {
        long Q = b.row[b.col_ptr[b.col0[i] + k]];
        if (entry_selected(P, Q)) lists[tile_of(P, Q)].push_back(int(b.z_block_offset[i] + j * m + k));
      }
    }
  }
  return lists;
}

/// irrep_tile_entry_lists with every entry
inline std::vector<std::vector<int>> irrep_tile_entry_lists(little_group_basis_t const& b, long n_tiles, auto&& tile_of) {
  return irrep_tile_entry_lists(b, n_tiles, tile_of, [](long, long) { return true; });
}

/**
 * The entries of the blocks of a Hermitian matrix that irrep_tile_entry_lists leaves out with the selection of the unordered pair
 * orbits, from their transposes: blocks(i, j, k) = conj(blocks(i, k, j)) for the entries whose pivots (of the columns (i, 0, j) and
 * (i, 0, k)) lie in an unselected block pair (B_i = F_{i,0}^H M F_{i,0} is Hermitian if M is). The unselected entries of the
 * transposed pair are selected, so the entries read are never written. For a trivial basis `blocks` is the dense Np x Np matrix
 * (row major) and the pairs (p, q) of the unselected block pairs are filled. The missing entries follow the checkerboard of the
 * selection (by closed block of the pivots), not a triangle. Called before the block solve of every matrix by
 * scr_coulomb_t::dyson_W_tau_irreps.
 */
inline void fill_hermitian_irrep_blocks(little_group_basis_t const& b, ComplexType* blocks, pair_orbit_selection_t const& selection) {
  long Np = b.Np;
  if (b.trivial()) {
    for (long o = 0; o < selection.n_blocks(); ++o)
      for (long o2 = 0; o2 < selection.n_blocks(); ++o2) {
        if (selection.selected(o, o2)) continue;
        for (long p = selection.block_start[o]; p < selection.block_start[o + 1]; ++p)
          for (long q = selection.block_start[o2]; q < selection.block_start[o2 + 1]; ++q) blocks[p * Np + q] = std::conj(blocks[q * Np + p]);
      }
    return;
  }
  for (long i = 0; i < b.n_irrep(); ++i) {
    long m = b.irrep_mult[i];
    ComplexType* B = blocks + b.z_block_offset[i];
    for (long j = 0; j < m; ++j) {
      long P = b.row[b.col_ptr[b.col0[i] + j]];
      for (long k = 0; k < m; ++k)
        if (not selection(P, b.row[b.col_ptr[b.col0[i] + k]])) B[j * m + k] = std::conj(B[k * m + j]);
    }
  }
}

/**
 * W_c = Z (I - Pi Z)^{-1} - Z of one matrix, in place over Pi, rank-local (the arithmetic of the Dyson step of
 * scr_coulomb_t::dyson_W_in_place on one rank): 1. A = I - Pi Z; 2. X = Z A^{-1} from the LU of A^T (the C-ordered A is
 * the Fortran-ordered A^T); 3. Pi = X - Z. A and X are scratch of the shape of Pi. Complex or real (double) arrays.
 * Returns the LAPACK info.
 */
inline long dyson_W_serial(nda::ArrayOfRank<2> auto&& Pi, nda::ArrayOfRank<2> auto const& Z,
                           nda::ArrayOfRank<2> auto&& A, nda::ArrayOfRank<2> auto&& X) {
  using value_t = typename std::decay_t<decltype(Pi)>::value_type;
  long n = Pi.extent(0);
  // 1. A = I - Pi Z
  nda::blas::gemm(value_t(-1.0), Pi, Z, value_t(0.0), A);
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

/// Scratch of solve_W_irrep_store, kept by the caller across matrices (grows to the largest matrix it sees).
struct w_irrep_workspace_t {
  std::vector<ComplexType> pi_blocks;   // all irrep blocks of Pi
  std::vector<ComplexType> pi_raw;      // raw row-0 blocks of Pi before the magnetic average
  std::vector<ComplexType> A, X;        // Dyson scratch (largest block, or the whole matrix)
  std::vector<double> Pr, Zr, Ar, Xr;  // real blocks (lg_real): Pi, Z, scratch
  std::vector<ComplexType> T;           // transform scratch
  double t_solve = 0.0;   // accumulated seconds
};

/**
 * W_c = Z (I - Pi Z)^{-1} - Z on the irrep blocks of a nontrivial basis b, from the raw row-0 blocks of Pi in ws.pi_raw (flat store of
 * to_irrep_blocks_first_row_tile) to the blocks of W in ws.pi_blocks: 1. B_i = the magnetic average of the raw blocks (lg_complex: B_i; lg_real:
 * Re B_i; lg_pair_first: (B_i + conj(B_i')) / 2); 2. W_i = Z_i (I - B_i Z_i)^{-1} - Z_i per irrep (dyson_W_serial; real for lg_real, conj of
 * the partner for lg_pair_conj). Z_i are the blocks of Z in the same basis (flat store with the offsets b.z_block_offset). Returns the first
 * nonzero LAPACK info. Called by solve_W_irrep_store.
 */
inline long solve_W_irrep_blocks_core(little_group_basis_t const& b, ComplexType const* Z_blocks, w_irrep_workspace_t& ws) {
  long info = 0;
  using view_t = nda::array_view<ComplexType, 2>;
  auto Zv = [&](long m, ComplexType const* p) { return view_t({m, m}, const_cast<ComplexType*>(p)); };
  // 1. magnetic average of the raw blocks (the conjugate partner of a pair is not computed)
  ws.pi_blocks.resize(b.block_elements());
  for (long i = 0; i < b.n_irrep(); ++i) {
    long m = b.irrep_mult[i];
    ComplexType const* Br = ws.pi_raw.data() + b.z_block_offset[i];
    ComplexType* Bo = ws.pi_blocks.data() + b.z_block_offset[i];
    int kind = b.irrep_kind[i];
    // lg_complex: the raw block; lg_real: its real part; lg_pair_first: (B_i + conj(B_i')) / 2; lg_pair_conj: set in step 2
    if (kind == lg_real) for (long e = 0; e < m * m; ++e) Bo[e] = ComplexType(Br[e].real(), 0.0);
    else if (kind == lg_pair_first) {
      ComplexType const* Bp = ws.pi_raw.data() + b.z_block_offset[b.irrep_partner[i]];
      for (long e = 0; e < m * m; ++e) Bo[e] = 0.5 * (Br[e] + std::conj(Bp[e]));
    } else if (kind == lg_complex) for (long e = 0; e < m * m; ++e) Bo[e] = Br[e];
  }
  // 2. Dyson step per irrep: complex, real (lg_real), or the conjugate of the partner (lg_pair_conj)
  long mmax_c = 0, mmax_r = 0;   // largest complex and real block
  for (long i = 0; i < b.n_irrep(); ++i) {
    if (b.irrep_kind[i] == lg_real) mmax_r = std::max(mmax_r, b.irrep_mult[i]);
    else if (b.irrep_kind[i] != lg_pair_conj) mmax_c = std::max(mmax_c, b.irrep_mult[i]);
  }
  ws.A.resize(mmax_c * mmax_c); ws.X.resize(mmax_c * mmax_c);
  ws.Pr.resize(mmax_r * mmax_r); ws.Zr.resize(mmax_r * mmax_r); ws.Ar.resize(mmax_r * mmax_r); ws.Xr.resize(mmax_r * mmax_r);
  for (long i = 0; i < b.n_irrep(); ++i) {
    long m = b.irrep_mult[i];
    if (b.irrep_kind[i] == lg_pair_conj) continue;
    view_t Bi({m, m}, ws.pi_blocks.data() + b.z_block_offset[i]);
    ComplexType const* Zi = Z_blocks + b.z_block_offset[i];
    long inf = 0;
    if (b.irrep_kind[i] == lg_real) {
      // Real block: Pi_i, Z_i are real up to round-off, so W_i is solved with real LU and GEMM
      using rview_t = nda::array_view<double, 2>;
      rview_t Pr({m, m}, ws.Pr.data()), Zr({m, m}, ws.Zr.data()), Ar({m, m}, ws.Ar.data()), Xr({m, m}, ws.Xr.data());
      for (long e = 0; e < m * m; ++e) { ws.Pr[e] = ws.pi_blocks[b.z_block_offset[i] + e].real(); ws.Zr[e] = Zi[e].real(); }
      inf = dyson_W_serial(Pr, Zr, Ar, Xr);
      for (long e = 0; e < m * m; ++e) ws.pi_blocks[b.z_block_offset[i] + e] = ComplexType(ws.Pr[e], 0.0);
    } else {
      view_t A({m, m}, ws.A.data()), X({m, m}, ws.X.data());
      inf = dyson_W_serial(Bi, Zv(m, Zi), A, X);
    }
    if (inf != 0 and info == 0) info = inf;
  }
  for (long i = 0; i < b.n_irrep(); ++i) {
    if (b.irrep_kind[i] != lg_pair_conj) continue;
    long m = b.irrep_mult[i];
    ComplexType const* Wp = ws.pi_blocks.data() + b.z_block_offset[b.irrep_partner[i]];
    for (long e = 0; e < m * m; ++e) ws.pi_blocks[b.z_block_offset[i] + e] = std::conj(Wp[e]);
  }
  return info;
}

/**
 * W_c = Z (I - Pi Z)^{-1} - Z of one matrix given by its irrep blocks (the matrices of the tau-side transforms of dyson_W_tau_irreps), in
 * place over the flat store `store` (raw row-0 blocks of Pi in, blocks of W out, b.block_elements() entries; the whole Np x Np matrix, row
 * major, when b.trivial()). Z_blocks as in solve_W_irrep_blocks_core. Returns the first nonzero LAPACK info. Called per (w, q) matrix by
 * scr_coulomb_t::dyson_W_tau_irreps.
 */
inline long solve_W_irrep_store(little_group_basis_t const& b, ComplexType const* Z_blocks, ComplexType* store, w_irrep_workspace_t& ws) {
  auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
  double t0 = now();
  long info = 0;
  using view_t = nda::array_view<ComplexType, 2>;
  if (b.trivial()) {
    long Np = b.Np;
    ws.A.resize(Np * Np); ws.X.resize(Np * Np);
    view_t Pi({Np, Np}, store), A({Np, Np}, ws.A.data()), X({Np, Np}, ws.X.data());
    info = dyson_W_serial(Pi, view_t({Np, Np}, const_cast<ComplexType*>(Z_blocks)), A, X);
  } else {
    ws.pi_raw.assign(store, store + b.block_elements());
    info = solve_W_irrep_blocks_core(b, Z_blocks, ws);
    std::copy(ws.pi_blocks.begin(), ws.pi_blocks.end(), store);
  }
  ws.t_solve += now() - t0;
  return info;
}

} // namespace methods

#endif // COQUI_LITTLE_GROUP_BASIS_HPP
