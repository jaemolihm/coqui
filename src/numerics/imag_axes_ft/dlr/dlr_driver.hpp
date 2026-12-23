/**
 * ==========================================================================
 * CoQuí: Correlated Quantum ínterface
 *
 * Copyright (c) 2022-2026 Simons Foundation & The CoQuí developer team
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ==========================================================================
 */

#ifndef COQUI_DLR_GENERATOR_HPP
#define COQUI_DLR_GENERATOR_HPP

#ifdef ENABLE_DLR

#include <string>
#include <map>
#include <vector>
#include <algorithm>
#include <functional>
#include <cmath>
#include <limits>

#include "nda/nda.hpp"
#include "nda/lapack.hpp"
#include "nda/lapack/gqr.hpp"

#include "numerics/nda_functions.hpp"
// FIXME hacky solution to updates nda namespace until cppdlr's nda dependency is updated. 
#include "numerics/imag_axes_ft/dlr/nda_linalg_compat.hpp"
// FIXME avoid including full cppdlr header until cppdlr's nda dependency is updated. 
//#include "cppdlr/cppdlr.hpp"
#include "cppdlr/dlr_build.hpp"
#include "cppdlr/dlr_imtime.hpp"
#include "cppdlr/dlr_imfreq.hpp"

#include "configuration.hpp"
#include "utilities/check.hpp"
#include "IO/app_loggers.h"
#include "../iaft_enum_e.hpp"

namespace imag_axes_ft {
  namespace dlr {

    struct DLR {
    public:
      DLR() = default;

      // dlr_nodes: how the tau and Matsubara nodes are selected, "value_based" (select_tau_nodes, select_matsubara_nodes) or
      // "cppdlr" (the nodes of cppdlr, needed to read checkpoints written on them; at some lambda its Matsubara nodes make
      // the scGW loop unstable and its tau nodes enlarge the truncation error).
      DLR(double beta_, double wmax_, std::string prec_ = "high", bool print_meta_log = false,
          std::string dlr_nodes_ = "value_based"):
          beta(beta_), wmax(wmax_), prec(prec_), dlr_nodes(dlr_nodes_) {
        eps = eps_from_prec(prec);
        init(print_meta_log);
      }

      DLR(double beta_, double wmax_, double eps_, bool print_meta_log = false,
          std::string dlr_nodes_ = "value_based"):
          beta(beta_), wmax(wmax_), prec("custom"), eps(eps_), dlr_nodes(dlr_nodes_) {
        utils::check(eps > 0.0,
          "imag_axes_ft::dlr::DLR: eps = {} must be positive.", eps);
        init(print_meta_log);
      }

      static double eps_from_prec(std::string const &prec) {
        if (prec == "high") {
          return 1e-13;
        } else if (prec == "medium") {
          return 1e-10;
        } else if (prec == "low") {
          return 1e-06;
        }

        utils::check(false,
          "imag_axes_ft::dlr::DLR: prec = {} is not acceptable. Acceptable list = \"high\", \"medium\", \"low\"",
          prec);
        return 0.0;
      }

      DLR(const DLR &other) = default;
      DLR(DLR &&other) = default;

      DLR &operator=(const DLR &other) = default;
      DLR &operator=(DLR &&other) = default;

      ~DLR() = default;

      void metadata_log(int level = 1) const {
        app_log(level, "  Mesh details on the imaginary axis");
        app_log(level, "  ----------------------------------");
        app_log(level, "  Discrete Lehmann Representation");
        app_log(level, "  Beta                   = {} a.u.", beta);
        app_log(level, "  Frequency cutoff       = {} a.u.", wmax);
        app_log(level, "  Lambda                 = {}", lambda);
        if (prec == "custom") {
          app_log(level, "  Precision              = {}", eps);
        } else {
          app_log(level, "  Precision              = {} (i.e. eps = {})", prec, eps);
        }
        app_log(level, "  Node selection         = {}", dlr_nodes);
        app_log(level, "  nt_f, nt_b, nw_f, nw_b = {}, {}, {}, {}\n", nt_f, nt_b, nw_f, nw_b);
      }


    // T(x, :) interpolates the values on the DLR tau nodes to tau = beta (x + 1) / 2, x in [-1, 1].
    // Each row is solved separately (see solve_cf2it_row) and averaged with the row of the mirror point,
    //   T(x, t) = (r(x, t) + r(-x, nt - 1 - t)) / 2,   r(x, :) = cf2eval(x) cf2it^{-1},
    // so that T(-x, t) = T(x, nt - 1 - t) bitwise, as for the exact matrix (cppdlr SYM nodes: tau_{nt-1-t} = beta - tau_t).
    auto construct_tau_interpolate_matrix(
      const nda::MemoryArrayOfRank<1> auto &tau_mesh_out,
      bool ph_sym=false) const
    -> nda::array<ComplexType, 2> {
      auto nt_out = tau_mesh_out.size();
      auto nt_in = _it_ops.rank();
      auto eye_nt_in = nda::eye<ComplexType>(nt_in);

      auto solve_tau_row = [&](double x) {
        auto cf2eval = _it_ops.coefs2eval(eye_nt_in, cppdlr::abs2rel((x + 1.0) * 0.5)); // [-1, 1] -> [0, 1]
        return solve_cf2it_row(nda::vector<ComplexType>(cf2eval));
      };

      auto T_full = nda::array<ComplexType, 2>(nt_out, nt_in);
      for (int it_out = 0; it_out < nt_out; ++it_out) {
        double x = tau_mesh_out(it_out);
        auto row_x = solve_tau_row(x);
        auto row_mirror = solve_tau_row(-x);
        for (int it_in = 0; it_in < nt_in; ++it_in)
          T_full(it_out, it_in) = 0.5 * (row_x(it_in) + row_mirror(nt_in - 1 - it_in));
      }

      if (not ph_sym) return T_full;

      // only keep the first half of the tau points for particle-hole symmetry.
      auto nt_half = nt_in / 2 + nt_in % 2;
      auto T_tt = nda::array<ComplexType, 2>(nt_out, nt_half);
      for (int it_out = 0; it_out < nt_out; ++it_out) {
        for (int it_in = 0; it_in < nt_half; ++it_in) {
          int imt = nt_in - it_in - 1;
          T_tt(it_out, it_in) = (it_in == imt)? T_full(it_out, it_in) : T_full(it_out, it_in) + T_full(it_out, imt);
        }
      }
      return T_tt;
    }

    auto construct_w_interpolate_matrix(
       const nda::MemoryArrayOfRank<1> auto &wn_mesh_out,
       imag_axes_ft::stats_e stats,
       bool ph_sym=false) const
    -> nda::array<ComplexType, 2> {

      auto const &if_ops = (stats == imag_axes_ft::fermion) ? _if_ops_f : _if_ops_b;
      auto nw_in    = static_cast<int>(if_ops.get_ifnodes().size());
      auto nw_out   = static_cast<int>(wn_mesh_out.size());

      // rhs = B_out * Ttw, with B_out = beta * cf2if(wn_out) * cf2it^{-1}: tau_to_w at the output points,
      // composed with the paired w_to_tau. B_out is built by build_tau_to_w_rows, as Twt, so that
      // B_out(wn_mesh) = Twt.
      auto const &Ttw = (stats == imag_axes_ft::fermion) ? Ttw_ff : Ttw_bb;
      auto B_out = build_tau_to_w_rows(if_ops, wn_mesh_out, stats);
      auto rhs = nda::matrix<ComplexType>(B_out * Ttw);

      if (not ph_sym) 
        return rhs;

      utils::check(stats == imag_axes_ft::boson, 
        "dlr_driver.hpp::DLR::construct_w_interpolate_matrix: "
        "ph_sym=true is only supported for bosons.");
      // Only keep the positive-frequency half of the input (including w=0),
      // matching wn_mesh[nw/2:] ordering in the Python ph-sym path.
      auto nw_half = nw_in / 2 + nw_in % 2;
      auto iw_zero = nw_in / 2;
      nda::array<ComplexType, 2> T_ww(nw_out, nw_half);
      for (int iw_pos = 0; iw_pos < nw_half; ++iw_pos) {
        int ipw = iw_zero + iw_pos;
        int imw = iw_zero - iw_pos;
        if (ipw == imw) {
          T_ww(nda::range::all, iw_pos) = rhs(nda::range::all, ipw);
        } else {
          for (int iw_out = 0; iw_out < nw_out; ++iw_out) {
            T_ww(iw_out, iw_pos) = rhs(iw_out, ipw) + rhs(iw_out, imw);
          }
        }
      }
      return T_ww;
    }

    auto construct_tau_to_zero_and_beta_matrices() 
    -> std::pair<nda::array<ComplexType, 1>, nda::array<ComplexType, 1>> {
      nda::array<double, 1> tau_mesh_0beta = {-1.0, 1.0}; // tau = 0, beta
      auto T_tt = construct_tau_interpolate_matrix(tau_mesh_0beta);
      return {T_tt(0, nda::range::all), T_tt(1, nda::range::all)};
    }

    private:
      // x^T cf2it^{-1} for one row x (cf2it^T y = x, nrhs = 1). getrs rounds differently for different nrhs, so a
      // row solved together with other rows depends on them; a single-row solve depends only on x.
      nda::vector<ComplexType> solve_cf2it_row(nda::vector<ComplexType> const &x) const {
        auto y = nda::matrix<ComplexType, nda::F_layout>(x.size(), 1);
        y(nda::range::all, 0) = x;
        auto info = nda::lapack::getrs(nda::transpose(_it_ops.get_it2cf_zlu()), y, _it_ops.get_it2cf_piv());
        utils::check(info == 0, "dlr_driver.hpp::DLR: Linear solve failed for cf2it^T y = x (getrs info = {}).", info);
        return nda::vector<ComplexType>(y(nda::range::all, 0));
      }

      // Projects M onto M(t) = s conj M(nt - 1 - t), s = +1 boson, -1 fermion, per row (tau_axis = 1: M(n, t)) or
      // per column (tau_axis = 0: M(t, n)): M(t) <- (M(t) + s conj M(nt-1-t)) / 2, M(nt-1-t) <- s conj M(t); a middle
      // entry t = nt-1-t becomes Re (boson) or i Im (fermion). Returns max |M(t) - s conj M(nt-1-t)| before projecting.
      // The exact tau <-> iw matrices satisfy it: cppdlr SYM nodes tau_{nt-1-t} = beta - tau_t, poles
      // omega_j = -omega_{r-1-j}, K(beta - tau, omega) = K(tau, -omega); the cf2it solve (cond ~1e13) breaks it
      // in Twt at ~3e-4 relative, the gelss solve in Ttw to rounding.
      static double project_tau_reflection(nda::matrix<ComplexType> &M, int tau_axis, imag_axes_ft::stats_e stats) {
        double s = (stats == imag_axes_ft::fermion) ? -1.0 : 1.0;
        long nt = M.extent(tau_axis);
        long n_other = M.extent(1 - tau_axis);
        auto at = [&](long t, long k) -> ComplexType & { return tau_axis == 1 ? M(k, t) : M(t, k); };
        double defect = 0.0;
        for (long k = 0; k < n_other; ++k) {
          for (long t = 0; t <= (nt - 1) / 2; ++t) {
            long mt = nt - 1 - t;
            defect = std::max(defect, std::abs(at(t, k) - s * std::conj(at(mt, k))));
            ComplexType a = 0.5 * (at(t, k) + s * std::conj(at(mt, k)));
            at(t, k) = a;
            at(mt, k) = s * std::conj(a);
          }
        }
        return defect;
      }

      // B(i, :) = beta * cf2if(wn_i, :) * cf2it^{-1}, the tau -> iw matrix at wn_mesh (IR notation): Twt and
      // B_out of construct_w_interpolate_matrix. Each row is solved alone (solve_cf2it_row) at wn and at -wn, and
      // projected onto the two relations of the exact matrix:
      //   (a) B(-wn, :) = conj B(wn, :) (cf2if(-wn) = conj cf2if(wn), cf2it real):
      //       B(wn, :) = (row(wn) + conj row(-wn)) / 2, Re row(0) for the bosonic wn = 0;
      //   (b) B(wn, nt - 1 - t) = s conj B(wn, t): project_tau_reflection.
      // Single-row solves already give (a) bitwise on every MKL path tested; the average makes it hold on any BLAS.
      // The two projections commute.
      nda::matrix<ComplexType> build_tau_to_w_rows(cppdlr::imfreq_ops const &if_ops,
                                                   nda::MemoryArrayOfRank<1> auto const &wn_mesh,
                                                   imag_axes_ft::stats_e stats) const {
        long nt = _it_ops.rank();
        auto eye_nt = nda::eye<ComplexType>(nt);
        auto solve_w_row = [&](long wn) {
          // IR notation -> cppdlr index: fermion wn = 2n + 1, boson wn = 2n
          utils::check((wn % 2 != 0) == (stats == imag_axes_ft::fermion),
                       "dlr_driver.hpp::DLR: wn = {} has the wrong parity for {} (IR notation: fermion odd, boson even).",
                       wn, stats == imag_axes_ft::fermion ? "fermion" : "boson");
          int n = static_cast<int>((stats == imag_axes_ft::fermion) ? (wn - 1) / 2 : wn / 2);
          auto cf2if = nda::vector<ComplexType>(if_ops.coefs2eval(eye_nt, n));
          return nda::vector<ComplexType>(beta * solve_cf2it_row(cf2if));
        };
        auto B = nda::matrix<ComplexType>(wn_mesh.size(), nt);
        for (long i = 0; i < long(wn_mesh.size()); ++i) {
          long wn = wn_mesh(i);
          auto row_wn = solve_w_row(wn);
          if (wn == 0) { // bosonic wn = 0: real row
            for (long t = 0; t < nt; ++t) B(i, t) = std::real(row_wn(t));
          } else {       // pair with the conjugate of the row at -wn
            auto row_mirror = solve_w_row(-wn);
            for (long t = 0; t < nt; ++t) B(i, t) = 0.5 * (row_wn(t) + std::conj(row_mirror(t)));
          }
        }
        project_tau_reflection(B, 1, stats);
        return B;
      }

      // Ttw = pinv(Twt), with the exact pairing Ttw(:, -wn) = conj(Ttw(:, wn)) and the exact reflection
      // Ttw(nt - 1 - t, :) = s conj Ttw(t, :) (project_tau_reflection(., 0)).
      // With weight(n) = W_nn given, T = (W B)^+ W instead: y = T x solves min_y sum_n weight(n)^2 |(B y)_n - x_n|^2
      // (T B = 1 for any weight). Called with an empty weight (unit weights) for Ttw_ff and Ttw_bb, and with
      // weight = |omega_n| for Ttw_ff_w_weighted. The exact T keeps the reflection for any real diagonal W, and the
      // pairing for W even in wn.
      // cppdlr::build_if2it is not used: it inverts the complex cf2if (cond ~1e14), whose rounding
      // breaks the wn <-> -wn conjugation pairing and leaves Ttw an inaccurate inverse of Twt.
      // Twt = beta * cf2if * cf2it^{-1} inverts only the real cf2it, and pinv(Twt) = cf2it * cf2if^+ / beta is the
      // same operator in exact arithmetic.
      static nda::matrix<ComplexType> paired_left_inverse(nda::matrix<ComplexType> const &B,
                                                          nda::array<long, 1> const &wn_mesh,
                                                          imag_axes_ft::stats_e stats,
                                                          nda::array<double, 1> const &weight = {}) {
        long nw = B.extent(0);
        long nt = B.extent(1);
        auto Bf = nda::matrix<ComplexType, nda::F_layout>(B);
        auto rhs = nda::matrix<ComplexType, nda::F_layout>(nw, nw);
        rhs() = 0.0;
        for (long i = 0; i < nw; ++i) rhs(i, i) = 1.0;
        // Scale the rows of B and of the identity right-hand side by the weight, then solve (W B) T = W
        if (weight.size() != 0) {
          for (long i = 0; i < nw; ++i) {
            for (long t = 0; t < nt; ++t) Bf(i, t) *= weight(i);
            rhs(i, i) = weight(i);
          }
        }
        auto s = nda::vector<double>(nt);
        int rank = 0;
        nda::lapack::gelss(Bf, rhs, s, -1.0, rank);
        utils::check(rank == nt, "imag_axes_ft::dlr::DLR: Twt is rank deficient, rank = {}, nt = {}.", rank, nt);
        auto T = nda::matrix<ComplexType>(rhs(nda::range(nt), nda::range::all));

        // mirror(i): index of -wn_mesh(i)
        std::map<long, long> index_of;
        for (long i = 0; i < nw; ++i) index_of[wn_mesh(i)] = i;
        std::vector<long> mirror(nw);
        for (long i = 0; i < nw; ++i) {
          auto it = index_of.find(-wn_mesh(i));
          utils::check(it != index_of.end(), "imag_axes_ft::dlr::DLR: mirror frequency of wn = {} is not in the mesh.", wn_mesh(i));
          mirror[i] = it->second;
        }

        // Pair the columns: T(:, -wn) = conj(T(:, wn)), and T(:, wn = 0) real, so that w_to_tau maps
        // X(-iwn) = conj(X(iwn)) to an exactly real X(tau). The gelss result already satisfies this up to
        // rounding, ~eps * cond(Twt) relative (the complex SVD rounds rows wn and -wn independently):
        // 1e-14 at Lambda = 600, 1e-10 at Lambda = 5e5. The averaging only makes it exact. A deviation
        // above 1e-8 means a wrong Twt or mesh, not rounding.
        double T_max = nda::max_element(nda::abs(T));
        double pair_err = 0.0;
        for (long i = 0; i < nw; ++i)
          for (long t = 0; t < nt; ++t)
            pair_err = std::max(pair_err, std::abs(T(t, i) - std::conj(T(t, mirror[i]))));
        utils::check(pair_err <= 1e-8 * T_max,
                     "imag_axes_ft::dlr::DLR: pinv(Twt) violates T(:, -wn) = conj(T(:, wn)) by {} (relative), > 1e-8.",
                     pair_err / T_max);
        for (long i = 0; i < nw; ++i) {
          long m = mirror[i];
          if (m < i) continue;
          if (m == i) {
            // wn = 0
            for (long t = 0; t < nt; ++t) T(t, i) = std::real(T(t, i));
          } else {
            for (long t = 0; t < nt; ++t) {
              ComplexType a = 0.5 * (T(t, i) + std::conj(T(t, m)));
              T(t, i) = a;
              T(t, m) = std::conj(a);
            }
          }
        }

        // Reflection, per column, so the pairing above is kept (conj distributes over the average). A defect above
        // 1e-8 means a wrong Twt or mesh, not rounding.
        double refl_err = project_tau_reflection(T, 0, stats);
        utils::check(refl_err <= 1e-8 * T_max,
                     "imag_axes_ft::dlr::DLR: pinv(Twt) violates T(nt-1-t, :) = s conj(T(t, :)) by {} (relative), > 1e-8.",
                     refl_err / T_max);
        return T;
      }


      // Candidate Matsubara indices m > 0 in IR notation (fermion odd, boson even), m <= 2 max(lambda, 20) (the range of cppdlr):
      // every index up to 120, then log-spaced ones (1700 from 1 to the top, 0.6% apart at lambda = 3e4).
      std::vector<long> matsubara_candidates(imag_axes_ft::stats_e stats) const {
        long top = 2 * std::max(static_cast<long>(std::ceil(lambda)), 20l);
        long parity = (stats == imag_axes_ft::fermion) ? 1 : 0;
        std::vector<long> m;
        for (long i = 2 - parity; i <= std::min(120l, top); i += 2) m.push_back(i);
        m.push_back(top - parity); // not left to the rounding of exp(log(top)) below
        int n_log = 1700;
        for (int i = 0; i < n_log - 1; ++i) {
          long x = static_cast<long>(std::exp(std::log(double(top)) * i / (n_log - 1)));
          x = 2 * (x / 2) + parity;
          if (x > 0 and x <= top) m.push_back(x);
        }
        std::sort(m.begin(), m.end());
        m.erase(std::unique(m.begin(), m.end()), m.end());
        return m;
      }

      /**
       * QR factors of W^{1/2} E = Q R (LAPACK geqrf storage: R in the upper triangle, reflectors below, and their factors).
       * E: values on the tau nodes -> values at the fine tau points t_rel (relative format); sqw: square roots of their
       * quadrature weights. ||R g||^2 = (1/beta) int_0^beta |g(tau)|^2 dtau for the node values g of a function of the DLR span.
       * Called by select_tau_nodes and select_matsubara_nodes (norm of the selection) and by build_Tlt.
       */
      std::pair<nda::matrix<double, nda::F_layout>, nda::vector<double>>
      tau_norm_qr(nda::vector<double> const &t_rel, nda::vector<double> const &sqw) const {
        long n = t_rel.size();
        long r = _it_ops.rank();
        nda::array<double, 1> x(n); // [-1, 1] notation of construct_tau_interpolate_matrix
        for (long i = 0; i < n; ++i) x(i) = 2.0 * cppdlr::rel2abs(t_rel(i)) - 1.0;
        auto E = construct_tau_interpolate_matrix(x);
        auto A = nda::matrix<double, nda::F_layout>(n, r);
        for (long i = 0; i < n; ++i)
          for (long j = 0; j < r; ++j) A(i, j) = sqw(i) * std::real(E(i, j));
        nda::vector<double> tau_qr(r);
        nda::lapack::geqrf(A, tau_qr);
        return {std::move(A), std::move(tau_qr)};
      }

      /**
       * Greedy choice of npair mirror pairs of nodes on which every function of the DLR span is well visible.
       * Called by select_tau_nodes and select_matsubara_nodes. The selections of cppdlr do not cover this: they run the same
       * pivoted Gram-Schmidt on the rows of cf2it and cf2if, i.e. they measure a function by its pole weights. The poles
       * are nearly linearly dependent, and at some lambda the selected nodes miss one function of the span almost
       * completely. Here a function is measured by its values, ||g||^2 = (1/beta) int_0^beta |g(tau)|^2 dtau, for the tau and
       * the Matsubara nodes.
       *
       * Y(k, :): maps the values on the tau nodes to the value at candidate k. Rows 2i, 2i + 1 are the two values of the
       * mirror pair i; with `single` the last row is the self-mirrored candidate, which is always taken.
       * R: upper triangle, ||R g|| = the norm of the function with the node values g (tau_norm_qr).
       *   1. Y <- Y R^{-1}: the values of functions orthonormal in that norm
       *   2. single: project the other rows on the complement of the last row
       *   3. repeat: take the first pair i with n_i >= 0.999 max_j n_j, n_i = ||Y(2i, :)||^2 + ||Y(2i + 1, :)||^2, and project
       *      the other rows on the complement of its two rows
       * Many candidates have nearly the same n_i: neighbors at a maximum, and all low Matsubara frequencies, as the
       * e^{i w_n tau} are orthonormal in this norm. The margin of 0.1% is far above the rounding of Y, so that the choice,
       * and with it the grid, is the same on different CPUs.
       * Returns the pair indices i.
       */
      static std::vector<long> select_pairs(nda::matrix<double> Y, nda::matrix<double, nda::F_layout> const &R, bool single, long npair) {
        long nrow = Y.extent(0);
        long r = Y.extent(1);
        long nc = nrow / 2;
        utils::check(nc >= npair, "imag_axes_ft::dlr::DLR: cannot select {} node pairs from {} candidates.", npair, nc);

        // 1. Y <- Y R^{-1}
        for (long k = 0; k < nrow; ++k)
          for (long t = 0; t < r; ++t) {
            double x = Y(k, t);
            for (long l = 0; l < t; ++l) x -= Y(k, l) * R(l, t);
            Y(k, t) = x / R(t, t);
          }

        // Project all rows of Y on the complement of row k; the basis Q is kept for the reorthogonalization of row k
        std::vector<nda::vector<double>> Q;
        auto project_out = [&](long k) {
          auto x = nda::vector<double>(Y(k, nda::range::all));
          for (int pass = 0; pass < 2; ++pass)
            for (auto const &u : Q) {
              double c = nda::blas::dot(u, x);
              x -= c * u;
            }
          x /= std::sqrt(nda::blas::dot(x, x));
          for (long j = 0; j < nrow; ++j) {
            double c = 0.0;
            for (long t = 0; t < r; ++t) c += Y(j, t) * x(t);
            for (long t = 0; t < r; ++t) Y(j, t) -= c * x(t);
          }
          Q.push_back(x);
        };
        auto norm2 = [&](long k) {
          double x = 0.0;
          for (long t = 0; t < r; ++t) x += Y(k, t) * Y(k, t);
          return x;
        };

        // 2., 3.
        if (single) project_out(nrow - 1);
        std::vector<long> pairs;
        for (long p = 0; p < npair; ++p) {
          auto norm = nda::vector<double>(nc);
          for (long i = 0; i < nc; ++i) norm(i) = norm2(2 * i) + norm2(2 * i + 1);
          double norm_max = nda::max_element(norm);
          long best = 0;
          while (norm(best) < 0.999 * norm_max) ++best;
          utils::check(std::find(pairs.begin(), pairs.end(), best) == pairs.end(),
                       "imag_axes_ft::dlr::DLR: a node pair was selected twice.");
          pairs.push_back(best);
          // the last fermionic Matsubara pair completes the odd rank r with one of its two rows
          long first = 2 * best + (norm2(2 * best) >= norm2(2 * best + 1) ? 0 : 1);
          project_out(first);
          if (long(Q.size()) < r) project_out(4 * best + 1 - first);
        }
        return pairs;
      }

      // tau nodes: beta/2 and (r - 1)/2 pairs (tau, beta - tau), by select_pairs.
      // Relative format in the order of cppdlr: t in (0, 1/2) ascending, 1/2, then the mirrors -t (= 1 - t) ascending.
      nda::vector<double> select_tau_nodes() const {
        long r = _it_ops.rank();
        auto [t_fine, sqw] = cppdlr::build_it_fine(cppdlr::fineparams(lambda), cppdlr::SYM);
        long nc = t_fine.size() / 2; // t_fine(nc) = 1/2, t_fine(2 nc - i) = -t_fine(i)
        long nrow = 2 * nc + 1;

        nda::array<double, 1> x(nrow); // [-1, 1] notation: x(2i) at t_i, x(2i + 1) at its mirror, last at beta/2
        for (long i = 0; i < nc; ++i) {
          x(2 * i) = 2.0 * t_fine(i) - 1.0;
          x(2 * i + 1) = -x(2 * i);
        }
        x(nrow - 1) = 0.0;
        auto Y = nda::matrix<double>(nda::real(construct_tau_interpolate_matrix(x)));

        auto pairs = select_pairs(Y, tau_norm_qr(t_fine, sqw).first, true, (r - 1) / 2);
        std::sort(pairs.begin(), pairs.end());
        nda::vector<double> t(r);
        t((r - 1) / 2) = 0.5;
        for (long i = 0; i < (r - 1) / 2; ++i) {
          t(i) = t_fine(pairs[i]);
          t(r - 1 - i) = -t_fine(pairs[i]);
        }
        return t;
      }

      // Matsubara nodes (IR notation, ascending): r + 1 fermionic, r bosonic (with m = 0), as cppdlr, by select_pairs.
      // The rows are Re and Im of B(m_i, :) (build_tau_to_w_rows). They have no weight in w: the same nodes serve
      // Ttw_ff_w_weighted (G ~ 1/w) and Ttw_ff (general data).
      nda::array<long, 1> select_matsubara_nodes(cppdlr::imfreq_ops const &if_ops, imag_axes_ft::stats_e stats) const {
        long r = _it_ops.rank();
        bool boson = (stats == imag_axes_ft::boson);
        long npair = boson ? (r - 1) / 2 : (r + 1) / 2;
        auto m = matsubara_candidates(stats);
        long nc = m.size();

        nda::array<long, 1> wn(nc + (boson ? 1 : 0));
        for (long i = 0; i < nc; ++i) wn(i) = m[i];
        if (boson) wn(nc) = 0;
        auto B = build_tau_to_w_rows(if_ops, wn, stats);
        long nrow = 2 * nc + (boson ? 1 : 0);
        auto Y = nda::matrix<double>(nrow, r);
        for (long i = 0; i < nc; ++i) {
          Y(2 * i, nda::range::all) = nda::real(B(i, nda::range::all));
          Y(2 * i + 1, nda::range::all) = nda::imag(B(i, nda::range::all));
        }
        if (boson) Y(nrow - 1, nda::range::all) = nda::real(B(nc, nda::range::all));
        auto [t_fine, sqw] = cppdlr::build_it_fine(cppdlr::fineparams(lambda), cppdlr::SYM);

        std::vector<long> nodes;
        if (boson) nodes.push_back(0);
        for (long i : select_pairs(Y, tau_norm_qr(t_fine, sqw).first, boson, npair)) {
          nodes.push_back(m[i]);
          nodes.push_back(-m[i]);
        }
        std::sort(nodes.begin(), nodes.end());
        nda::array<long, 1> out(nodes.size());
        for (long i = 0; i < long(nodes.size()); ++i) out(i) = nodes[i];
        return out;
      }

      // _it_ops on the given nodes (relative format), same poles
      cppdlr::imtime_ops imtime_ops_on_nodes(nda::vector<double> const &t) const {
        auto rf = nda::vector<double>(_it_ops.get_rfnodes());
        auto cf2it = cppdlr::build_k_it(nda::vector_const_view<double>(t), nda::vector_const_view<double>(rf));
        auto lu = cf2it;
        auto piv = nda::vector<int>(t.size());
        nda::lapack::getrf(lu, piv);
        return cppdlr::imtime_ops(lambda, rf, t, cf2it, lu, piv);
      }

      // if_ops on the given nodes (IR notation), same poles
      cppdlr::imfreq_ops imfreq_ops_on_nodes(cppdlr::imfreq_ops const &if_ops, nda::array<long, 1> const &wn,
                                             imag_axes_ft::stats_e stats) const {
        long r = _it_ops.rank();
        long nw = wn.size();
        auto nodes = nda::vector<int>(nw);
        auto cf2if = nda::matrix<ComplexType>(nw, r);
        for (long i = 0; i < nw; ++i) {
          nodes(i) = static_cast<int>((stats == imag_axes_ft::fermion) ? (wn(i) - 1) / 2 : wn(i) / 2);
          cf2if(i, nda::range::all) = if_ops.build_evalvec(nodes(i));
        }
        // no LU factors of cf2if: the iw -> tau maps of this class are the fits Ttw_*
        return cppdlr::imfreq_ops(lambda, if_ops.get_rfnodes(), if_ops.get_statistic(), nodes, cf2if,
                                  nda::matrix<ComplexType>(0, 0), nda::vector<int>(0));
      }

      // Tlt (r x r): DLR tau-node values g -> coefficients a_l = int_0^beta u_l(tau) g(tau) dtau of the modes u_l
      // that diagonalize the Lehmann kernel inside the DLR span (the DLR counterpart of the IR Tct, same ordering by
      // singular value). With X = W^{1/2} E_f = Q R (E_f: node values -> values on a fine tau grid, W: fine tau
      // quadrature weights) and Kt = W^{1/2} K(tau_f, omega_f) V^{1/2} (V: fine omega quadrature weights),
      // Q^T Kt = U S Vt gives Tlt = U^T R (u_l = Q U_l).
      // The DLR Tct (= it2cf) gives pole weights, which are not ordered by singular value, so their tail does not
      // measure truncation; the IR Tct is used as is.
      // E_f goes through an LU solve with cf2it (cond ~1e13); as a value -> value map it is accurate (error ~ eps
      // against an analytic model G; dlr_leakage_modes checks the orthonormality of the modes built from it).
      // Do not replace it with B_f * Tct (explicit inverse) without re-measuring.
      void build_Tlt() {
        auto r = _it_ops.rank();
        cppdlr::fineparams fine(lambda);

        // fine tau grid: relative format, sqrt of quadrature weights
        auto [t_rel, sqw_t] = cppdlr::build_it_fine(fine);

        // fine omega grid: Gauss-Legendre rule on the panels of cppdlr::build_rf_fine, mirrored about 0
        auto [x_gl, w_gl] = cppdlr::gaussquad(fine.p);
        long nom_fine = 2 * fine.npom * fine.p;
        nda::vector<double> om_fine(nom_fine);
        nda::vector<double> sqw_om(nom_fine);
        double a = 0.0;
        for (int ip = 0; ip < fine.npom; ++ip) {
          double b = fine.lambda / std::pow(2.0, fine.npom - ip - 1);
          for (int k = 0; k < fine.p; ++k) {
            double om = a + 0.5 * (b - a) * (x_gl(k) + 1.0);
            double sw = std::sqrt(0.5 * (b - a) * w_gl(k));
            long ipos = fine.npom * fine.p + ip * fine.p + k;
            long ineg = fine.npom * fine.p - 1 - (ip * fine.p + k);
            om_fine(ipos) = om;
            om_fine(ineg) = -om;
            sqw_om(ipos) = sw;
            sqw_om(ineg) = sw;
          }
          a = b;
        }

        // X = W^{1/2} E_f = Q R
        auto [X, tau_qr] = tau_norm_qr(t_rel, sqw_t);
        auto R = nda::matrix<double, nda::F_layout>(r, r);
        R() = 0.0;
        double rmax = 0.0, rmin = std::numeric_limits<double>::max();
        for (long i = 0; i < r; ++i) {
          for (long j = i; j < r; ++j) R(i, j) = X(i, j);
          rmax = std::max(rmax, std::abs(X(i, i)));
          rmin = std::min(rmin, std::abs(X(i, i)));
        }
        utils::check(rmin > 1e-10 * rmax,
                     "imag_axes_ft::dlr::DLR: interpolated DLR basis is rank deficient on the fine tau grid "
                     "(lambda = {}, eps = {}, rank = {}, min|R_ii|/max|R_ii| = {}).", lambda, eps, r, rmin / rmax);
        nda::lapack::gqr(X, tau_qr); // X <- Q

        // M = Q^T Kt = U S Vt
        auto Kt = cppdlr::build_k_it(nda::vector_const_view<double>(t_rel), nda::vector_const_view<double>(sqw_t),
                                     nda::vector_const_view<double>(om_fine));
        for (long j = 0; j < nom_fine; ++j) Kt(nda::range::all, j) *= sqw_om(j);
        auto Kt_f = nda::matrix<double, nda::F_layout>(Kt);
        auto M = nda::matrix<double, nda::F_layout>(nda::transpose(X) * Kt_f);
        nda::vector<double> sv(r);
        auto U = nda::matrix<double, nda::F_layout>(r, r);
        auto Vt = nda::matrix<double, nda::F_layout>(nom_fine, nom_fine);
        nda::lapack::gesvd(M, sv, U, Vt);

        // Tlt = U^T R, in the IR normalization int_0^beta u_l u_m dtau = delta_lm
        auto T_real = nda::matrix<double>(nda::transpose(U) * R);
        T_real *= std::sqrt(beta);
        Tlt = nda::matrix<ComplexType>(T_real);
      }

      void init(bool print_meta_log) {
        lambda = beta * wmax;
        utils::check(lambda > 0.0, "Invalid value of lambda, {}, in imag_axes_ft::dlr::DLR.", lambda);
        utils::check(beta > 0.0, "Invalid value of beta, {}, in imag_axes_ft::dlr::DLR.", beta);
        utils::check(wmax > 0.0, "Invalid value of wmax, {}, in imag_axes_ft::dlr::DLR.", wmax);
        utils::check(eps > 0.0, "Invalid value of eps, {}, in imag_axes_ft::dlr::DLR.", eps);
        utils::check(dlr_nodes == "value_based" or dlr_nodes == "cppdlr",
                     "imag_axes_ft::dlr::DLR: dlr_nodes = {} is not acceptable. Acceptable list = \"value_based\", \"cppdlr\"", dlr_nodes);

        // Construct DLR basis by obtaining DLR real frequencies 
        auto dlr_rf = cppdlr::build_dlr_rf(lambda, eps, cppdlr::SYM);
        auto dlr_rank = dlr_rf.size();

        // get DLR imaginary time object
        _it_ops = cppdlr::imtime_ops(lambda, dlr_rf, cppdlr::SYM);
        utils::check(dlr_rank == _it_ops.rank(), 
        "imag_axes_ft::dlr::DLR: size of DLR real frequency basis, {}, does not match the rank of DLR imaginary time object, {}", 
        dlr_rank, _it_ops.rank());
        // dlr imagianry time interpolation nodes. 
        if (dlr_nodes == "value_based") _it_ops = imtime_ops_on_nodes(select_tau_nodes());

        // get DLR imaginary frequency objects
        _if_ops_f = cppdlr::imfreq_ops(lambda, dlr_rf, cppdlr::Fermion, cppdlr::SYM);
        _if_ops_b = cppdlr::imfreq_ops(lambda, dlr_rf, cppdlr::Boson, cppdlr::SYM);
        if (dlr_nodes == "value_based") {
          _if_ops_f = imfreq_ops_on_nodes(_if_ops_f, select_matsubara_nodes(_if_ops_f, imag_axes_ft::fermion), imag_axes_ft::fermion);
          _if_ops_b = imfreq_ops_on_nodes(_if_ops_b, select_matsubara_nodes(_if_ops_b, imag_axes_ft::boson), imag_axes_ft::boson);
        }

        build_meshes_and_transforms();
        if (print_meta_log) metadata_log();
      }

      // Meshes in the IR notation and all transforms, from the poles and nodes of _it_ops, _if_ops_f and _if_ops_b.
      // Called by init and use_nodes.
      void build_meshes_and_transforms() {
        // TODO keep only one set of nt and tau_mesh for both fermions and bosons
        nt_f = _it_ops.rank();
        nt_b = _it_ops.rank();
        tau_mesh_f = nda::array<double, 1>(nt_f);
        tau_mesh_b = nda::array<double, 1>(nt_b);
        // The native DLR tau nodes live in [0, 1], rather than [0, beta] nor [-1, 1]
        // Convert to the IR basis notation which lives in [-1, 1] instead...
        for (int i = 0; i < nt_f; ++i) {
          tau_mesh_f(i) = 2.0 * cppdlr::rel2abs(_it_ops.get_itnodes(i)) - 1.0;
        }
        tau_mesh_b() = tau_mesh_f;

        nw_f = _if_ops_f.get_ifnodes().size();
        nw_b = _if_ops_b.get_ifnodes().size();
        wn_mesh_f = nda::array<long, 1>(nw_f);
        wn_mesh_b = nda::array<long, 1>(nw_b);
        // Convert to IR basis notation
        for (int i = 0; i < nw_f; ++i) wn_mesh_f(i) = long(2.0 * _if_ops_f.get_ifnodes(i) + 1);
        for (int i = 0; i < nw_b; ++i) wn_mesh_b(i) = long(2.0 * _if_ops_b.get_ifnodes(i));

        // Mirror-symmetric meshes: tau(i) = -tau(nt-1-i) is the reflection index nt-1-t used below;
        // wn(i) = -wn(nw-1-i) is the positive-half layout of the ph_sym transforms (iw_zero = nw/2).
        for (int i = 0; i < nw_f; ++i)
          utils::check(wn_mesh_f(i) == -wn_mesh_f(nw_f - 1 - i),
                       "imag_axes_ft::dlr::DLR: fermionic wn mesh is not mirror symmetric.");
        for (int i = 0; i < nw_b; ++i)
          utils::check(wn_mesh_b(i) == -wn_mesh_b(nw_b - 1 - i),
                       "imag_axes_ft::dlr::DLR: bosonic wn mesh is not mirror symmetric.");
        for (int i = 0; i < nt_f; ++i)
          utils::check(std::abs(tau_mesh_f(i) + tau_mesh_f(nt_f - 1 - i)) <= 1e-12,
                       "imag_axes_ft::dlr::DLR: tau mesh is not mirror symmetric.");

        // imaginary time to Matsubara frequency
        Twt_ff = build_tau_to_w_rows(_if_ops_f, wn_mesh_f, imag_axes_ft::fermion);
        Twt_bb = build_tau_to_w_rows(_if_ops_b, wn_mesh_b, imag_axes_ft::boson);
        // Matsubara frequency to imaginary time
        Ttw_ff = paired_left_inverse(Twt_ff, wn_mesh_f, imag_axes_ft::fermion);
        Ttw_bb = paired_left_inverse(Twt_bb, wn_mesh_b, imag_axes_ft::boson);
        nda::array<double, 1> weight_f(nw_f);
        for (long i = 0; i < nw_f; ++i) weight_f(i) = std::abs(double(wn_mesh_f(i))) * M_PI / beta; // |omega_n|
        Ttw_ff_w_weighted = paired_left_inverse(Twt_ff, wn_mesh_f, imag_axes_ft::fermion, weight_f);

        // fermion <-> boson tau interpolation (same DLR tau nodes)
        Ttt_bf = nda::eye<ComplexType>(nt_b);
        Ttt_fb = nda::eye<ComplexType>(nt_f); 

        // tau -> coefficients
        auto it2cf  = _it_ops.vals2coefs(nda::eye<ComplexType>(nt_f));
        Tct_ff = it2cf;
        Tct_bb = it2cf;
        
        std::tie(T_zero_t_ff, T_beta_t_ff) = construct_tau_to_zero_and_beta_matrices();
        build_Tlt();
      }

    public:
      /**
       * Move this DLR to other nodes, with the same poles. Called by read_iaft for a checkpoint on nodes that this build does
       * not select itself (written by a version with another selection, or on another CPU).
       *
       * @param tau  - [INPUT] tau nodes in the [-1, 1] notation of tau_mesh_f, ascending; as many as now
       * @param wn_f - [INPUT] fermionic nodes in the odd-integer notation of wn_mesh_f, ascending; as many as now
       * @param wn_b - [INPUT] bosonic nodes in the even-integer notation of wn_mesh_b, ascending; as many as now
       */
      void use_nodes(nda::array<double, 1> const &tau, nda::array<long, 1> const &wn_f, nda::array<long, 1> const &wn_b) {
        utils::check(tau.size() == nt_f and wn_f.size() == nw_f and wn_b.size() == nw_b,
                     "imag_axes_ft::dlr::DLR::use_nodes: {}, {}, {} nodes given, but the poles need {}, {}, {}.",
                     tau.size(), wn_f.size(), wn_b.size(), nt_f, nw_f, nw_b);
        auto ascending = [](auto const &x) { return std::adjacent_find(x.begin(), x.end(), std::greater_equal<>{}) == x.end(); };
        utils::check(ascending(tau) and tau(0) >= -1.0 and tau(nt_f - 1) <= 1.0 and ascending(wn_f) and ascending(wn_b),
                     "imag_axes_ft::dlr::DLR::use_nodes: the nodes are not ascending, or tau is outside [-1, 1].");
        utils::check(std::all_of(wn_f.begin(), wn_f.end(), [](long n) { return n % 2 != 0; }) and
                     std::all_of(wn_b.begin(), wn_b.end(), [](long n) { return n % 2 == 0; }),
                     "imag_axes_ft::dlr::DLR::use_nodes: fermionic nodes must be odd and bosonic nodes even.");
        // relative format: (0, 1/2] from tau = 0, (-1/2, 0) from tau = beta
        nda::vector<double> t(nt_f);
        for (long i = 0; i < nt_f; ++i) t(i) = (tau(i) <= 0.0) ? 0.5 * (1.0 + tau(i)) : -0.5 * (1.0 - tau(i));
        _it_ops = imtime_ops_on_nodes(t);
        _if_ops_f = imfreq_ops_on_nodes(_if_ops_f, wn_f, imag_axes_ft::fermion);
        _if_ops_b = imfreq_ops_on_nodes(_if_ops_b, wn_b, imag_axes_ft::boson);
        build_meshes_and_transforms();
      }

      double beta = 0.0;
      double wmax = 0.0;
      std::string prec = "high";
      double eps = 0.0;
      double lambda = 0.0;
      std::string dlr_nodes = "value_based"; // "value_based" or "cppdlr": the selection by init(); use_nodes keeps it

      cppdlr::imtime_ops _it_ops;
      cppdlr::imfreq_ops _if_ops_f;
      cppdlr::imfreq_ops _if_ops_b;

      int nt_f = 0;
      int nt_b = 0;
      int nw_f = 0;
      int nw_b = 0;

      // Matsubara frequency mesh
      nda::array<long, 1> wn_mesh_f;
      nda::array<long, 1> wn_mesh_b;
      // tau mesh: relative format (same convention as IR backend)
      nda::array<double, 1> tau_mesh_f;
      // TODO tau_mesh_b as an array view of tau_mesh_f since they are the same. 
      nda::array<double, 1> tau_mesh_b;

      // transformation from w_f to t_f
      nda::matrix<ComplexType> Ttw_ff;
      // |omega|-weighted transformation from w_f to t_f, min_y sum_n omega_n^2 |(Twt y)_n - x_n|^2.
      // Used only for G(iw) from the Dyson equation (IAFT::w_to_tau_w_weighted; its callers are listed there).
      // For such G ~ 1/(i omega), which is nearly representable on the nt_f DLR tau nodes, the part of G(iw)
      // outside the range of Twt (one direction of C^{nw_f}, as nw_f = nt_f + 1 on the SYM fermionic mesh) lies
      // where |G| is large, so the relative error of G(tau) stays small: a residual r proportional to
      // |G(i omega_n)| ~ 1/|omega_n| has W r = O(eps) at every node, and ||T r|| <= ||T W^-1||_2 ||W r||, so
      // ||T W^-1||_2 measures the gain.
      // Measured ||Ttw W^-1||_2 = 11 for Ttw_ff and 4.5 for Ttw_ff_w_weighted on beta 1000, wmax 30, high (244 and 4.5 on
      // the cppdlr nodes); the gain is grid dependent (none on beta 200, wmax 3, high and on beta 100, wmax 4, high).
      // Not for general data (impurity Sigma from CT-SEG/ED through w_interpolate): the weighted projection
      // Twt Ttw_w is oblique; it moves the removed component, along W^-2 u, onto the lowest |omega| nodes and
      // amplifies it (||Twt Ttw_w||_2 = 71 / 7.6 / 63 on beta 1000, wmax 30, high / beta 200, wmax 3, high /
      // beta 1000, wmax 30, medium), whereas the orthogonal fit Ttw_ff changes the data minimally.
      // tau -> w -> tau stays exact (Ttw_w Twt = 1).
      nda::matrix<ComplexType> Ttw_ff_w_weighted;
      // transformation from t_f to w_f
      nda::matrix<ComplexType> Twt_ff;
      // transformation from w_b to t_b
      nda::matrix<ComplexType> Ttw_bb;
      // transformation from t_b to w_b
      nda::matrix<ComplexType> Twt_bb;
      // interpolation from t_f to t_b
      nda::matrix<ComplexType> Ttt_bf;
      // interpolation from t_b to t_f
      nda::matrix<ComplexType> Ttt_fb;
      // interpolation matrix to t_f = beta^{-}
      nda::array<ComplexType, 1> T_beta_t_ff;
      // interpolation matrix to t_f = 0^{+}
      nda::array<ComplexType, 1> T_zero_t_ff;
      // tau to DLR coefficients
      nda::matrix<ComplexType> Tct_ff;
      nda::matrix<ComplexType> Tct_bb;
      // tau-node values to kernel-SVD mode coefficients (leakage diagnostic), same for fermions and bosons
      nda::matrix<ComplexType> Tlt;
    };
  } // dlr
} // imag_axes_ft

#endif // ENABLE_DLR
#endif // COQUI_DLR_GENERATOR_HPP
