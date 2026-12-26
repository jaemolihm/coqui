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


#ifndef COQUI_G0_DIV_UTILS_HPP
#define COQUI_G0_DIV_UTILS_HPP

#include <set>

#include "mpi3/communicator.hpp"
#include "nda/nda.hpp"
#include "nda/blas.hpp"
#include "nda/linalg/det_and_inverse.hpp"
#include "nda/h5.hpp"
#include "numerics/nda_functions.hpp"
#include "numerics/gemm_guard.hpp"
#include "numerics/distributed_array/nda.hpp"

#include "IO/app_loggers.h"
#include "utilities/check.hpp"

#include "numerics/imag_axes_ft/IAFT.hpp"
#include "methods/ERI/detail/concepts.hpp"
#include "methods/ERI/lr_field_stars.hpp"
#include "methods/ERI/pivot_symmetry.hpp"
#include "mean_field/MF.hpp"
#include "mean_field/symmetry/unfold_bz.h"
#include "utilities/kpoint_utils.hpp"

namespace methods {
  namespace solvers {
    /**
     * Utility functions for GW divergence treatments
     */
    struct div_utils {

      /**
       * q-points of the head fit (cartesian vectors, (n, 3)) and the column of eps_inv_wq that holds the value at each of
       * them. Every full-BZ q contributes all the shortest vectors q + G of its class (utils::shortest_G), several on the
       * zone boundary, so the fit depends on q modulo G only and +-n get equally many points. Where head_qpts of its column
       * is not a shortest vector of its own class (a THC file without "head_qpts" that stores a longer q), the stored vector
       * Qpts(iq) is listed, with -Qpts(iq) if 2 q is a reciprocal vector (the same head by time reversal). The test is made
       * per column, without the operation that maps the column's q to Qpts(iq): a rounded lattice does not keep |q| under it.
       * Called by extrapolate_eps_inv_q0.
       * @param Qpts      - [INPUT] full-BZ q list, cartesian, (nq, 3)
       * @param recv      - [INPUT] reciprocal vectors b_a (rows)
       * @param q_to_col  - [INPUT] column of eps_inv_wq of every q (qp_to_ibz)
       * @param head_qpts - [INPUT] vector of the head of every column (thc.head_qpts()); only its length is used
       */
      template<nda::ArrayOfRank<2> Array_q_t, nda::ArrayOfRank<2> Array_latt_t, nda::ArrayOfRank<1> Array_map_t,
               nda::ArrayOfRank<2> Array_head_t>
      static auto head_fit_points(Array_q_t const& Qpts, Array_latt_t const& recv, Array_map_t const& q_to_col,
                                  Array_head_t const& head_qpts)
      -> std::pair<nda::array<double, 2>, nda::array<long, 1>> {
        // 1. columns whose head belongs to a shortest vector: |head| = min_G |head + G|
        std::vector<bool> shortest_head(head_qpts.shape(0));
        for (long col = 0; col < head_qpts.shape(0); ++col) {
          auto head = head_qpts(col, nda::range::all);
          auto v = utils::head_vector(head, recv);
          shortest_head[col] = std::sqrt(utils::abs2_3d(head)) <= std::sqrt(utils::abs2_3d(v))*(1.0 + 1e-5) + 1e-10;
        }
        // b_a . a_b = 2 pi delta_ab: column a of recv^-1 gives the crystal coordinate c_a = q . a_a / (2 pi)
        nda::matrix<double> recv_inv(3, 3);
        for (int a = 0; a < 3; ++a)
          for (int d = 0; d < 3; ++d) recv_inv(a, d) = recv(a, d);
        nda::inverse3_in_place(recv_inv);

        // 2. the points of every q
        std::vector<std::array<double, 3>> points;
        std::vector<long> columns;
        for (long iq = 0; iq < Qpts.shape(0); ++iq) {
          long col = q_to_col(iq);
          if (shortest_head[col]) {
            for (auto const& n : utils::shortest_G(Qpts(iq, nda::range::all), recv)) {
              std::array<double, 3> p;
              for (int d = 0; d < 3; ++d) p[d] = Qpts(iq, d) + n[0]*recv(0,d) + n[1]*recv(1,d) + n[2]*recv(2,d);
              points.push_back(p);
              columns.push_back(col);
            }
          } else {
            points.push_back({Qpts(iq,0), Qpts(iq,1), Qpts(iq,2)});
            columns.push_back(col);
            // 2 q = G and q != 0
            bool boundary = utils::abs2_3d(Qpts(iq, nda::range::all)) > 1e-12;
            for (int a = 0; a < 3; ++a) {
              double c2 = 2.0 * (Qpts(iq,0)*recv_inv(0,a) + Qpts(iq,1)*recv_inv(1,a) + Qpts(iq,2)*recv_inv(2,a));
              boundary = boundary and std::abs(c2 - std::round(c2)) < 1e-6;
            }
            if (boundary) {
              points.push_back({-Qpts(iq,0), -Qpts(iq,1), -Qpts(iq,2)});
              columns.push_back(col);
            }
          }
        }
        nda::array<double, 2> points_(points.size(), 3);
        nda::array<long, 1> columns_(columns.size());
        for (size_t i = 0; i < points.size(); ++i) {
          for (int d = 0; d < 3; ++d) points_(i, d) = points[i][d];
          columns_(i) = columns[i];
        }
        return {std::move(points_), std::move(columns_)};
      }

      template<nda::ArrayOfRank<2> Array_q_t>
      static auto filter_qpts(Array_q_t &&Qpts, double threshold, int order, bool two_dim=false) {
        // one point per distinct |q|^order (equal to round-off: symmetry images and boundary partners are one abscissa)
        std::vector<int> q_indices;
        std::vector<double> norms;
        for (int i=0; i<Qpts.shape(0); ++i) {
          auto qpt = Qpts(i,nda::range::all);
          double norm = std::sqrt( qpt(0)*qpt(0) + qpt(1)*qpt(1) + qpt(2)*qpt(2) );
          norm = std::pow(norm, order);
          if (norm > 0.0 && norm <= threshold && (!two_dim or qpt(2)==0.0)) {
            if (std::none_of(norms.begin(), norms.end(), [&](double x) { return std::abs(x - norm) <= 1e-8*norm; })) {
              norms.push_back(norm);
              q_indices.push_back(i);
            }
          }
        }
        return q_indices;
      }

      /**
       * Estimate the inverse of symmetric dielectric function at q=0.  
       * @param eps_inv_wq    - [INPUT] inverse dielectric function on frequency axis, shape [niw, nqpts_ibz]
       * @param mf            - [INPUT] mean-field object
       * @param div_treatment - [INPUT] divergence treatment method
       * @param is_lr         - [INPUT] eps_inv_wq is a linear response Δε⁻¹: the "*_metal" row, pinned to the
       *                        constant -1 in the ground state, has derivative 0
       * @return - inverse dielectric function at q=0, shape [niw]
       */
      template<nda::ArrayOfRank<2> Array_axis_t, nda::ArrayOfRank<2> Array_head_t>
      static auto extrapolate_eps_inv_q0(const Array_axis_t &eps_inv_wq,
                                          mf::MF &mf,
                                          Array_head_t const& head_qpts,
                                          std::string div_treatment="gygi",
                                          bool is_lr=false)
      -> nda::array<ComplexType, 1> {
        // All treatments search their q points on the full BZ (head_fit_points), also when eps_inv_wq holds only the IBZ.
        // The head is symmetry invariant,
        //   eps_inv_00(S q) = eps_inv_00(q) for every point-group operation S, and
        //   eps_inv_00(-q)  = eps_inv_00(q) (time reversal),
        // so the value at a point of the full BZ is the column of its IBZ q. The points are shortest vectors q + G, not the
        // stored q: the head is not G-periodic (eps_inv_00(q+G) = eps_inv_GG(q) differs).
        long nqpts_ibz = eps_inv_wq.shape(1);
        utils::check(nqpts_ibz == mf.nqpts_ibz(), "extrapolate_eps_inv_q0: eps_inv_wq must have nqpts_ibz columns");
        utils::check(head_qpts.shape(0) == nqpts_ibz, "extrapolate_eps_inv_q0: head_qpts must have nqpts_ibz rows");
        auto [Qfit, fit_col] = head_fit_points(mf.Qpts(), mf.recv(), mf.qp_to_ibz(), head_qpts);

        // A full-BZ view has only the identity: its point group is that of the parent
        if (div_treatment.find("closed") != std::string::npos and Qfit.shape(0) > 1)
          check_head_directions_closed(Qfit, mf.lattv(), mf.is_parent_unfold_view() ? *mf.parent_mf() : mf, div_treatment);

        return extrapolate_fit_points_q0(eps_inv_wq, Qfit, fit_col, mf.lattv(), div_treatment, is_lr);
      }

      /**
       * The treatment div_treatment applied to the fit points of head_fit_points. Called by extrapolate_eps_inv_q0.
       * @param eps_inv_wq - [INPUT] inverse dielectric function, shape [niw, ncols]
       * @param Qfit       - [INPUT] fit points, cartesian, (n, 3)
       * @param fit_col    - [INPUT] column of eps_inv_wq of every fit point
       */
      template<nda::ArrayOfRank<2> Array_axis_t, nda::ArrayOfRank<2> Array_latt_t>
      static auto extrapolate_fit_points_q0(const Array_axis_t &eps_inv_wq,
                                            nda::array<double, 2> const& Qfit,
                                            nda::array<long, 1> const& fit_col,
                                            Array_latt_t const& lattv,
                                            std::string div_treatment,
                                            bool is_lr=false)
      -> nda::array<ComplexType, 1> {

        bool two_dimension = (div_treatment.find("2d") != std::string::npos)? true : false;
        
        auto [niw, nqpts_ibz] = eps_inv_wq.shape();
        nda::array<ComplexType, 1> eps_inv_q0_w(niw);
        eps_inv_q0_w() = 0.0;

        // The "closed" token acts only in the polynomial fit of plain "gygi"
        utils::check(div_treatment.find("closed") == std::string::npos or
                       (div_treatment.find("gygi_extrplt") == std::string::npos and
                        div_treatment.find("gygi_average") == std::string::npos and
                        div_treatment.find("gygi_smallest_q") == std::string::npos),
                     "extrapolate_eps_inv_q0: the 'closed' suffix applies only to the polynomial fit 'gygi', got '{}'",
                     div_treatment);

        if (div_treatment.find("gygi_extrplt") != std::string::npos) {
          nda::array<ComplexType, 1> Q_abs(Qfit.shape(0));
          for (int iq = 0; iq < Qfit.shape(0); ++iq) {
            auto qpt = Qfit(iq, nda::range::all);
            Q_abs(iq) = ComplexType( std::sqrt( qpt(0)*qpt(0) + qpt(1)*qpt(1) + qpt(2)*qpt(2) ) );
          }
          // TODO Deprecated method. Should be removed in the future. 
          utils::check(nqpts_ibz > 1, "extrapolate_eps_inv_q0: nqpts_ibz <= 1 while div_treatment==gygi_extrplt");
          
          auto q_indices = filter_qpts(Qfit, 0.8, 1, two_dimension);
          nda::array<ComplexType, 1> Q_filtered(q_indices.size());
          nda::array<ComplexType, 2> eps_inv_filtered(niw, q_indices.size());
          
          for (size_t i = 0; i < q_indices.size(); ++i) {
            Q_filtered(i) = Q_abs( q_indices[i] );
            eps_inv_filtered(nda::range::all, i) = eps_inv_wq(nda::range::all, fit_col(q_indices[i]) );
          }

          if ( q_indices.empty() ) {
            // If no q-points passed the filter, fall back to the smallest-|q| point
            int smallest_idx = find_smallest_qabs(Qfit, false);
            eps_inv_q0_w = eps_inv_wq(nda::range::all, fit_col(smallest_idx));
          } else if ( q_indices.size() < 3) {
            // Choose the closest point to the gamma instead
            eps_inv_q0_w = eps_inv_wq(nda::range::all, fit_col(q_indices[0]));
          } else {
            if (two_dimension)
              app_log(3, "  Extrapolate head of the inverse of the dielectric function from {} q-points on the xy-plane", q_indices.size());
            else
              app_log(3, "  Extrapolate head of the inverse of the dielectric function from {} q-points", q_indices.size());
            
            for (int n = 0; n < niw; ++n) {
              eps_inv_q0_w(n) = extrapolate_to_q0(Q_filtered, eps_inv_filtered(n, nda::range::all), 2,
                                                  (n==0)? true : false);
            }
          }

        } else if (div_treatment.find("gygi_average") != std::string::npos) {

          // Average over all fit points with smallest |q + G|
          // (a set of n symmetry-equivalent points contributes its value n times)
          auto smallest_indices = find_smallest_qabs_indices(Qfit, false, false);
          eps_inv_q0_w = 0.0;
          for (int idx : smallest_indices) {
            eps_inv_q0_w += eps_inv_wq(nda::range::all, fit_col(idx));
          }
          eps_inv_q0_w /= smallest_indices.size();

        } else if (div_treatment.find("gygi_smallest_q") != std::string::npos or div_treatment == "ignore_g0") {

          // Approximate q=0 value using the q-point closest to the Gamma point
          // This is the old "gygi" method. 
          int smallest_idx = find_smallest_qabs(Qfit, false);
          eps_inv_q0_w = eps_inv_wq(nda::range::all, fit_col(smallest_idx));

        } else if (div_treatment.find("gygi") != std::string::npos) {

          app_log(4, "");
          app_log(4, "╔═══════════════════════════════════════════════════════════════════════════════════════════╗");
          app_log(4, "║ [ NOTE ]                                                                                  ║");
          app_log(4, "║ The 'gygi' treatment for the inverse dielectric function has been updated.                ║");
          app_log(4, "║ The new 'gygi' method extrapolates to q=0 using a polynomial fit of the closest q-points. ║");
          app_log(4, "║ This provides a more accurate estimate at q=0, important for treating finite-size effects.║");
          app_log(4, "║                                                                                           ║");
          app_log(4, "║ You can still access the previous 'gygi' treatment (uses smallest-|q| point) via          ║");
          app_log(4, "║ 'gygi_smallest_q'. However, this older method is less accurate and not recommended.       ║");
          app_log(4, "╚═══════════════════════════════════════════════════════════════════════════════════════════╝\n");

          // default to a rather large fit order which seems to result in better extrapolation. 
          // The actual polynomial order will be automatically reduced if not enough q-points are found along each direction.
          int fit_order = 10; 
          // User can specify a smaller fit order by appending "order_{N}" to div_treatment, e.g. "gygi_order_4" to use a 4th-order polynomial fit.
          const std::string order_prefix = "order_";
          auto fit_pos = div_treatment.find(order_prefix);
          if (fit_pos != std::string::npos) {
            try {
              fit_order = std::stoi(div_treatment.substr(fit_pos + order_prefix.size()));
            } catch (...) {
              // no numeric order suffix, keep default
            }
          }

          if (div_treatment.find("closed") != std::string::npos)
            app_log(3, "\n Polynomial extrapolate head of the inverse of the dielectric function as O(q^2) along the symmetry-closed set of directions.");
          else if (two_dimension)
            app_log(3, "\n Polynomial extrapolate head of the inverse of the dielectric function as O(q^2) along +/-b1, and +/-b2 directions."); 
          else
            app_log(3, "\n Polynomial extrapolate head of the inverse of the dielectric function as O(q^2) along +/-b1, +/-b2, and +/-b3 directions."); 
          app_log(4, "   - Maximum polynomial fit order: {}", fit_order);
          app_log(4, "   - Maximum number of q-points used for fit per direction: {}", fit_order+1);

          // "closed" token (e.g. "gygi_closed"): fit along the symmetry-closed direction set (see head_fit_directions)
          bool closed_directions = div_treatment.find("closed") != std::string::npos;
          if (closed_directions)
            app_log(3, "   - Fit directions: orbit of +/-b_i under the lattice and k-mesh holohedry (\"closed\")");

          eps_inv_q0_w = extrapolate_gygi_q0(eps_inv_wq, Qfit, lattv, fit_col, fit_order, two_dimension,
                                             closed_directions);

          if (div_treatment.find("metal") != std::string::npos) {
            app_log(3, "\n Enforcing the static limit of the inverse dielectric function to 0 for metallic systems{}.\n",
                    is_lr ? " (linear response: its derivative, 0)" : "");
            // GS: ε⁻¹(q=0, ω=0) − 1 = −1 (ε⁻¹ → 0 in a metal); LR: the derivative of that constant, 0
            eps_inv_q0_w(0) = is_lr ? 0.0 : -1.0;
          }

        } else {

          utils::check(false, "extrapolate_eps_inv_q0: unrecognized div_treatment method: {}", div_treatment);

        }

        return eps_inv_q0_w;
      }

      /**
       * Extrapolate the head of the inverse dielectric function to q=0 as a polynomial in |q|^2 along each
       * fit direction (the signed crystal axes +b1, -b1, +b2, -b2, (+b3, -b3), or their symmetry-closed orbit,
       * see head_fit_directions), and average the extrapolated values over the directions
       * that have at least one q-point. Called by extrapolate_eps_inv_q0 for the "gygi" treatment.
       * @param eps_inv_wq - [INPUT] inverse dielectric function, shape [niw, ncols]
       * @param Qpts       - [INPUT] q-points in which the directions are searched, cartesian, shape [nq, 3]: the points of
       *                     head_fit_points, over the full BZ also when eps_inv_wq holds only the IBZ.
       * @param lattv      - [INPUT] lattice vectors (shape: [3, 3])
       * @param q_to_col   - [INPUT] column of eps_inv_wq that holds the value at Qpts(iq), shape [nq]
       * @param fit_order  - [INPUT] maximum polynomial order, reduced to (number of points - 1) in each direction
       * @param two_dim    - [INPUT] skip the directions with a b3 component
       * @param closed_directions - [INPUT] use the symmetry-closed direction set (default: the signed axes)
       * @return head at q=0, shape [niw]
       */
      template<nda::ArrayOfRank<2> Array_eps_t, nda::ArrayOfRank<2> Array_q_t, nda::ArrayOfRank<2> Array_latt_t,
               nda::ArrayOfRank<1> Array_map_t>
      static auto extrapolate_gygi_q0(const Array_eps_t &eps_inv_wq, const Array_q_t &Qpts,
                                      const Array_latt_t &lattv, const Array_map_t &q_to_col,
                                      int fit_order, bool two_dim, bool closed_directions=false)
      -> nda::array<ComplexType, 1> {

        long niw = eps_inv_wq.shape(0);
        nda::array<ComplexType, 1> eps_inv_q0_w(niw);
        eps_inv_q0_w() = 0.0;

        // 1. Fit directions and the points closest to the origin along each
        auto directions = head_fit_directions(Qpts, lattv, closed_directions);
        auto closest_indices = find_n_closest_per_direction(Qpts, lattv, fit_order+1, directions);

        int dim = 0;
        for (size_t dir = 0; dir < directions.size(); ++dir) {

          if (two_dim and directions[dir][2] != 0) continue; // skip b3 directions for 2D materials

          nda::array<ComplexType, 1> Q_filtered(closest_indices[dir].size());
          nda::array<ComplexType, 2> eps_inv_filtered(niw, closest_indices[dir].size());

          for (size_t i = 0; i < closest_indices[dir].size(); ++i) {
            int iq = closest_indices[dir][i];
            Q_filtered(i) = ComplexType( Qpts(iq,0)*Qpts(iq,0) + Qpts(iq,1)*Qpts(iq,1) + Qpts(iq,2)*Qpts(iq,2) );
            eps_inv_filtered(nda::range::all, i) = eps_inv_wq(nda::range::all, q_to_col(iq) );
          }

          if (closest_indices[dir].size() == 0) {
            continue; // no point found along this direction, skip extrapolation
          }

          app_log(3, "\n  Found {} points along the ({},{},{}) direction for extrapolation.", closest_indices[dir].size(),
                  directions[dir][0], directions[dir][1], directions[dir][2]);

          // 2. Value at q=0 of the polynomial in |q|^2, summed over the directions
          for (int n = 0; n < niw; ++n) {
            eps_inv_q0_w(n) += extrapolate_to_q0(
              Q_filtered, eps_inv_filtered(n, nda::range::all),
              closest_indices[dir].size()-1, (n==0)? true : false
            );
          }

          dim += 1;
        }

        utils::check(dim > 0, "extrapolate_eps_inv_q0: no valid q-point found for extrapolation in any direction");
        eps_inv_q0_w /= static_cast<double>(dim); // average over the number of dimensions extrapolated
        return eps_inv_q0_w;
      }

      /**
       * Estimate the inverse of symmetric dielectric function in plane-wave basis at G=G'=0
       * on the imaginary-time axis
       * @tparam extrapolate - perform extrapolation or not
       * @param dW_wqPQ - [INPUT] screened interaction in the THC auxiliary basis on
       *                          the imaginary-time or Matsubara frequency axis.
       * @param thc - [INPUT] THC-ERI
       * @param mf - [INPUT] mean-field object
       * @param is_lr - [INPUT] dW_tqPQ is a linear response ΔW (see extrapolate_eps_inv_q0)
       * @param selection - [INPUT] if not null, dW_tqPQ holds the selected block pairs of the unordered pair orbits only (see eval_eps_inv_q)
       * @return - inverse of symmetric dielectric function at finite q and q = 0
       */
      template<nda::MemoryArrayOfRank<4> Array_w_t, THC_ERI thc_t, typename communicator_t>
      static auto eps_inv_head_t(memory::darray_t<Array_w_t, communicator_t> &dW_tqPQ, thc_t &thc,
                                 mf::MF &mf, const imag_axes_ft::IAFT *ft,
                                 std::string div_treatment="gygi", bool is_lr=false,
                                 lr_field_stars const* stars=nullptr, bool vector=false,
                                 pair_orbit_selection_t const* selection=nullptr)
      -> std::tuple<nda::array<ComplexType, 2>, nda::array<ComplexType, 1> > {

        // Compute the head (i.e. G=G'=0 component) of the inverse dielectric function at finite q
        auto eps_inv_t = eval_eps_inv_q(dW_tqPQ, thc, mf, stars, vector, selection);
        auto [nts, nqpts_ibz] = eps_inv_t.shape();

        if (thc.MF()->nqpts_ibz() == 1 and div_treatment != "ignore_g0") {
          app_log(2, "eps_inv_head_t: nqpts_ibz == 1 while div_treatment != ignore. "
                     "CoQui will take div_treatment = ignore_g0 anyway!");
          div_treatment = "ignore_g0";
        }

        // Convert to Matsubara frequency axis for extrapolation
        long nw = (ft->nw_b()%2==0)? ft->nw_b()/2 : ft->nw_b()/2 + 1;
        nda::array<ComplexType, 2> eps_inv_w(nw, nqpts_ibz);
        ft->tau_to_w_PHsym(eps_inv_t, eps_inv_w);

        // Perform q=0 extrapolation on frequency domain data
        nda::array<ComplexType, 1> eps_inv_q0_w = 
          extrapolate_eps_inv_q0(eps_inv_w, mf, thc.head_qpts(), div_treatment, is_lr);

        // Convert result back to time domain
        nda::array<ComplexType, 1> eps_inv_q0_t(nts);
        auto eps_inv_q0_w_2D = nda::reshape(eps_inv_q0_w, std::array<long,2>{nw, 1});
        auto eps_inv_q0_t_2D = nda::reshape(eps_inv_q0_t, std::array<long,2>{nts,1});
        ft->w_to_tau_PHsym(eps_inv_q0_w_2D, eps_inv_q0_t_2D);

        return std::make_tuple(std::move(eps_inv_t), std::move(eps_inv_q0_t));
      }

      /**
       * Estimate the inverse of symmetric dielectric function in plane-wave basis at G=G'=0
       * on the Matsubara frequency axis
       * @tparam extrapolate - perform extrapolation or not
       * @param dW_wqPQ - [INPUT] screened interaction in the THC auxiliary basis on
       *                          the imaginary-time or Matsubara frequency axis.
       * @param thc - [INPUT] THC-ERI
       * @param mf - [INPUT] mean-field object
       * @return - inverse of symmetric dielectric function at finite q and q = 0
       */
      template<nda::MemoryArrayOfRank<4> Array_w_t, THC_ERI thc_t, typename communicator_t>
      static auto eps_inv_head_w(memory::darray_t<Array_w_t, communicator_t> &dW_wqPQ, thc_t &thc,
                                 mf::MF &mf, std::string div_treatment="gygi")
      -> std::tuple<nda::array<ComplexType, 2>, nda::array<ComplexType, 1> > {

        // Compute the head (i.e. G=G'=0 component) of the inverse dielectric function at finite q
        auto eps_inv_w = eval_eps_inv_q(dW_wqPQ, thc, mf);

        if (thc.MF()->nqpts_ibz() == 1 and div_treatment != "ignore_g0") {
          app_log(2, "eps_inv_head_w: nqpts_ibz == 1 while div_treatment != ignore. "
                     "CoQui will take div_treatment = ignore_g0 anyway!");
          div_treatment = "ignore_g0";
        }

        // Perform q=0 extrapolation on frequency domain data
        nda::array<ComplexType, 1> eps_inv_q0_w = 
          extrapolate_eps_inv_q0(eps_inv_w, mf, thc.head_qpts(), div_treatment);

        return std::make_tuple(std::move(eps_inv_w), std::move(eps_inv_q0_w));
      }

      /**
       * Extract the head (G=G'=0 component) of the inverse symmetric dielectric function at finite q
       * 
       * Computes \epsilon^{q,-1}_{G=0,G'=0} - 1 from the screened interaction W(x,q,P,Q) in the THC product basis.
       * Works for W on both imaginary-time and Matsubara frequency axes.
       * 
       * @param dW_xqPQ    - [INPUT] screened interaction in the THC product basis
       *                             with shape [nx, nqpts_ibz, NP, NQ], where x is the axis index
       *                             (x can be time τ or Matsubara frequency iω)
       * @param thc        - [INPUT] THC-ERI instance
       * @param mf         - [INPUT] mean-field instance
       * @param selection  - [INPUT] if not null, dW_xqPQ is Hermitian in (P, Q) and holds the selected block pairs of the unordered pair
       *                             orbits only (the rest of the tile is zero). The head sum_PQ chi_P W_PQ conj(chi_Q) of a Hermitian W
       *                             is real, and the unselected block pairs add the conjugate of the selected ones, so
       *                             head = 2 Re(sum over the tile) - Re(sum over the diagonal blocks), the diagonal blocks being
       *                             stored whole (weights 1 for the selected off-diagonal block pairs, 1/2 for the diagonal blocks).
       * @return - head of inverse dielectric function with shape [nx, nqpts_ibz],
       *           indexed as eps_inv_x(x_idx, q_idx)
       */
      template<nda::MemoryArrayOfRank<4> Array_w_t, THC_ERI thc_t, typename communicator_t>
      static auto eval_eps_inv_q(memory::darray_t<Array_w_t, communicator_t> &dW_xqPQ,
                                 thc_t &thc, mf::MF &mf, lr_field_stars const* stars=nullptr, bool vector=false,
                                 pair_orbit_selection_t const* selection = nullptr) {
        auto [nx_loc, nq_loc, NP_loc, NQ_loc] = dW_xqPQ.local_shape();
        auto x_rng = dW_xqPQ.local_range(0);
        auto P_rng = dW_xqPQ.local_range(2);
        auto Q_rng = dW_xqPQ.local_range(3);
        auto [nx, nqpts_ibz, NP, NQ] = dW_xqPQ.global_shape();

        if (stars) nqpts_ibz = stars->q.rep.size();
        nda::array<ComplexType, 2> eps_inv_x(nx, nqpts_ibz);
        eps_inv_x() = 0.0;
        nda::array<ComplexType, 1> Chi_bar_Q_conj(NQ_loc);
        nda::array<ComplexType, 1> buffer_P(NP_loc);
        const double fpi = 4.0*3.14159265358979323846;
        auto Chi_bar_qu = thc.basis_bar_head();
        auto head_qpts = thc.head_qpts();   // |v|^2 of the plane wave of the head
        auto Wloc = dW_xqPQ.local();
        std::vector<std::array<long, 4>> diag_blocks;   // diagonal blocks (o, o) of the tile, with the unordered pair orbits
        if (selection) diag_blocks = selection->local_diagonal_blocks(P_rng.first(), NP_loc, Q_rng.first(), NQ_loc);
        // On the compact field layout, rotate each physical q's two
        // contraction vectors instead of expanding the Np × Np matrix.
        nda::array<ComplexType,1> rotated(stars ? NP : 0);
        for (long iq = 0; iq < (stars ? nqpts_ibz : nq_loc); ++iq) {
          long q = stars ? iq : dW_xqPQ.origin()[1] + iq;
          long slot = stars ? stars->q.slot[q] : iq;
          double q_abs2 = utils::abs2_3d(head_qpts(q, nda::range::all));

          double factor = (q_abs2 / fpi) * mf.volume();
          auto contract = [&](auto const& chi) {
            Chi_bar_Q_conj = nda::conj(chi(Q_rng));
            for (auto [ix, x_idx] : itertools::enumerate(x_rng)) {
              math::detail::gemv_guarded(Wloc(ix, slot, nda::ellipsis{}), Chi_bar_Q_conj, buffer_P);
              ComplexType head = nda::blas::dot(chi(P_rng), buffer_P);
              if (selection) {
                // Unordered pair orbits: 2 Re(selected off-diagonal + whole diagonal blocks) - Re(whole diagonal blocks)
                ComplexType diag = 0.0;
                for (auto [p0, nP, q0, nQ] : diag_blocks)
                  for (long a = 0; a < nP; ++a)
                    for (long c = 0; c < nQ; ++c) diag += chi(P_rng.first() + p0 + a) * Wloc(ix, slot, p0 + a, q0 + c) * Chi_bar_Q_conj(q0 + c);
                head = 2.0 * head.real() - diag.real();
              }
              eps_inv_x(x_idx, q) += factor * head;
            }
          };
          if (stars) {
            if (vector) factor *= stars->q.sign[q];
            for (long p = 0; p < NP; ++p) {
              auto v = Chi_bar_qu(q,p)*stars->piv.q_phase(q,p);
              rotated(stars->piv.q_perm(q,p)) = stars->q.anti[q] ? std::conj(v) : v;
            }
            contract(rotated);
          } else contract(Chi_bar_qu(q,nda::range::all));
        }
        dW_xqPQ.communicator()->all_reduce_in_place_n(eps_inv_x.data(), eps_inv_x.size(), std::plus<>{});

        return eps_inv_x;
      }

      /**
       * Evaluate the head of a matrix, M_{G=0,G'=0}(t,q), for an arbitrary tensor, M(t,q,P,Q), in the thc product basis. 
       * @param dM_tqPQ - [INPUT] input tensor in the thc product basis
       * @param thc - [INPUT] thc-eri instance
       * @param mf - [INPUT] mean-field instance
       * @param bar_basis - [INPUT] bool (default = false). If true, use the "bar" basis, otherwise use the direct basis.
       * @return
       */
      template<nda::MemoryArrayOfRank<4> Array_w_t, THC_ERI thc_t, typename communicator_t>
      static auto head_from_prod_basis(memory::darray_t<Array_w_t, communicator_t> &dM_tqPQ,
                                 thc_t &thc, bool bar_basis = false) {
        auto [nt_loc, nq_loc, NP_loc, NQ_loc] = dM_tqPQ.local_shape();
        auto t_rng = dM_tqPQ.local_range(0);
        auto qpt_rng = dM_tqPQ.local_range(1);
        auto P_rng = dM_tqPQ.local_range(2);
        auto Q_rng = dM_tqPQ.local_range(3);
        auto [nts, nqpts_ibz, NP, NQ] = dM_tqPQ.global_shape();

        nda::array<ComplexType, 2> m_t(nts, nqpts_ibz);
        nda::array<ComplexType, 1> buffer_P(NP_loc);
        auto Mloc = dM_tqPQ.local();
        if(bar_basis) {
          // M(t,q) = sum_PQ B_bar(q,P) * M(t,q,P,Q) conj(B_bar(q,Q))
          auto Chi_bar_qu = thc.basis_bar_head();
          nda::array<ComplexType, 1> Chi_bar_Q_conj(NQ_loc);
          for (auto [iq, q] : itertools::enumerate(qpt_rng)) {
            Chi_bar_Q_conj = nda::conj(Chi_bar_qu(q, Q_rng));
            for (auto [it, t] : itertools::enumerate(t_rng)) {
              math::detail::gemv_guarded(Mloc(it, iq, nda::ellipsis{}), Chi_bar_Q_conj, buffer_P);
              m_t(t, q) += nda::blas::dot(Chi_bar_qu(q, P_rng), buffer_P);
            }
          }
        } else {
          // M(t,q) = sum_PQ conj(B(q,P)) * M(t,q,P,Q) B(q,Q)
          auto Chi_qu = thc.basis_head();
          for (auto [iq, q] : itertools::enumerate(qpt_rng)) {
            for (auto [it, t] : itertools::enumerate(t_rng)) {
              math::detail::gemv_guarded(Mloc(it, iq, nda::ellipsis{}), Chi_qu(q, Q_rng), buffer_P);
              m_t(t, q) += nda::blas::dotc(Chi_qu(q, P_rng), buffer_P);
            }
          }
        }
        dM_tqPQ.communicator()->all_reduce_in_place_n(m_t.data(), m_t.size(), std::plus<>{});

        return m_t;
      }

      /**
       * Crystal coordinates c of cartesian q-points, q = sum_j c_j b_j  (c = lattv . q / 2 pi).
       * @param Qpts  - [INPUT] cartesian q-points (shape: [nqpts, 3])
       * @param lattv - [INPUT] lattice vectors (shape: [3, 3])
       */
      template<nda::ArrayOfRank<2> Array_2D_t, nda::ArrayOfRank<2> Array_2D_latt_t>
      static nda::array<double, 2> crystal_coordinates(Array_2D_t &&Qpts, Array_2D_latt_t &&lattv) {
        nda::array<double, 2> Qpts_crys(Qpts.shape(0), 3);
        for (int iq = 0; iq < Qpts.shape(0); ++iq) {
          double tpiinv = 1.0 / (2.0 * 3.14159265358979);
          nda::blas::gemv(tpiinv, lattv, Qpts(iq,nda::range::all), 0.0, Qpts_crys(iq,nda::range::all));
        }
        return Qpts_crys;
      }

      /**
       * Signed crystal directions n (primitive integer vectors) along which the head is fitted to q=0.
       * closed=false: the six signed axes +b1, -b1, +b2, -b2, +b3, -b3 (the original fit).
       * closed=true: the orbit of these axes under the integer matrices M (entries -2..2) that are isometries of the
       * reciprocal lattice, M^T g M = g with g_ab = b_a . b_b, and map the q mesh onto itself, M_ab N_a / N_b integer
       * (N_a = mesh divisions along b_a, read off the crystal coordinates of Qpts). Where the axes are already invariant
       * (simple cubic, tetragonal, orthorhombic) the set is unchanged; face-centered cubic adds +-(1,1,1), body-centered
       * cubic gives the 12 <110> directions, hexagonal adds +-(1,-1,0) when b1, b2 are at 60 degrees (QE ibrav 4). Averaging the extrapolated head over a
       * closed set makes it invariant under the point group of the lattice, as the head of a perturbed
       * response (a T2 field or Gamma phonon) must be.
       * Called by extrapolate_gygi_q0; needs the full-BZ q list.
       * @param Qpts   - [INPUT] cartesian q-points (shape: [nqpts, 3])
       * @param lattv  - [INPUT] lattice vectors (shape: [3, 3])
       * @param closed - [INPUT] closed orbit instead of the six axes
       */
      template<nda::ArrayOfRank<2> Array_2D_t, nda::ArrayOfRank<2> Array_2D_latt_t>
      static std::vector<std::array<int, 3>> head_fit_directions(Array_2D_t &&Qpts, Array_2D_latt_t &&lattv,
                                                                  bool closed) {
        std::vector<std::array<int, 3>> axes;
        for (int a = 0; a < 3; ++a)
          for (int sgn : {1, -1}) {
            std::array<int, 3> n = {0, 0, 0};
            n[a] = sgn;
            axes.push_back(n);
          }
        if (not closed or Qpts.shape(0) == 1) return axes;

        // 1. Reciprocal metric g_ab = b_a . b_b, b_a = 2 pi (a_b x a_c) / V
        double b[3][3], vol;
        auto a_row = [&](int i, int d) { return lattv(i, d); };
        auto cross = [&](int i, int j, int d) {
          int d1 = (d + 1) % 3, d2 = (d + 2) % 3;
          return a_row(i, d1) * a_row(j, d2) - a_row(i, d2) * a_row(j, d1);
        };
        vol = 0.0;
        for (int d = 0; d < 3; ++d) vol += a_row(0, d) * cross(1, 2, d);
        for (int i = 0; i < 3; ++i)
          for (int d = 0; d < 3; ++d)
            b[i][d] = 2.0 * 3.14159265358979 * cross((i + 1) % 3, (i + 2) % 3, d) / vol;
        double g[3][3], gmax = 0.0;
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j) {
            g[i][j] = b[i][0]*b[j][0] + b[i][1]*b[j][1] + b[i][2]*b[j][2];
            gmax = std::max(gmax, std::abs(g[i][j]));
          }

        // 2. Mesh divisions N_a: smallest N such that N c_a is an integer for every q
        auto Qpts_crys = crystal_coordinates(Qpts, lattv);
        int N[3];
        for (int a = 0; a < 3; ++a) {
          N[a] = 1;
          for (int n = 1; n <= 256; ++n) {
            bool ok = true;
            for (int iq = 0; iq < Qpts_crys.shape(0) and ok; ++iq)
              ok = std::abs(n * Qpts_crys(iq, a) - std::round(n * Qpts_crys(iq, a))) < 1e-6;
            if (ok) { N[a] = n; break; }
          }
        }

        // 3. Orbit {M n} of the axes under the isometries M, M^T g M = g, that keep the mesh: (M c)_a = sum_b M_ab c_b is
        //    a mesh coordinate for every mesh point c iff M_ab N_a / N_b is an integer. The entries of M run over -2..2:
        //    cubic operations in the basis of a non-primitive looking cell, e.g. a1 = a (1,0,0), a2 = a (-1/2,1/2,0),
        //    a3 = a (-1/2,0,1/2), reach 2.
        // columns j of M: integer vectors v with v^T g v = g_jj
        std::array<std::vector<std::array<int, 3>>, 3> columns;
        for (int code = 0; code < 125; ++code) {
          std::array<int, 3> v = {code % 5 - 2, (code / 5) % 5 - 2, code / 25 - 2};
          double vgv = 0.0;
          for (int k = 0; k < 3; ++k)
            for (int l = 0; l < 3; ++l) vgv += v[k] * g[k][l] * v[l];
          for (int j = 0; j < 3; ++j)
            if (std::abs(vgv - g[j][j]) <= 1e-5 * gmax and (v[0] * N[0]) % N[j] == 0 and (v[1] * N[1]) % N[j] == 0 and
                (v[2] * N[2]) % N[j] == 0)
              columns[j].push_back(v);
        }
        auto dot = [&](std::array<int, 3> const& u, std::array<int, 3> const& v) {
          double s = 0.0;
          for (int k = 0; k < 3; ++k)
            for (int l = 0; l < 3; ++l) s += u[k] * g[k][l] * v[l];
          return s;
        };
        std::set<std::array<int, 3>> orbit;
        for (auto const& c0 : columns[0])
          for (auto const& c1 : columns[1]) {
            if (std::abs(dot(c0, c1) - g[0][1]) > 1e-5 * gmax) continue;
            for (auto const& c2 : columns[2]) {
              if (std::abs(dot(c0, c2) - g[0][2]) > 1e-5 * gmax or std::abs(dot(c1, c2) - g[1][2]) > 1e-5 * gmax) continue;
              for (auto &n : axes) {
                std::array<int, 3> Mn = {0, 0, 0};
                for (int i = 0; i < 3; ++i) Mn[i] = c0[i] * n[0] + c1[i] * n[1] + c2[i] * n[2];
                orbit.insert(Mn);
              }
            }
          }
        return std::vector<std::array<int, 3>>(orbit.begin(), orbit.end());
      }

      /**
       * Find up to n closest points to origin along each signed crystal direction (default: the axes
       * +-b1, +-b2, +-b3). The points on the direction n are those with crystal coordinates t n, t > 0.
       * Qpts are cartesian vectors; their crystal coordinates can lie outside (-0.5, 0.5]. The list of head_fit_points
       * holds both images of a zone-boundary point, so it is in the list of n and of -n.
       * @param Qpts       - [INPUT] array of q-points (shape: [nqpts, 3])
       * @param lattv      - [INPUT] lattice vectors (shape: [3, 3])
       * @param n          - [INPUT] number of closest points (at maximum) to return per direction
       * @param directions - [INPUT] signed integer crystal directions (see head_fit_directions)
       * @param tolerance  - [INPUT] threshold to consider a coordinate as zero (default: 1e-10)
       * @return for each direction (in the order of directions) the indices of its closest points
       */
      template<nda::ArrayOfRank<2> Array_2D_t, nda::ArrayOfRank<2> Array_2D_latt_t>
      static std::vector<std::vector<int>> find_n_closest_per_direction(
        Array_2D_t &&Qpts, Array_2D_latt_t &&lattv, int n,
        std::vector<std::array<int, 3>> const& directions = {{1,0,0}, {-1,0,0}, {0,1,0}, {0,-1,0}, {0,0,1}, {0,0,-1}},
        double tolerance=1e-10) {

        utils::check(n > 0, "g0_div_utils.hpp::find_n_closest_per_direction: n must be positive");

        if (Qpts.shape(0) == 1) return std::vector<std::vector<int>>(directions.size(), std::vector<int>{0});

        // Convert to crystal coordinates using the lattice vectors
        auto Qpts_crys = crystal_coordinates(Qpts, lattv);

        std::vector<std::vector<int>> result_indices(directions.size());

        for (size_t idir = 0; idir < directions.size(); ++idir) {
          auto const& dvec = directions[idir];
          double nn = dvec[0]*dvec[0] + dvec[1]*dvec[1] + dvec[2]*dvec[2];
          std::vector<std::pair<double, int>> coord_idx_pairs;

          for (int i = 0; i < Qpts_crys.shape(0); ++i) {
            // t: the coordinate along n; the point is on the line if c = t n
            double t = (Qpts_crys(i, 0)*dvec[0] + Qpts_crys(i, 1)*dvec[1] + Qpts_crys(i, 2)*dvec[2]) / nn;
            bool on_line = true;
            for (int d = 0; d < 3; ++d)
              if (std::abs(Qpts_crys(i, d) - t * dvec[d]) > tolerance) on_line = false;
            if (not on_line) continue;

            if (t > tolerance) coord_idx_pairs.push_back({t, i});
          }

          std::sort(coord_idx_pairs.begin(), coord_idx_pairs.end());
          int count = std::min(n, static_cast<int>(coord_idx_pairs.size()));
          for (int j = 0; j < count; ++j) result_indices[idir].push_back(coord_idx_pairs[j].second);
        }

        return result_indices;
      }

      /**
       * Whether the set of signed crystal directions n is invariant under the cartesian operations R_cart and inversion:
       * R v and -v must be in the set for every v = sum_a n_a b_a, b_a = 2 pi (row a of the inverse transpose of lattv).
       * head_fit_directions builds its set from the lattice and the mesh alone, with bounded matrix entries, so it can
       * miss operations of the crystal; a head averaged over such a set is not invariant. Called by
       * check_head_directions_closed.
       * @param directions - [INPUT] crystal directions, as head_fit_directions returns them
       * @param lattv      - [INPUT] lattice vectors (shape: [3, 3])
       * @param R_cart     - [INPUT] cartesian operations (shape: [nsym, 3, 3])
       */
      template<nda::ArrayOfRank<2> Array_2D_latt_t, nda::ArrayOfRank<3> Array_3D_t>
      static bool head_directions_closed(std::vector<std::array<int, 3>> const& directions, Array_2D_latt_t &&lattv,
                                         Array_3D_t &&R_cart) {
        std::set<std::array<int, 3>> set(directions.begin(), directions.end());
        // 1. v_cart = sum_a n_a b_a and its crystal coordinates n_a = a_a . v / (2 pi), b_a . a_b = 2 pi delta_ab
        nda::matrix<double> A(3, 3);
        for (int a = 0; a < 3; ++a)
          for (int d = 0; d < 3; ++d) A(a, d) = lattv(a, d);
        nda::matrix<double> B = A;
        nda::inverse3_in_place(B); // column a of A^-1 = b_a / 2 pi
        for (auto const& n : directions) {
          // 2. -n is in the set
          if (set.count({-n[0], -n[1], -n[2]}) == 0) return false;
          double v[3];
          for (int d = 0; d < 3; ++d) v[d] = B(d, 0) * n[0] + B(d, 1) * n[1] + B(d, 2) * n[2];
          for (long s = 0; s < R_cart.shape(0); ++s) {
            // 3. m = A R v is an integer vector of the set
            std::array<int, 3> m;
            for (int a = 0; a < 3; ++a) {
              double x = 0.0;
              for (int d = 0; d < 3; ++d)
                for (int e = 0; e < 3; ++e) x += A(a, d) * R_cart(s, d, e) * v[e];
              m[a] = static_cast<int>(std::llround(x));
              if (std::abs(x - m[a]) > 1e-6) return false;
            }
            if (set.count(m) == 0) return false;
          }
        }
        return true;
      }

      /**
       * Aborts unless the closed direction set of the head fit on Qpts is invariant under the point group of symmetric_mf.
       * Called by extrapolate_eps_inv_q0 for the '_closed' treatments, and by run_lr_efield before it uses the rotated head of
       * one field direction for the others (field_ibz).
       * @param Qpts          - [INPUT] cartesian q-points of the fit (shape: [nqpts, 3])
       * @param lattv         - [INPUT] lattice vectors (shape: [3, 3])
       * @param symmetric_mf  - [INPUT] mean field with the point group of the crystal
       * @param div_treatment - [INPUT] named in the message
       */
      static void check_head_directions_closed(nda::ArrayOfRank<2> auto const& Qpts, nda::ArrayOfRank<2> auto const& lattv,
                                               mf::MF const& symmetric_mf, std::string const& div_treatment) {
        utils::check(head_directions_closed(head_fit_directions(Qpts, lattv, true), lattv,
                                            mf::parent_symmetry_from_mf(symmetric_mf).R_cart),
                     "div_treatment '{}': the fit directions of the q -> 0 head are not closed under the point group of the mean "
                     "field (operations with matrix entries beyond +-2 in this cell basis, or lattice vectors given with fewer than "
                     "6 digits); use a reduced cell or a more precise lattice (or response_div_treatment = 'ignore_g0' for the head "
                     "of a response).", div_treatment);
      }

      template<nda::ArrayOfRank<2> Array_q_t>
      static int find_smallest_qabs(Array_q_t &&Qpts, bool two_dim=false) {
        if (Qpts.shape(0) == 1) return 0;

        double min = -1;
        int idx = -1;
        for (int i=0; i<Qpts.shape(0); ++i) {
          auto qpt = Qpts(i,nda::range::all);
          double norm = std::sqrt( qpt(0)*qpt(0) + qpt(1)*qpt(1) + qpt(2)*qpt(2) );
          if (norm > 0.0 and min==-1 and (!two_dim or qpt(2)!=0.0)) {
            min = norm;
            idx = i;
          }
          else if (norm > 0.0 and norm<min and (!two_dim or qpt(2)==0.0)) {
            min = norm;
            idx = i;
          }
        }
        return idx;
      }

      /**
       * Find all indices of q-points with the smallest absolute value
       * Returns all q-points that share the same minimum |q| (accounting for symmetry)
       * @param Qpts - [INPUT] array of q-points (shape: [nqpts, 3])
       * @param two_dim - [INPUT] if true, only consider q-points with qpt(2)==0
       * @param include_gamma - [INPUT] if true, include gamma point (q=0)
       * @return vector of all indices with the minimum |q| value
       */
      template<nda::ArrayOfRank<2> Array_q_t>
      static std::vector<int> find_smallest_qabs_indices(Array_q_t &&Qpts, bool two_dim=false, 
                                                          bool include_gamma=false) {
        if (Qpts.shape(0) == 1) return {0};
        
        double min_norm = -1.0;
        constexpr double tolerance = 1e-10;
        
        // First pass: find the minimum norm
        for (int i=0; i<Qpts.shape(0); ++i) {
          auto qpt = Qpts(i,nda::range::all);
          double norm = std::sqrt( qpt(0)*qpt(0) + qpt(1)*qpt(1) + qpt(2)*qpt(2) );
          
          // Skip gamma point if not requested
          if (!include_gamma && norm < tolerance) continue;
          
          // For 2D, only consider points with qpt(2)==0
          if (two_dim && std::abs(qpt(2)) > tolerance) continue;
          
          if (min_norm < 0.0 || norm < min_norm) {
            min_norm = norm;
          }
        }
        
        // Second pass: collect all indices with the minimum norm
        std::vector<int> indices;
        for (int i=0; i<Qpts.shape(0); ++i) {
          auto qpt = Qpts(i,nda::range::all);
          double norm = std::sqrt( qpt(0)*qpt(0) + qpt(1)*qpt(1) + qpt(2)*qpt(2) );
          
          // Skip gamma point if not requested
          if (!include_gamma && norm < tolerance) continue;
          
          // For 2D, only consider points with qpt(2)==0
          if (two_dim && std::abs(qpt(2)) > tolerance) continue;
          
          if (std::abs(norm - min_norm) < tolerance) {
            indices.push_back(i);
          }
        }
        
        return indices;
      }

      template<nda::ArrayOfRank<1> Array_q_t, nda::ArrayOfRank<1> Array_eps_t>
      static auto extrapolate_to_q0(const Array_q_t &Qpts_abs2, const Array_eps_t &eps_inv_q, int fit_order,
                                    bool print=false) {

        long num_sample = Qpts_abs2.shape(0);
        if (num_sample == 1) {
          return eps_inv_q(0);
        }

        nda::matrix<ComplexType> A(num_sample, fit_order+1);
        for (int i = 0; i < num_sample; ++i) {
          A(i, 0) = 1.0;
          for (int j = 1; j <= fit_order; ++j) {
            A(i, j) = std::pow(Qpts_abs2(i), j);
          }
        }

        auto AT = nda::make_regular(nda::transpose(A));
        nda::array<ComplexType, 1> AT_b(fit_order+1);
        nda::blas::gemv(AT, eps_inv_q, AT_b);
        nda::matrix<ComplexType> ATA_inv(fit_order+1, fit_order+1);
        nda::blas::gemm(AT, A, ATA_inv);
        ATA_inv = nda::inverse(ATA_inv);

        nda::array<ComplexType, 1> x(fit_order+1);
        nda::blas::gemv(ATA_inv, AT_b, x);

        if (print) {
          for (size_t n=0; n<=fit_order; ++n)
            app_log(3, "    x({}) = {}", n, x(n));
          app_log(3, "");
        }

        return x(0);
      }

    }; // div_utils
  } // solvers
} // methods



#endif //COQUI_G0_DIV_UTILS_HPP
