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


#include "chkpt_utils.h"
#include "utilities/check.hpp"
#include "mean_field/symmetry/unfold_bz.h"
#include "mean_field/active_bands.hpp"
#include "numerics/imag_axes_ft/iaft_utils.hpp"
#include "utilities/h5_utils.hpp"

#include <chrono>
#include <filesystem>

namespace methods {
  namespace chkpt {

void write_iaft(h5::group grp, imag_axes_ft::IAFT const& ft) {
  auto iaft_grp = grp.create_group("imaginary_fourier_transform");
  std::string iaft_basis = imag_axes_ft::basis_enum_to_string(ft.basis());
  h5::h5_write(iaft_grp, "basis", iaft_basis);
  h5::h5_write(iaft_grp, "prec", ft.prec());
  h5::h5_write(iaft_grp, "eps", ft.eps());
  if (ft.basis() == imag_axes_ft::dlr_basis) h5::h5_write(iaft_grp, "dlr_nodes", ft.dlr_nodes());
  h5::h5_write(iaft_grp, "beta", ft.beta());
  h5::h5_write(iaft_grp, "wmax", ft.wmax());
  h5::h5_write(iaft_grp, "lambda", ft.lambda());
  auto tau_grp = iaft_grp.create_group("tau_mesh");
  nda::h5_write(tau_grp, "fermion", ft.tau_mesh(), false);
  nda::h5_write(tau_grp, "boson", ft.tau_mesh_b(), false);
  auto iwn_grp = iaft_grp.create_group("iwn_mesh");
  nda::h5_write(iwn_grp, "fermion", ft.wn_mesh(), false);
  nda::h5_write(iwn_grp, "boson", ft.wn_mesh_b(), false);
}

template<typename communicator_t>
void write_metadata(communicator_t &comm, const mf::MF &mf, const imag_axes_ft::IAFT &ft,
                     const sArray_t<Array_view_4D_t> &sH0_skij,
                     const sArray_t<Array_view_4D_t> &sS_skij,
                     std::string output) {
  if (comm.root()) {
    std::string filename = output + ".mbpt.h5";
    h5::file file(filename, 'w');
    h5::group grp(file);

    auto sys_grp = grp.create_group("system");
    h5::h5_write(sys_grp, "number_of_spins", mf.nspin());
    h5::h5_write(sys_grp, "number_of_kpoints", mf.nkpts());
    h5::h5_write(sys_grp, "number_of_kpoints_ibz", mf.nkpts_ibz());
    h5::h5_write(sys_grp, "number_of_orbitals", mf.nbnd());
    if (mf.has_padded_bands()) nda::h5_write(sys_grp, "nbnd_k", mf.nbnd_k(), false);
    h5::h5_write(sys_grp, "number_of_polarizations", mf.npol());
    h5::h5_write(sys_grp, "volume", mf.volume());
    h5::h5_write(sys_grp, "madelung", mf.madelung());
    nda::h5_write(sys_grp, "kp_grid", mf.kp_grid(), false);
    nda::h5_write(sys_grp, "kpoints", mf.kpts(), false);
    nda::h5_write(sys_grp, "kpoints_crys", mf.kpts_crystal(), false);
    nda::h5_write(sys_grp, "k_weight", mf.k_weight(), false);
    nda::h5_write(sys_grp, "k_trev", mf.kp_trev(), false);
    nda::h5_write(sys_grp, "kp_to_ibz", mf.kp_to_ibz(), false);
    nda::h5_write(sys_grp, "qpoints", mf.Qpts(), false);
    nda::h5_write(sys_grp, "qk_to_k2", mf.qk_to_k2(), false);
    nda::h5_write(sys_grp, "qminus", mf.qminus(), false);
    auto sH0_loc = sH0_skij.local();
    nda::h5_write(sys_grp, "H0_skij", sH0_loc, false);
    auto sSloc = sS_skij.local();
    nda::h5_write(sys_grp, "S_skij", sSloc, false);

    auto mf_grp = grp.create_group("mean_field");
    nda::h5_write(mf_grp, "eigvals", mf.eigval(), false);

    write_iaft(grp, ft);
  }
  comm.barrier();
}

template<typename communicator_t, typename X_t, typename Xt_t>
void dump_scf(communicator_t &comm, long iter,
              const X_t &Dm, const Xt_t &G,
              const X_t &F, const Xt_t &Sigma,
              double mu, std::string output,
              std::string input_grp, long input_iter,
              bool slim, const X_t *K) {
  if (comm.root()) {
    using clock_t = std::chrono::steady_clock;
    auto elapsed = [](clock_t::time_point a, clock_t::time_point b) {
      return std::chrono::duration<double>(b - a).count();
    };
    double t_open = 0, t_G = 0, t_Sigma = 0, t_small = 0, t_close = 0;
    // In a slim iteration, omit the frequency-dependent G and Sigma datasets.
    // The explicit metadata flag lets readers distinguish this from old files
    // where a missing Sigma dataset meant an exactly-zero Sigma (e.g. HF).
    auto Sigma_loc = Sigma.local();
    const char *sigma_note = slim ? " (skipped, slim iter)" : "";

    std::string filename = output + ".mbpt.h5";
    std::string iter_grp_name = "iter" + std::to_string(iter);
    auto t0 = clock_t::now();
    {
      h5::file file(filename, 'a');
      h5::group grp(file);
      auto scf_grp = (grp.has_subgroup("scf"))? grp.open_group("scf") : grp.create_group("scf");
      auto iter_grp = (scf_grp.has_subgroup(iter_grp_name) )?
          scf_grp.open_group(iter_grp_name) : scf_grp.create_group(iter_grp_name);

      if (input_iter==-1) input_iter = iter-1;

      h5::h5_write(scf_grp, "final_iter", iter);
      h5::h5_write(iter_grp, "greens_func_source", input_grp);
      h5::h5_write(iter_grp, "greens_func_iteration", input_iter);
      auto t1 = clock_t::now(); t_open = elapsed(t0, t1);

      if (!slim)
        nda::h5_write(iter_grp, "G_tskij", G.local(), false);
      auto t2 = clock_t::now(); t_G = elapsed(t1, t2);

      if (!slim)
        nda::h5_write(iter_grp, "Sigma_tskij", Sigma_loc, false);
      auto t3 = clock_t::now(); t_Sigma = elapsed(t2, t3);

      nda::h5_write(iter_grp, "F_skij", F.local(), false);
      // Opt-in exchange-only Fock K (F = J + K). Written only when requested so
      // the default checkpoint layout is unchanged.
      if (K) nda::h5_write(iter_grp, "K_skij", K->local(), false);
      nda::h5_write(iter_grp, "Dm_skij", Dm.local(), false);
      h5::h5_write(iter_grp, "mu", mu);
      h5::h5_write(iter_grp, "Sigma_not_stored", slim);
      auto t4 = clock_t::now(); t_small = elapsed(t3, t4);
    } // file flush + close (the ceph-bound cost happens here)
    t_close = elapsed(t0, clock_t::now()) - t_open - t_G - t_Sigma - t_small;

    app_log(2, "  dump_scf write breakdown (s): open/meta {:.3f}, G {:.3f}{}, Sigma {:.3f}{}, "
               "F+Dm {:.3f}, flush/close {:.3f}, total {:.3f}",
            t_open, t_G, slim ? " (skipped, slim iter)" : "",
            t_Sigma, sigma_note,
            t_small, t_close, t_open + t_G + t_Sigma + t_small + t_close);
  }
  comm.barrier();
}

template<typename communicator_t, typename X_4D_t, typename X_3D_t>
void dump_scf(communicator_t &comm, long iter,
              const X_4D_t &Dm_skij, const X_4D_t &Heff_skij,
              const X_4D_t &MO_skia, const X_3D_t &E_ska,
              double mu, std::string output) {
  if (comm.root()) {
    std::string filename = output + ".mbpt.h5";
    std::string iter_grp_name = "iter" + std::to_string(iter);
    h5::file file(filename, 'a');
    h5::group grp(file);
    auto scf_grp = (grp.has_subgroup("scf"))? grp.open_group("scf") : grp.create_group("scf");
    auto iter_grp = (scf_grp.has_subgroup(iter_grp_name) )?
                    scf_grp.open_group(iter_grp_name) : scf_grp.create_group(iter_grp_name);

    h5::h5_write(scf_grp, "final_iter", iter);
    nda::h5_write(iter_grp, "Dm_skij", Dm_skij.local(), false);
    nda::h5_write(iter_grp, "Heff_skij", Heff_skij.local(), false);
    nda::h5_write(iter_grp, "MO_skia", MO_skia.local(), false);
    nda::h5_write(iter_grp, "E_ska", E_ska.local(), false);
    h5::h5_write(iter_grp, "mu", mu);
  }
  comm.barrier();
}

void check_nbnd_k(mpi3::communicator &comm, const mf::MF &mf, std::string output) {
  // 1. root reads system/nbnd_k (empty: legacy all-active file) and broadcasts it
  long n_stored = 0;
  nda::array<int, 1> nbnd_k_stored;
  if (comm.root()) {
    h5::file file(output + ".mbpt.h5", 'r');
    nbnd_k_stored = mf::read_stored_nbnd_k(h5::group(file).open_group("system"));
    n_stored = nbnd_k_stored.extent(0);
  }
  comm.broadcast_n(&n_stored, 1, 0);
  if (!comm.root()) nbnd_k_stored = nda::array<int, 1>(n_stored);
  comm.broadcast_n(nbnd_k_stored.data(), n_stored, 0);
  // 2. same layout as the mean field in use
  mf::check_nbnd_k_compatible(nbnd_k_stored, mf.nbnd_k(), mf.nbnd(), output + ".mbpt.h5");
}

template<typename X_t, typename Xt_t>
long read_scf(mpi3::shared_communicator node_comm,
              X_t &F, Xt_t &Sigma, double &mu,
              std::string output, std::string h5_grp, long iter) {
  // 1. The node root reads F, mu and the iteration; Sigma is read below by all ranks of the node, each its own tau slab
  int sigma_stored = 0;   // 1: the iteration has Sigma_tskij
  if (node_comm.root()) {
    std::string filename = output + ".mbpt.h5";
    h5::file file(filename, 'r');

    auto scf_grp = h5::group(file).open_group(h5_grp);
    if (iter == -1) h5::h5_read(scf_grp, "final_iter", iter);

    auto iter_grp = scf_grp.open_group("iter"+std::to_string(iter));
    auto Sloc = Sigma.local();
    auto Floc = F.local();
    if (iter_grp.has_dataset("F_skij")) {
      // checkpoint from a dyson scf
      nda::h5_read(iter_grp, "F_skij", Floc);
      bool sigma_not_stored = false;
      if (iter_grp.has_dataset("Sigma_not_stored"))
        h5::h5_read(iter_grp, "Sigma_not_stored", sigma_not_stored);
      utils::check(!sigma_not_stored,
                   "read_scf: Sigma_tskij was intentionally omitted from {}/iter{}. "
                   "This slim intermediate iteration cannot be used for restart.",
                   h5_grp, iter);
      // A missing Sigma_tskij without the new flag means Sigma is exactly zero
      // (e.g. an old HF checkpoint).
      if (iter_grp.has_dataset("Sigma_tskij")) {
        sigma_stored = 1;
        // the slab reads below would accept a larger dataset: the shape is checked here (lengths: the five axes and re/im)
        auto lengths = h5::array_interface::get_dataset_info(iter_grp, "Sigma_tskij").lengths;
        auto shape = Sloc.shape();
        utils::check(lengths.size() >= shape.size() && std::equal(shape.begin(), shape.end(), lengths.begin()),
                     "read_scf: {}/iter{}/Sigma_tskij of {} does not have the shape of the self-energy of this run", h5_grp, iter, filename);
      } else
        Sloc() = 0.0;
    } else if (iter_grp.has_dataset("Heff_skij")) {
      // checkpoint from a qp scf
      auto sys_grp = h5::group(file).open_group("system");
      nda::array<ComplexType, 4> H0(F.shape());
      nda::h5_read(iter_grp, "Heff_skij", Floc);
      nda::h5_read(sys_grp, "H0_skij", H0);
      Floc -= H0;
      Sloc() = 0.0;
    } else {
      utils::check(false, "read_scf: fail to find a scf solution from {}", output+".mbpt.h5");
    }
    h5::h5_read(iter_grp, "mu", mu);
  }
  node_comm.broadcast_n(&iter, 1, 0);
  node_comm.broadcast_n(&mu, 1, 0);
  node_comm.broadcast_n(&sigma_stored, 1, 0);
  // 2. Sigma: every rank of the node reads its tau slab
  if (sigma_stored) {
    auto Sloc = Sigma.local();
    auto [t0, t1] = itertools::chunk_range(0, long(Sloc.extent(0)), long(node_comm.size()), long(node_comm.rank()));
    if (t1 > t0) {
      h5::file file(output + ".mbpt.h5", 'r');
      auto iter_grp = h5::group(file).open_group(h5_grp).open_group("iter" + std::to_string(iter));
      auto S_t = Sloc(nda::range(t0, t1), nda::ellipsis{});
      nda::h5_read(iter_grp, "Sigma_tskij", S_t,
                   std::tuple{nda::range(t0, t1), nda::range::all, nda::range::all, nda::range::all, nda::range::all});
    }
  }
  F.node_sync();
  Sigma.node_sync();
  return iter;
}

template<typename shared_array_t>
void read_H0(mpi3::shared_communicator node_comm, std::string output, shared_array_t &H0) {
  if (node_comm.root()) {
    std::string filename = output + ".mbpt.h5";
    h5::file file(filename, 'r');
    auto sys_grp = h5::group(file).open_group("system");

    auto H0_loc = H0.local();
    nda::h5_read(sys_grp, "H0_skij", H0_loc);
  }
  node_comm.barrier();
}

template<typename shared_array_t>
void read_ovlp(mpi3::shared_communicator node_comm, std::string output, shared_array_t &S) {
  if (node_comm.root()) {
    std::string filename = output + ".mbpt.h5";
    h5::file file(filename, 'r');
    auto sys_grp = h5::group(file).open_group("system");

    auto S_loc = S.local();
    nda::h5_read(sys_grp, "S_skij", S_loc);
  }
  node_comm.barrier();
}

template<typename shared_array_t>
void read_dm(mpi3::shared_communicator node_comm, std::string output, long iter, shared_array_t &Dm) {
  if (node_comm.root()) {
    std::string filename = output + ".mbpt.h5";
    h5::file file(filename, 'r');
    auto scf_grp = h5::group(file).open_group("scf");

    if (iter == -1) h5::h5_read(scf_grp, "final_iter", iter);

    utils::check(scf_grp.has_subgroup("iter"+std::to_string(iter)),
                 "read_dm: \"scf/iter{}\" h5 group does not exist.", iter);

    auto Dm_loc = Dm.local();
    auto iter_grp = scf_grp.open_group("iter"+std::to_string(iter));
    nda::h5_read(iter_grp, "Dm_skij", Dm_loc);
  }
  node_comm.barrier();
}

template<typename X_4D_t>
long read_qpscf(mpi3::shared_communicator node_comm,
                X_4D_t &Heff_skij, double &mu, std::string output) {
  long iter;
  if (node_comm.root()) {
    std::string filename = output + ".mbpt.h5";
    h5::file file(filename, 'r');

    auto scf_grp = h5::group(file).open_group("scf");
    h5::h5_read(scf_grp, "final_iter", iter);

    auto iter_grp = scf_grp.open_group("iter"+std::to_string(iter));
    auto Heffloc = Heff_skij.local();
    if (iter_grp.has_dataset("Heff_skij")) {
      // checkpoint from a qp scf
      nda::h5_read(iter_grp, "Heff_skij", Heffloc);
    } else if (iter_grp.has_dataset("F_skij")) {
      // checkpoint from a dyson scf
      nda::h5_read(iter_grp, "F_skij", Heffloc);
      nda::array<ComplexType, 4> H0(Heff_skij.shape());
      auto sys_grp = h5::group(file).open_group("system");
      nda::h5_read(sys_grp, "H0_skij", H0);
      Heffloc += H0;
      if (iter_grp.has_dataset("Sigma_tskij")) {
        app_warning("read_qpscf: Self-energy data is found in {} although qp-scf will omit this term. "
                    "Check if this is what you want!", output+".mbpt.h5");
      }
    } else {
      utils::check(false, "read_qpscf: fail to find a scf solution from {}", output+".mbpt.h5");
    }
    h5::h5_read(iter_grp, "mu", mu);
  }
  node_comm.broadcast_n(&iter, 1, 0);
  node_comm.broadcast_n(&mu, 1, 0);
  node_comm.barrier();
  return iter;
}

template<typename X_4D_t, typename X_3D_t>
void read_qp_MOs(mpi3::shared_communicator node_comm,
                 X_4D_t &sMO_skia, X_3D_t &sE_ska,
                 std::string output, std::string h5_grp, long iter) {
  sMO_skia.win().fence();
  sE_ska.win().fence();
  if (node_comm.root()) {
    std::string filename = output + ".mbpt.h5";
    h5::file file(filename, 'r');
    auto scf_grp = h5::group(file).open_group(h5_grp);
    if (iter == -1) h5::h5_read(scf_grp, "final_iter", iter);
    utils::check(scf_grp.has_subgroup("iter"+std::to_string(iter)),
                 "read_qp_MOs: \"{}/iter{}\" h5 group does not exist in {}.",
                 h5_grp, iter, filename);
    auto iter_grp = scf_grp.open_group("iter"+std::to_string(iter));
    utils::check(iter_grp.has_dataset("MO_skia") && iter_grp.has_dataset("E_ska"),
                 "read_qp_MOs: '{}/iter{}' has no MO_skia/E_ska datasets (not a qp "
                 "checkpoint). Re-run qpGW so the QP eigenbasis is persisted.",
                 h5_grp, iter);
    auto MO_loc = sMO_skia.local();
    auto E_loc = sE_ska.local();
    nda::h5_read(iter_grp, "MO_skia", MO_loc);
    nda::h5_read(iter_grp, "E_ska", E_loc);
  }
  sMO_skia.win().fence();
  sE_ska.win().fence();
  node_comm.barrier();
}

template<typename X_4D_t, typename X_3D_t>
void write_qpgw_results(std::string filename, long gw_iter,
                        const X_3D_t &E_ska,
                        const X_4D_t &MO_skia,
                        const X_4D_t &Vcorr_skij,
                        double mu) {
  app_log(2, "Writing QPGW results to \"scf/iter{}\"\n", gw_iter);
  if (Vcorr_skij.communicator()->root()) {
    auto E_loc = E_ska.local();
    auto MO_loc = MO_skia.local();
    auto Vcorr_loc = Vcorr_skij.local();
    h5::file file(filename, 'a');
    auto iter_grp = h5::group(file).open_group("scf/iter"+std::to_string(gw_iter));
    auto qp_grp = (iter_grp.has_subgroup("qp_approx"))?
                  iter_grp.open_group("qp_approx") : iter_grp.create_group("qp_approx");
    nda::h5_write(qp_grp, "E_ska", E_loc, false);
    nda::h5_write(qp_grp, "MO_skia", MO_loc, false);
    nda::h5_write(qp_grp, "Vcorr_skij", Vcorr_loc, false);
    h5::h5_write(qp_grp, "mu", mu);
  }
  Vcorr_skij.communicator()->barrier();
}

template<typename X_4D_t>
void read_qp_hamilt_components(X_4D_t &Vhf_skij,
                               X_4D_t &Vcorr_skij,
                               double &mu,
                               std::string filename,
                               long gw_iter) {
  h5::file file(filename, 'r');
  auto scf_grp = h5::group(file).open_group("scf/iter" + std::to_string(gw_iter));
  auto qp_grp = scf_grp.open_group("qp_approx");

  h5::read(qp_grp, "mu", mu);

  if (Vcorr_skij.node_comm()->root()) {
    auto Vhf_loc = Vhf_skij.local();
    auto Vcorr_loc = Vcorr_skij.local();

    nda::h5_read(scf_grp, "F_skij", Vhf_loc);
    if (qp_grp.has_dataset("Vcorr_skij"))
      nda::h5_read(qp_grp, "Vcorr_skij", Vcorr_loc);
    else {
      // CNY: backward compatibility... Will be removed in the near future
      nda::h5_read(qp_grp, "Vcorr_skab", Vcorr_loc);
    }
  }
  Vcorr_skij.communicator()->barrier();
}

void write_scf_status(mpi3::communicator &comm, std::string output, std::string status) {
  if (comm.root()) {
    std::string filename = output + ".mbpt.h5";
    h5::file file(filename, 'a');
    h5::group grp(file);
    auto scf_grp = (grp.has_subgroup("scf"))? grp.open_group("scf") : grp.create_group("scf");
    h5::h5_write(scf_grp, "scf_status", status);
  }
  comm.barrier();
}

std::string read_scf_status(std::string filename) {
  h5::file file(filename, 'r');
  h5::group grp(file);
  if (not grp.has_subgroup("scf")) return "unknown";
  auto scf_grp = grp.open_group("scf");
  if (not scf_grp.has_dataset("scf_status")) return "unknown";
  std::string status;
  h5::h5_read(scf_grp, "scf_status", status);
  return status;
}

auto read_input_iterations(std::string filename)
-> std::tuple<long, long, long, long> {
  long gw_iter;
  long weiss_f_iter;
  long weiss_b_iter;
  long embed_iter;

  h5::file file(filename, 'r');

  // gw_iter
  utils::check(h5::group(file).has_subgroup("scf"),
               "embed_t::read_input_iterations: h5 group \"scf\" does not exist in {}", filename);
  auto gw_grp = h5::group(file).open_group("scf");
  h5::h5_read(gw_grp, "final_iter", gw_iter);

  // embed_iter
  if (h5::group(file).has_subgroup("embed")) {
    auto embed_grp = h5::group(file).open_group("embed");
    h5::h5_read(embed_grp, "final_iter", embed_iter);
  } else
    embed_iter = -1;

  // weiss_f_iter
  if (h5::group(file).has_subgroup("downfold_1e")) {
    auto weiss_f_grp = h5::group(file).open_group("downfold_1e");
    h5::h5_read(weiss_f_grp, "final_iter", weiss_f_iter);
  } else
    weiss_f_iter = -1;

  // weiss_b_iter
  if (h5::group(file).has_subgroup("downfold_2e")) {
    auto weiss_b_grp = h5::group(file).open_group("downfold_2e");
    h5::h5_read(weiss_b_grp, "final_iter", weiss_b_iter);
  } else
    weiss_b_iter = -1;

  return std::make_tuple(gw_iter, weiss_f_iter, weiss_b_iter, embed_iter);
}

bool is_qp_selfenergy(std::string filename) {
  long weiss_f_iter;
  h5::file file(filename, 'r');
  auto weiss_f_grp = h5::group(file).open_group("downfold_1e");
  h5::read(weiss_f_grp, "final_iter", weiss_f_iter);
  auto iter_grp = weiss_f_grp.open_group("iter"+std::to_string(weiss_f_iter));
  if (iter_grp.has_dataset("Vcorr_gw_sIab"))
    return true;
  else
    return false;
}

bool read_sigma_local(nda::array<ComplexType, 5> &Sigma_imp_wsIab,
                      nda::array<ComplexType, 4> &Vhf_imp_sIab,
                      std::string filename, long weiss_f_iter) {
  bool sigma_local_exist = false;
  h5::file file(filename, 'r');
  auto root_grp = h5::group(file);
  std::optional<h5::group> weiss_f_grp;
  if (root_grp.has_subgroup("downfold_1e")) {
    auto df_1e_grp = root_grp.open_group("downfold_1e");
    if (df_1e_grp.has_subgroup("iter" + std::to_string(weiss_f_iter)))
      weiss_f_grp = df_1e_grp.open_group("iter" + std::to_string(weiss_f_iter));
  }

  if (weiss_f_grp &&
      weiss_f_grp->has_dataset("Sigma_imp_wsIab") &&
      weiss_f_grp->has_dataset("Vhf_imp_sIab")) {

    nda::h5_read(*weiss_f_grp, "Sigma_imp_wsIab", Sigma_imp_wsIab);
    nda::h5_read(*weiss_f_grp, "Vhf_imp_sIab", Vhf_imp_sIab);
    sigma_local_exist = true;

  }
  return sigma_local_exist;
}

bool read_sigma_local(nda::array<ComplexType, 5> &Sigma_imp_wsIab,
                      nda::array<ComplexType, 4> &Vcorr_dc_sIab,
                      nda::array<ComplexType, 4> &Vhf_imp_sIab,
                      nda::array<ComplexType, 4> &Vhf_dc_sIab,
                      std::string filename, long weiss_f_iter) {
  bool sigma_local_exist = false;
  h5::file file(filename, 'r');
  auto root_grp = h5::group(file);
  std::optional<h5::group> weiss_f_grp;
  if (root_grp.has_subgroup("downfold_1e")) {
    auto df_1e_grp = root_grp.open_group("downfold_1e");
    if (df_1e_grp.has_subgroup("iter" + std::to_string(weiss_f_iter)))
      weiss_f_grp = df_1e_grp.open_group("iter" + std::to_string(weiss_f_iter));
  }

  if (weiss_f_grp &&
      weiss_f_grp->has_dataset("Sigma_imp_wsIab") &&
      weiss_f_grp->has_dataset("Vcorr_dc_sIab") &&
      weiss_f_grp->has_dataset("Vhf_imp_sIab") &&
      weiss_f_grp->has_dataset("Vhf_dc_sIab")) {

    nda::h5_read(*weiss_f_grp, "Sigma_imp_wsIab", Sigma_imp_wsIab);
    nda::h5_read(*weiss_f_grp, "Vcorr_dc_sIab", Vcorr_dc_sIab);
    nda::h5_read(*weiss_f_grp, "Vhf_imp_sIab", Vhf_imp_sIab);
    nda::h5_read(*weiss_f_grp, "Vhf_dc_sIab", Vhf_dc_sIab);
    sigma_local_exist = true;
  }
  return sigma_local_exist;
}

bool read_sigma_local(nda::array<ComplexType, 5> &Sigma_imp_wsIab,
                      nda::array<ComplexType, 5> &Sigma_dc_wsIab,
                      nda::array<ComplexType, 4> &Vhf_imp_sIab,
                      nda::array<ComplexType, 4> &Vhf_dc_sIab,
                      std::string filename, long weiss_f_iter) {
  bool sigma_local_exist = false;
  h5::file file(filename, 'r');
  auto root_grp = h5::group(file);
  std::optional<h5::group> weiss_f_grp;
  if (root_grp.has_subgroup("downfold_1e")) {
    auto df_1e_grp = root_grp.open_group("downfold_1e");
    if (df_1e_grp.has_subgroup("iter" + std::to_string(weiss_f_iter)))
      weiss_f_grp = df_1e_grp.open_group("iter" + std::to_string(weiss_f_iter));
  }

  if (weiss_f_grp &&
      weiss_f_grp->has_dataset("Sigma_imp_wsIab") &&
      weiss_f_grp->has_dataset("Sigma_dc_wsIab") &&
      weiss_f_grp->has_dataset("Vhf_imp_sIab") &&
      weiss_f_grp->has_dataset("Vhf_dc_sIab")) {

    nda::h5_read(*weiss_f_grp, "Sigma_imp_wsIab", Sigma_imp_wsIab);
    nda::h5_read(*weiss_f_grp, "Sigma_dc_wsIab", Sigma_dc_wsIab);
    nda::h5_read(*weiss_f_grp, "Vhf_imp_sIab", Vhf_imp_sIab);
    nda::h5_read(*weiss_f_grp, "Vhf_dc_sIab", Vhf_dc_sIab);
    sigma_local_exist = true;
  }
  return sigma_local_exist;
}

template<typename shared_array_t>
bool read_pi_local(shared_array_t &sPi_imp, shared_array_t &sPi_dc,
                   std::string filename, long weiss_b_iter) {
  bool pi_local_exist = false;
  auto Pi_imp = sPi_imp.local();
  auto Pi_dc = sPi_dc.local();
  if (sPi_imp.node_comm()->root()) {
    h5::file file(filename, 'r');
    auto root_grp = h5::group(file);

    std::optional<h5::group> weiss_b_grp;
    if (root_grp.has_subgroup("downfold_2e")) {
      auto df_2e_grp = root_grp.open_group("downfold_2e");

      if (weiss_b_iter == -1)
        h5::h5_read(df_2e_grp, "final_iter", weiss_b_iter);

      if (df_2e_grp.has_subgroup("iter" + std::to_string(weiss_b_iter)))
        weiss_b_grp = df_2e_grp.open_group("iter" + std::to_string(weiss_b_iter));
    }

    if (weiss_b_grp && weiss_b_grp->has_dataset("Pi_imp_wabcd")
        && weiss_b_grp->has_dataset("Pi_dc_wabcd")) {
      nda::h5_read(*weiss_b_grp, "Pi_imp_wabcd", Pi_imp);
      nda::h5_read(*weiss_b_grp, "Pi_dc_wabcd", Pi_dc);
      pi_local_exist = true;
    }
  }
  sPi_imp.node_comm()->broadcast_n(&pi_local_exist, 1, 0);
  sPi_imp.communicator()->barrier();

  return pi_local_exist;
}




/** Public template instantiation **/

template void write_metadata(
    mpi3::communicator&, const mf::MF&, const imag_axes_ft::IAFT&,
    const sArray_t<Array_view_4D_t>&, const sArray_t<Array_view_4D_t>&,
    std::string);

template void dump_scf(
    mpi3::communicator&, long,
    const sArray_t<Array_view_4D_t>&, const sArray_t<Array_view_5D_t>&,
    const sArray_t<Array_view_4D_t>&, const sArray_t<Array_view_5D_t>&,
    double, std::string, std::string, long, bool, const sArray_t<Array_view_4D_t>*);

template void dump_scf(
    mpi3::communicator&, long,
    const sArray_t<Array_view_4D_t>&, const sArray_t<Array_view_4D_t>&,
    const sArray_t<Array_view_4D_t>&, const sArray_t<Array_view_3D_t>&,
    double, std::string);

template long read_scf(
    mpi3::shared_communicator, sArray_t<Array_view_4D_t>&,
    sArray_t<Array_view_5D_t>&, double&, std::string, std::string, long);

template void read_H0(mpi3::shared_communicator, std::string, sArray_t<Array_view_4D_t>&);
template void read_ovlp(mpi3::shared_communicator, std::string, sArray_t<Array_view_4D_t>&);
template void read_dm(mpi3::shared_communicator, std::string, long, sArray_t<Array_view_4D_t>&);

template long read_qpscf(
    mpi3::shared_communicator, sArray_t<Array_view_4D_t>&,
    double&, std::string);

template void write_qpgw_results(
    std::string, long, const sArray_t<Array_view_3D_t>&,
    const sArray_t<Array_view_4D_t>&, const sArray_t<Array_view_4D_t>&, double);

template void read_qp_hamilt_components(
    sArray_t<Array_view_4D_t>&, sArray_t<Array_view_4D_t>&,
    double &, std::string, long);

template bool read_pi_local(sArray_t<Array_view_5D_t>&, sArray_t<Array_view_5D_t>&, std::string, long);

void unfold_scf_checkpoint(utils::mpi_context_t<mpi3::communicator> &ctx, mf::MF &mf_ibz, mf::MF &mf_unfold,
                std::string in_prefix, std::string out_prefix) {
  std::string in_file = in_prefix + ".mbpt.h5";
  std::string out_file = out_prefix + ".mbpt.h5";

  // mf_unfold is the unfolded mean field of mf_ibz: same k list (row by row), nspin and nbnd
  utils::check(in_prefix != out_prefix, "unfold_scf_checkpoint: the output prefix must differ from the input prefix.");
  utils::check(mf_unfold.nkpts_ibz() == mf_unfold.nkpts() and mf_unfold.nkpts() == mf_ibz.nkpts() and
               mf_ibz.nkpts_ibz() < mf_ibz.nkpts(),
               "unfold_scf_checkpoint: mf_unfold must be the unfolded mean field of mf_ibz (nkpts: {}/{}, nkpts_ibz: {}/{}).",
               mf_unfold.nkpts(), mf_ibz.nkpts(), mf_unfold.nkpts_ibz(), mf_ibz.nkpts_ibz());
  utils::check(mf_unfold.nspin() == mf_ibz.nspin() and mf_unfold.nbnd() == mf_ibz.nbnd(),
               "unfold_scf_checkpoint: mf_unfold and mf_ibz differ in nspin or nbnd.");
  {
    auto k_ibz = mf_ibz.kpts_crystal();
    auto k_unfold = mf_unfold.kpts_crystal();
    for (long ik = 0; ik < mf_unfold.nkpts(); ++ik)
      for (int i = 0; i < 3; ++i)
        utils::check(std::abs(k_ibz(ik, i) - k_unfold(ik, i)) < 1e-10,
                     "unfold_scf_checkpoint: k-point {} of mf_unfold differs from mf_ibz.", ik);
  }

  // Input checkpoint (root): written on mf_ibz, dyson type, Sigma stored at the final iteration
  long iter = 0;
  double mu = 0.0;
  if (ctx.comm.root()) {
    h5::file file(in_file, 'r');
    {
      auto sys_grp = h5::group(file).open_group("system");
      int nki_in = 0, nb_in = 0;
      h5::h5_read(sys_grp, "number_of_kpoints_ibz", nki_in);
      h5::h5_read(sys_grp, "number_of_orbitals", nb_in);
      utils::check(nki_in == mf_ibz.nkpts_ibz() and nb_in == mf_ibz.nbnd(),
                   "unfold_scf_checkpoint: {} has {} IBZ k-points and {} orbitals, mf_ibz has {} and {}.",
                   in_file, nki_in, nb_in, mf_ibz.nkpts_ibz(), mf_ibz.nbnd());
      nda::array<double, 2> kc;
      nda::h5_read(sys_grp, "kpoints_crys", kc);
      utils::check(kc.extent(0) == mf_ibz.nkpts() and kc.extent(1) == 3,
                   "unfold_scf_checkpoint: kpoints_crys of {} has shape ({}, {}), expected ({}, 3).",
                   in_file, kc.extent(0), kc.extent(1), mf_ibz.nkpts());
      for (long ik = 0; ik < mf_ibz.nkpts(); ++ik)
        for (int i = 0; i < 3; ++i)
          utils::check(std::abs(kc(ik, i) - mf_ibz.kpts_crystal(ik, i)) < 1e-10,
                       "unfold_scf_checkpoint: k-point {} of {} differs from mf_ibz (different k list or order).", ik, in_file);
    }
    auto scf_grp = h5::group(file).open_group("scf");
    h5::h5_read(scf_grp, "final_iter", iter);
    auto iter_grp = scf_grp.open_group("iter" + std::to_string(iter));
    utils::check(iter_grp.has_dataset("F_skij"),
                 "unfold_scf_checkpoint: {} scf/iter{} is not a dyson-type solution (no F_skij).", in_file, iter);
    utils::check(iter_grp.has_dataset("G_tskij") and iter_grp.has_dataset("Dm_skij"),
                 "unfold_scf_checkpoint: {} scf/iter{} has no G_tskij or Dm_skij.", in_file, iter);
    bool sigma_not_stored = false;
    if (iter_grp.has_dataset("Sigma_not_stored"))
      h5::h5_read(iter_grp, "Sigma_not_stored", sigma_not_stored);
    utils::check(not sigma_not_stored, "unfold_scf_checkpoint: Sigma_tskij was omitted from {} scf/iter{}.", in_file, iter);
    h5::h5_read(iter_grp, "mu", mu);
  }
  ctx.comm.broadcast_n(&iter, 1, 0);
  ctx.comm.broadcast_n(&mu, 1, 0);

  // Matrices unfolded from the IBZ k by copy, conjugated at time-reversal k
  std::string iter_path = "scf/iter" + std::to_string(iter);
  auto sH0 = unfold_1e_hamiltonian(ctx, mf_ibz, in_file, "system/H0_skij");
  auto sS = unfold_1e_hamiltonian(ctx, mf_ibz, in_file, "system/S_skij");
  auto sDm = unfold_1e_hamiltonian(ctx, mf_ibz, in_file, iter_path + "/Dm_skij");
  auto sF = unfold_1e_hamiltonian(ctx, mf_ibz, in_file, iter_path + "/F_skij");
  auto sG = unfold_dynamic_hamiltonian(ctx, mf_ibz, in_file, iter_path + "/G_tskij");
  auto sSigma = unfold_dynamic_hamiltonian(ctx, mf_ibz, in_file, iter_path + "/Sigma_tskij");

  // Output checkpoint: system/ of mf_unfold, IAFT of the input, one iteration scf/iter{N}
  auto ft = imag_axes_ft::read_iaft(in_file, false);
  write_metadata(ctx.comm, mf_unfold, ft, sH0, sS, out_prefix);
  dump_scf(ctx.comm, iter, sDm, sG, sF, sSigma, mu, out_prefix, "scf", iter);

  // Coulomb divergence settings, copied when present
  if (ctx.comm.root()) {
    h5::file fin(in_file, 'r');
    h5::file fout(out_file, 'a');
    auto in_scf = h5::group(fin).open_group("scf");
    auto out_scf = h5::group(fout).open_group("scf");
    for (std::string name : {"div_treatment", "hf_div_treatment"})
      if (in_scf.has_dataset(name)) utils::h5_copy(in_scf, name, out_scf);
  }
  ctx.comm.barrier();
}

h5::group lr_group(h5::file& file, std::optional<long> imode) {
  h5::group grp(file);
  auto lr_grp = grp.has_subgroup("linear_response") ?
                grp.open_group("linear_response") :
                grp.create_group("linear_response");
  if (imode) {
    std::string m = "mode" + std::to_string(*imode);
    lr_grp = lr_grp.has_subgroup(m) ? lr_grp.open_group(m) : lr_grp.create_group(m);
  }
  return lr_grp;
}

void drop_lr_result_groups(mpi3::communicator& comm, std::string const& output, imag_axes_ft::IAFT const& ft) {
  if (comm.root()) {
    h5::file file(output + ".mbpt.h5", 'a');
    h5::group root_grp(file);
    for (std::string name : {"linear_response", "linear_response_efield"})
      if (root_grp.has_subgroup(name)) {
        H5Ldelete(h5::hid_t(root_grp), name.c_str(), H5P_DEFAULT);
        app_log(1, "run_phonon_calc: removed {}/ of an earlier run from {}.mbpt.h5", name, output);
      }
    if (!root_grp.has_subgroup("imaginary_fourier_transform")) write_iaft(root_grp, ft);
  }
  comm.barrier();
}

template<typename communicator_t, typename G_t, typename Dm_t, typename F_t, typename Sigma_t>
void dump_lr(communicator_t& comm,
             std::string filename,
             nda::array<double, 1> const& q_vec,
             G_t const& sDeltaG_tskij,
             Dm_t const& sDeltaDm_skij,
             F_t const& sDeltaF_skij,
             Sigma_t const* sDeltaSigma_tskij,
             ComplexType Delta_mu,
             int niter,
             bool include_hartree,
             bool include_exchange,
             Sigma_t const* sDeltaSigma2_tskij,
             F_t const* sDeltaVcorr_skij,
             std::optional<long> imode,
             bool save_DeltaG,
             std::optional<long> nbnd_save,
             std::string const& gw_mode,
             std::string const& precond_method,
             std::optional<double> exchange_static_W_head,
             bool exclude_hartree_head,
             bool save_response) {
  if (comm.root()) {
    utils::check(std::filesystem::exists(filename),
                 "dump_lr: File {} does not exist. Cannot append.", filename);
    h5::file file(filename, 'a');
    // A multi-perturbation run gives each one its own subgroup; a single one
    // keeps writing straight into "linear_response/", as before.
    auto lr_grp = lr_group(file, imode);

    // Write an imaginary-time array, trimmed to the leading nbnd_save x nbnd_save
    // band block when asked (an array of that extent is that block already). A trimmed
    // dataset is the protected-band block of the quantity, not the full-basis object, so
    // it is stamped with the band count it was cut to; untrimmed datasets carry no attribute.
    auto write_tskij = [&](std::string const& name, auto const& A) {
      if (nbnd_save) {
        long nb = A.shape(3);
        utils::check(*nbnd_save >= 0 and *nbnd_save <= nb,
                     "dump_lr: nbnd_save must be in [0, {}], got {}", nb, *nbnd_save);
        auto rng = nda::range(0, *nbnd_save);
        if (*nbnd_save == nb) nda::h5_write(lr_grp, name, A, false);
        else nda::h5_write(lr_grp, name, nda::make_regular(A(nda::ellipsis{}, rng, rng)), false);
        h5::h5_write_attribute(lr_grp.open_dataset(name), "nbnd_save", *nbnd_save);
      } else {
        nda::h5_write(lr_grp, name, A, false);
      }
    };

    // the arrays of an earlier run into the same file, also those this run does not write
    for (auto name : {"DeltaG_tskij", "DeltaDm_skij", "DeltaF_skij", "DeltaSigma_tskij", "DeltaSigma_GdW_tskij",
                      "DeltaVcorr_skij"})
      if (lr_grp.has_dataset(name)) H5Ldelete(h5::hid_t(lr_grp), name, H5P_DEFAULT);

    nda::h5_write(lr_grp, "q_vec", q_vec, false);
    if (save_DeltaG) write_tskij("DeltaG_tskij", sDeltaG_tskij.local());
    if (save_response) nda::h5_write(lr_grp, "DeltaDm_skij", sDeltaDm_skij.local(), false);
    h5::h5_write(lr_grp, "Delta_mu", Delta_mu);
    h5::h5_write(lr_grp, "niter", niter);

    h5::h5_write(lr_grp, "include_hartree", static_cast<int>(include_hartree));
    h5::h5_write(lr_grp, "include_exchange", static_cast<int>(include_exchange));
    h5::h5_write(lr_grp, "exclude_hartree_head", static_cast<int>(exclude_hartree_head));
    h5::h5_write(lr_grp, "include_gw_sigma", static_cast<int>(sDeltaSigma_tskij != nullptr));
    // Refines include_gw_sigma, which cannot distinguish fixed_W from full.
    h5::h5_write(lr_grp, "gw_mode", gw_mode);
    // HSEX: include_exchange alone cannot say which interaction ΔK contracted.
    // Additive, so a bare-exchange checkpoint keeps exactly the fields it had.
    if (exchange_static_W_head) {
      h5::h5_write(lr_grp, "exchange_static_W", 1);
      h5::h5_write(lr_grp, "exchange_static_W_head", *exchange_static_W_head);
    }

    if (save_response && (include_hartree || include_exchange)) {
      auto DeltaF_loc = sDeltaF_skij.local();
      nda::h5_write(lr_grp, "DeltaF_skij", DeltaF_loc, false);
    }
    if (save_response && sDeltaSigma_tskij != nullptr)
      write_tskij("DeltaSigma_tskij", sDeltaSigma_tskij->local());
    // Split-term one-shot G0W0 output (opt-in): DeltaSigma_tskij above holds the
    // TOTAL correlation ΔΣ = dG0·W_c0 + G0·dW0 (same as the fused output); this
    // breaks out the G0·dW0 piece. So dG0·W_c0 = DeltaSigma_tskij - DeltaSigma_GdW,
    // and the full dG0·W0 = DeltaF (exchange) + (DeltaSigma_tskij - DeltaSigma_GdW).
    // The flag + GdW dataset are written only in split mode, so the standard
    // (fused) output format is unchanged.
    if (sDeltaSigma2_tskij != nullptr) {
      h5::h5_write(lr_grp, "split_sigma_terms", 1);
      if (save_response) write_tskij("DeltaSigma_GdW_tskij", sDeltaSigma2_tskij->local());
    }
    // Static ΔV_QPGW (LR-qpGW): the frequency-independent correlation potential
    // response that entered the Dyson RHS in place of the dynamic ΔΣ. Written
    // only in qp mode (additive dataset; standard output format is unchanged).
    if (sDeltaVcorr_skij != nullptr) {
      h5::h5_write(lr_grp, "qp_static_sigma", 1);
      if (save_response) nda::h5_write(lr_grp, "DeltaVcorr_skij", sDeltaVcorr_skij->local(), false);
    }
    // Preconditioner kernel, whose solution of ΔH0 was the start; absent when
    // unset, including when an earlier run wrote it into the same file.
    if (precond_method.empty() && lr_grp.has_dataset("precond_method"))
      H5Ldelete(h5::hid_t(lr_grp), "precond_method", H5P_DEFAULT);
    if (!precond_method.empty()) h5::h5_write(lr_grp, "precond_method", precond_method);

    app_log(2, "LR results written to \"{}\" in {}",
            imode ? fmt::format("linear_response/mode{}/", *imode) : "linear_response/",
            filename);
    app_log(2, "  - niter = {}, Delta_mu = {:.6e} {:+.6e}i", niter, Delta_mu.real(), Delta_mu.imag());
  }
  comm.barrier();
}

template<typename communicator_t>
void dump_qp_params(communicator_t& comm, std::string filename,
                    std::string const& off_diag_mode, double eta,
                    std::string const& ac_alg, int Nfit,
                    std::string const& div_treatment) {
  if (comm.root()) {
    utils::check(std::filesystem::exists(filename),
                 "dump_qp_params: File {} does not exist. Cannot append.", filename);
    h5::file file(filename, 'a');
    h5::group grp(file);
    utils::check(grp.has_subgroup("scf"),
                 "dump_qp_params: '{}' has no 'scf' group.", filename);
    auto scf_grp = grp.open_group("scf");
    auto qp_grp = scf_grp.has_subgroup("qp_params") ?
                  scf_grp.open_group("qp_params") : scf_grp.create_group("qp_params");
    h5::h5_write(qp_grp, "off_diag_mode", off_diag_mode);
    h5::h5_write(qp_grp, "eta", eta);
    h5::h5_write(qp_grp, "ac_alg", ac_alg);
    h5::h5_write(qp_grp, "Nfit", Nfit);
    // Stash div_treatment on the scf group (same convention as
    // scr_coulomb_t::dump_eps_inv_head) so LR reconstructs the head consistently.
    if (!scf_grp.has_dataset("div_treatment"))
      h5::h5_write(scf_grp, "div_treatment", div_treatment);
  }
  comm.barrier();
}

template<typename communicator_t>
void dump_hf_div_treatment(communicator_t& comm, std::string filename,
                           std::string const& hf_div_treatment) {
  if (comm.root()) {
    utils::check(std::filesystem::exists(filename),
                 "dump_hf_div_treatment: File {} does not exist. Cannot append.", filename);
    h5::file file(filename, 'a');
    h5::group grp(file);
    // Same create-if-absent convention as scr_coulomb_t::dump_eps_inv_head: this
    // may run before the first dump_scf on a restart.
    auto scf_grp = grp.has_subgroup("scf") ? grp.open_group("scf") : grp.create_group("scf");
    if (!scf_grp.has_dataset("hf_div_treatment"))
      h5::h5_write(scf_grp, "hf_div_treatment", hf_div_treatment);
  }
  comm.barrier();
}

template<typename communicator_t>
void dump_fixed_mu(communicator_t& comm, std::string filename, std::optional<double> mu,
                   std::string const& grp_name) {
  if (comm.root()) {
    utils::check(std::filesystem::exists(filename),
                 "dump_fixed_mu: File {} does not exist. Cannot append.", filename);
    auto stale = [&]() {
      h5::file file(filename, 'r');
      h5::group grp(file);
      return grp.has_subgroup(grp_name) and grp.open_group(grp_name).has_dataset("fixed_mu");
    };
    if (mu) {
      h5::file file(filename, 'a');
      h5::group grp(file);
      auto mu_grp = grp.has_subgroup(grp_name) ? grp.open_group(grp_name) : grp.create_group(grp_name);
      h5::h5_write(mu_grp, "fixed_mu", *mu);
    } else if (stale()) {
      h5::file file(filename, 'a');
      h5::group grp(file);
      H5Ldelete(h5::hid_t(grp.open_group(grp_name)), "fixed_mu", H5P_DEFAULT);
    }
  }
  comm.barrier();
}

template<typename communicator_t>
bool read_qp_params(communicator_t& comm, std::string filename,
                    std::string& off_diag_mode, double& eta,
                    std::string& ac_alg, int& Nfit) {
  int found = 0;
  char odm_buf[64] = {0};
  char ac_buf[64] = {0};
  if (comm.root()) {
    h5::file file(filename, 'r');
    auto grp = h5::group(file);
    if (grp.has_subgroup("scf")) {
      auto scf_grp = grp.open_group("scf");
      if (scf_grp.has_subgroup("qp_params")) {
        auto qp_grp = scf_grp.open_group("qp_params");
        h5::h5_read(qp_grp, "off_diag_mode", off_diag_mode);
        h5::h5_read(qp_grp, "eta", eta);
        h5::h5_read(qp_grp, "ac_alg", ac_alg);
        h5::h5_read(qp_grp, "Nfit", Nfit);
        utils::check(off_diag_mode.size() < sizeof(odm_buf) && ac_alg.size() < sizeof(ac_buf),
                     "read_qp_params: string field too long.");
        std::copy(off_diag_mode.begin(), off_diag_mode.end(), odm_buf);
        std::copy(ac_alg.begin(), ac_alg.end(), ac_buf);
        found = 1;
      }
    }
  }
  comm.broadcast_n(&found, 1, 0);
  if (found) {
    comm.broadcast_n(&eta, 1, 0);
    comm.broadcast_n(&Nfit, 1, 0);
    comm.broadcast_n(odm_buf, sizeof(odm_buf), 0);
    comm.broadcast_n(ac_buf, sizeof(ac_buf), 0);
    off_diag_mode = std::string(odm_buf);
    ac_alg = std::string(ac_buf);
  }
  comm.barrier();
  return found != 0;
}

// LR template instantiations
template void dump_qp_params(mpi3::communicator&, std::string,
                             std::string const&, double, std::string const&, int,
                             std::string const&);
template bool read_qp_params(mpi3::communicator&, std::string,
                             std::string&, double&, std::string&, int&);
template void dump_hf_div_treatment(mpi3::communicator&, std::string, std::string const&);
template void dump_fixed_mu(mpi3::communicator&, std::string, std::optional<double>, std::string const&);

template void read_qp_MOs(mpi3::shared_communicator,
                          sArray_t<Array_view_4D_t>&, sArray_t<Array_view_3D_t>&,
                          std::string, std::string, long);

template void dump_lr(mpi3::communicator&, std::string,
                      nda::array<double, 1> const&,
                      sArray_t<Array_view_5D_t> const&,
                      sArray_t<Array_view_4D_t> const&,
                      sArray_t<Array_view_4D_t> const&,
                      sArray_t<Array_view_5D_t> const*,
                      ComplexType, int, bool, bool,
                      sArray_t<Array_view_5D_t> const*,
                      sArray_t<Array_view_4D_t> const*,
                      std::optional<long>, bool, std::optional<long>,
                      std::string const&, std::string const&,
                      std::optional<double>, bool, bool);

  } // chkpt
} // methods
