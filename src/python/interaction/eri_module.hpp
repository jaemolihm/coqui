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


#ifndef ERI_MODULE_HPP
#define ERI_MODULE_HPP

#include "python/utils/mpi_handler.hpp"
#include "python/utils/mpi_handler.wrap.hxx"
#include "python/mean_field/mf_module.hpp"
#include "python/mean_field/mf_module.wrap.hxx"

#include "IO/ptree/InputParser.hpp"
#include "methods/ERI/eri_utils.hpp"
#include "methods/ERI/lr_thc_interp.hpp"
#include "methods/ERI/lr_thc.hpp"

namespace coqui_py {

  void run_isdf(const Mf &mf, const std::string &thc_params) {
    auto parser = InputParser(thc_params);
    methods::make_isdf(mf.get_mf(), parser.get_root());
  }

  // Compute only the ISDF interpolating (pivot) points and save them to an h5
  // file usable as "pivot_file" in a subsequent THC build.
  void make_thc_pivots(const Mf &mf, const std::string &thc_params) {
    auto parser = InputParser(thc_params);
    methods::make_thc_pivots(mf.get_mf(), parser.get_root());
  }

  C2PY_IGNORE
  inline decltype(auto) make_thc(const Mf &mf, const std::string &thc_params) {
    auto parser = InputParser(thc_params);
    return methods::make_thc(mf.get_mf(), parser.get_root());
  }

  class ThcCoulomb {
  public:
    ThcCoulomb(const Mf &mf, const std::string &thc_params):
    _thc(std::make_shared<methods::thc_reader_t>(make_thc(mf, thc_params))) {}

    ~ThcCoulomb() = default;
    ThcCoulomb(ThcCoulomb const&) = default;
    ThcCoulomb(ThcCoulomb &&) = default;
    ThcCoulomb& operator=(ThcCoulomb const&) = default;
    ThcCoulomb& operator=(ThcCoulomb &&) = default;

    void init() { _thc->init(!_thc->thc_builder_is_null()); }
    auto initialized() const { return _thc->initialized(); }

    auto Np() const { return _thc->Np(); }
    auto nkpts() const { return _thc->nkpts(); }
    auto nkpts_ibz() const { return _thc->nkpts_ibz(); }
    auto nqpts() const { return _thc->nqpts(); }
    auto nqpts_ibz() const { return _thc->nqpts_ibz(); }
    auto nspin() const { return _thc->ns(); }
    auto nspin_in_basis() const { return _thc->ns_in_basis(); }
    auto nbnd() const { return _thc->nbnd(); }

    // create a new MpiHandler from _thc's mpi
    auto mpi() const { return MpiHandler(_thc->mpi()); }
    // create a new Mf from _thc's MF
    auto mf() const { return Mf(_thc->MF()); }

    /// In-memory full-BZ view of this THC (built on a symmetry-reduced mean field, closed pivots, incore) on the mean
    /// field view mf.full_bz_view() of that mean field: X is shared, V(q) is rotated from the IBZ q on demand. The
    /// returned object keeps this one's integrals alive.
    ThcCoulomb full_bz_view(const Mf &mf_view) const {
      auto full_mf = mf_view.get_mf();
      utils::check(full_mf->is_parent_unfold_view(),
                   "ThcCoulomb.full_bz_view: the argument must be a mean-field view, Mf.full_bz_view().");
      auto parent_mf = full_mf->parent_mf();
      auto thc_mf = _thc->MF();
      utils::check(parent_mf->filename() == thc_mf->filename() and parent_mf->nkpts_ibz() == thc_mf->nkpts_ibz() and
                       parent_mf->nbnd() == thc_mf->nbnd(),
                   "ThcCoulomb.full_bz_view: the view is not one of the mean field of this THC: view of {} (nkpts_ibz = {}, "
                   "nbnd = {}), THC on {} (nkpts_ibz = {}, nbnd = {}).",
                   parent_mf->filename(), parent_mf->nkpts_ibz(), parent_mf->nbnd(), thc_mf->filename(),
                   thc_mf->nkpts_ibz(), thc_mf->nbnd());
      auto view_nbnd_k = parent_mf->nbnd_k();
      auto thc_nbnd_k = thc_mf->nbnd_k();
      utils::check(std::equal(view_nbnd_k.begin(), view_nbnd_k.end(), thc_nbnd_k.begin(), thc_nbnd_k.end()),
                   "ThcCoulomb.full_bz_view: the active band counts nbnd_k of the view's mean field and of the THC's differ; "
                   "open both with the same keep_multiplets and nbnd.");
      return ThcCoulomb(std::make_shared<methods::thc_reader_t>(
                            methods::thc_reader_t::make_parent_unfold_view(full_mf, *_thc)), _thc);
    }

    // Semilocal xc-kernel matrix Vxc(q)_PQ, present when the THC was built with
    // "Vxc_file" or read from a THC file carrying the "Vxc" dataset. Exposed
    // separately from the Coulomb matrix on purpose: Vxc is only valid in the
    // direct (Hartree) channel.
    auto has_Vxc() const { return _thc->has_Vxc(); }
    nda::array<ComplexType, 2> Vxc(int iq) const { return _thc->Vxc(iq); }

    C2PY_IGNORE
    auto& get_eri() { return *_thc; }

    // Linear response of V^q for a single mode / phonon momentum Q at every
    // internal q on the BZ k-grid. The pivot response (Δr_P) is ignored.
    // Both +Q (dpsi) and −Q (dpsi_adj) δψ data are required.
    nda::array<ComplexType, 3> compute_delta_V(
        const std::string& Deltapsi_prefix,
        const std::string& Deltapsi_adj_prefix,
        nda::array<double, 1> const& q_pert_cryst) {
      methods::lr_thc lr(*_thc);
      return lr.compute_delta_V(Deltapsi_prefix, Deltapsi_adj_prefix, q_pert_cryst);
    }
    C2PY_IGNORE
    auto get_mpi() const { return _thc->mpi(); }
    C2PY_IGNORE
    auto get_mf() const { return _thc->MF(); }

  private:
    C2PY_IGNORE
    ThcCoulomb(std::shared_ptr<methods::thc_reader_t> view, std::shared_ptr<methods::thc_reader_t> parent):
    _parent(std::move(parent)), _thc(std::move(view)) {}

    // Parent THC of a full_bz_view (the view holds a raw pointer to it); empty otherwise. Declared before _thc so that
    // it is destroyed after it.
    std::shared_ptr<methods::thc_reader_t> _parent;
    std::shared_ptr<methods::thc_reader_t> _thc;

  }; // ThcCoulomb

  C2PY_IGNORE
  inline decltype(auto) make_cholesky(const Mf &mf, const std::string &chol_params) {
    auto parser = InputParser(chol_params);
    return methods::make_cholesky(mf.get_mf(), parser.get_root());
  }

  class CholCoulomb {
  public:
    CholCoulomb(const Mf &mf, const std::string &chol_params):
    _cholesky(make_cholesky(mf, chol_params)) {}

    ~CholCoulomb() = default;
    CholCoulomb(CholCoulomb const&) = default;
    CholCoulomb(CholCoulomb &&) = default;
    CholCoulomb& operator=(CholCoulomb const&) = default;
    CholCoulomb& operator=(CholCoulomb &&) = default;

    //void init() { _thc.init(!_thc.thc_builder_is_null()); }
    //auto initialized() { return _thc.initialized(); }

    // create a new MpiHandler from _thc's mpi
    auto mpi() const { return MpiHandler(_cholesky.mpi()); }
    // create a new Mf from _thc's MF
    auto mf() const { return Mf(_cholesky.MF()); }

    C2PY_IGNORE
    auto& get_eri() { return _cholesky; }
    C2PY_IGNORE
    auto get_mpi() const { return _cholesky.mpi(); }
    C2PY_IGNORE
    auto get_mf() const { return _cholesky.MF(); }

  private:
    methods::chol_reader_t _cholesky;

  }; // CholCoulomb

  // Linear response of the THC collocation matrix X(k, P, m) = ψ_{mk}(r_P).
  // See methods::compute_delta_X in src/methods/ERI/lr_thc_interp.hpp for the
  // full mathematical setup (term 1 = δψ(r_P), term 2 = ∇ψ(r_P)·Δr_P).
  nda::array<ComplexType, 4> compute_delta_X(
      const Mf &mf,
      const std::string &Deltapsi_prefix,
      nda::array<long, 1> const& r_P,
      nda::array<double, 2> const& delta_r_P,
      nda::array<double, 1> const& q_vec_cryst,
      nda::array<long, 1> const& fft_grid)
  {
    return methods::compute_delta_X(
        *mf.get_mf(), Deltapsi_prefix, r_P, delta_r_P, q_vec_cryst, fft_grid);
  }

  // Adjoint (−q) companion of compute_delta_X. At index ik the returned array
  // stores δ^{-q} X evaluated at k_{ik}+q — the consumer convention of
  // DeltaX_right in lr_thc_comm. Term 1 reads [δ^q]†ψ_{k+q} from
  // {Deltapsi_adj_prefix}_ik{ik+1}.hdf5 (adjoint Sternheimer output).
  nda::array<ComplexType, 4> compute_delta_X_adj(
      const Mf &mf,
      const std::string &Deltapsi_adj_prefix,
      nda::array<long, 1> const& r_P,
      nda::array<double, 2> const& delta_r_P,
      nda::array<double, 1> const& q_vec_cryst,
      nda::array<long, 1> const& fft_grid)
  {
    return methods::compute_delta_X_adj(
        *mf.get_mf(), Deltapsi_adj_prefix, r_P, delta_r_P, q_vec_cryst, fft_grid);
  }


} // coqui_py

#endif
