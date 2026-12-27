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


#ifndef COQUI_THC_READER_T_HPP
#define COQUI_THC_READER_T_HPP

#include <string>
#include <optional>
#include <utility>

#include "configuration.hpp"
#include "IO/ptree/ptree_utilities.hpp"
#include "utilities/Timer.hpp"
#include "utilities/proc_grid_partition.hpp"
#include "mpi3/communicator.hpp"
#include "utilities/mpi_context.h"
#include "nda/nda.hpp"
#include "nda/h5.hpp"
#include "h5/h5.hpp"

#include "numerics/distributed_array/nda.hpp"
#include "methods/ERI/pivot_symmetry.hpp"
#include "methods/ERI/little_group_basis.hpp"
#include "numerics/distributed_array/h5.hpp"
#include "numerics/shared_array/nda.hpp"

#include "methods/ERI/detail/concepts.hpp"
#include "methods/ERI/eri_storage_e.hpp"
#include "methods/ERI/thc.h"
#include "methods/ERI/chol_reader_t.hpp"
#include "mean_field/MF.hpp"
#include "mean_field/active_bands.hpp"

namespace methods {

  namespace mpi3 = boost::mpi3;

  /**
   * Read-only interface for thc-ERIs, computed on the fly
   *   a) only supports q-independent interpolating points (i.e. q-independent X) at the moment
   *
   * Usage:
   *   thc_reader_t thc(...);
   *   auto Xk = thc.X(is, ik); // return nda::array_view
   *   auto Yk = thc.Y(is, ik); // return nda::array_view
   *   auto Zq = thc.Z(iq);
   */
  class thc_reader_t {
    template<MEMORY_SPACE MEM = HOST_MEMORY, long R = 1>
    using Array_t = memory::array<MEM, ComplexType, R>;
    template<MEMORY_SPACE MEM = HOST_MEMORY, long R = 1>
    using Array_view_t = memory::array_view<MEM, ComplexType, R>;
    template<MEMORY_SPACE MEM = HOST_MEMORY, long R = 1>
    using dArray_t = memory::darray_t<memory::array<MEM, ComplexType, R>, mpi3::communicator>;
    template<nda::Array Array_base_t>
    using sArray_t = math::shm::shared_array<Array_base_t>;
    template<int N>
    using shape_t = std::array<long,N>;
  public:
    thc_reader_t(std::shared_ptr<mf::MF> MF,
                 ptree const& pt, bool get_Sinv_Ivec = false,
                 bool isdf_only = false, bool intialize = true):
      _MF(std::move(MF)), _mpi(_MF->mpi()),
      _MEM_EVAL( io::get_compute_space(pt,"compute") ),
      _storage(string_to_eri_storage_enum(io::tolower_copy(io::get_value_with_default<std::string>(pt,"storage","incore")))), 
      _eri_file( io::get_value_with_default<std::string>(pt,"save","") ), 
      _format( io::get_value_with_default<std::string>(pt,"format","bdft") ),
      _cd_dir( io::get_value_with_default<std::string>(pt,"cd_dir","") ),
      _pivot_file( io::get_value_with_default<std::string>(pt,"pivot_file","") ),
      _X_type("q_indep"),
      _thc_builder_opt(thc(_MF.get(), *_mpi, pt, false)),
      _Np( int(io::get_value_with_default<int>(pt,"nIpts",0)) ), 
      _nkpts(_MF->nkpts()), _nkpts_ibz(_MF->nkpts_ibz()),
      _nqpts(_MF->nqpts()), _nqpts_ibz(_MF->nqpts_ibz()),
      _ns(_MF->nspin()), _ns_in_basis(_MF->nspin_in_basis()), _nbnd(_MF->nbnd()), 
      _npol(_MF->npol()), _npol_in_basis(_MF->npol_in_basis()),
      _get_Sinv_Ivec(get_Sinv_Ivec),
      x_range( io::get_value_with_default<nda::range>(pt,"X_orbital_range",nda::range(_nbnd)) ), 
      y_range( io::get_value_with_default<nda::range>(pt,"Y_orbital_range",x_range) ), 
      _dZ(math::nda::make_distributed_array<Array_t<HOST_MEMORY,3>>(_mpi->comm, {_mpi->comm.size(), 1, 1}, {_mpi->comm.size(), 1, 1})),
      _X_shm(math::shm::make_shared_array<Array_view_t<HOST_MEMORY,4>>(*_mpi,{1, 1, 1, 1})),
      _Y_shm{std::nullopt},
      _dSinv_Ivec(std::nullopt),
      _Timer() {
      _ecut = _thc_builder_opt.value().get_ecut();
      _ecut_center = _thc_builder_opt.value().get_ecut_center();
      utils::check(x_range.first() >= 0 and x_range.last() <= _nbnd, 
                   "X orbitals out of range: ({},{}), nbnd:{}",x_range.first(),x_range.last(),_nbnd);
      utils::check(y_range.first() >= 0 and y_range.last() <= _nbnd,
                   "Y orbitals out of range: ({},{}), nbnd:{}",y_range.first(),y_range.last(),_nbnd);
      auto thresh = io::get_value_with_default<double>(pt,"thresh",-1.0);
      // Auto-resolve thresh sentinel: when nIpts is set, use 1e-13 (numerical floor); otherwise use 1e-5
      if (thresh < 0.0) {
        thresh = (_Np > 0) ? 1e-13 : 1e-5;
      }
      utils::check( _Np>0 or thresh>0.0, "Error in thc_reader_t: Must set nIpts and/or thresh");
      utils::check( _pivot_file == "" or _cd_dir == "",
                    "thc_reader_t: pivot_file is not supported together with cd_dir (LS-THC).");
      utils::check( _pivot_file == "" or read_pivot_selection(pt) == "cholesky",
                    "thc_reader_t: pivot_selection = 'orbit_closed' selects the pivots itself and cannot be combined with pivot_file.");
      utils::check( _pivot_file == "" or not isdf_only,
                    "thc_reader_t: pivot_file is not supported with isdf_only.");
      utils::check( _ecut_center == "origin" or _cd_dir == "",
                    "thc_reader_t: ecut_center = 'q' is not supported together with cd_dir (LS-THC): the fit "
                    "does not form the interpolating vectors in G-space.");
      utils::check( _ecut_center == "origin" or not isdf_only,
                    "thc_reader_t: ecut_center = 'q' is not supported with isdf_only.");
      if(_storage == eri_storage_e::outcore and _eri_file == "")
        _eri_file = "./thc.eri.h5";

      if (intialize) {
        if (isdf_only) {
          build_isdf_only(io::get_value_with_default<bool>(pt, "check_accuracy", false),
                          io::get_value_with_default<bool>(pt, "write_zeta_on_fft_mesh", false));
        } else {
          init(true);
        }
      }
    }

    // read existing THC integrals
    thc_reader_t(std::shared_ptr<mf::MF> MF,
                 std::string storage,
                 std::string eri_file = "",
                 bool get_Sinv_Ivec = false, bool intialize = true,
                 std::optional<thc_band_counts_t> expected_counts = std::nullopt):
      _MF(MF), _mpi(_MF->mpi()), _MEM_EVAL( DEFAULT_MEMORY_SPACE ),
      _storage(string_to_eri_storage_enum(storage)), 
      _eri_file(eri_file), 
      _format("bdft"),
      _cd_dir(""),
      _X_type("q_indep"), 
      _thc_builder_opt{std::nullopt},
      _Np(read_Np()), _nkpts(_MF->nkpts()), _nkpts_ibz(_MF->nkpts_ibz()), 
      _nqpts(_MF->nqpts()), _nqpts_ibz(_MF->nqpts_ibz()),
      _ns(_MF->nspin()), _ns_in_basis(_MF->nspin_in_basis()), _nbnd(_MF->nbnd()),
      _npol(_MF->npol()),_npol_in_basis(_MF->npol_in_basis()), _get_Sinv_Ivec(get_Sinv_Ivec),
      x_range(0),  // read later
      y_range(0),  // read later
      _dZ(math::nda::make_distributed_array<Array_t<HOST_MEMORY,3>>(_mpi->comm, {_mpi->comm.size(), 1, 1}, {_mpi->comm.size(), 1, 1})),
      _X_shm(math::shm::make_shared_array<Array_view_t<HOST_MEMORY,4>>(*_mpi,{1, 1, 1, 1})),
      _Y_shm{std::nullopt},
      _dSinv_Ivec(std::nullopt),
      _Chi_head(_nqpts_ibz, _Np), _Chi_bar_head(_nqpts_ibz, _Np),
      _Timer() {
      _expected_counts = std::move(expected_counts);
      if (intialize) init(false);
    };

    ~thc_reader_t() = default;

    thc_reader_t(thc_reader_t const&) = default;
    thc_reader_t(thc_reader_t &&) = default;
    thc_reader_t& operator=(thc_reader_t const&) = default;

    /// Build a zero-copy full-BZ view wrapping an already-loaded in-core IBZ `parent_thc`.
    /// Delegates X() directly to `parent_thc` without duplicating _X_shm or _dZ, materializes
    /// full-BZ head vectors once, and rotates Z(q) / dZ(...) on demand via exact unwrapped q-routes.
    static thc_reader_t make_parent_unfold_view(std::shared_ptr<mf::MF> full_mf, thc_reader_t& parent_thc) {
      utils::check(parent_thc._initialized, "thc_reader_t::make_parent_unfold_view: parent_thc not initialized");
      utils::check(parent_thc.dZ_incore(), "thc_reader_t::make_parent_unfold_view: parent_thc must be incore");
      utils::check(full_mf->nkpts() == full_mf->nkpts_ibz() && full_mf->nqpts() == full_mf->nqpts_ibz(),
                   "thc_reader_t::make_parent_unfold_view: full_mf must be full-BZ");
      auto const& pmf = *parent_thc._MF;
      utils::check(pmf.nkpts() == full_mf->nkpts() && pmf.nqpts() == full_mf->nqpts() &&
                   pmf.nbnd() == full_mf->nbnd() && pmf.nspin() == full_mf->nspin() &&
                   pmf.npol() == full_mf->npol(),
                   "thc_reader_t::make_parent_unfold_view: MF dimensions mismatch");
      auto pnb = pmf.nbnd_k();
      auto fnb = full_mf->nbnd_k();
      utils::check(std::equal(pnb.begin(), pnb.end(), fnb.begin(), fnb.end()),
                   "thc_reader_t::make_parent_unfold_view: the active band counts nbnd_k of full_mf and of the parent "
                   "THC mean field differ");
      thc_reader_t view(std::move(full_mf), parent_thc);
      return view;
    }
    thc_reader_t& operator=(thc_reader_t &&) = default;

    void init(bool build_eri) {

      print_thc_reader_info(build_eri);

      utils::check(_X_type == "q_indep", "thc_reader_t: q-dependent Xk is not implemented yet!");
      _dZ_cache.dZ.reset();
      _V_symmetry_checked = false;

      for (auto &v: {"BUILD_TOTAL", "BUILD_THC", "BUILD_GATHER", "BUILD_WRITE",
                     "BUILD_WRITE_X", "BUILD_WRITE_Y", "READ_X", "READ_V", "GATHER_SHM_ZERO", "GATHER_SHM_ASSIGN", "GATHER_SHM_SKEW",
                     "GATHER_SHM_INTERNODE", "GATHER_SHM_BARRIER"})
        _Timer.add(v);

      if (build_eri) {
        utils::check(_thc_builder_opt!=std::nullopt, "thc_builder is not initialized!");
        _thc_builder_opt.value().print_metadata();
        if (_cd_dir == "")
          build();         // build THC-ERI from ISDF
        else
          build_from_CD(); // build THC-ERI from LS-THC
      } else
        read();            // read existing THC-ERI

      _initialized = true;
      app_log(1, "####### End of THC initialization routines #######\n");
    }

  private:

    // Guard the integral accessors against use before init(). A THC object
    // constructed with init=false (Python) / intialize=false (C++) leaves the
    // collocation/Coulomb data as tiny placeholder arrays until init() reads or
    // builds them; touching X/Y/Z/dZ first yields garbage GEMMs and a cryptic
    // downstream abort. Fail fast with an actionable message instead.
    void _check_initialized(const char* who) const {
      utils::check(_initialized,
                   "thc_reader_t::{}: THC integrals have not been initialized. "
                   "The object was created with init=false and init() was never "
                   "called. Construct with init=true, or call .init() before "
                   "accessing the integrals.", who);
    }

    // Copy rho_g and vG out of the thc builder, then discard the builder. Called
    // from each build path (build / build_from_CD / build_isdf_only) so that
    // downstream consumers that need √v(G+q) after init can still access the
    // original configuration.
    void capture_builder_state() {
      _rho_g = _thc_builder_opt.value().get_rho_g();
      _vG_opt.emplace(_thc_builder_opt.value().get_vG());
      _thc_builder_opt.reset();
    }

    void print_thc_reader_info(bool build_eri) {
      // http://patorjk.com/software/taag/#p=display&f=Calvin%20S&t=COQUI%20ThcCoulomb
      app_log(1, "\n"
                 "╔═╗╔═╗╔═╗ ╦ ╦╦  ╔╦╗┬ ┬┌─┐╔═╗┌─┐┬ ┬┬  ┌─┐┌┬┐┌┐ \n"
                 "║  ║ ║║═╬╗║ ║║   ║ ├─┤│  ║  │ ││ ││  │ ││││├┴┐\n"
                 "╚═╝╚═╝╚═╝╚╚═╝╩   ╩ ┴ ┴└─┘╚═╝└─┘└─┘┴─┘└─┘┴ ┴└─┘\n");
      app_log(1, "  Algorithm                       = {}", (_cd_dir=="")? "ISDF" : "LS-THC");
      if (_pivot_file != "")
        app_log(1, "  Interpolating points            = read from {}", _pivot_file);
      app_log(1, "  THC integrals access            = {}", eriform_enum_to_string(_storage));
      app_log(1, "  Found precomputed THC integrals = {}", !build_eri);
      if (build_eri) {
        if (_eri_file != "")
          app_log(1, "  --> CoQuí will compute THC integrals and save to: {}", _eri_file);
        else
          app_log(1, "  --> CoQuí will compute THC integrals.");
      } else
        app_log(1, "  --> Reading the precomputed THC integrals from file: {}", _eri_file);
      app_log(1, "");
    }

    void print_thc_summary() {
      app_log(1, "\n  Summary of THC Coulomb Integrals");
      app_log(1, "  --------------------------------");
      app_log(1, "  Number of interpolating points = {}", _Np);
      app_log(1, "  X orbital index range          = [{},{})", x_range.first(),x_range.last());
      app_log(1, "  Y orbital index range          = [{},{})\n", y_range.first(),y_range.last());
    }

    // Read precomputed interpolating points from _pivot_file and evaluate the
    // collocation matrices on them, returning the same tuple as
    // thc::interpolating_points(). The pivot indices refer to the rho_g FFT
    // grid, so the file's fft_grid must match the current THC grid.
    template<MEMORY_SPACE MEM>
    std::tuple<memory::array<MEM,long,1>, dArray_t<MEM,4>, std::optional<dArray_t<MEM,4>>>
    collocation_from_pivot_file() {
      nda::array<long,1> rp_h;
      {
        h5::file file(_pivot_file, 'r');
        h5::group grp(file);
        nda::h5_read(grp, "interpolating_points", rp_h);
        auto mesh = _thc_builder_opt.value().get_fft_mesh();
        if (grp.has_dataset("fft_grid")) {
          nda::array<long,1> fft_grid;
          nda::h5_read(grp, "fft_grid", fft_grid);
          utils::check(fft_grid.size() == 3 and fft_grid(0) == mesh(0) and
                       fft_grid(1) == mesh(1) and fft_grid(2) == mesh(2),
                       "thc_reader_t: FFT mesh mismatch between pivot_file ({},{},{}) and "
                       "the current THC grid ({},{},{}). Use the same ecut and ecut_center in both calculations.",
                       fft_grid(0), fft_grid(1), fft_grid(2), mesh(0), mesh(1), mesh(2));
        } else {
          app_log(1, "[WARNING] thc_reader_t: pivot_file lacks the 'fft_grid' dataset; "
                     "skipping the grid-consistency check.");
        }
        long nnr = mesh(0)*mesh(1)*mesh(2);
        for (auto r : rp_h)
          utils::check(r >= 0 and r < nnr,
                       "thc_reader_t: pivot index {} out of range [0,{}) in pivot_file: {}",
                       r, nnr, _pivot_file);
      }
      app_log(1, "  THC: reusing {} interpolating points from pivot_file: {}",
              rp_h.size(), _pivot_file);
      if (_Np > 0 and _Np != rp_h.size())
        app_log(1, "  [WARNING] thc_reader_t: nIpts = {} is ignored in favor of the {} points "
                   "from pivot_file.", _Np, rp_h.size());
      memory::array<MEM,long,1> ri(rp_h.size());
      ri = rp_h;
      auto [dXa,dXb] = _thc_builder_opt.value().interpolating_basis<MEM>(ri, 0, x_range, y_range);
      return {std::move(ri), std::move(dXa), std::move(dXb)};
    }

    void build() {
      _Timer.start("BUILD_TOTAL");

      _Timer.start("BUILD_THC");
      {
        auto eval = [&]<MEMORY_SPACE MEM>() {
          // Time the raw orbital IO across the two THC phases (interpolating
          // points + interpolating vectors); reported right after phase 2 below.
          _MF->reset_orbital_io_timer();
          auto [ri,dXa,dXb] = (_pivot_file != "") ?
              collocation_from_pivot_file<MEM>() :
              _thc_builder_opt.value().interpolating_points<MEM>(0, _Np, x_range, y_range);
          _rp = std::move(ri);
          _Np = _rp.size();
          _Timer.stop("BUILD_THC");

          // allocate structures with dynamic _Np
          //_Chi_head = memory::array<HOST_MEMORY, ComplexType, 2>(_nqpts_ibz, _Np);
          //_Chi_bar_head = memory::array<HOST_MEMORY, ComplexType, 2>(_nqpts_ibz, _Np);

          _Timer.start("BUILD_THC");
          auto [_dZ_d, _Chi_head_d, _Chi_bar_head_d, _dSinv_Ivec_d] = _thc_builder_opt.value().evaluate<MEM>(_rp,dXa,dXb,_get_Sinv_Ivec,x_range,y_range);
          utils::check( _get_Sinv_Ivec == _dSinv_Ivec_d.has_value(), "Error: Inconsistent optional return value.");
          // both orbital-read phases are done; report the accumulated /evc IO.
          _MF->report_orbital_io();
          _Timer.stop("BUILD_THC");

          // copy to host memory if needed, otherwise just move
          _dZ = std::move(_dZ_d);
          _Chi_head = std::move(_Chi_head_d);
          _Chi_bar_head = std::move(_Chi_bar_head_d());
          _dSinv_Ivec = std::move(_dSinv_Ivec_d);

          // gather dPa to _X_shm
          _Timer.start("BUILD_GATHER");
          gather_X_shm(dXa);
          if(dXb.has_value())
            gather_Y_shm(dXb.value());
          else
            utils::check(x_range == y_range, "thc_reader::build: x_range != y_range with missing dXb value.");
          _Timer.stop("BUILD_GATHER");
        };

        if(_MEM_EVAL == HOST_MEMORY)
          eval.operator()<HOST_MEMORY>();
#if defined(ENABLE_DEVICE)
        else if(_MEM_EVAL == DEVICE_MEMORY)
          eval.operator()<DEVICE_MEMORY>();
        else if(_MEM_EVAL == UNIFIED_MEMORY)
          eval.operator()<UNIFIED_MEMORY>();
#endif
      }

      // Take over Vxc before the builder is reset. It is already the physical
      // matrix, so it must not pick up the _nkpts rescaling applied to _dZ below
      // (that factor only undoes the 1/nkpts in the Coulomb assembly).
      if (_thc_builder_opt.value().has_Vxc()) {
        _Vxc = _thc_builder_opt.value().get_Vxc();
        _vxc_source = _thc_builder_opt.value().get_vxc_file();
      }

      // scale by nkpts
      auto Z_loc = _dZ.local();
      Z_loc *= _nkpts;

      // check the collocation matrix against the pivot permutation before anything is written
      check_pivot_symmetry_at_build();

      // save if requested
      write_eri_file();
      if (_storage == eri_storage_e::outcore) _dZ.reset();
      _Timer.stop("BUILD_TOTAL");

      _thc_builder_opt.value().print_timers();
      capture_builder_state();
      app_log(2, "  THC-READER::BUILD()");
      app_log(2, "  -------------------");
      app_log(2, "    Build total:                     {0:.3f} sec", _Timer.elapsed("BUILD_TOTAL"));
      app_log(2, "      - compute thc-eri:             {0:.3f} sec", _Timer.elapsed("BUILD_THC"));
      app_log(2, "      - gather collocation matrices: {0:.3f} sec", _Timer.elapsed("BUILD_GATHER"));
      print_gather_timers();
      print_write_timers();
      app_log(2, " ");

      print_thc_summary();
    }

    /// Writes the THC file (bdft format) at _eri_file: metadata, the X (and Y) collocation matrices, then the interpolating
    /// points and V. Collective: rank 0 writes, the others take part in the gather inside save. Called at the end of
    /// build and build_from_CD, once the matrices are gathered into _X_shm / _Y_shm. Does nothing if _eri_file is empty.
    void write_eri_file() {
      if (_eri_file != "") {
        _Timer.start("BUILD_WRITE");
        if (_mpi->comm.root()) {
          h5::file file(_eri_file, 'w');
          h5::group grp(file);
          // MAM: write thc meta-data to into a "metadata" dataset. Useful for external codes/afqmc
          if (_format == "bdft") {
            std::vector<int> arng = {x_range.first(),x_range.last()};
            std::vector<int> brng = {y_range.first(),y_range.last()};
            h5::h5_write(grp, "Np", (int)_Np);
            h5::h5_write(grp, "number_of_bands", (int)_nbnd);
            h5::h5_write(grp, "X_orbital_range", arng);
            h5::h5_write(grp, "Y_orbital_range", brng);
            // band layout the collocation matrices were fitted with (absent: every band active)
            if (_MF->has_padded_bands()) nda::h5_write(grp, "nbnd_k", _MF->nbnd_k(), false);
            write_band_counts(grp);
            nda::h5_write(grp, "kpts", _MF->kpts(), false);
            nda::h5_write(grp, "qpts", _MF->Qpts(), false);
            h5::h5_write(grp, "nkpts_ibz", _nkpts_ibz);
            h5::h5_write(grp, "nqpts_ibz", _nqpts_ibz);
            h5::h5_write(grp, "ecut", _thc_builder_opt.value().get_ecut());
            nda::h5_write(grp, "fft_grid", _thc_builder_opt.value().get_fft_mesh(), false);
            auto X_0 = _X_shm.local();
            _Timer.start("BUILD_WRITE_X");
            nda::h5_write(grp, "collocation_matrix", X_0, false);
            _Timer.stop("BUILD_WRITE_X");
            if(_Y_shm.has_value()) {
              auto Y_0 = _Y_shm.value().local();
              _Timer.start("BUILD_WRITE_Y");
              nda::h5_write(grp, "Y_collocation_matrix", Y_0, false);
              _Timer.stop("BUILD_WRITE_Y");
            }
            _thc_builder_opt.value().save(grp, _format, _rp, _dZ, _Chi_head, _Chi_bar_head);
          } else {
            APP_ABORT("thc: Unknown file format: {}", _format);
          }
        } else {
          h5::group grp;
          if(_format == "bdft" ) {
            _thc_builder_opt.value().save(grp, _format, _rp, _dZ, _Chi_head, _Chi_bar_head);
          } else {
            APP_ABORT("thc: Unknown file format: {}", _format);
          }
        }
        _mpi->comm.barrier();
        _Timer.stop("BUILD_WRITE");
      }
    }

    /// Prints the write timers of write_eri_file (nothing if no file was written). `label` is the padded name of the
    /// total line, "write ISDF:" for build_isdf_only.
    void print_write_timers(std::string const& label = "write eri:") {
      if (_Timer.elapsed("BUILD_WRITE") > 0) {
        app_log(2, "      - {:<29}{:.3f} sec", label, _Timer.elapsed("BUILD_WRITE"));
        app_log(2, "        - X, Y collocation matrices (rank 0): {0:.3f}, {1:.3f} sec; V: IO (save) in the THC timers", _Timer.elapsed("BUILD_WRITE_X"), _Timer.elapsed("BUILD_WRITE_Y"));
      }
    }

    void build_from_CD() {
      using math::nda::make_distributed_array;
      utils::check(x_range==y_range, "thc_reader::build_from_CD: x_range!=y_range needs testing. Disabling for now.");
      utils::check(not _thc_builder_opt.value().vxc_requested(),
                   "thc_reader::build_from_CD: Vxc_file is only supported by the ISDF "
                   "algorithm; the LS-THC (cd_dir) fit never forms the interpolating "
                   "vectors in G-space.");
      _Timer.start("BUILD_TOTAL");

      _Timer.start("BUILD_THC");
      auto [ri,dXa,dXb] = _thc_builder_opt.value().interpolating_points<HOST_MEMORY>(0, _Np, x_range, y_range);
      _rp = std::move(ri);
      _Np = _rp.size();
      _Timer.stop("BUILD_THC");
     
      utils::check( not _get_Sinv_Ivec, "Finish: SinvIvec not yet written to file. Finish!!!");

      // allocate structures with dynamic _Np
      _Chi_head = nda::array<ComplexType, 2>(_nqpts_ibz, _Np);
      _Chi_bar_head = nda::array<ComplexType, 2>(_nqpts_ibz, _Np);

      _Timer.start("BUILD_THC");
      /*** Read Cholesky ERIs and fit them to THC solver ***/
      auto chol_reader = chol_reader_t(_MF, _cd_dir, "chol_info.h5", single_kpair);
      long nchol_max = chol_reader.Np();
      // MAM: need chol_reader_t with different x/y ranges!

      long np = _mpi->comm.size();
      long nkpools = utils::find_proc_grid_max_npools(np, _nkpts, 0.2);
      np /= nkpools;
      long np_i = utils::find_proc_grid_min_diff(np,1,1);
      long np_j = np / np_i;

      for (size_t q = 0; q < _nqpts_ibz; ++q) {
        // read Cholesky ERIs; nchol might be different at different q-points
        long nchol_q = chol_reader.read_Np(q);
        auto chol_rng = nda::range(0, nchol_q);

        // MAM: might be a problem if I don't propagate change to cholesky code
        auto dbuffer = make_distributed_array<Array_t<HOST_MEMORY,5>>(
            _mpi->comm, {1, 1, nkpools, np_i, np_j}, {nchol_q, _ns_in_basis*_npol_in_basis, _nkpts, x_range.size(), y_range.size()});
        auto s_rng = dbuffer.local_range(1);
        auto k_rng = dbuffer.local_range(2);
        auto i_rng = dbuffer.local_range(3);
        auto j_rng = dbuffer.local_range(4);

        auto buffer_loc = dbuffer.local();
        if(_nkpts != 1) {
          for (auto [is,s] : itertools::enumerate(s_rng)) {
            for (auto [ik, k]: itertools::enumerate(k_rng)) {
              // Lqk_Pij = (nchol_max, nbnd, nbnd)
              auto Lqk_Pij = chol_reader.V(q, s, k);
              buffer_loc(nda::range::all, is, ik, nda::ellipsis{}) = Lqk_Pij(chol_rng, i_rng, j_rng);
            }
          }
        }
        else { // molecular case
          auto sLqk_Pij = math::shm::make_shared_array<nda::array<ComplexType, 3> >(_mpi->comm, 
                             _mpi->internode_comm, _mpi->node_comm,
                             std::array<long int, 3>{nchol_max, x_range.size(), y_range.size()});
          for (auto [is,s] : itertools::enumerate(s_rng)) {
            sLqk_Pij.win().fence();
            if (_mpi->node_comm.root()) {
              sLqk_Pij.local() = chol_reader.V(0, s, 0);
            }
            sLqk_Pij.win().fence();
            buffer_loc(nda::range::all, is, 0, nda::ellipsis{}) = sLqk_Pij.local()(chol_rng, i_rng, j_rng);
          }
        }
        // solve the least-square problem
        // TODO CNY: we need to evaluate _Chi_head and _Chi_bar_head for finite-size corrections
        // TODO CNY: proper warning on the missing _Chi_head and _Chi_bar_head
        auto dZq_uv = _thc_builder_opt.value().evaluate<HOST_MEMORY>(q, _rp, dbuffer);
        auto Zq_loc = dZq_uv.local();
        if (q == 0) {
          auto pgrid = dZq_uv.grid();
          auto block_size = dZq_uv.block_size();
          auto gshape = dZq_uv.global_shape();
          // choose distribution of _dZ based on dZq_uv at q = 0
          _dZ = make_distributed_array<Array_t<HOST_MEMORY,3>>(
              _mpi->comm, {1, pgrid[0], pgrid[1]}, {_nqpts_ibz, gshape[0], gshape[1]},
              {1, block_size[0], block_size[1]});
        }
        auto Z_loc = _dZ.local();
        Z_loc(q, nda::ellipsis{}) = Zq_loc;
      }
      // The LS-THC fit never forms the interpolating vectors in G-space, so it neglects the
      // head: basis_head() is zero, and its users (e.g. LR exclude_hartree_head) remove nothing.
      _Chi_head() = 0.0;
      _Chi_bar_head() = 0.0;
      _Timer.stop("BUILD_THC");

      // gather dPa to _X_shm
      _Timer.start("BUILD_GATHER");
      gather_X_shm(dXa);
      if(dXb.has_value()) 
        gather_Y_shm(dXb.value());
      else
        utils::check(x_range == y_range, "thc_reader::build: x_range != y_range with missing dXb value.");
      _Timer.stop("BUILD_GATHER");

      // check the collocation matrix against the pivot permutation before anything is written
      check_pivot_symmetry_at_build();

      // save if requested
      write_eri_file();
      if (_storage == eri_storage_e::outcore) _dZ.reset();
      _Timer.stop("BUILD_TOTAL");
      _thc_builder_opt.value().print_timers();
      capture_builder_state();
      app_log(2, "\n  THC-READER::BUILD_FROM_CD()");
      app_log(2, "  ---------------------------");
      app_log(2, "    Build total:                     {0:.3f} sec", _Timer.elapsed("BUILD_TOTAL"));
      app_log(2, "      - compute thc-eri:             {0:.3f} sec", _Timer.elapsed("BUILD_THC"));
      app_log(2, "      - gather collocation matrices: {0:.3f} sec", _Timer.elapsed("BUILD_GATHER"));
      print_gather_timers();
      print_write_timers();
      app_log(2, " ");

      print_thc_summary();
    }

    void build_isdf_only(bool check_accuracy=true, bool write_zeta_on_fft_mesh=false) {
      utils::check(not _thc_builder_opt.value().vxc_requested(),
                   "thc_reader::build_isdf_only: Vxc_file requires the full THC build "
                   "(make_thc_coulomb), not the ISDF-only path.");
      _Timer.start("BUILD_TOTAL");

      _Timer.start("BUILD_ISDF");
      auto [ri,dXa,dXb] = _thc_builder_opt.value().interpolating_points<HOST_MEMORY>(0, _Np);
      _rp = std::move(ri);
      _Np = _rp.size();
      _Timer.stop("BUILD_ISDF");

      app_log(1, "*******************************");
      app_log(1, " ISDF-only builder: ");
      app_log(1, "*******************************");
      app_log(1, "    - Np       = {}", _Np);
      app_log(1, "    - h5 chkpt file = {}", _eri_file);

      _Timer.start("BUILD_ISDF");
      auto dzeta_qur = _thc_builder_opt.value().evaluate_isdf_only<HOST_MEMORY>(_rp,dXa,dXb);
      _Timer.stop("BUILD_ISDF");

      _Timer.start("BUILD_GATHER");
      gather_X_shm(dXa);
      _Timer.stop("BUILD_GATHER");

      _Timer.start("ISDF_CHECK");
      if (check_accuracy) isdf_check(dzeta_qur);
      _Timer.stop("ISDF_CHECK");

      if (_eri_file != "") {
        _Timer.start("BUILD_WRITE");
        if (_mpi->comm.root()) {
          h5::file file(_eri_file, 'w');
          h5::group grp(file);
          if (_format == "bdft") {
            h5::h5_write(grp, "Np", (int)_Np);
            // band layout the collocation matrices were fitted with (absent: every band active)
            if (_MF->has_padded_bands()) nda::h5_write(grp, "nbnd_k", _MF->nbnd_k(), false);
            write_band_counts(grp);
            nda::h5_write(grp, "kpts", _MF->kpts(), false);
            nda::h5_write(grp, "qpts", _MF->Qpts(), false);
            h5::h5_write(grp, "nkpts_ibz", _nkpts_ibz);
            h5::h5_write(grp, "nqpts_ibz", _nqpts_ibz);
            h5::h5_write(grp, "ecut", _thc_builder_opt.value().get_ecut());
            nda::h5_write(grp, "fft_grid", _thc_builder_opt.value().get_fft_mesh(), false);
            _Timer.start("BUILD_WRITE_X");
            nda::h5_write(grp, "collocation_matrix", _X_shm.local(), false);
            _Timer.stop("BUILD_WRITE_X");
            _thc_builder_opt.value().save(grp, _format, _rp, dzeta_qur, write_zeta_on_fft_mesh);
          } else {
            APP_ABORT("thc: Unknown file format: {}", _format);
          }
        } else {
          h5::group grp;
          if(_format == "bdft" ) {
            _thc_builder_opt.value().save(grp, _format, _rp, dzeta_qur, write_zeta_on_fft_mesh);
          } else {
            APP_ABORT("thc: Unknown file format: {}", _format);
          }
        }
        _mpi->comm.barrier();
        _Timer.stop("BUILD_WRITE");
      }
      if (_storage == eri_storage_e::outcore) _dZ.reset();
      _Timer.stop("BUILD_TOTAL");
      _thc_builder_opt.value().print_timers();
      capture_builder_state();
      _initialized = true;
      app_log(2, "***************************************************");
      app_log(2, "                  THC-READER::BUILD_ISDF_ONLY() ");
      app_log(2, "***************************************************");
      app_log(2, "    Build total:                     {0:.3f} sec", _Timer.elapsed("BUILD_TOTAL"));
      app_log(2, "      - compute ISDF:                {0:.3f} sec", _Timer.elapsed("BUILD_ISDF"));
      app_log(2, "      - gather collocation matrices: {0:.3f} sec", _Timer.elapsed("BUILD_GATHER"));
      print_gather_timers();
      app_log(2, "      - ISDF check:                  {0:.3f} sec", _Timer.elapsed("ISDF_CHECK"));
      print_write_timers("write ISDF:");
      app_log(2, "***************************************************\n");
    }

    /// Writes N_P(k) and M(k) of the builder next to nbnd_k; only the ones that differ between k-points.
    void write_band_counts(h5::group& grp) {
      auto const& N_P = _thc_builder_opt.value().get_protected_bands_k();
      auto const& M = _thc_builder_opt.value().get_original_bands_k();
      if (N_P.size() > 0) nda::h5_write(grp, "nbnd_protected_k", N_P, false);
      if (M.size() > 0) nda::h5_write(grp, "nbnd_orig_k", M, false);
    }

    /// Aborts when the per-k protected or original counts of an existing THC file differ from the ones the parameters
    /// and mean field of this run produce (thc_band_counts); an absent dataset stands for counts that are the same at
    /// every k. Called by read() when the caller gave the expected counts (make_thc).
    void check_band_counts(h5::group const& grp) {
      auto check = [&](std::string const& name, nda::array<int,1> const& now) {
        nda::array<int,1> stored;
        if (grp.has_dataset(name)) nda::h5_read(grp, name, stored);
        auto list = [](nda::array<int,1> const& a) {
          std::string res;
          for (auto n : a) res += (res.empty() ? "" : " ") + std::to_string(n);
          return "[" + res + "]";
        };
        utils::check(stored.size() == now.size() and std::equal(stored.begin(), stored.end(), now.begin()),
                     "thc_reader_t: {} of {} differs from the current run: {} in the file, {} now (counts per k; [] means "
                     "the same count at every k). Pass the nbnd_protected (and nbnd_orig) used to build the file, or "
                     "rebuild it.", name, _eri_file, list(stored), list(now));
      };
      check("nbnd_protected_k", _expected_counts->protected_k);
      check("nbnd_orig_k", _expected_counts->original_k);
    }

    void read() {
      _Timer.start("BUILD_TOTAL");
      // Cache precomputed THC ERIs
      h5::file file(_eri_file, 'r');
      h5::group grp(file);

      utils::check( not _get_Sinv_Ivec, "Finish: SinvIvec not yet written to file. Finish!!!");

      if (grp.has_dataset("ecut") and grp.has_dataset("fft_grid")) {
        h5::h5_read(grp, "ecut", _ecut);
        // a file without the dataset was built with the origin-centred sphere
        _ecut_center = "origin";
        if (grp.has_dataset("ecut_center")) h5::h5_read(grp, "ecut_center", _ecut_center);
        if (_ecut_center != "origin") app_log(1, "  THC ecut_center = {} (from file)", _ecut_center);
        nda::array<long, 1> fft_grid;
        nda::h5_read(grp, "fft_grid", fft_grid);
        _rho_g = grids::truncated_g_grid(_ecut, fft_grid, _MF->recv());
        _vG_opt.emplace(ptree{}, false);
      } else {
        // app_log: the read path can run before the loggers are initialized,
        // where app_warning would abort.
        app_log(1, "[WARNING] thc_reader_t::read: THC file lacks 'ecut'/'fft_grid' datasets "
                   "(written by older versions); rho_g()/vG() will be unavailable.");
      }

      mf::check_nbnd_k_compatible(mf::read_stored_nbnd_k(grp), _MF->nbnd_k(), _nbnd, _eri_file);
      if (_expected_counts.has_value()) check_band_counts(grp);

      {
        std::vector<int> arng(2);  
        h5::h5_read(grp, "X_orbital_range", arng);
        utils::check(arng.size()==2 and arng[0]>=0 and arng[1]<=_nbnd,
                     "thc_reader::read(): Invalid X_orbital_range."); 
        x_range = nda::range(arng[0],arng[1]);
        h5::h5_read(grp, "Y_orbital_range", arng);
        utils::check(arng.size()==2 and arng[0]>=0 and arng[1]<=_nbnd,
                     "thc_reader::read(): Invalid Y_orbital_range."); 
        y_range = nda::range(arng[0],arng[1]);
      }
      nda::h5_read(grp, "interpolating_points", _rp);
      nda::h5_read(grp, "interpolating_vectors_G0", _Chi_head);
      nda::h5_read(grp, "dual_interpolating_vectors_G0", _Chi_bar_head);
      utils::check(_rp.shape(0) == _Np,
                   "thc_reader_t::read: rp.shape() != Np. Inconsistent dimensions from the precomputed THC-ERI.");

      if(_X_shm.shape() != std::array<long,4>{_ns_in_basis*_npol_in_basis, _nkpts, _Np, x_range.size()})
        _X_shm = make_collocation_shm(x_range.size());
      // every rank of the node reads its k range of the collocation matrix (spin/polarization, k, P, a)
      auto read_collocation = [&](auto& shm, std::string const& name) {
        auto Xloc = shm.local();
        // the slab reads below would accept a larger dataset: the shape is checked here (lengths: the four axes and re/im)
        auto lengths = h5::array_interface::get_dataset_info(grp, name).lengths;
        auto shape = Xloc.shape();
        utils::check(lengths.size() >= shape.size() && std::equal(shape.begin(), shape.end(), lengths.begin()),
                     "thc_reader_t::read: {} of {} does not have the shape of the collocation matrix of this run", name, _eri_file);
        auto [k0, k1] = itertools::chunk_range(0, long(Xloc.extent(1)), long(_mpi->node_comm.size()), long(_mpi->node_comm.rank()));
        shm.node_sync();
        for (long id = 0; id < long(Xloc.extent(0)) && k1 > k0; ++id) {
          auto X_k = Xloc(id, nda::range(k0, k1), nda::ellipsis{});
          nda::h5_read(grp, name, X_k, std::tuple{id, nda::range(k0, k1), nda::range::all, nda::range::all});
        }
        shm.node_sync();
      };
      _Timer.start("READ_X");
      read_collocation(_X_shm, "collocation_matrix");

      if(x_range != y_range) {
        if(not _Y_shm.has_value() or _Y_shm.value().shape() != std::array<long,4>{_ns_in_basis*_npol_in_basis, _nkpts, _Np, y_range.size()})
          _Y_shm = make_collocation_shm(y_range.size());
        read_collocation(_Y_shm.value(), "Y_collocation_matrix");
      }
      _Timer.stop("READ_X");

      const bool read_Z   = (_storage == eri_storage_e::incore);
      // Vxc is read for either storage mode: the build path keeps it resident under
      // outcore too, so gating it on incore would make a rebuild and a reread of the
      // same input disagree about has_Vxc().
      const bool read_Vxc = grp.has_dataset("Vxc");

      std::array<long, 3> q_pgrid = {1, 1, 1};
      if (read_Z or read_Vxc) {
        int np = _mpi->comm.size();
        long nqpools = utils::find_proc_grid_max_npools(np, _nqpts_ibz, 0.2);
        utils::check(nqpools > 0 and nqpools <= _nqpts_ibz, "thc_reader_t::read: nqpools <= 0 or nqpools > nqpts");
        utils::check(np % nqpools == 0, "thc_reader_t::read: comm.size() % nqpools != 0");
        int np_PQ = np / nqpools;
        int np_P = utils::find_proc_grid_min_diff(np_PQ, 1, 1);
        int np_Q = np_PQ / np_P;
        q_pgrid = {nqpools, np_P, np_Q};
      }

      _Timer.start("READ_V");
      if (read_Z) {
        _dZ = math::nda::make_distributed_array<Array_t<HOST_MEMORY,3>>(_mpi->comm, q_pgrid, {_nqpts_ibz, _Np, _Np});
        math::nda::h5_read(grp, "coulomb_matrix", _dZ);
      }

      if (read_Vxc) {
        _Vxc = math::nda::make_distributed_array<Array_t<HOST_MEMORY,3>>(_mpi->comm, q_pgrid, {_nqpts_ibz, _Np, _Np});
        math::nda::h5_read(grp, "Vxc", _Vxc.value());
        if (grp.has_dataset("Vxc_source")) {
          h5::h5_read(grp, "Vxc_source", _vxc_source);
        }
        app_log(1, "  THC: found a semilocal xc-kernel matrix (Vxc) in {}{}.", _eri_file,
                _vxc_source.empty() ? "" : fmt::format(" (from {})", _vxc_source));
      }

      _Timer.stop("READ_V");

      if (read_Z or read_Vxc) _mpi->comm.barrier();
      _Timer.stop("BUILD_TOTAL");

      print_thc_summary();
    }

    int read_Np() {
      int Np;
      h5::file file(_eri_file, 'r');
      h5::group grp(file);
      h5::h5_read(grp, "Np", Np);
      return Np;
    }

  public:
    // The q-independent collocation matrix
    /**
     * Collocation matrix for a given spin 'is', polarization 'ip' and k-point 'ik'
     */
    template<MEMORY_SPACE MEM = HOST_MEMORY>
    auto X(int is, int ip, int ik) const {
      _check_initialized("X");
      _Timer.start("READ_X");
      utils::check(is >= 0 and is < _ns, "Error in thc::reader_t::X(is,ip,ik): is out of bounds: is:{}",is);
      utils::check(ip >= 0 and ip < _npol, "Error in thc::reader_t::X(is,ip,ik): is out of bounds: ip:{}",ip);
      int id = is*_npol_in_basis+ip;
      if(_ns_in_basis == 1) id = std::min(ip,_npol_in_basis-1);
      else if(_npol_in_basis == 1) id = is;
      auto const& x_shm = _parent_view ? _parent_view->parent->_X_shm : _X_shm;
      auto Xsk = x_shm.local()(id, ik, nda::ellipsis{});
      _Timer.stop("READ_X");
      if constexpr (MEM == HOST_MEMORY) {
        return std::as_const(Xsk);  // to make sure it is not modified
      } else {
        return memory::to_memory_space<MEM>(Xsk); 
      }
    }

    template<MEMORY_SPACE MEM = HOST_MEMORY>
    auto X() const {
      _check_initialized("X");
      auto const& x_shm = _parent_view ? _parent_view->parent->_X_shm : _X_shm;
      if constexpr (MEM == HOST_MEMORY) {
        auto X_ = x_shm.local();
        return std::as_const(X_);
      } else {
        return memory::to_memory_space<MEM>(x_shm.local());
      }
    }

    // The q-independent collocation matrix
    template<MEMORY_SPACE MEM = HOST_MEMORY>
    auto Y(int is, int ip, int ik) const {
      _check_initialized("Y");
      if(x_range == y_range) {
        return X<MEM>(is,ip,ik);
      } else {
        auto const& y_shm = _parent_view ? _parent_view->parent->_Y_shm : _Y_shm;
        utils::check(y_shm.has_value(), "thc_reader::Y(is,ik): _Y_shm has no value.");
        utils::check(is >= 0 and is < _ns, "Error in thc::reader_t::Y(is,ip,ik): is out of bounds: is:{}",is);
        utils::check(ip >= 0 and ip < _npol, "Error in thc::reader_t::Y(is,ip,ik): is out of bounds: ip:{}",ip);
        _Timer.start("READ_X");
        int id = is*_npol_in_basis+ip;
        if(_ns_in_basis == 1) id = std::min(ip,_npol_in_basis-1);
        else if(_npol_in_basis == 1) id = is;
        auto Ysk = y_shm.value().local()(id, ik, nda::ellipsis{});
        _Timer.stop("READ_X");
        if constexpr (MEM == HOST_MEMORY) {
          return std::as_const(Ysk);  // to make sure it is not modified
        } else {
          return memory::to_memory_space<MEM>(Ysk);
        }
      }
    }

    template<MEMORY_SPACE MEM = HOST_MEMORY>
    auto Y() const {
      _check_initialized("Y");
      if(x_range == y_range) return X<MEM>();
      auto const& y_shm = _parent_view ? _parent_view->parent->_Y_shm : _Y_shm;
      utils::check(y_shm.has_value(), "thc_reader::Y(): _Y_shm has no value.");
      if constexpr (MEM == HOST_MEMORY) {
        auto Y_ = y_shm.value().local();
        return std::as_const(Y_);
      } else {
        return memory::to_memory_space<MEM>(y_shm.value().local());
      }
    }

    template<MEMORY_SPACE MEM = HOST_MEMORY>
    memory::array<MEM, ComplexType, 2> Z_same_q(int iq) const {
      _check_initialized("Z_same_q");
      if (_parent_view) {
        auto const& pv = *_parent_view;
        auto Zj = pv.parent->Z_same_q<HOST_MEMORY>(int(pv.q_to_ibz(iq)));
        nda::array<ComplexType, 2> Zq(_Np, _Np);
        pv.rotate_Z(iq, Zj, Zq);
        if constexpr (MEM == HOST_MEMORY) return Zq;
        else return memory::to_memory_space<MEM>(Zq);
      }
      _Timer.start("READ_V");
      nda::array<ComplexType, 2> Zq(_Np, _Np);
      if (_storage == eri_storage_e::incore) {
        math::nda::gather_sub_matrix(iq, 0, _dZ, &Zq);
        _dZ.communicator()->all_reduce_in_place_n(Zq.data(), Zq.size(), std::plus<>{});
      } else {
        if (_dZ.communicator()->rank()==0) {
          h5::file file(_eri_file, 'r');
          h5::group grp(file);
          nda::h5_read(grp, "coulomb_matrix", Zq,
                       std::tuple{iq, nda::range::all, nda::range::all});
        }
        _dZ.communicator()->all_reduce_in_place_n(Zq.data(), Zq.size(), std::plus<>{});
      }
      _Timer.stop("READ_V");
      if constexpr (MEM == HOST_MEMORY) {
        return Zq;
      } else {
        return memory::to_memory_space<MEM>(Zq);
      }
    }

    template<MEMORY_SPACE MEM = HOST_MEMORY>
    memory::array<MEM, ComplexType, 2> Z(int iq, bool same_q=false) const {
      _check_initialized("Z");
      if (same_q)
        return Z_same_q<MEM>(iq);
      if (_parent_view) {
        auto const& pv = *_parent_view;
        auto Zj = pv.parent->Z<HOST_MEMORY>(int(pv.q_to_ibz(iq)), false);
        nda::array<ComplexType, 2> Zq(_Np, _Np);
        pv.rotate_Z(iq, Zj, Zq);
        if constexpr (MEM == HOST_MEMORY) return Zq;
        else return memory::to_memory_space<MEM>(Zq);
      }
      _Timer.start("READ_V");
      nda::array<ComplexType, 2> Zq(_Np, _Np);
      if (_storage == eri_storage_e::incore) {
        int iq_at_ip = -1;
        for (int ip = 0; ip < _dZ.communicator()->size(); ++ip) {
          if (ip == _dZ.communicator()->rank()) iq_at_ip = iq;
          _dZ.communicator()->broadcast_n(&iq_at_ip, 1, ip);
          utils::check(iq_at_ip >= 0, "Error: iq_at_ip < 0");
          math::nda::gather_sub_matrix(iq_at_ip, ip, _dZ, &Zq);
        }
      } else {
        h5::file file(_eri_file, 'r');
        h5::group grp(file);
        nda::h5_read(grp, "coulomb_matrix", Zq,
                     std::tuple{iq, nda::range::all, nda::range::all});
      }
      _Timer.stop("READ_V");
      if constexpr (MEM == HOST_MEMORY) {
        return Zq;
      } else {
        return memory::to_memory_space<MEM>(Zq);
      }
    }

    // Gather Z(qj) of source (this reader, or the parent of this view) into a node-shared (Np, Np) buffer without
    // all_reduce or per-rank full-matrix copies. Collective on _mpi->comm.
    void gather_Z_to_shm(thc_reader_t const& source, long qj,
        math::shm::shared_array<nda::array_view<ComplexType, 2>>& sZj) const {
      sZj.win().fence();
      if (_mpi->comm.root()) {
        auto Zloc = sZj.local();
        if (source._storage == eri_storage_e::incore) {
          nda::array<ComplexType, 2> Zbuf(_Np, _Np);
          Zbuf() = ComplexType(0.0);
          math::nda::gather_sub_matrix(qj, 0, source._dZ, &Zbuf);
          Zloc() = Zbuf();
        } else {
          h5::file file(source._eri_file, 'r');
          h5::group grp(file);
          nda::h5_read(grp, "coulomb_matrix", Zloc,
                       std::tuple{qj, nda::range::all, nda::range::all});
        }
      } else if (source._storage == eri_storage_e::incore) {
        nda::array<ComplexType, 2> dummy;
        math::nda::gather_sub_matrix(qj, 0, source._dZ, &dummy);
      }
      if (_mpi->node_comm.root() && _mpi->internode_comm.size() > 1) {
        auto Zloc = sZj.local();
        _mpi->internode_comm.broadcast_n(Zloc.data(), Zloc.size(), 0);
      }
      sZj.win().fence();
    }

    // version that requires less communication
    template<MEMORY_SPACE MEM = HOST_MEMORY>
    memory::array<MEM, ComplexType, 2> Z(long iq, nda::range P_rng, nda::range Q_rng,
                                 long qpool_id, long nqpool,
                                 mpi3::communicator &q_intra_comm) const {
      _check_initialized("Z");
      if (_parent_view) {
        auto const& pv = *_parent_view;
        nda::array<ComplexType, 2> Z_PQ(P_rng.size(), Q_rng.size());
        Z_PQ() = 0.0;
        math::shm::shared_array<nda::array_view<ComplexType, 2>> sZj(*_mpi, {_Np, _Np});
        for (long iqpool = 0; iqpool < nqpool; ++iqpool) {
          long iqq = (qpool_id == iqpool and q_intra_comm.root()) ? iq : 0;
          _mpi->comm.all_reduce_in_place_n(&iqq, 1, std::plus<>{});
          gather_Z_to_shm(*pv.parent, pv.q_to_ibz(iqq), sZj);
          if (qpool_id == iqpool) {
            pv.rotate_Z_tile(iqq, sZj.local().data(), P_rng, Q_rng, Z_PQ.data());
          }
        }
        if constexpr (MEM == HOST_MEMORY) return Z_PQ;
        else return memory::to_memory_space<MEM>(Z_PQ);
      }
      _Timer.start("READ_V");
      nda::array<ComplexType, 2> Z_PQ(P_rng.size(), Q_rng.size());
      Z_PQ() = 0.0;
      if (_storage == eri_storage_e::incore) {
        for (long iqpool = 0; iqpool < nqpool; ++iqpool) {
          long iqq = (qpool_id==iqpool and q_intra_comm.root())? iq : 0;
          long ip  = (qpool_id==iqpool and q_intra_comm.root())? _mpi->comm.rank() : 0;
          _mpi->comm.all_reduce_in_place_n(&iqq, 1, std::plus<>{});
          _mpi->comm.all_reduce_in_place_n(&ip, 1, std::plus<>{});

          nda::array<ComplexType, 2> Zq;
          if (qpool_id == iqpool) {
            // CNY: improve this! not all processors need the entire matrix
            Zq = nda::array<ComplexType, 2>(_Np, _Np);
            Zq() = 0.0;
            math::nda::gather_sub_matrix(iqq, ip, _dZ, &Zq);
            q_intra_comm.all_reduce_in_place_n(Zq.data(), Zq.size(), std::plus<>{});
            Z_PQ = Zq(P_rng, Q_rng);
          } else {
            math::nda::gather_sub_matrix(iqq, ip, _dZ, &Zq);
          }
        }
      } else {
        h5::file file(_eri_file, 'r');
        h5::group grp(file);
        nda::h5_read(grp, "coulomb_matrix", Z_PQ, std::tuple{iq, P_rng, Q_rng});
      }

      _Timer.stop("READ_V");
      if constexpr (MEM == HOST_MEMORY) {
        return Z_PQ;
      } else {
        return memory::to_memory_space<MEM>(Z_PQ);
      }
    }


    // The parent Z(q_ibz) of every parent IBZ q in one node-shared (nqpts_ibz, Np, Np) array, for a caller that forms the images
    // on several q lists (fill_Z_tiles_from_parent takes it). Parent view only. Collective on _mpi->comm.
    auto parent_Z_to_shm() const {
      utils::check(_parent_view.has_value(), "thc_reader_t::parent_Z_to_shm: needs a parent view");
      const long nq_ibz = _parent_view->parent->nqpts_ibz();
      math::shm::shared_array<nda::array_view<ComplexType, 3>> sZ(*_mpi, {nq_ibz, _Np, _Np});
      math::shm::shared_array<nda::array_view<ComplexType, 2>> sZj(*_mpi, {_Np, _Np});
      for (long qj = 0; qj < nq_ibz; ++qj) {
        gather_Z_to_shm(*_parent_view->parent, qj, sZj);
        if (_mpi->node_comm.root()) sZ.local()(qj, nda::ellipsis{}) = sZj.local();
      }
      sZ.node_sync();
      return sZ;
    }

    // Z(q)[P_rng, Q_rng] for every q of q_list (rank-local list, any length) of a parent view, written to Z_loc(i, :, :),
    // from the parent Z(q_ibz) (parent_unfold_data_t::rotate_Z_tile). With parent_Z (from parent_Z_to_shm) the call is
    // rank-local, else one node-shared gather of Zj per parent IBZ q serves every rank and the call is collective on
    // _mpi->comm.
    template<typename Out>
    void fill_Z_tiles_from_parent(std::vector<long> const& q_list, nda::range P_rng, nda::range Q_rng, Out& Z_loc,
                                  math::shm::shared_array<nda::array_view<ComplexType, 3>> const* parent_Z = nullptr) const {
      auto const& pv = *_parent_view;
      const long nq_ibz = pv.parent->nqpts_ibz();
      std::optional<math::shm::shared_array<nda::array_view<ComplexType, 2>>> sZj;  // the gathered parent Z, without parent_Z
      if (!parent_Z) sZj.emplace(*_mpi, std::array<long, 2>{_Np, _Np});
      std::vector<std::vector<std::pair<long, long>>> q_by_ibz(nq_ibz);
      for (long iq_l = 0; iq_l < long(q_list.size()); ++iq_l)
        q_by_ibz[pv.q_to_ibz(q_list[iq_l])].push_back({iq_l, q_list[iq_l]});
      for (long qj = 0; qj < nq_ibz; ++qj) {
        if (!parent_Z) gather_Z_to_shm(*pv.parent, qj, *sZj);
        ComplexType const* Zj = parent_Z ? parent_Z->local().data() + qj * _Np * _Np : sZj->local().data();
        for (auto [iq_l, q] : q_by_ibz[qj]) pv.rotate_Z_tile(q, Zj, P_rng, Q_rng, Z_loc(iq_l, nda::ellipsis{}).data());
      }
    }


    // With use_cache = true (incore storage only), the redistributed array is kept and later
    // calls with the same (pgrid, bsize) copy it instead of redistributing. The cache is
    // one more distributed copy of the Coulomb matrix (nqpts_ibz*Np^2 complex) and stays
    // until release_dZ_cache(). Every call returns its own copy, since callers overwrite
    // it in place (U(q) -> U(R) in thc_hf).
    //
    // block = (origin, local shape) of this rank's (q, P, Q) block on pgrid, in place of the chunk layout of
    // (pgrid, bsize): the orbit-aligned layout of pivot_permutation (pivot_orbit_block). It is not cached: the
    // result is redistributed from _dZ on every call, so use_cache is ignored.
    template<MEMORY_SPACE MEM = HOST_MEMORY>
    auto dZ(std::array<long, 3> pgrid, std::array<long, 3> bsize = {0, 0, 0}, bool use_cache = false,
            std::optional<std::pair<std::array<long, 3>, std::array<long, 3>>> block = std::nullopt) const {
      _check_initialized("dZ");
      utils::check(not block.has_value() or MEM == HOST_MEMORY, "thc_reader_t::dZ: a block needs HOST_MEMORY");
      _Timer.start("READ_V");
      use_cache = use_cache and _storage == eri_storage_e::incore and not block.has_value();
      bool hit = use_cache and _dZ_cache.dZ.has_value()
                 and _dZ_cache.pgrid == pgrid and _dZ_cache.bsize == bsize;
      dArray_t<HOST_MEMORY,3> dZ_qPQ = hit ? *_dZ_cache.dZ :
          block.has_value() ?
          dArray_t<HOST_MEMORY,3>(std::addressof(_mpi->comm), pgrid, {_nqpts_ibz, _Np, _Np}, block->second,
                                  block->first, {1, 1, 1}) :
          math::nda::make_distributed_array<Array_t<HOST_MEMORY,3>>(_mpi->comm, pgrid, {_nqpts_ibz, _Np, _Np}, bsize);
      if (_parent_view) {
        if (not hit) {
          // Rotate the parent Z(q_ibz) to the local q range of the block
          std::vector<long> q_list;
          for (long q : dZ_qPQ.local_range(0)) q_list.push_back(q);
          auto Z_loc = dZ_qPQ.local();
          fill_Z_tiles_from_parent(q_list, dZ_qPQ.local_range(1), dZ_qPQ.local_range(2), Z_loc);
          if (use_cache) {
            _dZ_cache.pgrid = pgrid;
            _dZ_cache.bsize = bsize;
            _dZ_cache.dZ = dZ_qPQ;
          }
        }
      } else if (_storage == eri_storage_e::incore) {
        if (not hit) {
          math::nda::redistribute(_dZ, dZ_qPQ);
          if (use_cache) {
            _dZ_cache.pgrid = pgrid;
            _dZ_cache.bsize = bsize;
            _dZ_cache.dZ = dZ_qPQ;
          }
        }
      } else {
        auto q_rng = dZ_qPQ.local_range(0);
        auto P_rng = dZ_qPQ.local_range(1);
        auto Q_rng = dZ_qPQ.local_range(2);

        auto Z_loc = dZ_qPQ.local();
        for( auto [iq,q] : itertools::enumerate(q_rng) ) {
          auto Zq = Z(q);
          Z_loc(iq, nda::ellipsis{}) = Zq(P_rng, Q_rng);
        }
      }
      _Timer.stop("READ_V");
      if constexpr (MEM == HOST_MEMORY) {
        return dZ_qPQ;
      } else {
        auto dZ_qPQ_d = math::nda::make_distributed_array<Array_t<MEM,3>>(_mpi->comm, pgrid, {_nqpts_ibz, _Np, _Np}, bsize);  
        dZ_qPQ_d.local() = dZ_qPQ.local();
        return dZ_qPQ_d; 
      }
    }

    // ||Z(q)||_F^2 of every IBZ q of an in-core reader, from the stored blocks of the ranks (collective, one reduction of
    // nqpts_ibz doubles). Called by star_W_builder for the round-off floor of the realness check of W_c = W - Z.
    nda::array<double, 1> Z_norm2() const {
      _check_initialized("Z_norm2");
      utils::check(!_parent_view and _storage == eri_storage_e::incore, "thc_reader_t::Z_norm2: needs an in-core parent THC");
      nda::array<double, 1> norm2 = nda::zeros<double>(_nqpts_ibz);
      auto Z_loc = _dZ.local();
      for (auto [iq, q] : itertools::enumerate(_dZ.local_range(0)))
        for (auto const& z : Z_loc(iq, nda::ellipsis{})) norm2(q) += std::norm(z);
      _dZ.communicator()->all_reduce_in_place_n(norm2.data(), norm2.size(), std::plus<>{});
      return norm2;
    }

    // Semilocal xc-kernel matrix. Only meaningful in the direct (Hartree)
    // channel, where it adds to V(q); it is intentionally reachable only through
    // this accessor and never through Z()/dZ(), so it cannot leak into the
    // exchange channel, which contracts V(R) with the off-diagonal density.
    bool has_Vxc() const { return _Vxc.has_value(); }

    // Path of the kernel dump the stored Vxc was built from; empty when the THC file
    // predates Vxc_source. Used to reject reuse of a Vxc built from a different dump.
    std::string const& vxc_source() const { return _vxc_source; }

    // Vxc(q,P,Q) redistributed onto the requested processor grid, mirroring dZ().
    template<MEMORY_SPACE MEM = HOST_MEMORY>
    auto dVxc(std::array<long, 3> pgrid, std::array<long, 3> bsize = {0, 0, 0}) const {
      _check_initialized("dVxc");
      utils::check(_Vxc.has_value(),
                   "thc_reader_t::dVxc: no xc-kernel matrix. Build the THC with "
                   "Vxc_file set, or point 'save' at a THC file containing the "
                   "'Vxc' dataset.");
      auto dVxc_qPQ = math::nda::make_distributed_array<Array_t<HOST_MEMORY,3>>(_mpi->comm, pgrid, {_nqpts_ibz, _Np, _Np}, bsize);
      math::nda::redistribute(_Vxc.value(), dVxc_qPQ);
      if constexpr (MEM == HOST_MEMORY) {
        return dVxc_qPQ;
      } else {
        auto dVxc_qPQ_d = math::nda::make_distributed_array<Array_t<MEM,3>>(_mpi->comm, pgrid, {_nqpts_ibz, _Np, _Np}, bsize);
        dVxc_qPQ_d.local() = dVxc_qPQ.local();
        return dVxc_qPQ_d;
      }
    }

    // Vxc(q) for a single q, replicated on every rank.
    nda::array<ComplexType, 2> Vxc(int iq) const {
      _check_initialized("Vxc");
      utils::check(_Vxc.has_value(),
                   "thc_reader_t::Vxc: no xc-kernel matrix. Build the THC with "
                   "Vxc_file set, or point 'save' at a THC file containing the "
                   "'Vxc' dataset.");
      // gather_sub_matrix matches nothing for an out-of-range iq, which would
      // otherwise return a zero matrix instead of failing.
      utils::check(iq >= 0 and iq < _nqpts_ibz,
                   "thc_reader_t::Vxc: iq = {} out of range [0, {}).", iq, _nqpts_ibz);
      nda::array<ComplexType, 2> Vq(_Np, _Np);
      Vq() = ComplexType(0.0);
      math::nda::gather_sub_matrix(iq, 0, _Vxc.value(), &Vq);
      _mpi->comm.all_reduce_in_place_n(Vq.data(), Vq.size(), std::plus<>{});
      return Vq;
    }

    template<MEMORY_SPACE MEM = HOST_MEMORY>
    auto basis_head() const {
      if constexpr (MEM == HOST_MEMORY) {
        auto _C = _Chi_head();
        return std::as_const(_C);
      } else {
        return memory::to_memory_space<MEM>(_Chi_head);
      }
    }

    template<MEMORY_SPACE MEM = HOST_MEMORY>
    auto basis_bar_head() const
    {
      if constexpr (MEM == HOST_MEMORY) {
        auto _C = _Chi_bar_head();
        return std::as_const(_C);
      } else {
        return memory::to_memory_space<MEM>(_Chi_bar_head);
      }
    }

    bool initialized() const { return _initialized; }
    bool thc_builder_is_null() const { return _thc_builder_opt == std::nullopt; }

    // Truncated G-space grid (ecut, FFT mesh, reciprocal vectors) captured
    // from the thc builder at init time. Survives builder reset.
    grids::truncated_g_grid const& rho_g() const { return _rho_g; }
    // Centre of the Coulomb sphere V(q) was summed over: "origin" (|G|^2 <= 2 ecut) or "q" (|G - Q|^2 <= 2 ecut).
    // From the builder on the build path, from the THC file ("ecut_center", absent = "origin") on the read path.
    std::string const& ecut_center() const { return _ecut_center; }
    // Potential evaluator (defines v(G+q)) captured from the thc builder at
    // init time. Survives builder reset.
    pots::potential_t& vG() {
      utils::check(_vG_opt != std::nullopt,
                   "thc_reader_t::vG: potential not initialized; call init() first.");
      return _vG_opt.value();
    }

    // Saved interpolating-point indices on the FFT grid. Populated by both init
    // and read paths; use this instead of re-running interpolating_points() to
    // guarantee MPI-independent r_P (ordinary THC pivot selection can be slightly
    // MPI-nondeterministic at loose thresholds).
    auto const& ri() const { return _rp; }

    /**
     * Called by build() and build_from_CD() after the collocation matrix is gathered and before the THC file is written, so that a failed check leaves
     * no file: if the pivots are closed under the space group of an IBZ mean field, builds the pivot maps from the mesh of the
     * builder and aborts if X(k) differs from the permuted X(k_ibz) (pivot_collocation_defect). Other pivots are not checked.
     * build_isdf_only makes no Coulomb matrix and does not run it; a THC file read from disk is not checked (consistency of the
     * file with the mean field is a separate matter, independent of closed pivots).
     * Reads _X_shm directly, since X() needs _initialized.
     */
    void check_pivot_symmetry_at_build() {
      nda::array<long,1> rp_h(_rp.size());
      rp_h = _rp;
      auto mesh = _thc_builder_opt.value().get_rho_g().mesh();
      if (_nkpts_ibz >= _nkpts or not pivots_are_closed(*_MF, rp_h, mesh)) return;
      double t0 = MPI_Wtime();
      double defect = pivot_collocation_defect(*_MF, make_pivot_symmetry(*_MF, rp_h, mesh, &_mpi->node_comm), _X_shm.local(), _mpi->comm);
      app_log(2, "  Pivot symmetry: max |X(k) - phase * X(k_ibz)[perm]| / max |X| = {:.2e}, {:.3f} s", defect, MPI_Wtime() - t0);
      utils::check(defect <= pivot_collocation_tol,
                   "thc_reader_t: X(k) is not the permuted X(k_ibz) (relative defect {:.3e}). "
                   "Pivot closure or the symmetry conventions are violated.", defect);
    }

    /**
     * Permutation and phase maps of the pivots under the space group, built on first use (aborts if the pivots
     * are not closed under the group). The tables are one copy per node (collective over all ranks of the reader, as the kernels that
     * call it are). Called by the permutation kernels once per run.
     */
    pivot_symmetry_t const& pivot_symmetry() const {
      if (not _pivot_symmetry.has_value()) {
        nda::array<long,1> rp(_rp.size());
        rp = _rp;
        _pivot_symmetry = make_pivot_symmetry(*_MF, rp, _rho_g.mesh(), &_mpi->node_comm);
      }
      return _pivot_symmetry.value();
    }
    /// Limit of check_V_symmetry, the relative L2 distance of V(q) from its little-group average: a THC built with
    /// thc_symmetry = True averages V(q) and stays at round-off (6e-16), one built without it is at 2e-8 or more.
    static constexpr double V_symmetry_tolerance = 1e-10;

    /**
     * Abort unless V(q) has the symmetry of the magnetic little group of every IBZ q: ||avg V(q) - V(q)|| <=
     * V_symmetry_tolerance ||V(q)|| (average_little_group_columns), and unless the pivots are closed under the group
     * (pivot_symmetry). A THC built with thc_symmetry = True averages V(q) over that group and the symmetry paths of the
     * ground state and of linear response assume it; a THC file does not record how it was made. Called for every run
     * with thc_symmetry = True (make_thc, mbpt, run_lr_calc, run_lr_efield_calc); measured once per reader, a full-BZ view
     * measures its parent. Collective on _mpi->comm.
     */
    void check_V_symmetry() const {
      _check_initialized("check_V_symmetry");
      thc_reader_t const& thc = _parent_view ? *_parent_view->parent : *this;
      if (thc._V_symmetry_checked) return;
      double t0 = MPI_Wtime(), worst = 0.0;
      // 1. the pivot maps, and V(q) of one IBZ q at a time in node-shared memory
      auto const& ps = thc.pivot_symmetry();
      auto symm_list = thc._MF->symm_list();
      auto q_crys = qpts_to_crystal(*thc._MF, thc._MF->Qpts_ibz());
      math::shm::shared_array<nda::array_view<ComplexType, 2>> sV(*_mpi, {_Np, _Np});
      auto [Q0, Q1] = itertools::chunk_range(0, long(_Np), long(_mpi->comm.size()), long(_mpi->comm.rank()));
      nda::array<ComplexType, 2> V_avg(_Np, Q1 - Q0);
      for (long iq = 0; iq < thc._nqpts_ibz; ++iq) {
        gather_Z_to_shm(thc, iq, sV);
        // 2. |avg V - V|^2 and |V|^2, the columns Q split over the ranks
        auto rep = make_little_group_rep(ps, symm_list, q_crys(iq, nda::range::all));
        auto [diff, norm] = average_little_group_columns(rep, sV.local(), nda::range(Q0, Q1), V_avg);
        std::array<double, 2> sums = {diff, norm};
        _mpi->comm.all_reduce_in_place_n(sums.data(), 2, std::plus<>{});
        double defect = std::sqrt(sums[0] / sums[1]);
        utils::check(defect <= V_symmetry_tolerance,
                     "thc_symmetry = True, but the THC was made without the symmetry: V(q) of IBZ point {} (q = ({:.4f}, "
                     "{:.4f}, {:.4f}) crystal) breaks the symmetry of its little group by {:.1e} (relative L2, limit {:.0e}). "
                     "Delete the THC file{}{} and make the THC and the ground state again with thc_symmetry = True.",
                     iq, q_crys(iq, 0), q_crys(iq, 1), q_crys(iq, 2), defect, V_symmetry_tolerance, thc._eri_file.empty() ? "" : " ",
                     thc._eri_file);
        worst = std::max(worst, defect);
      }
      thc._V_symmetry_checked = true;
      app_log(2, "  THC symmetry: largest relative defect of V(q) under its little group {:.1e}, {:.3f} s", worst,
              MPI_Wtime() - t0);
    }

    int Np() const { return _Np; }
    int nkpts() const { return _nkpts; }
    int nkpts_ibz() const { return _nkpts_ibz; }
    int nqpts() const { return _nqpts; }
    int nqpts_ibz() const { return _nqpts_ibz; }
    int ns() const { return _ns; }
    int ns_in_basis() const { return _ns_in_basis; }
    int npol() const { return _npol; }
    int npol_in_basis() const { return _npol_in_basis; }
    int nbnd() const { return _nbnd; }
    int nbnd_aux() const { return 0; }
    std::string& set_X_type() { return _X_type; }
    const std::string thc_X_type() const { return _X_type; }
    /// The THC of the symmetry-reduced mean field behind a full-BZ view (make_parent_unfold_view). The view does not own
    /// it: whoever built the view keeps it alive as long as the view (ThcCoulomb.full_bz_view holds a shared_ptr).
    thc_reader_t const& parent_thc() const {
      utils::check(_parent_view.has_value(), "thc_reader_t::parent_thc: this THC is not a full-BZ view.");
      return *_parent_view->parent;
    }
    thc_reader_t& parent_thc() { return const_cast<thc_reader_t&>(std::as_const(*this).parent_thc()); }

    // True when the Coulomb matrix _dZ is held in memory (incore), so a redistribute
    // in dZ() reuses resident data rather than re-reading from disk.
    bool dZ_incore() const { return _parent_view ? _parent_view->parent->dZ_incore() : (_storage == eri_storage_e::incore); }
    void release_dZ_cache() const { _dZ_cache.dZ.reset(); }
    std::string filename() const { return _eri_file; }
    //mpi3::communicator* comm() const { return std::addressof(_mpi->comm); }
    auto& MF() const { return _MF; }
    auto& mpi() const { return _mpi; }
    auto X_orbital_range() const { return x_range; }
    auto Y_orbital_range() const { return y_range; }

    void print_timers() const {
      app_log(2, "\n  THC-READER timers");
      app_log(2, "  -----------------");
      app_log(2, "    BUILD:                {0:.3f} sec", _Timer.elapsed("BUILD_TOTAL"));
      app_log(2, "    READ_X:               {0:.3f} sec", _Timer.elapsed("READ_X"));
      app_log(2, "    READ_V:               {0:.3f} sec\n", _Timer.elapsed("READ_V"));
    }

  private:
    /// Breakdown of BUILD_GATHER (X and Y gathers together) by gather_to_shm phase; printed by the three build paths.
    void print_gather_timers() const {
      app_log(2, "        - zero fill:                 {0:.3f} sec  ({1} calls; none if the tiles are allgathered)", _Timer.elapsed("GATHER_SHM_ZERO"), _Timer.number_of_calls("GATHER_SHM_ZERO"));
      app_log(2, "        - local assign (transposed): {0:.3f} sec", _Timer.elapsed("GATHER_SHM_ASSIGN"));
      app_log(2, "        - barrier before the exchange (skew): {0:.3f} sec", _Timer.elapsed("GATHER_SHM_SKEW"));
      app_log(2, "        - internode exchange:        {0:.3f} sec", _Timer.elapsed("GATHER_SHM_INTERNODE"));
      app_log(2, "        - trailing barrier:          {0:.3f} sec", _Timer.elapsed("GATHER_SHM_BARRIER"));
    }

    /// Node-shared striped (s,k,Np,norb) array for the collocation matrix X or Y. Striped so that the zero fill and the
    /// first touch run on all ranks of the node, not on the one rank that owns a single window file. The constructor
    /// does not zero it (zero_init = false): gather_to_shm writes every element (it zero-fills only on its all_reduce path).
    sArray_t<Array_view_t<HOST_MEMORY,4>> make_collocation_shm(long norb) {
      return sArray_t<Array_view_t<HOST_MEMORY,4>>(*_mpi, {_ns_in_basis*_npol_in_basis, _nkpts, _Np, norb},
                                                   /*zero_init=*/false, /*striped=*/true);
    }

    /// Replicates the distributed X(s,k,a,u) into the node-shared _X_shm(s,k,u,a), transposing while each rank
    /// assigns its local block. Called by build/build_from_CD/build_isdf_only once per build, on all ranks.
    void gather_X_shm(math::nda::DistributedArrayOfRank<4> auto &dXa) {
      long norb = x_range.size();
      if(_X_shm.shape() != std::array<long,4>{_ns_in_basis*_npol_in_basis, _nkpts, _Np, norb} )
        _X_shm = make_collocation_shm(norb);
      math::nda::gather_to_shm(dXa, _X_shm, &_Timer, /*transpose_last_two=*/true);
    }

    /// Same as gather_X_shm, for Y (only when y_range != x_range).
    void gather_Y_shm(math::nda::DistributedArrayOfRank<4> auto &dXb) {
      long norb = y_range.size();
      if( not _Y_shm.has_value() or
          _Y_shm.value().shape() != std::array<long,4>{_ns_in_basis*_npol_in_basis, _nkpts, _Np, norb} )
        _Y_shm = make_collocation_shm(norb);
      math::nda::gather_to_shm(dXb, _Y_shm.value(), &_Timer, /*transpose_last_two=*/true);
    }

    void isdf_check(dArray_t<HOST_MEMORY, 3> const& dzeta_qur) {

      utils::check(_nkpts==1, "isdf_check: currently only supports gamma point. ");

      auto zeta = math::nda::make_distributed_array<Array_t<HOST_MEMORY, 3>>(
          _mpi->comm, {1, 1, _mpi->comm.size()}, dzeta_qur.global_shape());
      math::nda::redistribute(dzeta_qur, zeta);

      auto r_rng = zeta.local_range(2);

      auto sphi_ir = math::shm::make_shared_array<Array_view_t<HOST_MEMORY, 2>>(
          *_mpi, {_nbnd, _MF->nnr()});
      if (_mpi->node_comm.root())
        _MF->get_orbital_set('r', 0, 0, nda::range(_nbnd), sphi_ir.local());
      _mpi->comm.barrier();

      auto zeta_loc = zeta.local();
      auto phi_ir = sphi_ir.local();
      auto phi_ui = _X_shm.local();
      nda::array<ComplexType, 1> rho_fit_r(r_rng.size());
      nda::array<RealType, 1> error_r(r_rng.size());
      double max_diff = -1;
      for (size_t i=0; i<_nbnd; ++i) {
        for (size_t j=0; j<_nbnd; ++j) {
          rho_fit_r() = 0.0;
          for (size_t u=0; u<_Np; ++u)
            rho_fit_r += std::conj(phi_ui(0,0,u,i)) * phi_ui(0,0,u,j) * zeta_loc(0,u,nda::range::all);

          for( auto [ir,r] : itertools::enumerate(r_rng) )
            error_r(ir) = std::abs( std::conj(phi_ir(i, r)) * phi_ir(j, r) - rho_fit_r(ir) );
          max_diff = std::max(max_diff, nda::max_element(error_r));
        }
      }
      double max_diff_global = _mpi->comm.max(max_diff);
      app_log(1, "\nMaximum error of ISDF: {}\n", max_diff_global);
      _mpi->comm.barrier();
    }

  private:
    std::shared_ptr<mf::MF> _MF;
    std::shared_ptr<utils::mpi_context_t<mpi3::communicator>> _mpi;
    // where to perform THC evaluation
    MEMORY_SPACE _MEM_EVAL = DEFAULT_MEMORY_SPACE;
    // whether the thc integrals has been initialized
    bool _initialized = false;
    // eri storage type: incore or outcore
    eri_storage_e _storage;
    // file to store eris
    std::string _eri_file;
    // eri format to store
    std::string _format;
    std::string _cd_dir;     // directory for CD eris;
    // Optional h5 file holding precomputed interpolating (pivot) points; when set,
    // build() reuses those pivots instead of running the pivoted-Cholesky search.
    std::string _pivot_file;
    std::string _X_type;

    std::optional<thc> _thc_builder_opt;
    std::optional<thc_band_counts_t> _expected_counts; // counts an existing file must have (read path)
    // Plane-wave cutoff. Captured from the builder on the build path; read from
    // the THC checkpoint ("ecut") on the read path.
    double _ecut = 0.0;
    std::string _ecut_center = "origin";   // centre of the Coulomb sphere of V(q): "origin" or "q"
    // rho_g and vG copied from the thc builder before it is reset at the end of
    // init(). Persisted so downstream consumers can still apply √v(G+q) after
    // the builder is gone.
    grids::truncated_g_grid   _rho_g;
    std::optional<pots::potential_t> _vG_opt;

    int _Np;
    int _nkpts;
    int _nkpts_ibz;
    int _nqpts;
    int _nqpts_ibz;
    int _ns;
    int _ns_in_basis;
    int _nbnd;
    int _npol;
    int _npol_in_basis;
    bool _get_Sinv_Ivec;
    nda::range x_range;
    nda::range y_range;

    // add option to keep data on device or on host memory with INCORE
    // keep everything as optionals to keep things simple

    dArray_t<HOST_MEMORY,3> _dZ;
    // _dZ redistributed by dZ(pgrid, bsize, use_cache = true). Copying the reader leaves
    // the copy's cache empty, so a copy never silently duplicates it; a move keeps it.
    struct dZ_cache_t {
      std::array<long,3> pgrid{0,0,0};
      std::array<long,3> bsize{0,0,0};
      std::optional<dArray_t<HOST_MEMORY,3>> dZ;
      dZ_cache_t() = default;
      dZ_cache_t(dZ_cache_t const&) {}
      dZ_cache_t& operator=(dZ_cache_t const&) { dZ.reset(); return *this; }
      dZ_cache_t(dZ_cache_t&& o) noexcept
          : pgrid(o.pgrid), bsize(o.bsize), dZ(std::exchange(o.dZ, std::nullopt)) {}
      dZ_cache_t& operator=(dZ_cache_t&& o) noexcept {
        pgrid = o.pgrid; bsize = o.bsize; dZ = std::exchange(o.dZ, std::nullopt);
        return *this;
      }
    };
    mutable dZ_cache_t _dZ_cache;
    // Semilocal xc-kernel matrix Vxc(q,P,Q), same shape and distribution as _dZ.
    // Present only when the THC was built with Vxc_file, or read from a THC
    // checkpoint that carries the "Vxc" dataset. Deliberately NOT merged into
    // _dZ: Vxc is only defined in the direct (Hartree) channel, and dZ() feeds
    // the exchange channel as well.
    std::optional<dArray_t<HOST_MEMORY,3>> _Vxc;
    // Kernel dump _Vxc was built from, when the THC file records it.
    std::string _vxc_source;
    // Used if storing in HOST_MEMORY
    sArray_t<memory::array_view<HOST_MEMORY, ComplexType, 4>> _X_shm;
    std::optional<sArray_t<memory::array_view<HOST_MEMORY, ComplexType, 4>>> _Y_shm;

    std::optional<dArray_t<HOST_MEMORY,3>> _dSinv_Ivec; 
    memory::array<HOST_MEMORY, ComplexType, 2> _Chi_head;
    memory::array<HOST_MEMORY, ComplexType, 2> _Chi_bar_head;
    memory::array<HOST_MEMORY, long, 1> _rp;
    mutable std::optional<pivot_symmetry_t> _pivot_symmetry;
    mutable bool _V_symmetry_checked = false;   // true once check_V_symmetry passed for this V

    struct parent_unfold_data_t {
      thc_reader_t* parent = nullptr;
      nda::array<long, 1> q_to_ibz;
      nda::array<int, 1> q_sign;
      nda::array<long, 2> u_q;
      nda::array<ComplexType, 2> a_q;

      // Z(q)[P_rng, Q_rng] (row-major) from the Np x Np parent matrix Zj = Z(q_ibz):
      // Z(q)_PQ = a_P conj(a_Q) Zj(u_P, u_Q), with Zj conjugated if q_sign < 0
      void rotate_Z_tile(long q, ComplexType const* Zj, nda::range P_rng, nda::range Q_rng, ComplexType* Z) const {
        const long Np = u_q.extent(1), nQ = Q_rng.size();
        const bool conj_z = (q_sign(q) < 0);
        std::vector<long> uQ(nQ);
        std::vector<ComplexType> conj_aQ(nQ);
        for (long b = 0; b < nQ; ++b) {
          const long l = Q_rng.first() + b;
          uQ[b] = u_q(q, l);
          conj_aQ[b] = std::conj(a_q(q, l));
        }
        for (long a = 0; a < P_rng.size(); ++a) {
          const long p = P_rng.first() + a;
          const auto ap = a_q(q, p);
          auto const* zrow = Zj + u_q(q, p) * Np;
          auto* row = Z + a * nQ;
          if (conj_z)
            for (long b = 0; b < nQ; ++b) row[b] = ap * conj_aQ[b] * std::conj(zrow[uQ[b]]);
          else
            for (long b = 0; b < nQ; ++b) row[b] = ap * conj_aQ[b] * zrow[uQ[b]];
        }
      }
      void rotate_Z(long iq, nda::array<ComplexType, 2> const& Zj, nda::array<ComplexType, 2>& Zq) const {
        const nda::range all_P(u_q.extent(1));
        rotate_Z_tile(iq, Zj.data(), all_P, all_P, Zq.data());
      }
    };
    std::optional<parent_unfold_data_t> _parent_view;

    // Private constructor for make_parent_unfold_view (zero copy of _X_shm / _dZ).
    thc_reader_t(std::shared_ptr<mf::MF> full_mf, thc_reader_t& parent_thc)
      : _MF(std::move(full_mf)), _mpi(_MF->mpi()),
        _MEM_EVAL(parent_thc._MEM_EVAL),
        _initialized(true),
        _storage(eri_storage_e::incore),
        _eri_file(parent_thc._eri_file),
        _format(parent_thc._format),
        _X_type(parent_thc._X_type),
        _ecut(parent_thc._ecut),
        _rho_g(parent_thc._rho_g),
        _Np(parent_thc._Np),
        _nkpts(_MF->nkpts()), _nkpts_ibz(_MF->nkpts_ibz()),
        _nqpts(_MF->nqpts()), _nqpts_ibz(_MF->nqpts_ibz()),
        _ns(_MF->nspin()), _ns_in_basis(_MF->nspin_in_basis()), _nbnd(_MF->nbnd()),
        _npol(_MF->npol()), _npol_in_basis(_MF->npol_in_basis()),
        _get_Sinv_Ivec(false),
        x_range(parent_thc.x_range), y_range(parent_thc.y_range),
        _dZ(math::nda::make_distributed_array<Array_t<HOST_MEMORY, 3>>(_mpi->comm, {_mpi->comm.size(), 1, 1}, {_mpi->comm.size(), 1, 1})),
        _X_shm(math::shm::make_shared_array<Array_view_t<HOST_MEMORY, 4>>(*_mpi, {1, 1, 1, 1})),
        _Y_shm(std::nullopt),
        _dSinv_Ivec(std::nullopt),
        _Chi_head(_nqpts, _Np), _Chi_bar_head(_nqpts, _Np),
        _rp(parent_thc._rp),
        _Timer()
    {
      auto const& pmf = *parent_thc._MF;
      auto symm_list = pmf.symm_list();
      const long nq_ibz = pmf.nqpts_ibz();
      auto q_full_crys = qpts_to_crystal(*_MF, _MF->Qpts());
      auto q_ibz_crys = qpts_to_crystal(pmf, pmf.Qpts_ibz());
      nda::array<long, 1> mesh(_rho_g.mesh());
      const auto op_img = detail::pivot_permutations(symm_list, _rp, mesh, detail::sorted_pivot_list(_rp));

      parent_unfold_data_t pv;
      pv.parent = &parent_thc;
      pv.q_to_ibz.resize(_nqpts);
      pv.q_sign.resize(_nqpts);
      pv.u_q.resize(_nqpts, _Np);
      pv.a_q.resize(_nqpts, _Np);

      nda::array<ComplexType, 1> ph_q(_Np), ph_qj(_Np);
      nda::array<double, 1> y_pos(3), qj_vec(3);
      auto const& ch_p = parent_thc.basis_head();
      auto const& chb_p = parent_thc.basis_bar_head();

      for (long q = 0; q < _nqpts; ++q) {
        long found_qj = -1, found_g = -1;
        int found_s = 0;
        for (int s : {1, -1}) {
          for (long qj = 0; qj < nq_ibz && found_qj < 0; ++qj) {
            for (size_t g = 0; g < symm_list.size(); ++g) {
              auto const& Rinv = symm_list[g].Rinv;
              double maxd = 0.0;
              for (int a = 0; a < 3; ++a) {
                double y = Rinv(0, a) * q_ibz_crys(qj, 0) + Rinv(1, a) * q_ibz_crys(qj, 1) + Rinv(2, a) * q_ibz_crys(qj, 2);
                maxd = std::max(maxd, std::abs(double(s) * y - q_full_crys(q, a)));
              }
              if (maxd < 1e-8) {
                found_qj = qj;
                found_g = long(g);
                found_s = s;
                break;
              }
            }
          }
          if (found_qj >= 0) break;
        }
        utils::check(found_qj >= 0,
                     "thc_reader_t::make_parent_unfold_view: no exact unwrapped q-route for q={} ({}, {}, {})",
                     q, q_full_crys(q, 0), q_full_crys(q, 1), q_full_crys(q, 2));
        pv.q_to_ibz(q) = found_qj;
        pv.q_sign(q) = found_s;
        auto img = op_img(found_g, nda::range::all);
        for (int a = 0; a < 3; ++a) {
          y_pos(a) = double(found_s) * q_full_crys(q, a);  // = q_j R_g^{-1}
          qj_vec(a) = q_ibz_crys(found_qj, a);
        }
        utils::rspace_phase_factor(y_pos, mesh, _rp, ph_q);
        utils::rspace_phase_factor(qj_vec, mesh, _rp, ph_qj);
        const bool conj_y = (found_s < 0);
        for (long p = 0; p < _Np; ++p) {
          const long up = img(p);
          auto phase = ph_q(p) / ph_qj(up);
          if (conj_y) phase = std::conj(phase);
          pv.u_q(q, p) = up;
          pv.a_q(q, p) = phase;
          auto y_head = ch_p(found_qj, up);
          auto yb_head = chb_p(found_qj, up);
          _Chi_head(q, p) = std::conj(phase) * (conj_y ? std::conj(y_head) : y_head);
          _Chi_bar_head(q, p) = std::conj(phase) * (conj_y ? std::conj(yb_head) : yb_head);
        }
      }
      _parent_view.emplace(std::move(pv));
      // The Coulomb kernel definition of the parent: the centre of the V(q) sphere and the evaluator of v(G+q), both
      // read by lr_thc::compute_delta_V. _Vxc is left empty: a view has no xc kernel (run_lr rejects include_xc).
      _ecut_center = parent_thc._ecut_center;
      _vG_opt = parent_thc._vG_opt;
    }

    mutable utils::TimerManager _Timer;
  };

} // methods

#endif //COQUI_THC_READER_T_HPP
