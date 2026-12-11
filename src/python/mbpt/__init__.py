"""
==========================================================================
CoQuí: Correlated Quantum ínterface

Copyright (c) 2022-2026 Simons Foundation & The CoQuí developer team

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==========================================================================
"""

from .mbpt_driver import (
    run_hf, run_gw, run_evgw, run_qpgw, run_lr, run_lr_g0w0, run_lr_qpgw, run_lr_hf,
    lr_qp_approx,
    hf_evaluate, run_lr_gw_sigma_DeltaG, gw_evaluate_sigma,
    run_lr_gw_Pi, gw_evaluate_Pi,
    run_lr_gw_W, gw_evaluate_W_from_Pi,
    run_lr_gw_sigma_DeltaW, gw_evaluate_sigma_with_W,
    compute_eps_inv_head,
)
from coqui._lib.mbpt_module import release_lr_W_cache
from .chi_driver import run_chi
from .efield_driver import run_lr_efield
from .phonon_driver import run_phonon
from .lr_driver import (
    calculate_kpq_map,
    lr_DeltaH0_from_thc_aux,
    read_lr_results,
    read_lr_hessian,
    METHOD_KERNEL,
    resolve_kernel,
)

__all__ = [
    "run_hf", "run_gw", "run_evgw", "run_qpgw",
    # Linear response
    "run_lr",
    "release_lr_W_cache",
    "run_lr_g0w0",
    "run_lr_qpgw",
    "run_lr_hf",
    "lr_qp_approx",
    "hf_evaluate",
    # LR-GW
    "run_lr_gw_sigma_DeltaG",
    "gw_evaluate_sigma",
    # LR-Pi
    "run_lr_gw_Pi",
    "gw_evaluate_Pi",
    # LR-W
    "run_lr_gw_W",
    "gw_evaluate_W_from_Pi",
    # LR-GW full (term 2)
    "run_lr_gw_sigma_DeltaW",
    "gw_evaluate_sigma_with_W",
    "compute_eps_inv_head",
    "calculate_kpq_map",
    "lr_DeltaH0_from_thc_aux",
    "read_lr_results",
    "read_lr_hessian",
    "METHOD_KERNEL",
    "resolve_kernel",
    # Charge susceptibility / dielectric matrix
    "run_chi",
    # Electronic dielectric tensor from Q = 0 LR solves
    "run_lr_efield",
    "run_phonon",
]
