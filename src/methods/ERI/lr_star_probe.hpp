#ifndef COQUI_LR_STAR_PROBE_HPP
#define COQUI_LR_STAR_PROBE_HPP

#include "utilities/Timer.hpp"

namespace methods {

/// Sub-timers that the pair kernels of the response stars (lift_response_pairs, response_pairs::inverse) report into. `timer` may be null.
struct star_probe_t {
  utils::TimerManager* timer = nullptr;
  void start(const char* name) const { if (timer) timer->start(name); }
  void stop(const char* name) const { if (timer) timer->stop(name); }
};

/// Names of the sub-timers added by `star_probe_t` users; register them in the kernel's TimerManager.
inline constexpr const char* star_subtimer_names[] = {"STAR_FFT", "STAR_UNPACK", "STAR_MIRROR", "STAR_W_SLAB", "STAR_W_GATHER",
                                                      "P2A_GEMM", "P2A_SYNC", "P2A_GATHER"};

}  // namespace methods

#endif
