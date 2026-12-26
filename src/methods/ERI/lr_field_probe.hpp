#ifndef COQUI_LR_FIELD_PROBE_HPP
#define COQUI_LR_FIELD_PROBE_HPP

#include "utilities/Timer.hpp"

namespace methods {

/// Sub-timers that the field pair kernels (lift_response_pairs, response_pairs::inverse) report into. `timer` may be null.
struct field_probe_t {
  utils::TimerManager* timer = nullptr;
  void start(const char* name) const { if (timer) timer->start(name); }
  void stop(const char* name) const { if (timer) timer->stop(name); }
};

/// Names of the field-kernel sub-timers added by `field_probe_t` users; register them in the kernel's TimerManager.
inline constexpr const char* field_subtimer_names[] = {"FIELD_FFT", "FIELD_UNPACK", "FIELD_MIRROR", "FIELD_W_SLAB", "FIELD_W_GATHER",
                                                       "P2A_GEMM", "P2A_SYNC", "P2A_GATHER"};

}  // namespace methods

#endif
