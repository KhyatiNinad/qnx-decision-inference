/*
 * trace_markers.h - Lightweight QNX kernel TraceEvent instrumentation hooks.
 * QNX is a descriptor only. Not affiliated with BlackBerry/QNX.
 */
#pragma once

#ifdef __QNXNTO__
#include <sys/trace.h>
#endif

namespace detinfer {

inline void emit_trace_marker(const char* label) noexcept {
#ifdef __QNXNTO__
    if (label) {
        (void)TraceEvent(_NTO_TRACE_INSERTUSRSTREVENT, 1, label);
    }
#else
    (void)label;
#endif
}

} // namespace detinfer
