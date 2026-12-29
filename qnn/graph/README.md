# Ventuno Q offline step graph build

Mimi applies ELU to individual values. Moving ELU before a channel swap
gives HTP a chance to remove layout conversions between convolutions.
The adapter keeps the original transpose for any other consumers. It
forwards prefill and unmatched nodes unchanged.

Use Linux x86-64 with g++, the QAIRT 2.51.0.260929 host dependencies
and QAIRT_ROOT pointing at the extracted SDK. Pass build.sh the original
prefill DLC, step DLC and a new output directory, in that order. Both
DLCs must come from the same model. The graph names are prefill and step.

The script builds control.bin through the stock backend and candidate.bin
through a composition adapter that delegates to the same backend. The
adapter never runs on the board. Both builds use the v75 compiler target
and its SDK default SoC code 57. This is a compiler preset, not a QCS8275
identifier. Check both logs. This SDK reports an unexpected GraphHtpSettings
option 66 on both paths even when the contexts build and execute.

Check the reported count before testing. The nine matching Ventuno exports
moved ten ELUs each. The 31M export already had this layout and produced
identical control and candidate files. Keep the original for zero matches.
Verify PCM parity and measure both contexts on the board with identical
bundle metadata and runner settings before considering a replacement.

For a host-only test, compile test.cpp with C++17, the SDK include/QNN
directory, assertions enabled and libdl. It checks the emitted edges and
the pass-through behavior for another permutation and a non-step graph.
