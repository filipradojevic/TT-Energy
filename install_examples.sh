#!/bin/bash
# Adds the measurement programs to a tt-metal checkout and builds them.
#   Usage: TT_METAL_HOME=/path/to/tt-metal bash install_examples.sh
# Requires tt-metal already built with ./build_metal.sh (build_Release). The programs are added as programming examples,
# so their kernels are found as tt_metal/programming_examples/<name>/kernels/... at run time (OVERRIDE_KERNEL_PREFIX).
#   prim               compute kernels: floor, kernel ladder (lad), operation timing (opf), stage timing (opcal)
#   floorx             floor power of a running program that moves and computes nothing (FX_MODE one/dm/all), pod* plans
#   dmcal              DRAM read / write paths
#   nocx               core-to-core transfers and multicast
#   high_power_matmul  warm-up kernel and matmul variants; see patches/high_power_matmul.patch for the changes we made
#   ex2, ex3           validation set A (binary element-wise kernels, our and tt-metal kernels; plans/r30val/binval_*)
#   ttnnop             launcher + ttnn_op_run.py: one TT-NN operation as a workload (validation sets B and N)
set -eu
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); . "$REPO/config.sh"
PE=$TTM/tt_metal/programming_examples
[ -d "$PE" ] || { echo "no tt-metal checkout at $TTM (set TT_METAL_HOME)"; exit 1; }
[ -d "$TTM/build_Release" ] || { echo "build tt-metal first: cd $TTM && ./build_metal.sh"; exit 1; }
# check the build tools before touching the checkout (new sources next to old binaries fail only at run time)
command -v ninja >/dev/null || { echo "ninja not found (tt-metal's build_metal.sh needs it too)"; exit 1; }
need=$(grep -m1 -oiE 'cmake_minimum_required\(VERSION [0-9]+(\.[0-9]+)*' "$TTM/CMakeLists.txt" | grep -oE '[0-9]+(\.[0-9]+)*$' || true)
have=$(cmake --version 2>/dev/null | grep -m1 -oE '[0-9]+\.[0-9]+(\.[0-9]+)?' || true)
[ -n "$have" ] && [ "$(printf '%s\n' "${need:-0}" "$have" | sort -V | head -1)" = "${need:-0}" ] ||
  { echo "cmake ${need:+>= $need }not found (found: ${have:-none})"; exit 1; }
for d in prim floorx dmcal nocx high_power_matmul ex2 ex3; do
  if [ -d "$PE/$d" ] && ! diff -rq "$REPO/examples/$d" "$PE/$d" >/dev/null; then
    echo "note: $PE/$d exists and differs; saving it as $d.orig"; rm -rf "$PE/$d.orig"; mv "$PE/$d" "$PE/$d.orig"
  fi
  cp -R "$REPO/examples/$d" "$PE/"
  grep -q "add_subdirectory(\${CMAKE_CURRENT_SOURCE_DIR}/$d)" "$PE/CMakeLists.txt" ||
    echo "add_subdirectory(\${CMAKE_CURRENT_SOURCE_DIR}/$d)" >> "$PE/CMakeLists.txt"
done
cd "$TTM"
# build_metal.sh leaves the programming examples out unless --build-programming-examples; switch them on in this build
grep -q "^BUILD_PROGRAMMING_EXAMPLES:BOOL=ON" build_Release/CMakeCache.txt ||
  cmake -B build_Release -DBUILD_PROGRAMMING_EXAMPLES=ON > /dev/null
# ninja re-runs cmake by itself when CMakeLists.txt changed (a new add_subdirectory line)
ninja -C build_Release metal_example_prim metal_example_floorx metal_example_dmcal metal_example_nocx metal_example_high_power_matmul metal_example_ex2 metal_example_ex3
cp "$REPO/examples/ttnnop/metal_example_ttnnop" "$REPO/examples/ttnnop/ttnn_op_run.py" build_Release/programming_examples/
ls -l build_Release/programming_examples/metal_example_{prim,floorx,dmcal,nocx,high_power_matmul,ex2,ex3,ttnnop}
