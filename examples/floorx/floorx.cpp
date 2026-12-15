// SPDX-License-Identifier: Apache-2.0
// floorx: floor power of a running program on GXxGY cores (HIGH_POWER_GRIDS), nothing moved and nothing computed.
//   FX_MODE = one  : only the BRISC data-movement processor loops (the other four return at once)
//             dm   : both data-movement processors loop
//             all  : all five processors loop (BRISC, NCRISC, unpack, math, pack TRISCs)
//   FX_N no-ops per iteration. Usage: floorx [..] ITERS. Output in the format of the other runners.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>
#include <fmt/core.h>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/distributed.hpp>
using namespace tt::tt_metal;
static std::string ft(std::chrono::system_clock::time_point tp) {
    auto t = std::chrono::system_clock::to_time_t(tp);
    auto us = std::chrono::duration_cast<std::chrono::microseconds>(tp.time_since_epoch()) % std::chrono::seconds(1);
    std::tm tm{}; localtime_r(&t, &tm); char b[64];
    std::snprintf(b, sizeof(b), "%04d-%02d-%02d %02d:%02d:%02d.%06lld", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec, (long long)us.count());
    return b;
}
static uint32_t envu(const char* k, uint32_t d) { const char* v = std::getenv(k); return (v && *v) ? std::stoul(v) : d; }
int main(int argc, char** argv) {
    const uint32_t iters = argc >= 2 ? std::stoul(argv[argc - 1]) : 10;
    const uint32_t N = envu("FX_N", 100000);
    const std::string mode = std::getenv("FX_MODE") ? std::getenv("FX_MODE") : "all";
    TT_FATAL(mode == "one" || mode == "dm" || mode == "all", "FX_MODE one|dm|all");
    const std::string gl = std::getenv("HIGH_POWER_GRIDS") ? std::getenv("HIGH_POWER_GRIDS") : "8x7";
    const uint32_t gx = std::stoul(gl.substr(0, gl.find('x'))), gy = std::stoul(gl.substr(gl.find('x') + 1)), n = gx * gy;
    auto mesh_device = distributed::MeshDevice::create_unit_mesh(0);
    auto& cq = mesh_device->mesh_command_queue();
    const CoreRange cores(CoreCoord(0, 0), CoreCoord(gx - 1, gy - 1));
    Program program = CreateProgram();
    auto k0 = CreateKernel(program, "tt_metal/programming_examples/floorx/kernels/fx_dm.cpp", cores, DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    auto k1 = CreateKernel(program, "tt_metal/programming_examples/floorx/kernels/fx_dm.cpp", cores, DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
    auto kc = CreateKernel(program, "tt_metal/programming_examples/floorx/kernels/fx_compute.cpp", cores, ComputeConfig{});
    const uint32_t b1 = mode != "one", bc = mode == "all";
    auto set = [&](Program& p, uint32_t it) { SetRuntimeArgs(p, k0, cores, {N, it, 1u}); SetRuntimeArgs(p, k1, cores, {N, it, b1}); SetRuntimeArgs(p, kc, cores, {N, it, bc}); };
    set(program, 2);
    fmt::print("=== floorx: mode={} N={} grid={} ===\nPer iteration: W = 0 FLOP, Q_r = 0 B, Q_w = 0 B\n", mode, N, gl);
    distributed::MeshWorkload wl; wl.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(cq, wl, false); distributed::Finish(cq);
    for (auto& [rr, p] : wl.get_programs()) { set(p, iters); }
    fmt::print("\n============================================================\nStarting run for compute grid: {} ({} cores)\n============================================================\n", gl, n);
    fmt::print("Active cores: {}  |  Tiles/core: 0\n", n);
    auto s = std::chrono::system_clock::now(); auto t0 = std::chrono::high_resolution_clock::now();
    distributed::EnqueueMeshWorkload(cq, wl, false); distributed::Finish(cq);
    auto t1 = std::chrono::high_resolution_clock::now(); auto e = std::chrono::system_clock::now();
    const double el = std::chrono::duration<double>(t1 - t0).count();
    fmt::print("\n=== Results for {} ===\nStart time:      {}\nEnd time:        {}\nTotal time:      {:.3f} s\n", gl, ft(s), ft(e), el);
    fmt::print("Throughput:      0.00 TFLOPS\nPer-iteration:   {:.3f} ms\nTest Passed\n", el * 1000.0 / iters);
    fmt::print("\n\n========================================================================================================================\nSUMMARY REPORT\n========================================================================================================================\n");
    fmt::print("{:>8} {:>12} {:>16} {:>16} {:>16} {:>18} {:>26} {:>26}\n", "Grid", "Cores", "Tiles/Core", "Time [s]", "TFLOPS", "Per iter [ms]", "Start Time", "End Time");
    fmt::print("{:>8} {:>12} {:>16} {:>16.3f} {:>16.2f} {:>18.3f} {:>26} {:>26}\n", gl, n, 0, el, 0.0, el * 1000.0 / iters, ft(s), ft(e));
    mesh_device->close();
    return 0;
}
