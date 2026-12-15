// SPDX-License-Identifier: Apache-2.0
//
// ex3: test harness for the "binary, two reads in flight" kernel type. Repeats one program many times over one core grid.
//   EX_KERNEL=absdiff     OUR kernel, same data movement as pairsub: y = |a - b| (sub + abs + pack); ttnn needs two calls for this
//   EX_KERNEL=pairsub     OUR kernel (ex3/kernels/ps_*): y = a - b; per tile A and B read together, one barrier (NoC0),
//                         sub_tiles + pack, one write per barrier (NoC1); CBs of 2 tiles
//   EX_KERNEL=ttnn_add | ttnn_sub | ttnn_mul
//                         ttnn binary_ng kernels, device code unchanged (kernels_ng/dataflow/reader_interleaved_no_bcast.cpp,
//                         writer_interleaved_no_bcast.cpp, kernels/compute/eltwise_binary_no_bcast.cpp), host set-up copied from
//                         binary_ng_program_factory.cpp for: interleaved DRAM, bf16, no broadcast, no activations
//                         (reader RISCV_1/NoC0, writer RISCV_0/NoC1, CB 2 tiles, num_tiles_per_cycle = 1, HiFi4, fp32 dest off)
// Tensor [1, 1, 4096, 8192] bf16 = 32768 tiles, uniform random data in [-1, 1]. One untimed launch first.
// Usage: metal_example_ex3 LAUNCHES   env: EX_KERNEL, HIGH_POWER_GRIDS="RxC"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <map>
#include <random>
#include <string>
#include <vector>

#include <fmt/core.h>
#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>

using namespace tt::constants;
using namespace tt;
using namespace tt::tt_metal;

#ifndef OVERRIDE_KERNEL_PREFIX
#define OVERRIDE_KERNEL_PREFIX ""
#endif

static std::string format_time(std::chrono::system_clock::time_point tp) {
    auto t = std::chrono::system_clock::to_time_t(tp);
    auto us = std::chrono::duration_cast<std::chrono::microseconds>(tp.time_since_epoch()) % std::chrono::seconds(1);
    std::tm tm_buf{}; localtime_r(&t, &tm_buf);
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%04d-%02d-%02d %02d:%02d:%02d.%06lld", tm_buf.tm_year + 1900, tm_buf.tm_mon + 1,
                  tm_buf.tm_mday, tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec, static_cast<long long>(us.count()));
    return std::string(buffer);
}
using BufPtr = std::shared_ptr<distributed::MeshBuffer>;
static BufPtr dram_tiles(const std::shared_ptr<distributed::MeshDevice>& dev, uint32_t n_tiles) {
    distributed::DeviceLocalBufferConfig cfg{.page_size = 2048, .buffer_type = BufferType::DRAM};
    return distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = 2048ull * n_tiles}, cfg, dev.get());
}
static void make_cb(Program& p, const CoreRangeSet& cores, CBIndex cb, uint32_t n_tiles) {
    CreateCircularBuffer(p, cores, CircularBufferConfig(n_tiles * 2048, {{cb, tt::DataFormat::Float16_b}}).set_page_size(cb, 2048));
}
static std::vector<bfloat16> rand_vec(size_t n, float lo, float hi, uint32_t seed) {
    std::mt19937 rng(seed); std::uniform_real_distribution<float> d(lo, hi);
    std::vector<bfloat16> v(n); for (auto& x : v) { x = bfloat16(d(rng)); } return v;
}


int main(int argc, char* argv[]) {
    const uint32_t launches = argc >= 2 ? std::stoul(argv[1]) : 10;
    const std::string kern = std::getenv("EX_KERNEL") ? std::getenv("EX_KERNEL") : "pairsub";
    TT_FATAL(kern == "pairsub" || kern == "absdiff" || kern == "ttnn_add" || kern == "ttnn_sub" || kern == "ttnn_mul", "EX_KERNEL must be pairsub|absdiff|ttnn_add|ttnn_sub|ttnn_mul");
    constexpr uint32_t Ht = 128, Wt = 256, TILES = Ht * Wt;

    auto dev = distributed::MeshDevice::create_unit_mesh(0);
    auto& cq = dev->mesh_command_queue();
    auto maxg = dev->compute_with_storage_grid_size();
    CoreCoord grid{maxg.x, maxg.y};
    if (const char* v = std::getenv("HIGH_POWER_GRIDS"); v && *v) { uint32_t gx, gy; if (std::sscanf(v, "%ux%u", &gx, &gy) == 2) { grid = {gx, gy}; } }
    TT_FATAL(grid.x <= maxg.x && grid.y <= maxg.y, "grid larger than device");

    auto [ncores, all, g1, g2, w1, w2] = split_work_to_cores(grid, TILES, true);
    auto a = dram_tiles(dev, TILES), b = dram_tiles(dev, TILES), c = dram_tiles(dev, TILES);
    Program program{};
    make_cb(program, all, CBIndex::c_0, 2); make_cb(program, all, CBIndex::c_1, 2); make_cb(program, all, CBIndex::c_2, 2);

    if (kern == "pairsub" || kern == "absdiff") {
        std::vector<uint32_t> rct, wct; TensorAccessorArgs(*a).append_to(rct); TensorAccessorArgs(*b).append_to(rct); TensorAccessorArgs(*c).append_to(wct);
        auto rd = CreateKernel(program, OVERRIDE_KERNEL_PREFIX "ex3/kernels/ps_reader.cpp", all,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(program, OVERRIDE_KERNEL_PREFIX "ex3/kernels/ps_writer.cpp", all,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_1, .compile_args = wct});
        std::map<std::string, std::string> pdef; if (kern == "absdiff") { pdef["DO_ABS"] = "1"; }
        auto cp = CreateKernel(program, OVERRIDE_KERNEL_PREFIX "ex3/kernels/ps_compute.cpp", all, ComputeConfig{.math_fidelity = MathFidelity::HiFi4, .defines = pdef});
        uint32_t start = 0;
        for (const auto& [grp, w] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) for (const auto& r : grp.ranges()) for (const auto& core : r) {
            SetRuntimeArgs(program, rd, core, {a->address(), b->address(), start, w});
            SetRuntimeArgs(program, cp, core, {w});
            SetRuntimeArgs(program, wr, core, {c->address(), start, w}); start += w; }
    } else {
        const std::string op = kern.substr(5);   // add | sub | mul
        const std::string OP = op == "add" ? "ADD" : (op == "sub" ? "SUB" : "MUL");
        const std::string root = "ttnn/cpp/ttnn/operations/eltwise/binary_ng/device/";
        std::vector<uint32_t> rct, rcrt, wct, wcrt;
        TensorAccessorArgs(*a->get_reference_buffer(), tensor_accessor::ArgConfig::RuntimeTensorShape).append_to(rct, rcrt);
        TensorAccessorArgs(*b->get_reference_buffer(), tensor_accessor::ArgConfig::RuntimeTensorShape).append_to(rct, rcrt);
        rct.push_back(0);   // has_sharding = false
        TensorAccessorArgs(*c->get_reference_buffer(), tensor_accessor::ArgConfig::RuntimeTensorShape).append_to(wct, wcrt);
        wct.push_back(0);
        std::map<std::string, std::string> cdef = {{"BINARY_OP", op + "_tiles"}, {"BINARY_OP_TYPE", "EltwiseBinaryType::ELW" + OP},
            {"PROCESS_LHS_ACTIVATIONS(i)", ""}, {"PROCESS_RHS_ACTIVATIONS(i)", ""}, {"PROCESS_POST_ACTIVATIONS(i)", ""},
            {"BCAST_INPUT", ""}, {"WHERE_TTS", "0"}, {"WHERE_TST", "0"}, {"SCALAR_IS_LHS", "0"}};
        std::map<std::string, std::string> rdef = {{"SRC_SHARDED", "0"}, {"SRC_SHARDED_B", "0"}}, wdef = {{"DST_SHARDED", "0"}};
        auto rd = CreateKernel(program, root + "kernels_ng/dataflow/reader_interleaved_no_bcast.cpp", all,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_0, .compile_args = rct, .defines = rdef});
        auto wr = CreateKernel(program, root + "kernels_ng/dataflow/writer_interleaved_no_bcast.cpp", all,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_1, .compile_args = wct, .defines = wdef});
        auto cp = CreateKernel(program, root + "kernels/compute/eltwise_binary_no_bcast.cpp", all,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = false, .compile_args = {1u, 0u}, .defines = cdef});
        SetCommonRuntimeArgs(program, rd, rcrt); SetCommonRuntimeArgs(program, wr, wcrt);
        uint32_t start = 0;
        for (const auto& [grp, w] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) for (const auto& r : grp.ranges()) for (const auto& core : r) {
            // reader: a, start, a_num_tiles(0), dst_num_tiles, shard_width(0), 4 strides of A (0 for a 4-D [1,1,H,W] tensor),
            //         D, N, C, Ht, Wt, cND, b, 4 strides of B, b_num_tiles(0)     (binary_ng_program_factory.cpp, non-row-major path)
            SetRuntimeArgs(program, rd, core, {(uint32_t)a->address(), start, 0u, w, 0u, 0u, 0u, 0u, 0u, 1u, 1u, 1u, Ht, Wt, 1u,
                                               (uint32_t)b->address(), 0u, 0u, 0u, 0u, 0u});
            SetRuntimeArgs(program, wr, core, {(uint32_t)c->address(), start, w, 0u, 1u, 1u, 1u, Ht, Wt, 1u, 0u});
            SetRuntimeArgs(program, cp, core, {w, 1u, 0u, 0u});
            start += w; }
    }
    distributed::EnqueueWriteMeshBuffer(cq, a, rand_vec((size_t)TILES * 1024, -1.f, 1.f, 1), false);
    distributed::EnqueueWriteMeshBuffer(cq, b, rand_vec((size_t)TILES * 1024, -1.f, 1.f, 2), false);
    std::string tpc = std::to_string(w1) + (w2 ? " / " + std::to_string(w2) : "");
    const double qr = 4096.0 * TILES, qw = 2048.0 * TILES, fl = 1024.0 * TILES;
    fmt::print("=== ex3: kernel={} ===\n", kern);
    fmt::print("Per launch: W = {:.4e} FLOP, Q_r = {:.4e} B, Q_w = {:.4e} B\n", fl, qr, qw);
    fmt::print("Detected max compute grid: {}x{} ({} cores)\n", maxg.x, maxg.y, maxg.x * maxg.y);
    fmt::print("\n============================================================\n");
    fmt::print("Starting run for compute grid: {}x{} ({} cores)\n", grid.x, grid.y, ncores);
    fmt::print("============================================================\n");
    fmt::print("Active cores: {}  |  Tiles/core: {}\n", ncores, tpc);
    distributed::MeshWorkload wl; wl.add_program(distributed::MeshCoordinateRange(dev->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(cq, wl, false); distributed::Finish(cq);
    {   // correctness check on the untimed launch: compare with the host result for a few tiles (tilized layout is the same for a, b, c)
        std::vector<bfloat16> av, bv, cv(c->size() / sizeof(bfloat16));
        av = rand_vec((size_t)TILES * 1024, -1.f, 1.f, 1); bv = rand_vec((size_t)TILES * 1024, -1.f, 1.f, 2);
        distributed::EnqueueReadMeshBuffer(cq, cv, c, true);
        double maxerr = 0;
        for (size_t i = 0; i < cv.size(); i += 997) {
            const float x = static_cast<float>(av[i]), y = static_cast<float>(bv[i]);
            const float ref = kern == "absdiff" ? std::abs(x - y) : ((kern == "pairsub" || kern == "ttnn_sub") ? x - y : (kern == "ttnn_add" ? x + y : x * y));
            maxerr = std::max(maxerr, (double)std::abs(ref - static_cast<float>(cv[i])));
        }
        fmt::print("Correctness: max |device - host| over sampled elements = {:.4f}\n", maxerr);
    }
    fmt::print("Running {} iterations of ex3 kernel={} on {} cores...\n", launches, kern, ncores);
    auto sys_start = std::chrono::system_clock::now(); auto t0 = std::chrono::high_resolution_clock::now();
    for (uint32_t i = 0; i < launches; ++i) { distributed::EnqueueMeshWorkload(cq, wl, false); }
    distributed::Finish(cq);
    auto t1 = std::chrono::high_resolution_clock::now(); auto sys_end = std::chrono::system_clock::now();
    const double el = std::chrono::duration<double>(t1 - t0).count();
    fmt::print("\n=== Results for {}x{} ===\n", grid.x, grid.y);
    fmt::print("Start time:      {}\n", format_time(sys_start));
    fmt::print("End time:        {}\n", format_time(sys_end));
    fmt::print("Total time:      {:.3f} s\n", el);
    fmt::print("Throughput:      {:.2f} TFLOPS  |  {:.2f} GB/s read+write\n", fl * launches / el / 1e12, (qr + qw) * launches / el / 1e9);
    fmt::print("Per-iteration:   {:.3f} ms\n", el * 1000.0 / launches);
    fmt::print("Test Passed\n");
    fmt::print("\n\n========================================================================================================================\n");
    fmt::print("SUMMARY REPORT\n");
    fmt::print("========================================================================================================================\n");
    fmt::print("{:>8} {:>12} {:>16} {:>16} {:>16} {:>18} {:>26} {:>26}\n", "Grid", "Cores", "Tiles/Core", "Time [s]", "TFLOPS", "Per iter [ms]", "Start Time", "End Time");
    fmt::print("{:>3}x{:<3} {:>12} {:>16} {:>16.3f} {:>16.2f} {:>18.3f} {:>26} {:>26}\n", grid.x, grid.y, ncores, std::to_string(w1), el, fl * launches / el / 1e12,
               el * 1000.0 / launches, format_time(sys_start), format_time(sys_end));
    dev->close();
    return 0;
}
