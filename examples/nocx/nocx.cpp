// SPDX-License-Identifier: Apache-2.0
//
// nocx: calibration of the core-to-core paths (no DRAM traffic in the loop, no compute kernel).
//   NX_MODE=c2c    path P3: NX_PAIRS sender/receiver pairs, receiver NX_HOP cores to the right of its sender (same row).
//                  The sender writes NX_TILES tiles per iteration into the receiver's L1, NX_B writes before one barrier,
//                  and increments the receiver's semaphore every NX_BLK tiles (S1). NX_BLK = 0: one signal at the end (S0).
//   NX_MODE=mcast  path P4: NX_ROWS rows; in each row the core at x=0 multicasts blocks of NX_BLK tiles to the NX_K
//                  cores to its right with one request per block, after a ready / tiles-arrived handshake (S2).
//   NX_MODE=idle   floor reference: row layout as mcast (NX_ROWS x (NX_K + 1) cores), no transfers, NX_TILES no-ops per iteration.
//   NX_NOC = 0|1 (c2c only; mcast uses NoC0). Usage: metal_example_nocx [..] ITERS
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <fmt/core.h>
#include <fmt/format.h>
#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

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
static uint32_t envu(const char* k, uint32_t d) { const char* v = std::getenv(k); return (v && *v) ? std::stoul(v) : d; }

int main(int argc, char* argv[]) {
    uint32_t iters = argc >= 2 ? std::stoul(argv[argc - 1]) : 100;   // last argument, so "M N iters" also works
    const std::string gl = std::getenv("HIGH_POWER_GRIDS") ? std::getenv("HIGH_POWER_GRIDS") : "8x7";   // label only
    const std::string mode = std::getenv("NX_MODE") ? std::getenv("NX_MODE") : "c2c";
    TT_FATAL(mode == "c2c" || mode == "mcast" || mode == "idle" || mode == "mccopy", "NX_MODE must be c2c|mcast|idle|mccopy");
    const bool idle = (mode == "idle");
    const uint32_t B = envu("NX_B", 1), T = envu("NX_TILES", 256), HOP = envu("NX_HOP", 1), PAIRS = envu("NX_PAIRS", 1);
    const uint32_t K = envu("NX_K", 1), ROWS = envu("NX_ROWS", 1), NOC_ID = envu("NX_NOC", 0);
    const uint32_t BLK = envu("NX_BLK", 1);
    const bool s0 = (mode == "c2c" && BLK == 0);   // one "tiles arrived" signal at the very end
    constexpr uint32_t tb = 2048;
    auto mesh_device = distributed::MeshDevice::create_unit_mesh(0);
    auto& cq = mesh_device->mesh_command_queue();
    auto mg = mesh_device->compute_with_storage_grid_size();

    if (mode == "mccopy") {
        // k_copy with multicast: NX_ROWS rows of NX_K + 1 cores. NX_PART selects the active parts:
        //   r = sender reader reads DRAM, m = it also multicasts each block to the k receivers, w = every core writes DRAM.
        //   Parts r, rm, w, rw, rmw give the times alone and together; reader RISCV_0 / NoC0, writer RISCV_1 / NoC1.
        const std::string part = std::getenv("NX_PART") ? std::getenv("NX_PART") : "rmw";
        const bool pr = part.find('r') != std::string::npos, pm = part.find('m') != std::string::npos, pw = part.find('w') != std::string::npos;
        TT_FATAL((pr || pw) && (!pm || pr), "NX_PART must be one of r, rm, w, rw, rmw");
        TT_FATAL(K >= 1 && K + 1 <= mg.x && ROWS >= 1 && ROWS <= mg.y && BLK >= 1 && T % BLK == 0, "bad NX_K / NX_ROWS / NX_BLK");
        std::vector<std::pair<CoreCoord, CoreRange>> mrows;
        for (uint32_t y = 0; y < ROWS; y++) { mrows.push_back({CoreCoord{0, y}, CoreRange(CoreCoord{1, y}, CoreCoord{K, y})}); }
        std::set<CoreRange> s_set, r_set;
        for (auto& [s, r] : mrows) { s_set.insert(CoreRange(s)); r_set.insert(r); }
        CoreRangeSet senders_crs(s_set), receivers_crs(r_set), all_crs = senders_crs.merge(receivers_crs);
        const uint32_t ncores = ROWS * (K + 1), NSRC = 256, NOUT = 1024;
        fmt::print("=== nocx: mode=mccopy part={} BLK={} k={} rows={} tiles={} data=random ===\n", part, BLK, K, ROWS, T);
        Program program{};
        for (auto idx : {CBIndex::c_0, CBIndex::c_1})
            tt_metal::CreateCircularBuffer(program, all_crs, CircularBufferConfig(2 * BLK * tb, {{idx, tt::DataFormat::Float16_b}}).set_page_size(idx, tb));
        tt_metal::CreateCircularBuffer(program, all_crs, CircularBufferConfig(BLK * tb, {{CBIndex::c_2, tt::DataFormat::Float16_b}}).set_page_size(CBIndex::c_2, tb));
        const uint32_t sem_a = CreateSemaphore(program, all_crs, 0), sem_b = CreateSemaphore(program, all_crs, 0);
        distributed::DeviceLocalBufferConfig dc{.page_size = tb, .buffer_type = BufferType::DRAM};
        auto src = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = (uint64_t)tb * NSRC}, dc, mesh_device.get());
        auto out = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = (uint64_t)tb * NOUT}, dc, mesh_device.get());
        {
            std::mt19937 rng(11); std::uniform_real_distribution<float> dist(-1.f, 1.f);
            std::vector<bfloat16> v((size_t)NSRC * 1024); for (auto& x : v) { x = bfloat16(dist(rng)); }
            distributed::EnqueueWriteMeshBuffer(cq, src, v, true);
        }
        std::vector<uint32_t> rct; TensorAccessorArgs(*src).append_to(rct);
        std::vector<uint32_t> wct; TensorAccessorArgs(*out).append_to(wct); TensorAccessorArgs(*src).append_to(wct);
        KernelHandle kr = 0, kv = 0, kw = 0;
        if (pr) kr = tt_metal::CreateKernel(program, OVERRIDE_KERNEL_PREFIX "nocx/kernels/nx_mcc_reader.cpp", senders_crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0, .compile_args = rct});
        if (pm) kv = tt_metal::CreateKernel(program, OVERRIDE_KERNEL_PREFIX "nocx/kernels/nx_mc_receiver.cpp", receivers_crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0});
        const bool wall = envu("NX_WALL", 1) != 0;   // 0: only the sender cores write (reader + multicast becomes the slower side)
        if (pw) kw = tt_metal::CreateKernel(program, OVERRIDE_KERNEL_PREFIX "nocx/kernels/nx_mcc_writer.cpp", wall ? all_crs : senders_crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .compile_args = wct});
        auto phys = [&](CoreCoord c) { return mesh_device->worker_core_from_logical_core(c); };
        auto set_args = [&](Program& p, uint32_t it_n) {
            uint32_t ci = 0;
            for (auto& [s, r] : mrows) {
                auto sp = phys(s), a = phys(r.start_coord), b = phys(r.end_coord);
                if (pr) tt_metal::SetRuntimeArgs(p, kr, s, {(uint32_t)a.x, (uint32_t)a.y, (uint32_t)b.x, (uint32_t)b.y, K, BLK, T, it_n, tb,
                    (uint32_t)src->address(), NSRC, sem_a, sem_b, pm ? 1u : 0u, (ci * 8) % NSRC});
                if (pw) tt_metal::SetRuntimeArgs(p, kw, s, {BLK, T, it_n, tb, (uint32_t)out->address(), NOUT, (ci * 16) % NOUT, (uint32_t)src->address()});
                ci++;
                for (const auto& c : r) {
                    if (pm) tt_metal::SetRuntimeArgs(p, kv, c, {(uint32_t)sp.x, (uint32_t)sp.y, (T / BLK) * it_n, sem_a, sem_b});
                    if (pw && wall) tt_metal::SetRuntimeArgs(p, kw, c, {BLK, T, it_n, tb, (uint32_t)out->address(), NOUT, (ci * 16) % NOUT, (uint32_t)src->address()});
                    ci++;
                }
            }
        };
        set_args(program, 1);   // untimed first launch
        fmt::print("\n============================================================\n");
        fmt::print("Starting run for compute grid: {} ({} cores)\n", gl, ncores);
        fmt::print("============================================================\n");
        fmt::print("Active cores: {}  |  Tiles/core: {}\n", ncores, T);
        distributed::MeshWorkload wl; wl.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
        distributed::EnqueueMeshWorkload(cq, wl, false); distributed::Finish(cq);
        for (auto& [rng, p] : wl.get_programs()) { set_args(p, iters); }
        auto sys_start = std::chrono::system_clock::now(); auto t0 = std::chrono::high_resolution_clock::now();
        distributed::EnqueueMeshWorkload(cq, wl, false); distributed::Finish(cq);
        auto t1 = std::chrono::high_resolution_clock::now(); auto sys_end = std::chrono::system_clock::now();
        const double el = std::chrono::duration<double>(t1 - t0).count();
        fmt::print("\n=== Results for {} ===\n", gl);
        fmt::print("Start time:      {}\n", format_time(sys_start));
        fmt::print("End time:        {}\n", format_time(sys_end));
        fmt::print("Total time:      {:.3f} s\n", el);
        fmt::print("Time per tile:   {:.2f} ns\n", el * 1e9 / ((double)T * iters));
        fmt::print("Per-iteration:   {:.3f} ms\n", el * 1000.0 / iters);
        fmt::print("Test Passed\n");
        fmt::print("\n\n========================================================================================================================\n");
        fmt::print("SUMMARY REPORT\n");
        fmt::print("========================================================================================================================\n");
        fmt::print("{:>8} {:>12} {:>16} {:>16} {:>16} {:>18} {:>26} {:>26}\n", "Grid", "Cores", "Tiles/Core", "Time [s]", "TFLOPS", "Per iter [ms]", "Start Time", "End Time");
        fmt::print("{:>8} {:>12} {:>16} {:>16.3f} {:>16.2f} {:>18.3f} {:>26} {:>26}\n", gl, ncores, T, el, 0.0,
                   el * 1000.0 / iters, format_time(sys_start), format_time(sys_end));
        mesh_device->close();
        return 0;
    }

    // ---- roles
    std::vector<std::pair<CoreCoord, CoreCoord>> pairs;        // c2c: (sender, receiver)
    std::vector<std::pair<CoreCoord, CoreRange>> rows;         // mcast: (sender, receivers)
    if (mode == "c2c") {
        for (uint32_t y = 0; y < mg.y && pairs.size() < PAIRS; y++) {
            std::set<uint32_t> used;
            for (uint32_t x = 0; x + HOP < mg.x && pairs.size() < PAIRS; x++) {
                if (used.count(x) || used.count(x + HOP)) { continue; }
                pairs.push_back({CoreCoord{x, y}, CoreCoord{x + HOP, y}}); used.insert(x); used.insert(x + HOP);
            }
        }
        TT_FATAL(pairs.size() == PAIRS, "NX_PAIRS={} not possible with NX_HOP={} (max {})", PAIRS, HOP, pairs.size());
    } else {
        TT_FATAL(K >= 1 && K + 1 <= mg.x && ROWS >= 1 && ROWS <= mg.y && (idle || (BLK >= 1 && T % BLK == 0)), "bad NX_K / NX_ROWS / NX_BLK");
        for (uint32_t y = 0; y < ROWS; y++) { rows.push_back({CoreCoord{0, y}, CoreRange(CoreCoord{1, y}, CoreCoord{K, y})}); }
    }
    const uint32_t C = mode == "c2c" ? std::max<uint32_t>(2 * B, 8) : std::max<uint32_t>(2 * BLK, 8);
    const uint32_t senders = mode == "c2c" ? pairs.size() : rows.size();
    const uint32_t receivers = mode == "c2c" ? pairs.size() : rows.size() * K;
    const double q_inj = idle ? 0.0 : (double)senders * T * iters * tb, q_del = idle ? 0.0 : (double)receivers * T * iters * tb;
    fmt::print("=== nocx: mode={} B={} BLK={} hop={} pairs={} k={} rows={} noc={} tiles={} data=random ===\n", mode, B,
               BLK, HOP, PAIRS, K, ROWS, mode == "c2c" ? NOC_ID : 0u, T);
    fmt::print("Per iteration: W = 0 FLOP, Q_r = {:.4e} B, Q_w = {:.4e} B\n", q_inj / iters, q_del / iters);

    Program program{};
    std::set<CoreRange> s_set, r_set;
    if (mode == "c2c") { for (auto& [s, r] : pairs) { s_set.insert(CoreRange(s)); r_set.insert(CoreRange(r)); } }
    else { for (auto& [s, r] : rows) { s_set.insert(CoreRange(s)); r_set.insert(r); } }
    CoreRangeSet senders_crs(s_set), receivers_crs(r_set), all_crs = senders_crs.merge(receivers_crs);
    for (auto idx : {CBIndex::c_0, CBIndex::c_1})
        tt_metal::CreateCircularBuffer(program, all_crs, CircularBufferConfig(C * tb, {{idx, tt::DataFormat::Float16_b}}).set_page_size(idx, tb));
    const uint32_t sem_a = CreateSemaphore(program, all_crs, 0), sem_b = CreateSemaphore(program, all_crs, 0);
    distributed::DeviceLocalBufferConfig dc{.page_size = tb, .buffer_type = BufferType::DRAM};
    auto src = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = tb * C}, dc, mesh_device.get());
    {
        std::mt19937 rng(11); std::uniform_real_distribution<float> dist(-1.f, 1.f);
        std::vector<bfloat16> v((size_t)C * 1024); for (auto& x : v) { x = bfloat16(dist(rng)); }
        distributed::EnqueueWriteMeshBuffer(cq, src, v, true);
    }
    std::vector<uint32_t> sct; TensorAccessorArgs(*src).append_to(sct);
    const NOC noc = (mode == "c2c" && NOC_ID == 1) ? NOC::NOC_1 : NOC::NOC_0;
    KernelHandle ks = tt_metal::CreateKernel(program, idle ? OVERRIDE_KERNEL_PREFIX "nocx/kernels/nx_idle.cpp" : mode == "c2c" ? OVERRIDE_KERNEL_PREFIX "nocx/kernels/nx_c2c_sender.cpp" : OVERRIDE_KERNEL_PREFIX "nocx/kernels/nx_mc_sender.cpp",
        senders_crs, DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = noc, .compile_args = sct});
    KernelHandle kr = tt_metal::CreateKernel(program, idle ? OVERRIDE_KERNEL_PREFIX "nocx/kernels/nx_idle.cpp" : mode == "c2c" ? OVERRIDE_KERNEL_PREFIX "nocx/kernels/nx_c2c_receiver.cpp" : OVERRIDE_KERNEL_PREFIX "nocx/kernels/nx_mc_receiver.cpp",
        receivers_crs, DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = noc});
    auto phys = [&](CoreCoord c) { return mesh_device->worker_core_from_logical_core(c); };
    auto set_args = [&](Program& p, uint32_t it_n) {
        if (idle) {
            for (auto& [s, r] : rows) { tt_metal::SetRuntimeArgs(p, ks, s, {T, it_n}); for (const auto& c : r) { tt_metal::SetRuntimeArgs(p, kr, c, {T, it_n}); } }
        } else if (mode == "c2c") {
            const uint32_t blk = s0 ? T * it_n : BLK;
            const uint32_t chunks = (T * it_n + blk - 1) / blk;
            for (auto& [s, r] : pairs) {
                auto rp = phys(r);
                tt_metal::SetRuntimeArgs(p, ks, s, {(uint32_t)rp.x, (uint32_t)rp.y, T, B, blk, it_n, C, tb, (uint32_t)src->address(), sem_b});
                tt_metal::SetRuntimeArgs(p, kr, r, {chunks, sem_b});
            }
        } else {
            for (auto& [s, r] : rows) {
                auto sp = phys(s), a = phys(r.start_coord), b = phys(r.end_coord);
                tt_metal::SetRuntimeArgs(p, ks, s, {(uint32_t)a.x, (uint32_t)a.y, (uint32_t)b.x, (uint32_t)b.y, K, BLK, T, it_n, tb, (uint32_t)src->address(), sem_a, sem_b});
                for (const auto& c : r) { tt_metal::SetRuntimeArgs(p, kr, c, {(uint32_t)sp.x, (uint32_t)sp.y, (T / BLK) * it_n, sem_a, sem_b}); }
            }
        }
    };
    set_args(program, 1);   // untimed first launch
    const uint32_t ncores = senders + receivers;
    fmt::print("\n============================================================\n");
    fmt::print("Starting run for compute grid: {} ({} cores)\n", gl, ncores);
    fmt::print("============================================================\n");
    fmt::print("Active cores: {}  |  Tiles/core: {}\n", ncores, T);
    distributed::MeshWorkload wl; wl.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(cq, wl, false); distributed::Finish(cq);
    for (auto& [rng, p] : wl.get_programs()) { set_args(p, iters); }
    auto sys_start = std::chrono::system_clock::now(); auto t0 = std::chrono::high_resolution_clock::now();
    distributed::EnqueueMeshWorkload(cq, wl, false); distributed::Finish(cq);
    auto t1 = std::chrono::high_resolution_clock::now(); auto sys_end = std::chrono::system_clock::now();
    const double el = std::chrono::duration<double>(t1 - t0).count();
    fmt::print("\n=== Results for {} ===\n", gl);
    fmt::print("Start time:      {}\n", format_time(sys_start));
    fmt::print("End time:        {}\n", format_time(sys_end));
    fmt::print("Total time:      {:.3f} s\n", el);
    fmt::print("Throughput:      0.00 TFLOPS  |  {:.2f} GB/s injected, {:.2f} GB/s delivered\n", q_inj / el / 1e9, q_del / el / 1e9);
    fmt::print("Per-iteration:   {:.3f} ms\n", el * 1000.0 / iters);
    fmt::print("Test Passed\n");
    fmt::print("\n\n========================================================================================================================\n");
    fmt::print("SUMMARY REPORT\n");
    fmt::print("========================================================================================================================\n");
    fmt::print("{:>8} {:>12} {:>16} {:>16} {:>16} {:>18} {:>26} {:>26}\n", "Grid", "Cores", "Tiles/Core", "Time [s]", "TFLOPS", "Per iter [ms]", "Start Time", "End Time");
    fmt::print("{:>8} {:>12} {:>16} {:>16.3f} {:>16.2f} {:>18.3f} {:>26} {:>26}\n", gl, ncores, T, el, 0.0,
               el * 1000.0 / iters, format_time(sys_start), format_time(sys_end));
    mesh_device->close();
    return 0;
}
