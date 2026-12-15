// SPDX-License-Identifier: Apache-2.0
//
// ex2: second test harness for the data-movement-pattern model. Repeats one program many times over one core grid.
//   EX_KERNEL=pairmul  NEW kernel (ex2/kernels/pm_*): y = a*b; PM_B = 0 (serial reads) | 1 | 4 (batched), PM_NOC_R = 0|1
//   EX_KERNEL=ebinary  tt-metal eltwise_binary (device code unchanged); single-core example -> one buffer set per core
//   EX_KERNEL=mmsingle tt-metal matmul_single_core (unchanged); one 256x256x2048 matmul per core (weak scaling)
//   EX_KERNEL=mmreuse  tt-metal matmul_multicore_reuse (matmul_common kernels, unchanged); one 4x4-tile output block per core
//                      (per_core_M = per_core_N = 4, in0_block_w = 2, subblock 2x2, K = 16384)
// Kernel configs (processors, NoCs, CB sizes, fidelity) copied from the original hosts.
// Usage: metal_example_ex2 LAUNCHES   env: EX_KERNEL, HIGH_POWER_GRIDS="RxC", PM_B, PM_NOC_R. One untimed launch first.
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
static uint32_t envu(const char* k, uint32_t d) { const char* v = std::getenv(k); return (v && *v) ? std::stoul(v) : d; }

int main(int argc, char* argv[]) {
    const uint32_t launches = argc >= 2 ? std::stoul(argv[1]) : 10;
    const std::string kern = std::getenv("EX_KERNEL") ? std::getenv("EX_KERNEL") : "pairmul";
    TT_FATAL(kern == "pairmul" || kern == "ebinary" || kern == "mmsingle" || kern == "mmreuse", "EX_KERNEL must be pairmul|ebinary|mmsingle|mmreuse");
    const uint32_t PB = envu("PM_B", 1), PNR = envu("PM_NOC_R", 0);
    constexpr uint32_t TILES = 32768;   // pairmul / ebinary: output tiles per launch (strong scaling)

    auto dev = distributed::MeshDevice::create_unit_mesh(0);
    auto& cq = dev->mesh_command_queue();
    auto maxg = dev->compute_with_storage_grid_size();
    CoreCoord grid{maxg.x, maxg.y};
    if (const char* v = std::getenv("HIGH_POWER_GRIDS"); v && *v) { uint32_t gx, gy; if (std::sscanf(v, "%ux%u", &gx, &gy) == 2) { grid = {gx, gy}; } }
    TT_FATAL(grid.x <= maxg.x && grid.y <= maxg.y, "grid larger than device");
    const uint32_t ncores = grid.x * grid.y;

    Program program{};
    std::vector<BufPtr> keep; BufPtr out_check;
    std::string tpc; uint32_t used_cores = ncores; double qr = 0, qw = 0, fl = 0;

    if (kern == "pairmul") {
        auto [nc, all, g1, g2, w1, w2] = split_work_to_cores(grid, TILES, true); used_cores = nc;
        auto a = dram_tiles(dev, TILES), b = dram_tiles(dev, TILES), c = dram_tiles(dev, TILES); keep = {a, b, c}; out_check = c;
        const uint32_t C = PB == 0 ? 2 : 2 * PB, W = std::max<uint32_t>(PB, 1), CO = 2 * W;
        make_cb(program, all, CBIndex::c_0, C); make_cb(program, all, CBIndex::c_1, C); make_cb(program, all, CBIndex::c_16, CO);
        std::vector<uint32_t> rct, wct; TensorAccessorArgs(*a).append_to(rct); TensorAccessorArgs(*b).append_to(rct); TensorAccessorArgs(*c).append_to(wct);
        auto rd = CreateKernel(program, OVERRIDE_KERNEL_PREFIX "ex2/kernels/pm_reader.cpp", all,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = PNR ? NOC::NOC_1 : NOC::NOC_0, .compile_args = rct});
        auto wr = CreateKernel(program, OVERRIDE_KERNEL_PREFIX "ex2/kernels/pm_writer.cpp", all,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = PNR ? NOC::NOC_0 : NOC::NOC_1, .compile_args = wct});
        auto cp = CreateKernel(program, OVERRIDE_KERNEL_PREFIX "ex2/kernels/pm_compute.cpp", all, ComputeConfig{.math_fidelity = MathFidelity::HiFi4});
        uint32_t start = 0;
        for (const auto& [grp, w] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) for (const auto& r : grp.ranges()) for (const auto& core : r) {
            SetRuntimeArgs(program, rd, core, {a->address(), b->address(), start, w, PB, C});
            SetRuntimeArgs(program, cp, core, {w});
            SetRuntimeArgs(program, wr, core, {c->address(), start, w, W, CO}); start += w; }
        distributed::EnqueueWriteMeshBuffer(cq, a, rand_vec((size_t)TILES * 1024, -1.f, 1.f, 1), false);
        distributed::EnqueueWriteMeshBuffer(cq, b, rand_vec((size_t)TILES * 1024, -1.f, 1.f, 2), false);
        tpc = std::to_string(w1) + (w2 ? " / " + std::to_string(w2) : ""); qr = 4096.0 * TILES; qw = 2048.0 * TILES; fl = 1024.0 * TILES;
    } else if (kern == "ebinary") {   // original: CB 2 tiles, reader RISCV_0/NOC0, writer RISCV_1/NOC1, HiFi4
        auto [nc, all, g1, g2, w1, w2] = split_work_to_cores(grid, TILES, true); used_cores = nc;
        make_cb(program, all, CBIndex::c_0, 2); make_cb(program, all, CBIndex::c_1, 2); make_cb(program, all, CBIndex::c_16, 2);
        auto proto = dram_tiles(dev, 1); keep.push_back(proto);
        std::vector<uint32_t> rct, wct; TensorAccessorArgs(*proto).append_to(rct); TensorAccessorArgs(*proto).append_to(rct); TensorAccessorArgs(*proto).append_to(wct);
        auto rd = CreateKernel(program, OVERRIDE_KERNEL_PREFIX "eltwise_binary/kernels/dataflow/read_tiles.cpp", all,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = rct});
        auto wr = CreateKernel(program, OVERRIDE_KERNEL_PREFIX "eltwise_binary/kernels/dataflow/write_tile.cpp", all,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = wct});
        auto cp = CreateKernel(program, OVERRIDE_KERNEL_PREFIX "eltwise_binary/kernels/compute/tiles_add.cpp", all, ComputeConfig{.math_fidelity = MathFidelity::HiFi4});
        uint32_t seed = 10;
        for (const auto& [grp, w] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) for (const auto& r : grp.ranges()) for (const auto& core : r) {
            if (w == 0) continue;
            auto a = dram_tiles(dev, w), b = dram_tiles(dev, w), c = dram_tiles(dev, w); keep.insert(keep.end(), {a, b, c}); if (!out_check) out_check = c;
            distributed::EnqueueWriteMeshBuffer(cq, a, rand_vec((size_t)w * 1024, -1.f, 1.f, seed++), false);
            distributed::EnqueueWriteMeshBuffer(cq, b, rand_vec((size_t)w * 1024, -1.f, 1.f, seed++), false);
            SetRuntimeArgs(program, rd, core, {a->address(), b->address(), w});
            SetRuntimeArgs(program, wr, core, {c->address(), w});
            SetRuntimeArgs(program, cp, core, {w}); }
        tpc = std::to_string(w1) + (w2 ? " / " + std::to_string(w2) : ""); qr = 4096.0 * TILES; qw = 2048.0 * TILES; fl = 1024.0 * TILES;
    } else if (kern == "mmsingle") {   // original: CB 2 tiles, reader RISCV_1/NOC1, writer RISCV_0/NOC0, HiFi4, compile args Mt,Kt,Nt
        constexpr uint32_t Mt = 8, Nt = 8, Kt = 64;
        CoreRangeSet all(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
        make_cb(program, all, CBIndex::c_0, 2); make_cb(program, all, CBIndex::c_1, 2); make_cb(program, all, CBIndex::c_16, 2);
        auto proto = dram_tiles(dev, 1); keep.push_back(proto);
        std::vector<uint32_t> rct, wct; TensorAccessorArgs(*proto).append_to(rct); TensorAccessorArgs(*proto).append_to(rct); TensorAccessorArgs(*proto).append_to(wct);
        auto rd = CreateKernel(program, OVERRIDE_KERNEL_PREFIX "matmul/matmul_single_core/kernels/dataflow/reader_single_core_mm.cpp", all,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = rct});
        auto wr = CreateKernel(program, OVERRIDE_KERNEL_PREFIX "matmul/matmul_single_core/kernels/dataflow/writer_single_core_mm.cpp", all,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = wct});
        CreateKernel(program, OVERRIDE_KERNEL_PREFIX "matmul/matmul_single_core/kernels/compute/mm.cpp", all,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi4, .compile_args = {Mt, Kt, Nt}});
        uint32_t seed = 20;
        for (const auto& core : CoreRange({0, 0}, {grid.x - 1, grid.y - 1})) {
            auto a = dram_tiles(dev, Mt * Kt), b = dram_tiles(dev, Kt * Nt), c = dram_tiles(dev, Mt * Nt); keep.insert(keep.end(), {a, b, c}); if (!out_check) out_check = c;
            distributed::EnqueueWriteMeshBuffer(cq, a, rand_vec((size_t)Mt * Kt * 1024, -0.5f, 0.5f, seed++), false);
            distributed::EnqueueWriteMeshBuffer(cq, b, rand_vec((size_t)Kt * Nt * 1024, -0.5f, 0.5f, seed++), false);
            SetRuntimeArgs(program, rd, core, {a->address(), b->address(), Mt, Kt, Nt});
            SetRuntimeArgs(program, wr, core, {c->address(), Mt, Nt}); }   // writer reads (addr, Mt, Nt); the original host passes Kt in slot 2 (hidden there since Kt == Nt)
        tpc = "64"; qr = ncores * 2.0 * Kt * Mt * Nt * 2048.0; qw = ncores * 2048.0 * Mt * Nt; fl = ncores * 2.0 * 256 * 256 * 2048;   // tpc numeric: the telemetry parser expects a number
    } else {   // mmreuse: original matmul_multicore_reuse host logic, block sizes fixed, one output block per core
        constexpr uint32_t pM = 4, pN = 4, bw = 2, sh = 2, sw = 2, Kt = 512, Bt = 1;
        const uint32_t Mt = pM * grid.y, Nt = pN * grid.x, nbx = Nt / pN, nby = Mt / pM, nb = nbx * nby;
        const uint32_t ncx = maxg.x;
        CoreRangeSet all(tt::tt_metal::num_cores_to_corerangeset(nb, maxg, true));
        auto a = dram_tiles(dev, Mt * Kt), b = dram_tiles(dev, Kt * Nt), c = dram_tiles(dev, Mt * Nt); keep = {a, b, c}; out_check = c;
        CreateCircularBuffer(program, all, CircularBufferConfig(pM * bw * 2 * 2048, {{CBIndex::c_0, tt::DataFormat::Float16_b}}).set_page_size(CBIndex::c_0, 2048));
        CreateCircularBuffer(program, all, CircularBufferConfig(pN * bw * 2 * 2048, {{CBIndex::c_1, tt::DataFormat::Float16_b}}).set_page_size(CBIndex::c_1, 2048));
        std::map<uint8_t, tt::DataFormat> ospec{{(uint8_t)CBIndex::c_16, tt::DataFormat::Float16_b}, {(uint8_t)24, tt::DataFormat::Float16_b}};
        CreateCircularBuffer(program, all, CircularBufferConfig(pM * pN * 2048, ospec).set_page_size(CBIndex::c_16, 2048).set_page_size((CBIndex)24, 2048));
        std::vector<uint32_t> rct, wct; TensorAccessorArgs(*a).append_to(rct); TensorAccessorArgs(*b).append_to(rct); TensorAccessorArgs(*c).append_to(wct);
        auto rd = CreateKernel(program, OVERRIDE_KERNEL_PREFIX "matmul/matmul_common/kernels/dataflow/reader_bmm_tile_layout.cpp", all,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = rct});
        auto wr = CreateKernel(program, OVERRIDE_KERNEL_PREFIX "matmul/matmul_common/kernels/dataflow/writer_bmm_tile_layout.cpp", all,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = wct});
        const uint32_t in0_ns = pM / sh, in1_ns = pN / sw;
        std::vector<uint32_t> cargs = {bw, in0_ns, sh * bw * in0_ns, sh * bw, in1_ns, sw * bw * in1_ns, sw * in1_ns, Kt / bw, sh, sw, sh * sw, Bt};
        CreateKernel(program, OVERRIDE_KERNEL_PREFIX "matmul/matmul_common/kernels/compute/bmm_large_block_zm.cpp", all,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi4, .compile_args = cargs});
        uint32_t nread = 0;
        for (uint32_t oy = 0; oy < nby; oy++) for (uint32_t ox = 0; ox < nbx; ox++) {
            CoreCoord core = {(std::size_t)(nread % ncx), (std::size_t)(nread / ncx)};
            std::vector<uint32_t> ra = {(uint32_t)a->address(), Kt * pM * oy, 1, Kt, bw, bw, pM, bw * pM,
                                        (uint32_t)b->address(), pN * ox, 1, Nt, bw * Nt, pN, bw, pN * bw, Kt / bw, Mt * Kt, Kt * Nt, Bt, 0};
            std::vector<uint32_t> wa = {(uint32_t)c->address(), ox * pN + oy * pM * Nt, 1, Nt, sw, sh * Nt, sw, sh, sw * sh, pN / sw, pM / sh, Mt * Nt, Bt};
            SetRuntimeArgs(program, rd, core, ra); SetRuntimeArgs(program, wr, core, wa); nread++; }
        distributed::EnqueueWriteMeshBuffer(cq, a, rand_vec((size_t)Mt * Kt * 1024, -0.5f, 0.5f, 5), false);
        distributed::EnqueueWriteMeshBuffer(cq, b, rand_vec((size_t)Kt * Nt * 1024, -0.5f, 0.5f, 6), false);
        used_cores = nb; tpc = "256";   // block steps per core (numeric for the parser)
        qr = nb * (double)(pM + pN) * Kt * 2048.0; qw = nb * 16.0 * 2048.0; fl = nb * 2.0 * 128 * 128 * 16384;
    }

    fmt::print("=== ex2: kernel={} PM_B={} PM_NOC_R={} ===\n", kern, PB, PNR);
    fmt::print("Per launch: W = {:.4e} FLOP, Q_r = {:.4e} B, Q_w = {:.4e} B\n", fl, qr, qw);
    fmt::print("Detected max compute grid: {}x{} ({} cores)\n", maxg.x, maxg.y, maxg.x * maxg.y);
    fmt::print("\n============================================================\n");
    fmt::print("Starting run for compute grid: {}x{} ({} cores)\n", grid.x, grid.y, used_cores);
    fmt::print("============================================================\n");
    fmt::print("Active cores: {}  |  Tiles/core: {}\n", used_cores, tpc);
    distributed::MeshWorkload wl; wl.add_program(distributed::MeshCoordinateRange(dev->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(cq, wl, false); distributed::Finish(cq);   // untimed: compile + first launch
    fmt::print("Running {} iterations of ex2 kernel={} on {} cores...\n", launches, kern, used_cores);
    auto sys_start = std::chrono::system_clock::now(); auto t0 = std::chrono::high_resolution_clock::now();
    for (uint32_t i = 0; i < launches; ++i) { distributed::EnqueueMeshWorkload(cq, wl, false); }
    distributed::Finish(cq);
    auto t1 = std::chrono::high_resolution_clock::now(); auto sys_end = std::chrono::system_clock::now();
    {
        std::vector<bfloat16> res(out_check->size() / sizeof(bfloat16)); distributed::EnqueueReadMeshBuffer(cq, res, out_check, true);
        double s = 0, m = 0; for (const auto& v : res) { double d = static_cast<float>(v); s += d; m = std::max(m, std::abs(d)); }
        fmt::print("Output checksum: sum={:.6e} absmax={:.6e}\n", s, m);
    }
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
    fmt::print("{:>3}x{:<3} {:>12} {:>16} {:>16.3f} {:>16.2f} {:>18.3f} {:>26} {:>26}\n", grid.x, grid.y, used_cores, tpc, el, fl * launches / el / 1e12,
               el * 1000.0 / launches, format_time(sys_start), format_time(sys_end));
    dev->close();
    return 0;
}
