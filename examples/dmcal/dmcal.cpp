// SPDX-License-Identifier: Apache-2.0
//
// dmcal: data-movement calibration. No compute kernel. Each core moves its share of an Mt x Nt bf16 tile tensor.
//   DM_MODE=read   reader only: R reads in flight, then one barrier (data overwritten in L1)
//   DM_MODE=write  writer only: W writes in flight, then one barrier (source = L1 as is)
//   DM_MODE=copy   reader -> CB -> writer (R reads per barrier, W writes per barrier)
//   DM_R, DM_W (default 1); DM_NOC_R, DM_NOC_W = 0|1 (default reader NoC1, writer NoC0)
//   DM_PAGE = tiles per request (default 1; >1 = one large request, code R3); DM_CB_MULT = CB depth in batches (default 2; 1 = single buffer, code D1)
// Usage: metal_example_dmcal M N ITERS   env above + HIGH_POWER_GRIDS="RxC" (one grid)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <fmt/core.h>
#include <fmt/format.h>
#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/tilize_utils.hpp>
#include <tt-metalium/work_split.hpp>

using namespace tt::constants;
using namespace tt;
using namespace tt::tt_metal;

#ifndef OVERRIDE_KERNEL_PREFIX
#define OVERRIDE_KERNEL_PREFIX ""
#endif

struct GridCandidate { uint32_t x = 0; uint32_t y = 0; };
struct RunReport { uint32_t gx, gy, cores; std::string tiles; double t, tflops, per_iter; std::string start, end; };

static std::string format_time(std::chrono::system_clock::time_point tp) {
    auto t = std::chrono::system_clock::to_time_t(tp);
    auto us = std::chrono::duration_cast<std::chrono::microseconds>(tp.time_since_epoch()) % std::chrono::seconds(1);
    std::tm tm_buf{}; localtime_r(&t, &tm_buf);
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%04d-%02d-%02d %02d:%02d:%02d.%06lld", tm_buf.tm_year + 1900, tm_buf.tm_mon + 1,
                  tm_buf.tm_mday, tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec, static_cast<long long>(us.count()));
    return std::string(buffer);
}

static std::vector<GridCandidate> parse_env_grids(uint32_t max_x, uint32_t max_y) {
    std::vector<GridCandidate> result;
    const char* v = std::getenv("HIGH_POWER_GRIDS");
    if (v == nullptr || *v == '\0') { result.push_back({max_x, max_y}); return result; }
    std::string spec(v); size_t pos = 0;
    while (pos < spec.size()) {
        size_t comma = spec.find(',', pos); if (comma == std::string::npos) { comma = spec.size(); }
        std::string item = spec.substr(pos, comma - pos); size_t xp = item.find('x');
        if (xp != std::string::npos) {
            uint32_t gx = static_cast<uint32_t>(std::stoul(item.substr(0, xp)));
            uint32_t gy = static_cast<uint32_t>(std::stoul(item.substr(xp + 1)));
            if (gx >= 1 && gy >= 1 && gx <= max_x && gy <= max_y) { result.push_back({gx, gy}); }
            else { fmt::print("HIGH_POWER_GRIDS: dropping {}x{} (device grid is {}x{})\n", gx, gy, max_x, max_y); }
        }
        pos = comma + 1;
    }
    return result;
}


static uint32_t envu(const char* k, uint32_t d) { const char* v = std::getenv(k); return (v && *v) ? std::stoul(v) : d; }
int main(int argc, char* argv[]) {
    uint32_t M = 1024, N = 2048, iters = 100;
    if (argc >= 2) { M = std::stoul(argv[1]); } if (argc >= 3) { N = std::stoul(argv[2]); } if (argc >= 4) { iters = std::stoul(argv[3]); }
    std::string mode = std::getenv("DM_MODE") ? std::getenv("DM_MODE") : "read";
    TT_FATAL(mode == "read" || mode == "write" || mode == "copy", "DM_MODE must be read|write|copy");
    const uint32_t R = envu("DM_R", 1), W = envu("DM_W", 1), nocr = envu("DM_NOC_R", 1), nocw = envu("DM_NOC_W", 0);
    const uint32_t PG = envu("DM_PAGE", 1), CBM = envu("DM_CB_MULT", 2);
    const bool has_r = mode != "write", has_w = mode != "read";
    const uint32_t Mt = M / TILE_HEIGHT, Nt = N / TILE_WIDTH, total_tiles = Mt * Nt;
    TT_FATAL(PG >= 1 && total_tiles % PG == 0 && CBM >= 1, "DM_PAGE must divide the tile count, DM_CB_MULT >= 1");
    const uint32_t total = total_tiles / PG;   // pages; one request moves one page of PG tiles
    const double qr = has_r ? 2048.0 * total_tiles : 0, qw = has_w ? 2048.0 * total_tiles : 0;
    fmt::print("=== dmcal: mode={} R={} W={} nocr={} nocw={} page={} cbm={} data=random ===\n", mode, R, W, nocr, nocw, PG, CBM);
    fmt::print("Tensor: M={} N={} (tiles: {}, pages: {})  |  Iterations: {}\n", M, N, total_tiles, total, iters);
    fmt::print("Per iteration: W = 0 FLOP, Q_r = {:.4e} B, Q_w = {:.4e} B\n", qr, qw);
    auto mesh_device = distributed::MeshDevice::create_unit_mesh(0);
    auto& cq = mesh_device->mesh_command_queue();
    auto mg = mesh_device->compute_with_storage_grid_size();
    fmt::print("Detected max compute grid: {}x{} ({} cores)\n", mg.x, mg.y, mg.x * mg.y);
    auto grids = parse_env_grids(mg.x, mg.y); TT_FATAL(grids.size() == 1, "one grid per run");
    CoreCoord core_grid{grids[0].x, grids[0].y};
    auto [num_cores, all_cores, g1, g2, w1, w2] = split_work_to_cores(core_grid, total);
    Program program{};
    const uint32_t ts = 2048 * PG;   // page size in bytes
    distributed::DeviceLocalBufferConfig dc{.page_size = ts, .buffer_type = BufferType::DRAM};
    auto src = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = ts * total}, dc, mesh_device.get());
    auto dst = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = ts * total}, dc, mesh_device.get());
    const uint32_t cb_tiles = CBM * std::max(R, W);   // CB size in pages
    tt_metal::CreateCircularBuffer(program, all_cores, CircularBufferConfig(cb_tiles * ts, {{CBIndex::c_0, tt::DataFormat::Float16_b}}).set_page_size(CBIndex::c_0, ts));
    std::vector<uint32_t> rct, wct; TensorAccessorArgs(*src).append_to(rct); TensorAccessorArgs(*dst).append_to(wct); TensorAccessorArgs(*src).append_to(wct);
    const uint32_t use_cb = mode == "copy" ? 1 : 0;
    KernelHandle rd = 0, wr = 0;
    if (has_r) rd = tt_metal::CreateKernel(program, OVERRIDE_KERNEL_PREFIX "dmcal/kernels/reader_dm.cpp", all_cores,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = nocr ? NOC::NOC_1 : NOC::NOC_0, .compile_args = rct});
    if (has_w) wr = tt_metal::CreateKernel(program, OVERRIDE_KERNEL_PREFIX "dmcal/kernels/writer_dm.cpp", all_cores,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = nocw ? NOC::NOC_1 : NOC::NOC_0, .compile_args = wct});
    auto set_args = [&](Program& p, uint32_t it_n) {
        uint32_t off = 0;
        for (const auto& [grp, w] : {std::make_pair(g1, w1), std::make_pair(g2, w2)}) for (const auto& r : grp.ranges()) for (const auto& core : r) {
            if (has_r) tt_metal::SetRuntimeArgs(p, rd, core, {src->address(), off, w, R, it_n, use_cb, cb_tiles, ts});
            if (has_w) tt_metal::SetRuntimeArgs(p, wr, core, {dst->address(), off, w, W, it_n, use_cb, cb_tiles, (uint32_t)src->address(), ts});
            off += w; }
    };
    set_args(program, 1);   // untimed first launch (binary load, dispatch setup) with 1 iteration
    {   // random bf16 data in the source tensor, same distribution as the test kernels (energy of a byte depends on the data)
        std::mt19937 rng(7); std::uniform_real_distribution<float> dist(-1.f, 1.f);
        std::vector<bfloat16> v((size_t)total_tiles * 1024); for (auto& x : v) { x = bfloat16(dist(rng)); }
        distributed::EnqueueWriteMeshBuffer(cq, src, v, true);
    }
    std::string tpc = std::to_string(w1); if (w2 > 0) { tpc += " / " + std::to_string(w2); }
    fmt::print("\n============================================================\n");
    fmt::print("Starting run for compute grid: {}x{} ({} cores)\n", core_grid.x, core_grid.y, num_cores);
    fmt::print("============================================================\n");
    fmt::print("Active cores: {}  |  Tiles/core: {}\n", num_cores, tpc);
    fmt::print("Running {} iterations of dmcal mode={} R={} W={} on {} cores...\n", iters, mode, R, W, num_cores);
    distributed::MeshWorkload wl; wl.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(cq, wl, false); distributed::Finish(cq);
    for (auto& [rng, p] : wl.get_programs()) { set_args(p, iters); }
    auto sys_start = std::chrono::system_clock::now(); auto t0 = std::chrono::high_resolution_clock::now();
    distributed::EnqueueMeshWorkload(cq, wl, false); distributed::Finish(cq);
    auto t1 = std::chrono::high_resolution_clock::now(); auto sys_end = std::chrono::system_clock::now();
    const double el = std::chrono::duration<double>(t1 - t0).count();
    fmt::print("\n=== Results for {}x{} ===\n", core_grid.x, core_grid.y);
    fmt::print("Start time:      {}\n", format_time(sys_start));
    fmt::print("End time:        {}\n", format_time(sys_end));
    fmt::print("Total time:      {:.3f} s\n", el);
    fmt::print("Throughput:      0.00 TFLOPS  |  {:.2f} GB/s read+write\n", (qr + qw) * iters / el / 1e9);
    fmt::print("Per-iteration:   {:.3f} ms\n", el * 1000.0 / iters);
    fmt::print("Test Passed\n");
    fmt::print("\n\n========================================================================================================================\n");
    fmt::print("SUMMARY REPORT\n");
    fmt::print("========================================================================================================================\n");
    fmt::print("{:>8} {:>12} {:>16} {:>16} {:>16} {:>18} {:>26} {:>26}\n", "Grid", "Cores", "Tiles/Core", "Time [s]", "TFLOPS", "Per iter [ms]", "Start Time", "End Time");
    fmt::print("{:>3}x{:<3} {:>12} {:>16} {:>16.3f} {:>16.2f} {:>18.3f} {:>26} {:>26}\n", core_grid.x, core_grid.y, num_cores, tpc, el, 0.0,
               el * 1000.0 / iters, format_time(sys_start), format_time(sys_end));
    mesh_device->close();
    return 0;
}
