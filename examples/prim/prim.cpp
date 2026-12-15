// SPDX-License-Identifier: Apache-2.0
// prim: micro-kernels that each exercise ONE primitive of a tt-metal kernel, from 1 core to the full grid.
// PRIM_MODE = read | write | rw | l1copy | mcast | unpackA | mul1 | mul_k | add_k | matmul_k | sfpu_exp_k | sfpu_gelu_k | pack | unpack_pack
// STREAM_K = repetitions inside a step for *_k modes. HIGH_POWER_GRIDS = grid list. Usage: prim M N ITERS
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <fmt/core.h>
#include <fmt/format.h>
#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/bfloat8.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/tilize_utils.hpp>
#include <tt-metalium/work_split.hpp>
using namespace tt::constants; using namespace tt; using namespace tt::tt_metal;
#ifndef OVERRIDE_KERNEL_PREFIX
#define OVERRIDE_KERNEL_PREFIX ""
#endif
struct GridCandidate { uint32_t x = 0; uint32_t y = 0; };
struct RunReport { uint32_t gx, gy, cores; std::string tiles; double t, tflops, per_iter; std::string start, end; };
struct ModeSpec { std::string rdef, wdef, cdef; bool l1_bytes = false; bool mcast = false; };
static const std::map<std::string, ModeSpec> kModes = {
    {"read",        {"R_STREAM_A", "",        "C_POPIN"}},
    {"write",       {"",           "W_STREAM","C_PUSHOUT"}},
    {"rw",          {"R_STREAM_A", "W_STREAM","C_PASS"}},
    {"l1copy",      {"R_L1COPY",   "",        "C_POPIN", true}},
    {"mcast",       {"",           "W_MCAST", "C_PUSHOUT", false, true}},
    {"unpackA",     {"R_ONCE_A",   "",        "C_UNPACK_A"}},
    {"mul1",        {"R_ONCE_AB",  "",        "C_MUL1"}},
    {"mul_k",       {"R_ONCE_AB",  "",        "C_MUL_K"}},
    {"add_k",       {"R_ONCE_AB",  "",        "C_ADD_K"}},
    {"matmul_k",    {"R_ONCE_AB",  "",        "C_MATMUL_K"}},
    {"sfpu_exp_k",  {"R_ONCE_A",   "",        "C_SFPU_EXP_K"}},
    {"sfpu_gelu_k", {"R_ONCE_A",   "",        "C_SFPU_GELU_K"}},
    {"pack",        {"",           "W_SINK",  "C_PACK"}},
    {"unpack_pack", {"R_ONCE_A",   "W_SINK",  "C_UNPACK_PACK"}},
    {"opcal",       {"R_ONCE_AB",  "",        "OPCAL"}},
    {"opcal_pack",  {"R_ONCE_AB",  "W_SINK",  "OPCAL"}},
    {"opf",         {"R_RES_AB",   "",        "OPF"}},
    {"lad",         {"R_RES_AB",   "W_SINK",  "LAD"}},   // kernel ladder: one tile per step, structure of a real ttnn kernel
    {"pur",         {"R_RES_AB",   "W_SINK",  "LAD"}},   // pure stages (LLK level): unpack only, op without pack, see pur_compute.cpp
};
static std::string format_time(std::chrono::system_clock::time_point tp) {
    auto t = std::chrono::system_clock::to_time_t(tp);
    auto us = std::chrono::duration_cast<std::chrono::microseconds>(tp.time_since_epoch()) % std::chrono::seconds(1);
    std::tm tm_buf{}; localtime_r(&t, &tm_buf); char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%04d-%02d-%02d %02d:%02d:%02d.%06lld", tm_buf.tm_year + 1900, tm_buf.tm_mon + 1, tm_buf.tm_mday, tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec, static_cast<long long>(us.count()));
    return std::string(buffer);
}
static std::vector<GridCandidate> parse_env_grids(uint32_t max_x, uint32_t max_y) {
    std::vector<GridCandidate> result; const char* v = std::getenv("HIGH_POWER_GRIDS");
    if (v == nullptr || *v == '\0') { result.push_back({max_x, max_y}); return result; }
    std::string spec(v); size_t pos = 0;
    while (pos < spec.size()) {
        size_t comma = spec.find(',', pos); if (comma == std::string::npos) { comma = spec.size(); }
        std::string item = spec.substr(pos, comma - pos); size_t xp = item.find('x');
        if (xp != std::string::npos) { uint32_t gx = std::stoul(item.substr(0, xp)), gy = std::stoul(item.substr(xp + 1)); if (gx >= 1 && gy >= 1 && gx <= max_x && gy <= max_y) result.push_back({gx, gy}); else fmt::print("HIGH_POWER_GRIDS: dropping {}x{}\n", gx, gy); }
        pos = comma + 1;
    }
    return result;
}
int main(int argc, char* argv[]) {
    uint32_t M = 1024, N = 2048, num_iterations = 100;
    if (argc >= 2) { M = std::stoul(argv[1]); } if (argc >= 3) { N = std::stoul(argv[2]); } if (argc >= 4) { num_iterations = std::stoul(argv[3]); }
    uint32_t k_rep = 1; if (const char* v = std::getenv("STREAM_K"); v != nullptr && *v != '\0') { k_rep = std::stoul(v); }
    std::string mode = "rw"; if (const char* v = std::getenv("PRIM_MODE"); v != nullptr && *v != '\0') { mode = v; }
    TT_FATAL(kModes.count(mode) == 1, "unknown PRIM_MODE {}", mode);
    std::string pop = "base"; if (const char* v = std::getenv("PRIM_OP"); v != nullptr && *v != '\0') { pop = v; }
    std::string pdst = "same"; if (const char* v = std::getenv("PRIM_DST"); v != nullptr && *v != '\0') { pdst = v; }
    static const std::map<std::string, std::string> kOps{{"base","OP_BASE"},{"unpack","OP_UNPACK"},{"add","OP_ADD"},{"sub","OP_SUB"},{"mul","OP_MUL"},{"matmul","OP_MATMUL"},{"exp","OP_EXP"},{"gelu","OP_GELU"},{"gelu_acc","OP_GELU_ACC"},{"abs","OP_ABS"},
        {"copy","OP_COPY"},{"copy1","OP_COPY1"},{"copypack","OP_COPYPACK"},{"relu","OP_RELU"},{"sqrt","OP_SQRT"},{"recip","OP_RECIP"},{"tanh","OP_TANH"},{"log","OP_LOG"},{"square","OP_SQUARE"},{"silu","OP_SILU"},{"sigmoid","OP_SIGMOID"},
        {"badd_row","OP_BADD_ROW"},{"badd_col","OP_BADD_COL"},{"badd_scal","OP_BADD_SCAL"},{"bmul_row","OP_BMUL_ROW"},{"bmul_col","OP_BMUL_COL"},{"bmul_scal","OP_BMUL_SCAL"},
        {"rsum_row","OP_RSUM_ROW"},{"rsum_col","OP_RSUM_COL"},{"rsum_scal","OP_RSUM_SCAL"},{"rmax_row","OP_RMAX_ROW"},{"transpose","OP_TRANSPOSE"},
        {"tc_bf16_u16","OP_TC_BF16_U16"},{"tc_u16_bf16","OP_TC_U16_BF16"},
        {"s0","LAD_S0"},{"c","LAD_C"},{"cp","LAD_CP"},
        {"ua","PUR_UA"},{"uab","PUR_UAB"},{"umm","PUR_UMM"},{"addn","OP_ADD_NP"},{"subn","OP_SUB_NP"},{"muln","OP_MUL_NP"}};
    // opf operand format (A and B in DRAM and L1): PRIM_FMT = bf16 (default) | bfp8 | fp32
    std::string pfmt = "bf16"; if (const char* v = std::getenv("PRIM_FMT"); v != nullptr && *v != '\0') { pfmt = v; }
    static const std::map<std::string, std::pair<tt::DataFormat, uint32_t>> kFmt{{"bf16", {tt::DataFormat::Float16_b, 2048}}, {"bfp8", {tt::DataFormat::Bfp8_b, 1088}}, {"fp32", {tt::DataFormat::Float32, 4096}}};
    TT_FATAL(kFmt.count(pfmt) == 1, "PRIM_FMT must be bf16|bfp8|fp32: {}", pfmt);
    // opf (fresh data): PRIM_NR resident tiles per operand, PRIM_DIST = unif (U(-0.5,0.5), default) | randn | absrandn, PRIM_FID = LoFi | HiFi2 | HiFi3 | HiFi4
    uint32_t nr = 16; if (const char* v = std::getenv("PRIM_NR"); v != nullptr && *v != '\0') { nr = std::stoul(v); }
    std::string pdist = "unif"; if (const char* v = std::getenv("PRIM_DIST"); v != nullptr && *v != '\0') { pdist = v; }
    std::string pfid = "HiFi4"; if (const char* v = std::getenv("PRIM_FID"); v != nullptr && *v != '\0') { pfid = v; }
    static const std::map<std::string, MathFidelity> kFid{{"LoFi", MathFidelity::LoFi}, {"HiFi2", MathFidelity::HiFi2}, {"HiFi3", MathFidelity::HiFi3}, {"HiFi4", MathFidelity::HiFi4}};
    TT_FATAL(kFid.count(pfid) == 1 && (pdist == "unif" || pdist == "randn" || pdist == "absrandn") && nr >= 8, "PRIM_FID/PRIM_DIST/PRIM_NR invalid: {} {} {}", pfid, pdist, nr);
    TT_FATAL(kOps.count(pop) == 1 && (pdst == "same" || pdst == "ind"), "PRIM_OP/PRIM_DST invalid: {} {}", pop, pdst);
    const bool is_pur = (mode == "pur");
    const bool is_lad = (mode == "lad" || is_pur);
    const bool is_opf = (mode == "opf" || is_lad);   // lad uses the same resident operands (NR tiles of A and B)
    const bool is_opcal = (mode == "opcal" || mode == "opcal_pack" || is_opf);
    const ModeSpec& ms = kModes.at(mode);
    const bool has_reader = !ms.rdef.empty(), has_writer = !ms.wdef.empty();
    const bool streams_in = (ms.rdef == "R_STREAM_A" || ms.rdef == "R_STREAM_AB"), streams_out = (ms.wdef == "W_STREAM");
    const uint32_t Mt = M / TILE_HEIGHT, Nt = N / TILE_WIDTH, total_tiles = Mt * Nt;
    const double bytes_r = streams_in ? (ms.rdef == "R_STREAM_AB" ? 2.0 : 1.0) * total_tiles * 2048.0 : 0.0;
    const double bytes_w = streams_out ? total_tiles * 2048.0 : 0.0;
    const double bytes_l1 = ms.l1_bytes ? total_tiles * 2048.0 : 0.0;
    const bool compute_counts = (mode != "read" && mode != "write" && mode != "rw" && mode != "l1copy" && mode != "mcast" && mode != "pack") && !(is_opcal && (pop == "base" || pop == "unpack" || pop == "copy"));
    const double flop_per_issue = (is_opcal && pop == "matmul") ? 2.0 * 32 * TILE_HW : static_cast<double>(TILE_HW);
    const double ops_per_iter = compute_counts ? static_cast<double>(k_rep) * total_tiles * flop_per_issue : 0.0;
    const bool init_each = std::getenv("PRIM_INITEACH") && std::string(std::getenv("PRIM_INITEACH")) == "1";
    fmt::print("=== prim: mode={} K={} op={} dst={} nr={} dist={} fid={} fmt={} ie={} ===\n", mode, k_rep, is_opcal ? pop : std::string("-"), is_opcal ? pdst : std::string("-"), is_opf ? nr : 0u, pdist, pfid, pfmt, init_each ? 1 : 0);
    fmt::print("Tensor: M={} N={} (tiles: {}x{} = {})  |  Iterations: {}\n", M, N, Mt, Nt, total_tiles, num_iterations);
    fmt::print("Per iteration: steps = {} tiles, W = {:.4e} ops, Q_r(DRAM) = {:.4e} B, Q_w(DRAM) = {:.4e} B, Q_l1(NoC L1->L1) = {:.4e} B\n", total_tiles, ops_per_iter, bytes_r, bytes_w, bytes_l1);
    fmt::print("Data format: {}\n", pfmt);
    constexpr int device_id = 0;
    auto mesh_device = distributed::MeshDevice::create_unit_mesh(device_id);
    auto& cq = mesh_device->mesh_command_queue();
    auto max_core_grid = mesh_device->compute_with_storage_grid_size();
    const uint32_t max_x = max_core_grid.x, max_y = max_core_grid.y;
    fmt::print("Detected max compute grid: {}x{} ({} cores)\n", max_x, max_y, max_x * max_y);
    const auto test_grids = parse_env_grids(max_x, max_y);
    fmt::print("Selected test grids:\n"); for (const auto& g : test_grids) { fmt::print("  {}x{} ({})\n", g.x, g.y, g.x * g.y); }
    std::mt19937 rng(42); std::uniform_real_distribution<float> dist(-0.5f, 0.5f); std::normal_distribution<float> ndist(0.0f, 1.0f);
    auto draw = [&]() { if (pdist == "randn") return ndist(rng); if (pdist == "absrandn") return std::fabs(ndist(rng)); return dist(rng); };
    std::vector<bfloat16> a_vec(M * N), b_vec(M * N);
    for (auto& v : a_vec) { v = bfloat16(draw()); } for (auto& v : b_vec) { v = bfloat16(draw()); }
    a_vec = tilize_nfaces(a_vec, M, N); b_vec = tilize_nfaces(b_vec, M, N);
    // operands in another format: random values in tile order (layout does not matter for the cost)
    std::vector<uint32_t> a_raw, b_raw;
    if (pfmt != "bf16") {
        std::vector<float> af(a_vec.size()), bf(b_vec.size());
        for (size_t i = 0; i < af.size(); i++) { af[i] = static_cast<float>(a_vec[i]); bf[i] = static_cast<float>(b_vec[i]); }
        if (pfmt == "bfp8") { a_raw = pack_as_bfp8_tiles(ttsl::Span<const float>(af), false, false); b_raw = pack_as_bfp8_tiles(ttsl::Span<const float>(bf), false, false); }
        else { a_raw.resize(af.size()); b_raw.resize(bf.size()); std::memcpy(a_raw.data(), af.data(), af.size() * 4); std::memcpy(b_raw.data(), bf.data(), bf.size() * 4); }
    }
    std::vector<RunReport> reports;
    for (size_t gi = 0; gi < test_grids.size(); ++gi) {
        if (gi > 0) { fmt::print("\nWaiting 5 seconds before next run...\n"); std::this_thread::sleep_for(std::chrono::seconds(5)); }
        CoreCoord core_grid{}; core_grid.x = test_grids[gi].x; core_grid.y = test_grids[gi].y;
        fmt::print("\n============================================================\nStarting run for compute grid: {}x{} ({} cores)\n============================================================\n", core_grid.x, core_grid.y, core_grid.x * core_grid.y);
        auto [num_cores, all_cores, core_group_1, core_group_2, work_per_core1, work_per_core2] = split_work_to_cores(core_grid, total_tiles);
        Program program{};
        constexpr uint32_t single_tile_size = sizeof(bfloat16) * TILE_HEIGHT * TILE_WIDTH;
        distributed::DeviceLocalBufferConfig dram_config{.page_size = single_tile_size, .buffer_type = BufferType::DRAM};
        const auto [ab_fmt, ab_tile] = kFmt.at(pfmt);
        distributed::DeviceLocalBufferConfig ab_config{.page_size = ab_tile, .buffer_type = BufferType::DRAM};
        auto a_dram = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = ab_tile * total_tiles}, ab_config, mesh_device.get());
        auto b_dram = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = ab_tile * total_tiles}, ab_config, mesh_device.get());
        auto d_dram = distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = single_tile_size * total_tiles}, dram_config, mesh_device.get());
        const auto cb_fmt = tt::DataFormat::Float16_b;
        for (auto idx : {CBIndex::c_0, CBIndex::c_1, CBIndex::c_16}) { const bool ab = idx != CBIndex::c_16; const uint32_t ntl = (is_opf && ab) ? nr : 2; const uint32_t ts = ab ? ab_tile : single_tile_size; tt_metal::CreateCircularBuffer(program, all_cores, CircularBufferConfig(ntl * ts, {{idx, ab ? ab_fmt : cb_fmt}}).set_page_size(idx, ts)); }
        std::vector<uint32_t> reader_ct_args; TensorAccessorArgs(*a_dram).append_to(reader_ct_args); TensorAccessorArgs(*b_dram).append_to(reader_ct_args);
        std::vector<uint32_t> writer_ct_args; TensorAccessorArgs(*d_dram).append_to(writer_ct_args);
        std::map<std::string, std::string> rdef, wdef, cdef{{"K_REP", std::to_string(k_rep)}, {ms.cdef, "1"}};
        if (is_opcal && init_each) { cdef["INIT_EACH"] = "1"; }
        if (is_opcal) { cdef[kOps.at(pop)] = "1"; if (is_opf) cdef["DIST_" + pdist] = "1"; if (pdst == "ind") cdef["DST_IND"] = "1"; if (mode == "opcal_pack") cdef["OPCAL_PACK"] = "1"; }
        if (has_reader) rdef[ms.rdef] = "1"; if (has_writer) wdef[ms.wdef] = "1";
        KernelHandle reader_id = 0, writer_id = 0;
        if (has_reader) reader_id = tt_metal::CreateKernel(program, OVERRIDE_KERNEL_PREFIX "prim/kernels/dataflow/prim_reader.cpp", all_cores, DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = reader_ct_args, .defines = rdef});
        if (has_writer) writer_id = tt_metal::CreateKernel(program, OVERRIDE_KERNEL_PREFIX "prim/kernels/dataflow/prim_writer.cpp", all_cores, DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = writer_ct_args, .defines = wdef});
        auto compute_id = tt_metal::CreateKernel(program, is_pur ? OVERRIDE_KERNEL_PREFIX "prim/kernels/compute/pur_compute.cpp" : is_lad ? OVERRIDE_KERNEL_PREFIX "prim/kernels/compute/lad_compute.cpp" : is_opf ? OVERRIDE_KERNEL_PREFIX "prim/kernels/compute/opf_compute.cpp" : is_opcal ? OVERRIDE_KERNEL_PREFIX "prim/kernels/compute/opcal_compute.cpp" : OVERRIDE_KERNEL_PREFIX "prim/kernels/compute/prim_compute.cpp", all_cores, ComputeConfig{.math_fidelity = kFid.at(pfid), .defines = cdef});
        // multicast rectangle (physical coords) and neighbour map (next core in the grid, wrapping)
        const CoreCoord p_start = mesh_device->worker_core_from_logical_core(CoreCoord{0, 0});
        const CoreCoord p_end = mesh_device->worker_core_from_logical_core(CoreCoord{core_grid.x - 1, core_grid.y - 1});
        std::vector<CoreCoord> cores_list; for (const auto& range : all_cores.ranges()) for (const auto& c : range) cores_list.push_back(c);
        uint32_t work_offset = 0, ci = 0;
        auto work_groups = {std::make_pair(core_group_1, work_per_core1), std::make_pair(core_group_2, work_per_core2)};
        for (const auto& [ranges, work_per_core] : work_groups) for (const auto& range : ranges.ranges()) for (const auto& core : range) {
            const CoreCoord nbr = mesh_device->worker_core_from_logical_core(cores_list[(ci + 1) % cores_list.size()]);
            const bool sender = (core.x == 0 && core.y == 0);
            if (has_reader) tt_metal::SetRuntimeArgs(program, reader_id, core, {a_dram->address(), b_dram->address(), work_offset, work_per_core, num_iterations, (uint32_t)nbr.x, (uint32_t)nbr.y, nr, total_tiles});
            if (has_writer) tt_metal::SetRuntimeArgs(program, writer_id, core, {d_dram->address(), work_offset, work_per_core, num_iterations, sender ? 1u : 0u, (uint32_t)p_start.x, (uint32_t)p_start.y, (uint32_t)p_end.x, (uint32_t)p_end.y, num_cores});
            tt_metal::SetRuntimeArgs(program, compute_id, core, {work_per_core, num_iterations, nr});
            work_offset += work_per_core; ++ci;
        }
        if (pfmt == "bf16") { distributed::EnqueueWriteMeshBuffer(cq, a_dram, a_vec, false); distributed::EnqueueWriteMeshBuffer(cq, b_dram, b_vec, false); }
        else { distributed::EnqueueWriteMeshBuffer(cq, a_dram, a_raw, false); distributed::EnqueueWriteMeshBuffer(cq, b_dram, b_raw, false); }
        std::string tiles_str = std::to_string(work_per_core1); if (work_per_core2 > 0) tiles_str += " / " + std::to_string(work_per_core2);
        fmt::print("Active cores: {}  |  Tiles/core: {}\n", num_cores, tiles_str);
        fmt::print("Running {} iterations of prim mode={} K={} on {} cores...\n", num_iterations, mode, k_rep, num_cores);
        distributed::MeshWorkload workload; distributed::MeshCoordinateRange device_range(mesh_device->shape()); workload.add_program(device_range, std::move(program));
        auto sys_start = std::chrono::system_clock::now(); auto t_start = std::chrono::high_resolution_clock::now();
        distributed::EnqueueMeshWorkload(cq, workload, false);
        std::vector<bfloat16> result_vec(total_tiles * TILE_HW); distributed::EnqueueReadMeshBuffer(cq, result_vec, d_dram, true);
        auto t_end = std::chrono::high_resolution_clock::now(); auto sys_end = std::chrono::system_clock::now();
        const double elapsed_s = std::chrono::duration<double>(t_end - t_start).count();
        fmt::print("\n=== Results for {}x{} ===\nStart time:      {}\nEnd time:        {}\nTotal time:      {:.3f} s\nThroughput:      {:.2f} TFLOPS\nPer-iteration:   {:.3f} ms\nTest Passed\n", core_grid.x, core_grid.y, format_time(sys_start), format_time(sys_end), elapsed_s, ops_per_iter * num_iterations / elapsed_s / 1e12, elapsed_s * 1000.0 / num_iterations);
        reports.push_back(RunReport{core_grid.x, core_grid.y, num_cores, tiles_str, elapsed_s, ops_per_iter * num_iterations / elapsed_s / 1e12, elapsed_s * 1000.0 / num_iterations, format_time(sys_start), format_time(sys_end)});
    }
    fmt::print("\n\n========================================================================================================================\nSUMMARY REPORT\n========================================================================================================================\n");
    fmt::print("{:>8} {:>12} {:>16} {:>16} {:>16} {:>18} {:>26} {:>26}\n", "Grid", "Cores", "Tiles/Core", "Time [s]", "TFLOPS", "Per iter [ms]", "Start Time", "End Time");
    for (const auto& r : reports) fmt::print("{:>3}x{:<3} {:>12} {:>16} {:>16.3f} {:>16.2f} {:>18.3f} {:>26} {:>26}\n", r.gx, r.gy, r.cores, r.tiles, r.t, r.tflops, r.per_iter, r.start, r.end);
    mesh_device->close();
    return 0;
}
