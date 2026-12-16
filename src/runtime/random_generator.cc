// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include <sstream>
#include <chrono>
#include <cstring>
#include "runtime/random_generator.h"
#include "runtime/rng_state.h"

namespace jittor {

// Marks the counter-based CUDA offset. Strings written before it carry a
// curand host-generator offset, which cannot be replayed on this stream.
static const char* const kCudaStreamTag = "philox";

RandomGeneratorState::RandomGeneratorState(int64 seed, int device_id, const string& kind)
    : seed_(seed), device_id(device_id), cpu_engine(seed) {
    USER_CHECK(kind == "native" || kind == "mt19937") << "Unknown CPU RNG engine" << kind;
    USER_CHECK(kind == "native" || device_id < 0)
        << "MT19937 is a CPU-only generator engine";
    if (kind == "mt19937") cpu_mt.reset(new std::mt19937((uint32)seed));
}

void RandomGeneratorState::set_seed(int64 seed, const string& kind) {
    USER_CHECK(kind.empty() || kind == "native" || kind == "mt19937")
        << "Unknown CPU RNG engine";
    USER_CHECK(kind != "mt19937" || device_id < 0)
        << "MT19937 is a CPU-only generator engine";
    std::lock_guard<std::mutex> guard(cpu_mutex);
    const bool use_mt = kind.empty() ? bool(cpu_mt) : kind == "mt19937";
    if (use_mt) {
        if (!cpu_mt) cpu_mt.reset(new std::mt19937((uint32)seed));
        else cpu_mt->seed((uint32)seed);
    } else {
        cpu_engine.seed((uint64)seed);
        cpu_mt.reset();
    }
    seed_ = seed;
    cuda_offset = 0;
}

int64 RandomGeneratorState::reserve_cuda(int64 raw_count) {
    ASSERT(raw_count >= 0);
    int64 base = cuda_offset;
    USER_CHECK(!__builtin_add_overflow(cuda_offset, raw_count, &cuda_offset))
        << "Generator: CUDA stream position overflows int64";
    return base;
}

string RandomGeneratorState::get_state() {
    std::lock_guard<std::mutex> guard(cpu_mutex);
    std::ostringstream oss;
    if (cpu_mt) {
        return encode_cpu_mt_rng_state((uint64)seed_, *cpu_mt);
    }
    oss << seed_ << ' ' << device_id << ' ' << cuda_offset << ' '
        << kCudaStreamTag << ' ' << cpu_engine;
    return oss.str();
}

void RandomGeneratorState::set_state(const string& s) {
    std::istringstream header(s);
    string frame;
    header >> frame;
    if (frame == "JITTOR_CPU_MT19937_1" || frame == "JITTOR_RNG_1" || frame == "JTCPU1") {
        USER_CHECK(device_id < 0)
            << "Generator.set_state(): the state belongs to cpu but this generator is on cuda";
        const auto snapshot = decode_cpu_rng_snapshot(s);
        auto mt = snapshot.is_mt ? std::unique_ptr<std::mt19937>(new std::mt19937(snapshot.mt_engine)) : nullptr;
        int64 restored_seed;
        static_assert(sizeof(restored_seed) == sizeof(snapshot.seed), "seed width mismatch");
        std::memcpy(&restored_seed, &snapshot.seed, sizeof(restored_seed));
        std::lock_guard<std::mutex> guard(cpu_mutex);
        seed_ = restored_seed;
        cuda_offset = 0;
        cpu_engine = snapshot.engine;
        cpu_mt = std::move(mt);
        return;
    }
    std::istringstream iss(s);
    int64 new_seed, new_offset;
    int new_device;
    iss >> new_seed >> new_device >> new_offset >> std::ws;
    USER_CHECK(!iss.fail()) << "Generator.set_state(): malformed state string "
        "(expected the byte string previously returned by get_state()).";
    auto engine_start = iss.tellg();
    string tag;
    iss >> tag;
    bool tagged = !iss.fail() && tag == kCudaStreamTag;
    if (!tagged) {
        // A state from before the counter-based CUDA stream. Its CPU part is
        // still exact; a CUDA position into the old curand stream is not.
        USER_CHECK(new_device < 0 || new_offset == 0)
            << "Generator.set_state(): this CUDA state was saved by an older "
               "Jittor whose curand stream cannot be replayed here; reseed with "
               "manual_seed() instead of restoring it.";
        iss.clear();
        iss.seekg(engine_start);
    }
    std::default_random_engine new_engine;
    // std::default_random_engine's own operator>> does not skip leading
    // whitespace (unlike operator>> for the built-in numeric types before
    // it) -- without the explicit std::ws here it tries to parse starting
    // at the separating space itself and silently fails every time.
    iss >> std::ws >> new_engine;
    USER_CHECK(!iss.fail() && new_offset >= 0)
        << "Generator.set_state(): malformed state string "
        "(expected the byte string previously returned by get_state()).";
    iss >> std::ws;
    USER_CHECK(iss.eof()) << "Generator.set_state(): unexpected trailing state bytes";
    USER_CHECK(new_device == device_id)
        << "Generator.set_state(): the state belongs to"
        << (new_device < 0 ? string("cpu") : "cuda:" + std::to_string(new_device))
        << "but this generator is on"
        << (device_id < 0 ? string("cpu") : "cuda:" + std::to_string(device_id));
    USER_CHECK(new_device >= 0 || new_offset == 0)
        << "Generator.set_state(): CPU stream has no CUDA offset";
    std::lock_guard<std::mutex> guard(cpu_mutex);
    seed_ = new_seed;
    cuda_offset = new_offset;
    cpu_engine = new_engine;
    cpu_mt.reset();
}

static int parse_device(const string& device) {
    if (device == "cpu") return -1;
    if (device.substr(0, 4) == "cuda") {
        if (device.size() > 5 && device[4] == ':')
            return std::stoi(device.substr(5));
        return 0;
    }
    LOGf << "Generator: unknown device string" << device << "(expected \"cpu\", \"cuda\", or \"cuda:N\")";
    return -1;
}

static int64 fresh_seed() {
    // matches the intent of torch.Generator().seed(): unpredictable,
    // process/time-derived, not required to be cryptographically secure.
    auto now = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    std::random_device rd;
    uint64 a = (uint64)now, b;
    try { b = ((uint64)rd() << 32) ^ (uint64)rd(); }
    catch (...) { b = 0; }
    return (int64)(a ^ b ^ (a << 21) ^ (b >> 13));
}

RandomGenerator::RandomGenerator(const string& device, const string& cpu_engine) : device_str(device) {
    int device_id = parse_device(device);
    state = std::make_shared<RandomGeneratorState>(fresh_seed(), device_id, cpu_engine);
}

RandomGenerator* RandomGenerator::manual_seed(int64 seed, const string& cpu_engine) {
    state->set_seed(seed, cpu_engine);
    return this;
}

int64 RandomGenerator::reseed(const string& cpu_engine) {
    int64 s = fresh_seed();
    state->set_seed(s, cpu_engine);
    return s;
}

int64 RandomGenerator::initial_seed() {
    std::lock_guard<std::mutex> guard(state->cpu_mutex);
    return state->seed_;
}

string RandomGenerator::get_state() {
    return state->get_state();
}

string RandomGenerator::get_cpu_rng_state() {
    USER_CHECK(state->device_id < 0 && state->cuda_offset == 0)
        << "CPU RNG snapshot requires a CPU-only generator stream";
    std::lock_guard<std::mutex> guard(state->cpu_mutex);
    if (state->cpu_mt) return encode_cpu_mt_rng_state((uint64)state->seed_, *state->cpu_mt);
    return encode_cpu_rng_state((uint64)state->seed_, state->cpu_engine);
}

RandomGenerator* RandomGenerator::set_state(const string& s) {
    state->set_state(s);
    return this;
}

string RandomGenerator::get_device() {
    return device_str;
}

string RandomGenerator::get_cpu_engine() {
    std::lock_guard<std::mutex> guard(state->cpu_mutex);
    return state->cpu_mt ? "mt19937" : "native";
}

} // jittor
