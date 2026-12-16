#include "runtime/rng_state.h"
#include "runtime/runtime.h"
#include "runtime/backend.h"
#include "runtime/device.h"
#include "runtime/executor_entry.h"
#include "runtime/async_exec.h"
#include <cstring>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace jittor {

EXTERN_LIB void sync_all(bool device_sync);

RuntimeRngState& runtime_rng_state() { return native_runtime().rng(); }

namespace {

int stream_count(const string& backend) {
    if (backend == "cpu") return 1;
    if (backend != "acl")
        throw std::invalid_argument("RNG state supports CPU and ACL, not " + backend);
    const int count = backend_device_count("acl");
    if (count <= 0) throw std::runtime_error("ACL RNG requires an available ACL device");
    return count;
}

int stream_device(const string& backend, int device) {
    const int count = stream_count(backend);
    if (device == -1) device = backend == "cpu" ? 0 : current_device();
    if (device < 0 || device >= count)
        throw std::invalid_argument("RNG device index is outside the visible backend");
    return device;
}

AclRngStream& acl_stream(int device) {
    auto& owner = runtime_rng_state();
    auto found = owner.acl_streams.find(device);
    if (found == owner.acl_streams.end()) {
        AclRngStream initial;
        initial.seed = owner.global_seed;
        found = owner.acl_streams.emplace(device, initial).first;
    }
    return found->second;
}

struct ParsedState {
    uint64 seed = 0;
    int64 offset = 0;
    std::default_random_engine engine;
    bool is_mt = false;
    std::mt19937 mt_engine;
};

// Entire malformed payload is rejected before flushing queued work or changing
// any generator. The engine's parameters identify this serialization format.
ParsedState parse_state(const string& payload, const string& backend, int device) {
    if (payload.empty() || payload.size() > 65536)
        throw std::invalid_argument("Invalid RNG state byte length");
    std::istringstream input(payload);
    input.imbue(std::locale::classic());
    string version, saved_backend;
    int saved_device = -1;
    ParsedState result;
    input >> version;
    if (version == "JITTOR_CPU_MT19937_1") {
        if (backend != "cpu" || device != 0)
            throw std::invalid_argument("RNG MT state backend/device mismatch");
        const auto parsed = decode_cpu_rng_snapshot(payload);
        result.seed = parsed.seed;
        result.is_mt = true;
        result.mt_engine = parsed.mt_engine;
        return result;
    } else if (version == "JTCPU1") {
        // Checkpoints before the runtime RNG API stored a signed 32-bit seed
        // and this same complete host engine. Restore its position, not a
        // freshly seeded engine; this format never described an ACL stream.
        int32 legacy_seed;
        if (backend != "cpu" || device != 0
                || !(input >> legacy_seed >> std::ws >> result.engine))
            throw std::invalid_argument("RNG legacy host engine state mismatch");
        result.seed = static_cast<uint64>(static_cast<int64>(legacy_seed));
    } else {
        if (!(input >> saved_backend >> saved_device >> result.seed >> result.offset)
                || version != "JITTOR_RNG_1" || saved_backend != backend
                || saved_device != device || result.offset < 0)
            throw std::invalid_argument("RNG state version/backend/device/header mismatch");
        if (backend == "cpu") {
            uint64 minimum, maximum;
            if (result.offset != 0 || !(input >> minimum >> maximum >> std::ws >> result.engine)
                    || minimum != std::default_random_engine::min()
                    || maximum != std::default_random_engine::max())
                throw std::invalid_argument("RNG host engine state mismatch");
        } else {
            string kind;
            if (!(input >> kind) || kind != "ACL_COUNTER")
                throw std::invalid_argument("RNG ACL counter state mismatch");
        }
    }
    input >> std::ws;
    if (!input.eof()) throw std::invalid_argument("Unexpected trailing RNG state bytes");
    return result;
}

string encode_state(const string& backend, int device) {
    auto& owner = runtime_rng_state();
    if (backend == "cpu") {
        std::lock_guard<std::mutex> guard(owner.host_mutex);
        return owner.host_mt ? encode_cpu_mt_rng_state(owner.host_seed, *owner.host_mt)
                             : encode_cpu_rng_state(owner.host_seed, owner.host_engine);
    }
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << "JITTOR_RNG_1 " << backend << ' ' << device << ' ';
    const auto& stream = acl_stream(device);
    output << stream.seed << ' ' << stream.offset << " ACL_COUNTER";
    return output.str();
}

void apply_state(const string& backend, int device, const ParsedState& state) {
    auto& owner = runtime_rng_state();
    if (backend == "cpu") {
        auto mt = state.is_mt ? std::unique_ptr<std::mt19937>(new std::mt19937(state.mt_engine)) : nullptr;
        std::lock_guard<std::mutex> guard(owner.host_mutex);
        owner.host_seed = state.seed;
        owner.host_engine = state.engine;
        owner.host_mt = std::move(mt);
    } else {
        auto& stream = acl_stream(device);
        stream.seed = state.seed;
        stream.offset = state.offset;
    }
}

void seed_stream(const string& backend, int device, uint64 seed, const string& cpu_engine="native") {
    auto& owner = runtime_rng_state();
    if (backend == "cpu") {
        seed_cpu_rng(seed, cpu_engine);
    } else {
        auto& stream = acl_stream(device);
        stream.seed = seed;
        stream.offset = 0;
    }
}

} // namespace

string encode_cpu_rng_state(uint64 seed, const std::default_random_engine& engine) {
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << "JITTOR_RNG_1 cpu 0 " << seed << " 0 "
           << std::default_random_engine::min() << ' '
           << std::default_random_engine::max() << ' ' << engine;
    return output.str();
}

void decode_cpu_rng_state(const string& payload, uint64& seed,
                          std::default_random_engine& engine) {
    const auto parsed = parse_state(payload, "cpu", 0);
    if (parsed.is_mt) throw std::invalid_argument("MT snapshot requires its modeful CPU decoder");
    seed = parsed.seed;
    engine = parsed.engine;
}

string encode_cpu_mt_rng_state(uint64 seed, const std::mt19937& engine) {
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << "JITTOR_CPU_MT19937_1 " << seed << ' ' << engine;
    return output.str();
}

CpuRngSnapshot decode_cpu_rng_snapshot(const string& payload) {
    if (payload.empty() || payload.size() > 65536)
        throw std::invalid_argument("Invalid CPU RNG snapshot byte length");
    std::istringstream input(payload);
    input.imbue(std::locale::classic());
    string tag;
    input >> tag;
    CpuRngSnapshot result;
    if (tag != "JITTOR_CPU_MT19937_1") {
        const auto legacy = parse_state(payload, "cpu", 0);
        result.seed = legacy.seed;
        result.engine = legacy.engine;
        return result;
    }
    string seed_word;
    if (!(input >> seed_word) || seed_word.empty() || seed_word[0] == '-')
        throw std::invalid_argument("Malformed CPU MT seed");
    std::istringstream seed_input(seed_word);
    seed_input.imbue(std::locale::classic());
    if (!(seed_input >> result.seed) || !seed_input.eof())
        throw std::invalid_argument("Malformed CPU MT seed");
    std::ostringstream engine_bytes;
    engine_bytes.imbue(std::locale::classic());
    bool any_word = false;
    for (int i = 0; i <= 624; ++i) {
        uint64 word;
        string token;
        if (!(input >> token) || token.empty() || token[0] == '-')
            throw std::invalid_argument("Malformed CPU MT engine word");
        std::istringstream word_input(token);
        word_input.imbue(std::locale::classic());
        if (!(word_input >> word) || !word_input.eof()
                || word > (i == 624 ? 624ull : 0xffffffffull))
            throw std::invalid_argument("Malformed CPU MT engine state/cursor");
        if (i < 624) any_word |= word != 0;
        engine_bytes << word << ' ';
    }
    input >> std::ws;
    if (!input.eof() || !any_word)
        throw std::invalid_argument("Invalid CPU MT complete state or trailing bytes");
    std::istringstream engine_input(engine_bytes.str());
    engine_input.imbue(std::locale::classic());
    if (!(engine_input >> result.mt_engine))
        throw std::invalid_argument("Malformed CPU MT engine");
    result.is_mt = true;
    return result;
}

void seed_cpu_rng(uint64 seed, const string& kind) {
    if (kind != "native" && kind != "mt19937")
        throw std::invalid_argument("Unknown CPU RNG engine");
    auto mt = kind == "mt19937" ? std::unique_ptr<std::mt19937>(new std::mt19937(uint32(seed))) : nullptr;
    std::default_random_engine legacy(seed);
    auto& owner = runtime_rng_state();
    std::lock_guard<std::mutex> guard(owner.host_mutex);
    owner.host_seed = seed;
    owner.host_engine = legacy;
    owner.host_mt = std::move(mt);
}

string rng_cpu_engine() {
    auto& owner = runtime_rng_state();
    std::lock_guard<std::mutex> guard(owner.host_mutex);
    return owner.host_mt ? "mt19937" : "native";
}

AclRngSpan reserve_acl_random(int device, int64 elements) {
    // Kernel launchers already own the executor. Compatibility generator
    // hooks can reserve counters from the host before a graph is submitted,
    // so acquire the same process-wide entry lock when called externally.
    // ExecutorEntryScope is recursive by thread; the recursive call below
    // reaches the state mutation with the lock held in either case.
    //
    // The async-execution worker is the exception at both ends. It runs a
    // batch whose entry scope is held by no thread -- the caller let go of it
    // when it handed the batch over -- so it looks external, and taking the
    // scope here would deadlock against a Python thread that holds it and is
    // waiting for this batch inside `sync_all`. It needs no scope: one batch
    // runs at a time and every executor entry waits for it first, so the
    // worker and the Python thread never reach this state together. An
    // external caller does have to wait for that batch, since its counters
    // are reserved as the batch runs.
    if (!inside_executor() && !on_async_worker()) {
        async_exec_wait();
        ExecutorEntryScope lock;
        return reserve_acl_random(device, elements);
    }
    if (device < 0 || elements < 0) throw std::invalid_argument("Invalid ACL random reservation");
    auto& state = acl_stream(device);
    if (elements > std::numeric_limits<int64>::max() - state.offset)
        throw std::overflow_error("ACL RNG offset exhausted");
    AclRngSpan span;
    // CANN receives a signed int64 seed carrying the original 64 seed bits.
    static_assert(sizeof(span.seed) == sizeof(state.seed), "seed width mismatch");
    std::memcpy(&span.seed, &state.seed, sizeof(span.seed));
    span.offset = state.offset;
    state.offset += elements;
    return span;
}

string rng_state(const string& backend, int device) {
    // The worker reserves counters as it runs, and takes no entry scope.
    async_exec_wait();
    ExecutorEntryScope lock;
    device = stream_device(backend, device);
    sync_all(true);
    return encode_state(backend, device);
}

void set_rng_state(const string& backend, const string& state, int device) {
    // The worker reserves counters as it runs, and takes no entry scope.
    async_exec_wait();
    ExecutorEntryScope lock;
    device = stream_device(backend, device);
    auto parsed = parse_state(state, backend, device);
    sync_all(true);
    apply_state(backend, device, parsed);
}

vector<string> rng_states(const string& backend) {
    // The worker reserves counters as it runs, and takes no entry scope.
    async_exec_wait();
    ExecutorEntryScope lock;
    const int count = stream_count(backend);
    sync_all(true);
    vector<string> result;
    result.reserve(count);
    for (int device = 0; device < count; ++device) result.push_back(encode_state(backend, device));
    return result;
}

void set_rng_states(const string& backend, const vector<string>& states) {
    // The worker reserves counters as it runs, and takes no entry scope.
    async_exec_wait();
    ExecutorEntryScope lock;
    const int count = stream_count(backend);
    if (states.size() != static_cast<size_t>(count))
        throw std::invalid_argument("RNG state count must match every visible device");
    vector<ParsedState> parsed;
    parsed.reserve(count);
    for (int device = 0; device < count; ++device)
        parsed.push_back(parse_state(states[device], backend, device));
    sync_all(true);
    for (int device = 0; device < count; ++device) apply_state(backend, device, parsed[device]);
}

uint64 rng_initial_seed(const string& backend, int device) {
    // The worker reserves counters as it runs, and takes no entry scope.
    async_exec_wait();
    ExecutorEntryScope lock;
    device = stream_device(backend, device);
    return backend == "cpu" ? runtime_rng_state().host_seed : acl_stream(device).seed;
}

void rng_manual_seed(const string& backend, uint64 seed, int device, const string& cpu_engine) {
    // The worker reserves counters as it runs, and takes no entry scope.
    async_exec_wait();
    ExecutorEntryScope lock;
    device = stream_device(backend, device);
    if ((cpu_engine != "native" && cpu_engine != "mt19937")
            || (backend != "cpu" && cpu_engine != "native"))
        throw std::invalid_argument("RNG CPU engine/backend mismatch");
    sync_all(true);
    seed_stream(backend, device, seed, cpu_engine);
}

void rng_manual_seed_all(const string& backend, uint64 seed) {
    // The worker reserves counters as it runs, and takes no entry scope.
    async_exec_wait();
    ExecutorEntryScope lock;
    const int count = stream_count(backend);
    sync_all(true);
    for (int device = 0; device < count; ++device) seed_stream(backend, device, seed);
}

} // namespace jittor
