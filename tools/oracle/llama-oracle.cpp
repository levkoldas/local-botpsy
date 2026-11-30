#include "llama.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <memory>
#include <string_view>
#include <vector>

#include <unistd.h>

static constexpr int vocab_size = 248320;
static constexpr int max_context = 262144;
static constexpr int batch_size = 512;

enum class case_result { row, end, error };

class case_input {
    unsigned char buffer[32 * 1024];
    size_t first = 0;
    size_t end = 0;

public:
    template <typename Emit>
    case_result read_case(size_t line_number, Emit emit) {
        const auto fail = [&](const char * message) {
            std::fprintf(stderr, "stdin:%zu: %s\n", line_number, message);
            return case_result::error;
        };
        size_t tokens = 0;
        int id = 0;
        bool in_token = false;
        bool saw_byte = false;
        const auto finish = [&] {
            if (in_token) {
                emit(id);
                ++tokens;
            }
            return tokens == 0 ? fail("empty case row") : case_result::row;
        };
        for (;;) {
            if (first == end) {
                // Read whatever is available; a pipe client can wait for
                // logits after sending a row shorter than the buffer.
                ssize_t n;
                do {
                    n = ::read(STDIN_FILENO, buffer, sizeof buffer);
                } while (n < 0 && errno == EINTR);
                if (n < 0) return fail("could not read cases");
                if (n == 0) return saw_byte ? finish() : case_result::end;
                first = 0;
                end = static_cast<size_t>(n);
            }
            saw_byte = true;
            const auto * p = buffer + first;
            const auto * last = buffer + end;
            while (p != last) {
                unsigned char byte = *p++;
                unsigned digit = byte - '0';
                if (digit < 10) {
                    if (!in_token && tokens == max_context) {
                        return fail("row exceeds maximum context (262144 tokens)");
                    }
                    in_token = true;
                    do {
                        // The previous value was below vocab_size.
                        id = id * 10 + static_cast<int>(digit);
                        if (id >= vocab_size) return fail("token ID out of range (expected 0..248319)");
                        if (p == last) break;
                        byte = *p++;
                        digit = byte - '0';
                    } while (digit < 10);
                    // No separator yet: keep accumulating after the refill.
                    if (digit < 10) break;
                }
                if (byte == '\n') {
                    first = static_cast<size_t>(p - buffer);
                    return finish();
                }
                if (byte != ' ' && (byte < '\t' || byte > '\r')) {
                    return fail("expected an ASCII decimal token ID or whitespace");
                }
                if (in_token) {
                    emit(id);
                    ++tokens;
                    id = 0;
                    in_token = false;
                }
            }
            first = end;
        }
    }

    template <typename Emit>
    case_result read_first_case(Emit emit) {
        const auto result = read_case(1, emit);
        if (result == case_result::end) std::fputs("stdin: no case rows\n", stderr);
        return result;
    }
};

struct backend_scope {
    backend_scope() { llama_backend_init(); }
    ~backend_scope() { llama_backend_free(); }
};

struct oracle_context {
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch{nullptr, llama_batch_ext_free};

    bool prepare(llama_model * model, size_t length) {
        // The pinned llama.cpp rounds each context up to 256 positions.
        // Request that size up front so cases in one bucket use the same
        // allocation. The actual decode batches still contain only live tokens.
        static constexpr size_t alignment = 256;
        const auto capacity = static_cast<uint32_t>((length + alignment - 1) / alignment * alignment);
        if (batch && llama_n_ctx(ctx.get()) == capacity) {
            // Each row is independent. Clear both metadata and the underlying
            // KV and recurrent buffers, retaining only the allocation.
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            return true;
        }
        batch.reset();
        ctx.reset();
        auto params = llama_context_default_params();
        params.n_ctx = capacity;
        params.n_batch = batch_size;
        params.n_ubatch = batch_size;
        params.n_outputs_max = 1; // Only the final token requests logits.
        params.n_seq_max = 1;
        params.type_k = GGML_TYPE_F16;
        params.type_v = GGML_TYPE_F16;
        params.offload_kqv = false;
        params.op_offload = false;
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        ctx.reset(llama_init_from_model(model, params));
        if (!ctx || !llama_get_memory(ctx.get())) return false;
        batch.reset(llama_batch_ext_init(ctx.get()));
        return batch != nullptr;
    }
};

static bool logits(llama_model * model, oracle_context & scratch, const std::vector<llama_token> & ids) {
    if (!scratch.prepare(model, ids.size())) return false;
    const auto & ctx = scratch.ctx;
    const auto & batch = scratch.batch;
    for (size_t base = 0; base < ids.size(); base += batch_size) {
        const auto end = std::min(ids.size(), base + batch_size);
        llama_batch_ext_clear(batch.get());
        for (size_t pos = base; pos < end; ++pos) {
            const auto idx = llama_batch_ext_add_token(batch.get(), 0, ids[pos]);
            if (idx < 0) return false;
            const auto position = static_cast<llama_pos>(pos);
            if (!llama_batch_ext_set_pos(batch.get(), idx, &position) ||
                !llama_batch_ext_set_output_logits(batch.get(), idx, pos + 1 == ids.size())) {
                return false;
            }
        }
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) return false;
    }
    // Positive indices refer to batch tokens, not the compressed output rows.
    // Asking for the last output could otherwise accept a row for another token.
    const auto final_idx = static_cast<int>((ids.size() - 1) % batch_size);
    const auto * row = llama_get_logits_ith(ctx.get(), final_idx);
    static_assert(sizeof(float) == 4 && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
    // Pipe clients may wait for this entire row before sending the next case.
    return row && std::fwrite(row, sizeof(float), vocab_size, stdout) == vocab_size
        && std::fflush(stdout) == 0;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fputs("usage: llama-oracle MODEL < CASES\n"
                   "       llama-oracle --check-cases < CASES\n", stderr);
        return 2;
    }
    case_input input;
    size_t line_number = 1;
    if (std::string_view(argv[1]) == "--check-cases") {
        const auto discard = [](llama_token) {};
        auto result = input.read_first_case(discard);
        if (result != case_result::row) return 1;
        do {
            result = input.read_case(++line_number, discard);
        } while (result == case_result::row);
        return result == case_result::end ? 0 : 1;
    }
    std::vector<llama_token> ids;
    const auto collect = [&](llama_token id) { ids.push_back(id); };
    auto result = input.read_first_case(collect);
    if (result != case_result::row) return 1;
    llama_log_set([](ggml_log_level, const char * message, void *) { std::fputs(message, stderr); }, nullptr);
    const backend_scope backend;
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    ggml_backend_dev_t no_devices[] = { nullptr };
    params.devices = no_devices;
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1], params), llama_model_free);
    if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model.get())) != vocab_size) {
        std::fputs("failed to open expected BotPsy vocabulary\n", stderr);
        return 1;
    }
    oracle_context scratch;
    do {
        if (!logits(model.get(), scratch, ids)) {
            std::fprintf(stderr, "stdin:%zu: could not evaluate or write logits\n", line_number);
            return 1;
        }
        ids.clear();
        result = input.read_case(++line_number, collect);
    } while (result == case_result::row);
    return result == case_result::end ? 0 : 1;
}
