// Single-sequence CPU teacher forcing. The controller samples resctrl at each barrier.
#include "llama.h"
#ifdef SPECIALISTS
#include "specialist_bank.h"
#endif
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using Tokens = std::vector<llama_token>;

static void barrier(const json & data) {
    std::cout << data.dump() << std::endl;
    std::string reply;
    if (!std::getline(std::cin, reply) || reply != "go") throw std::runtime_error("missing counter signal");
}

int main(int argc, char ** argv) try {
    if (argc != 2) return 2;
    llama_backend_init();
    ggml_backend_dev_t cpu_only[] = {nullptr};
    auto mp = llama_model_default_params();
    mp.devices = cpu_only;
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false; // keep the GGUF block types, no CPU repacking
#ifdef SPECIALISTS
    mp.load_mode = LLAMA_LOAD_MODE_NONE; // writable CPU tensors for per-request specialization
#endif
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) throw std::runtime_error("model load failed");
#ifdef SPECIALISTS
    const auto * file = std::getenv("DRAFT_BANK");
    if (!file) throw std::runtime_error("DRAFT_BANK is required");
    SpecialistBank bank(model, file);
#endif
    auto * vocab = llama_model_get_vocab(model);
    const int nv = llama_vocab_n_tokens(vocab);
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = 2048;
    cp.n_threads = cp.n_threads_batch = 6;
    cp.offload_kqv = cp.op_offload = false;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) throw std::runtime_error("context creation failed");
    auto * batch = llama_batch_ext_init(ctx);
    if (!batch || nv != 151936) throw std::runtime_error("invalid batch or vocabulary");
    auto predict = [&](const llama_token * tokens, int n, int pos) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; ++i) {
            const llama_pos p = pos + i;
            if (llama_batch_ext_add_token(batch, 0, tokens[i]) != i ||
                !llama_batch_ext_set_pos(batch, i, &p)) throw std::runtime_error("bad batch");
        }
        if (!llama_batch_ext_set_output_logits(batch, n-1, true) ||
            llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) throw std::runtime_error("decode failed");
        const float * scores = llama_get_logits_ith(ctx, -1);
        if (!scores) throw std::runtime_error("missing logits");
        auto best = std::max_element(scores, scores + nv);
        if (!std::isfinite(*best)) throw std::runtime_error("invalid logits");
        return llama_token(best - scores);
    };
    std::cout << json{{"model_bytes", llama_model_size(model)}}.dump() << std::endl;
    std::string line;
    while (std::getline(std::cin, line)) {
        auto row = json::parse(line);
        int n = row.at("prompt_n");
        auto reference = row.at("tokens").get<Tokens>();
        if (n < 1 || n > 2048 || reference.size() < 2 || reference.size() > 128 ||
            n + reference.size() - 1 > cp.n_ctx)
            throw std::runtime_error("invalid lengths");
        Tokens prompt(n);
        if (row.contains("prompt")) {
            auto s = row.at("prompt").get<std::string>();
            if (llama_tokenize(vocab, s.data(), s.size(), prompt.data(), n, true, true) != n)
                throw std::runtime_error("prompt token count mismatch");
        } else {
            prompt = row.at("prefix").get<Tokens>();
            if (int(prompt.size()) != n) throw std::runtime_error("prefix length mismatch");
        }
        for (auto * v : {&prompt, &reference})
            for (auto id : *v) if (id < 0 || id >= nv) throw std::runtime_error("bad ID");
        Tokens predicted(reference.size());
        llama_memory_clear(llama_get_memory(ctx), true);
        barrier("prefill");
        auto t0 = Clock::now();
#ifdef SPECIALISTS
        bank.select(row.at("route").get<int>());
#endif
        predicted[0] = predict(prompt.data(), n, 0);
        auto t1 = Clock::now();
        barrier({{"prefill_us", std::chrono::duration<double, std::micro>(t1-t0).count()}});
        t0 = Clock::now();
        for (int i = 1; i < int(reference.size()); ++i)
            predicted[i] = predict(&reference[i-1], 1, n+i-1);
        t1 = Clock::now();
        std::cout << json{{"decode_us", std::chrono::duration<double, std::micro>(t1-t0).count()},
                          {"predicted", predicted}}.dump() << std::endl;
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
