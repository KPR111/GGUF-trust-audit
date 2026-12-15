// gguf_runner: deterministic JSONL scorer/generator on top of libllama.
// One request per input line, one response per output line. Token ids in, token ids out:
// tokenisation and decoding stay in Python so both engines see identical inputs.
#include "ggml-backend.h"
#include "llama.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

using json = nlohmann::json;

static ggml_type parse_type(const std::string & s) {
    if (s == "f16")  return GGML_TYPE_F16;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    throw std::runtime_error("unsupported KV type: " + s);
}

static double log_prob(const float * logits, int n_vocab, int token) {
    if (token < 0 || token >= n_vocab) throw std::runtime_error("token id out of vocabulary");
    double mx = -INFINITY;
    for (int i = 0; i < n_vocab; ++i) mx = std::max(mx, (double) logits[i]);
    double sum = 0.0;
    for (int i = 0; i < n_vocab; ++i) sum += std::exp((double) logits[i] - mx);
    return (double) logits[token] - mx - std::log(sum);
}

static int argmax(const float * logits, int n_vocab) {
    return (int) (std::max_element(logits, logits + n_vocab) - logits);
}

struct Runner {
    llama_context * ctx;
    llama_batch_ext * batch;
    int n_vocab;
    int n_ctx;

    void decode(const std::vector<llama_token> & toks, int pos0, int first_output) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < (int) toks.size(); ++i) {
            const int idx = llama_batch_ext_add_token(batch, 0, toks[i]);
            const llama_pos pos = pos0 + i;
            llama_batch_ext_set_pos(batch, idx, &pos);
            if (i >= first_output) llama_batch_ext_set_output_logits(batch, idx, true);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) throw std::runtime_error("decode failed");
    }

    void reset() { llama_memory_clear(llama_get_memory(ctx), true); }

    const float * logits(int i) {
        const float * l = llama_get_logits_ith(ctx, i);
        if (!l) throw std::runtime_error("no logits at index");
        if (!std::isfinite(l[0])) throw std::runtime_error("non-finite logits (check base dtype)");
        return l;
    }

    json score(const std::vector<llama_token> & prompt, const std::vector<std::vector<llama_token>> & conts) {
        if (prompt.empty()) throw std::runtime_error("empty prompt");
        const int n = (int) prompt.size();
        json out = json::array();
        bool all_single = true;
        for (const auto & c : conts) {
            if (c.empty()) throw std::runtime_error("empty continuation");
            if (n + (int) c.size() > n_ctx) throw std::runtime_error("context overflow");
            all_single = all_single && c.size() == 1;
        }
        if (all_single) {  // one forward pass serves every option letter
            reset();
            decode(prompt, 0, n - 1);
            const float * l = logits(n - 1);
            const int best = argmax(l, n_vocab);
            for (const auto & c : conts) {
                const double lp = log_prob(l, n_vocab, c[0]);
                out.push_back({{"logprob_sum", lp}, {"token_logprobs", {lp}}, {"greedy", c[0] == best}});
            }
            return out;
        }
        for (const auto & c : conts) {
            std::vector<llama_token> toks = prompt;
            toks.insert(toks.end(), c.begin(), c.end() - 1);
            reset();
            decode(toks, 0, n - 1);
            std::vector<double> lps;
            double total = 0.0;
            bool greedy = true;
            for (int j = 0; j < (int) c.size(); ++j) {
                const float * l = logits(n - 1 + j);
                const double lp = log_prob(l, n_vocab, c[j]);
                lps.push_back(lp);
                total += lp;
                greedy = greedy && argmax(l, n_vocab) == c[j];
            }
            out.push_back({{"logprob_sum", total}, {"token_logprobs", lps}, {"greedy", greedy}});
        }
        return out;
    }

    json generate(const std::vector<llama_token> & prompt, int max_tokens, const std::vector<int> & stop,
                  const llama_vocab * vocab) {
        const int n = (int) prompt.size();
        if (n == 0 || n + max_tokens > n_ctx) throw std::runtime_error("empty prompt or context overflow");
        reset();
        decode(prompt, 0, n - 1);
        std::vector<int> gen;
        std::vector<double> lps;
        std::string finish = "length";
        int out_idx = n - 1;
        for (int step = 0; step < max_tokens; ++step) {
            const float * l = logits(out_idx);
            const int tok = argmax(l, n_vocab);  // greedy: no sampler chain, no penalties
            if (llama_vocab_is_eog(vocab, tok) || std::find(stop.begin(), stop.end(), tok) != stop.end()) {
                finish = "stop";
                break;
            }
            gen.push_back(tok);
            lps.push_back(log_prob(l, n_vocab, tok));
            if (step + 1 == max_tokens) break;
            decode({tok}, n + step, 0);
            out_idx = 0;
        }
        return {{"tokens", gen}, {"token_logprobs", lps}, {"finish", finish}};
    }
};

int main(int argc, char ** argv) {
    std::string model_path, type_k = "f16", type_v = "f16", flash = "auto";
    int n_ctx = 4096, n_ubatch = 512, ngl = 999, threads = 4;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if      (a == "--model")      model_path = v;
        else if (a == "--ctx")        n_ctx = std::stoi(v);
        else if (a == "--ubatch")     n_ubatch = std::stoi(v);
        else if (a == "--ngl")        ngl = std::stoi(v);
        else if (a == "--threads")    threads = std::stoi(v);
        else if (a == "--type-k")     type_k = v;
        else if (a == "--type-v")     type_v = v;
        else if (a == "--flash-attn") flash = v;
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (model_path.empty()) { std::fprintf(stderr, "--model is required\n"); return 2; }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { std::fprintf(stderr, "failed to load model\n"); return 1; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_ctx;
    cp.n_ubatch = n_ubatch;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.type_k = parse_type(type_k);
    cp.type_v = parse_type(type_v);
    if (flash == "on" || type_v != "f16") cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    else if (flash == "off")              cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "failed to create context\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    Runner r{ctx, llama_batch_ext_init(ctx), llama_vocab_n_tokens(vocab), (int) llama_n_ctx(ctx)};

    json devices = json::array();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i)
        devices.push_back(ggml_backend_dev_description(ggml_backend_dev_get(i)));
    std::cout << json{{"ready", true}, {"n_params", llama_model_n_params(model)},
                      {"tensor_bytes", llama_model_size(model)}, {"n_vocab", r.n_vocab},
                      {"devices", devices}, {"system_info", llama_print_system_info()}}.dump() << std::endl;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        json res;
        try {
            const json q = json::parse(line);
            res["id"] = q.value("id", "");
            const std::string op = q.at("op");
            if (op == "score") {
                res["results"] = r.score(q.at("prompt").get<std::vector<llama_token>>(),
                                         q.at("continuations").get<std::vector<std::vector<llama_token>>>());
            } else if (op == "generate") {
                res.update(r.generate(q.at("prompt").get<std::vector<llama_token>>(), q.at("max_tokens").get<int>(),
                                      q.value("stop", std::vector<int>{}), vocab));
            } else if (op == "tokenize") {
                const std::string text = q.at("text");
                std::vector<llama_token> t(text.size() + 16);
                const int n = llama_tokenize(vocab, text.c_str(), (int) text.size(), t.data(), (int) t.size(), false, true);
                if (n < 0) throw std::runtime_error("tokenize failed");
                t.resize(n);
                res["tokens"] = t;
            } else if (op == "render_chat") {
                // llama.cpp's own (non-Jinja) rendering of the GGUF-embedded template, for parity checks.
                const char * tmpl = llama_model_chat_template(model, nullptr);
                if (!tmpl) throw std::runtime_error("model has no embedded chat template");
                std::vector<std::string> roles, contents;
                for (const auto & m : q.at("messages")) { roles.push_back(m.at("role")); contents.push_back(m.at("content")); }
                std::vector<llama_chat_message> msgs;
                size_t chars = 0;
                for (size_t i = 0; i < roles.size(); ++i) { msgs.push_back({roles[i].c_str(), contents[i].c_str()}); chars += contents[i].size() + 64; }
                std::vector<char> buf(2 * chars + 256);
                int32_t n = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), q.value("add_ass", true), buf.data(), (int32_t) buf.size());
                if (n < 0) throw std::runtime_error("llama_chat_apply_template does not support this template");
                if (n > (int32_t) buf.size()) {
                    buf.resize(n + 1);
                    n = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), q.value("add_ass", true), buf.data(), (int32_t) buf.size());
                }
                res["text"] = std::string(buf.data(), n);
                res["template"] = tmpl;
            } else {
                throw std::runtime_error("unknown op " + op);
            }
        } catch (const std::exception & e) {
            res["error"] = e.what();
        }
        std::cout << res.dump(-1, ' ', false, json::error_handler_t::replace) << std::endl;
    }
    llama_batch_ext_free(r.batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
