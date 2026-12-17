// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "state.h"
#include "configuration.h"

namespace pii::server {
pii::Config load_standalone_config(const std::string& checkpoint) {
    pii::Config cfg;
    std::string path = checkpoint;
    if (!path.empty() && path.back() != '/') path += '/';
    std::ifstream f(path + "config.json");
    if (f.is_open()) {
        try {
            json j = json::parse(f);
            if (j.contains("num_labels") && j["num_labels"].is_number_integer())
                cfg.num_labels = j["num_labels"].get<int>();
            else if (j.contains("id2label") && j["id2label"].is_object()
                     && !j["id2label"].empty())
                // Fine-tuned checkpoints may omit num_labels; derive the label
                // count from id2label for the weightless scheduler front.
                cfg.num_labels = static_cast<int>(j["id2label"].size());
            if (j.contains("num_hidden_layers") && j["num_hidden_layers"].is_number_integer())
                cfg.num_layers = j["num_hidden_layers"].get<int>();
            if (j.contains("hidden_size") && j["hidden_size"].is_number_integer())
                cfg.hidden_size = j["hidden_size"].get<int>();
            if (j.contains("vocab_size") && j["vocab_size"].is_number_integer())
                cfg.vocab_size = j["vocab_size"].get<int>();
        } catch (...) {}
    }
    return cfg;
}

static const json& fallback_id2label_33() {
    static json map = []() {
        json m;
        m["0"] = "O";
        const char* cats[] = {"account_number", "private_address", "private_date",
            "private_email", "private_person", "private_phone", "private_url", "secret"};
        int id = 1;
        for (auto cat : cats) {
            m[std::to_string(id++)] = "B-" + std::string(cat);
            m[std::to_string(id++)] = "I-" + std::string(cat);
            m[std::to_string(id++)] = "E-" + std::string(cat);
            m[std::to_string(id++)] = "S-" + std::string(cat);
        }
        return m;
    }();
    return map;
}

json load_id2label(const std::string& checkpoint_path) {
    std::string path = checkpoint_path;
    if (!path.empty() && path.back() != '/') path += '/';
    std::ifstream f(path + "config.json");
    if (f.is_open()) {
        try {
            auto j = json::parse(f);
            if (j.contains("id2label") && j["id2label"].is_object())
                return j["id2label"];
            // Fallback: if num_labels=33, use the standard OPF origin mapping
            if (j.contains("num_labels") && j["num_labels"].is_number_integer()
                && j["num_labels"].get<int>() == 33) {
                return fallback_id2label_33();
            }
        } catch (...) {}
    }
    return json::object();
}

int count_categories(const json& id2label) {
    std::set<std::string> cats;
    for (auto& [_, v] : id2label.items()) {
        std::string label = v.get<std::string>();
        auto pos = label.find('-');
        std::string cat = (pos != std::string::npos) ? label.substr(pos + 1) : label;
        if (cat != "O") cats.insert(cat);
    }
    return std::max(1, static_cast<int>(cats.size()));
}

static int post_rule_count(const pii::PostConfig& p) {
    int n = 0;
    n += p.addr_full.cat >= 0;
    n += p.multi_unit.cat >= 0;
    n += p.amount.cat >= 0;
    n += p.quoted_sys.cat >= 0;
    n += p.trademark.prod_cat >= 0;
    n += p.court_geo.cat >= 0;
    n += p.brand.cat >= 0;
    n += p.model_form.enabled && p.model_form.cat >= 0;
    n += p.alias.enabled;
    n += p.party.enabled;
    n += p.ctx.short_addr.on;
    n += p.ctx.court.on;
    n += p.ctx.wechat.on;
    n += p.ctx.bank.on;
    return n;
}

void configure_decode_stack(const std::string& checkpoint,
                                   const json& id2label, int num_labels,
                                   bool with_engine) {
    if (runtime.decode_stack_disabled) {
        runtime.decode = pii::DecodeStack{};
        std::cerr << "Decode stack: disabled by --no-decode-stack\n";
        return;
    }
    pii::DecodeStack stack;
    std::string err;
    if (!pii::load_decode_stack(checkpoint, id2label, stack, err)) {
        std::cerr << "Warning: " << err << " (decode stack disabled)\n";
        runtime.decode = pii::DecodeStack{};
        return;
    }
    runtime.decode = std::move(stack);
    if (runtime.decode.chunk_tokens > 0 && !runtime.chunk_tokens_set)
        runtime.batch_cfg.chunk_tokens = runtime.decode.chunk_tokens;
    if (runtime.decode.chunk_halo >= 0 && !runtime.chunk_halo_set)
        runtime.batch_cfg.chunk_halo = runtime.decode.chunk_halo;
    // A checkpoint may require an emit window smaller than the default floor
    // (e.g. a 256-token training window with 60-token overlap -> emit 196).
    if (runtime.decode.chunk_tokens > 0 && runtime.decode.chunk_tokens < runtime.min_emit)
        runtime.min_emit = std::max(64, runtime.decode.chunk_tokens);
    if (!runtime.decode.enabled) {
        std::cerr << "Decode stack: off (no decode_config.json)\n";
        return;
    }

    std::vector<std::string> names(static_cast<size_t>(num_labels));
    bool complete = true;
    for (int i = 0; i < num_labels; ++i) {
        auto it = id2label.find(std::to_string(i));
        if (it == id2label.end() || !it->is_string()) { complete = false; break; }
        names[i] = it->get<std::string>();
    }
    if (with_engine) {
        if (runtime.decode.viterbi && complete)
            runtime.engine.enable_viterbi(names, runtime.decode.viterbi_biases);
        if (!runtime.decode.boost_label_ids.empty())
            runtime.engine.set_boost_labels(runtime.decode.boost_label_ids);
    }
    // The text owner (standalone server or scheduler front) decodes chunked
    // documents with one Viterbi over the stitched logits.
    if (runtime.decode.viterbi && complete && runtime.worker_listen.empty())
        runtime.viterbi.build(names, runtime.decode.viterbi_biases);
    std::cerr << "Decode stack: viterbi="
              << (runtime.decode.viterbi && complete ? "on" : "off")
              << " boost_cats=" << runtime.decode.boost_cats.size()
              << " tau=" << runtime.decode.boost_tau
              << " dict_nodes=" << runtime.decode.trie.nodes
              << " min_span=" << runtime.decode.min_span_chars.size()
              << " titles=" << runtime.decode.titles_pre.size() << "+"
              << runtime.decode.titles_post.size()
              << " services=" << runtime.decode.service_numbers.size()
              << " post=" << (runtime.decode.post.enabled ? "on" : "off")
              << " post_rules=" << post_rule_count(runtime.decode.post)
              << " chunk_tokens=" << runtime.batch_cfg.chunk_tokens
              << " chunk_halo=" << runtime.batch_cfg.chunk_halo
              << " chunk_positions=" << runtime.decode.chunk_positions << "\n";
}


} // namespace pii::server
