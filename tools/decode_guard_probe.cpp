// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
// decode_guard_probe: run the per-checkpoint guard stack on precomputed JSONL
// inputs for standalone output comparison without loading model weights.
//
//   decode_guard_probe <checkpoint_dir> <input.jsonl> [output.jsonl]
//
// Each input line:
//   {"text": "...", "spans": [[s,e,"cat"],...],      // Viterbi spans, pre-trim
//    "tok_byte": [0,3,...],                          // token start bytes, +sentinel
//    "boost": [...]}                                 // tokens x 2*ncat, row-major
// Output line: {"ranges": [[s,e,"cat"],...], "changed": true}
#include <fstream>
#include <iostream>
#include <string>

#include "pii/decode_l1.h"

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: decode_guard_probe <checkpoint> <input.jsonl> [out.jsonl]\n";
        return 2;
    }
    const std::string dir = argv[1];

    std::ifstream cfgf(dir + "/config.json");
    if (!cfgf.is_open()) {
        std::cerr << "cannot open " << dir << "/config.json\n";
        return 2;
    }
    nlohmann::json ccfg;
    cfgf >> ccfg;
    const nlohmann::json id2label = ccfg.value("id2label", nlohmann::json::object());

    pii::DecodeStack stack;
    std::string err;
    if (!pii::load_decode_stack(dir, id2label, stack, err)) {
        std::cerr << "decode_config: " << err << "\n";
        return 1;
    }

    std::ifstream in(argv[2]);
    std::ofstream fout;
    std::ostream* out = &std::cout;
    if (argc > 3) {
        fout.open(argv[3]);
        out = &fout;
    }

    std::string line;
    int n = 0, changed = 0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        nlohmann::json j;
        try {
            j = nlohmann::json::parse(line);
        } catch (const std::exception& e) {
            std::cerr << "line " << n << ": " << e.what() << "\n";
            return 1;
        }
        const std::string text = j.value("text", std::string());
        nlohmann::json ranges = nlohmann::json::array();
        for (const auto& s : j["spans"])
            ranges.push_back({{"range", {s[0], s[1]}}, {"mask", s[2]}});
        std::vector<size_t> tok_byte;
        for (const auto& v : j["tok_byte"]) tok_byte.push_back(v.get<size_t>());
        std::vector<float> boost;
        for (const auto& v : j["boost"]) boost.push_back(v.get<float>());

        const bool ch = pii::apply_guards(text, ranges, tok_byte, boost, stack);
        changed += ch;
        (*out) << nlohmann::json({{"ranges", ranges}, {"changed", ch}}).dump() << "\n";
        ++n;
    }
    std::cerr << "decoded " << n << " cases (" << changed << " changed)\n";
    return 0;
}
