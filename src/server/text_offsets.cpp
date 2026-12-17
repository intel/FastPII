// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "state.h"
#include "text_offsets.h"

namespace pii::server {
static int token_codepoints(tokenizers::Tokenizer* tokenizer, int32_t id) {
    const std::string tok = tokenizer->IdToToken(id);
    int cp = 0;
    for (unsigned char c : tok)
        if ((c & 0xC0) != 0x80) ++cp;   // codepoints, not bytes
    return cp;
}

void build_token_length_table(tokenizers::Tokenizer* tokenizer) {
    const size_t n = tokenizer->GetVocabSize();
    runtime.tok_cp_len.resize(n);
    for (size_t id = 0; id < n; ++id)
        runtime.tok_cp_len[id] = token_codepoints(tokenizer, static_cast<int32_t>(id));
}

std::vector<int> token_byte_offsets_exact(
    const std::vector<int32_t>& token_ids, tokenizers::Tokenizer* tokenizer) {
    std::vector<int> off;
    off.reserve(token_ids.size() + 1);
    off.push_back(0);
    for (int32_t id : token_ids) {
        int len;
        if (id >= 0 && static_cast<size_t>(id) < runtime.tok_cp_len.size()) {
            len = runtime.tok_cp_len[id];
        } else {
            std::lock_guard<std::mutex> tk(runtime.tokenizer_mutex);
            len = token_codepoints(tokenizer, id);
        }
        off.push_back(off.back() + len);
    }
    return off;
}


} // namespace pii::server
