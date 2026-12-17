// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "state.h"

namespace pii::server {
void build_token_length_table(tokenizers::Tokenizer* tokenizer);
std::vector<int> token_byte_offsets_exact(
    const std::vector<int32_t>& token_ids, tokenizers::Tokenizer* tokenizer);

} // namespace pii::server
