// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "state.h"
#include "runtime.h"

namespace pii::server {
Runtime runtime;
int exec_vocab() {
    int v = runtime.exec_vocab.load(std::memory_order_relaxed);
    return v ? v : runtime.engine.vocab_size();
}

int exec_max_tokens() {
    int v = runtime.exec_max.load(std::memory_order_relaxed);
    return v ? v : runtime.engine.max_tokens();
}

bool decode_boost_active() {
    return runtime.decode.enabled && !runtime.decode.boost_cats.empty()
        && !runtime.decode.boost_label_ids.empty();
}

int decode_boost_stride() {
    return 2 * static_cast<int>(runtime.decode.boost_cats.size());
}


} // namespace pii::server
