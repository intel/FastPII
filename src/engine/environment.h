// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pii/model.h"
#include <algorithm>
#include <cstdlib>

namespace pii::detail {
inline bool amx_disabled_by_env() {
    const char* isa = std::getenv("DNNL_MAX_CPU_ISA");
    return isa && std::string(isa).find("AVX512") != std::string::npos;
}

inline int effective_experts_per_token(const Config& cfg) {
    static int value = []() {
        const char* env = std::getenv("PII_EXPERTS_PER_TOKEN");
        return env ? std::atoi(env) : 0;
    }();
    if (value <= 0) return cfg.experts_per_token;
    return std::clamp(value, 1, cfg.experts_per_token);
}

inline int env_int_or(const char* name, int fallback) {
    const char* env = std::getenv(name);
    if (!env) return fallback;
    int value = std::atoi(env);
    return value > 0 ? value : fallback;
}

inline bool env_enabled(const char* name) {
    const char* env = std::getenv(name);
    return env && std::atoi(env) != 0;
}

} // namespace pii::detail
