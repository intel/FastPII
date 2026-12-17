// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "state.h"

namespace pii::server {
struct HttpContext {
    std::string checkpoint;
    int threads;
    bool distributed;
    json id2label;
    int categories;
    std::string display_name;
};

void install_http(httplib::Server&, const HttpContext&, int http_threads);

} // namespace pii::server
