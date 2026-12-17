// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "state.h"

namespace pii::server {
int run_worker(const std::string& checkpoint, int threads,
                      const std::string& path);

} // namespace pii::server
