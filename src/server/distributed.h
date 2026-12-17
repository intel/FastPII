// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "state.h"

namespace pii::server {
void reaper_loop();
void scheduler_loop_distributed();

} // namespace pii::server
