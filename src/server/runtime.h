// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "state.h"

namespace pii::server {
int exec_vocab();
int exec_max_tokens();
bool decode_boost_active();
int decode_boost_stride();

} // namespace pii::server
