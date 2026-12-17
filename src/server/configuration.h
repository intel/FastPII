// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "state.h"

namespace pii::server {
pii::Config load_standalone_config(const std::string& checkpoint);
json load_id2label(const std::string& checkpoint_path);
int count_categories(const json& id2label);
void configure_decode_stack(const std::string& checkpoint,
                                   const json& id2label, int num_labels,
                                   bool with_engine);

} // namespace pii::server
