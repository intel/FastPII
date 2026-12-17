// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "state.h"

namespace pii::server {
void finish(const std::shared_ptr<Job>& job);
void retire_chunk(const std::shared_ptr<Job>& j, bool ran);
bool enqueue_document(const std::shared_ptr<Job>& req,
                             std::shared_ptr<DocState>& doc_out);
void abandon_request(const std::shared_ptr<Job>& req,
                            const std::shared_ptr<DocState>& doc);
std::vector<std::shared_ptr<Job>> collect_batch();

} // namespace pii::server
