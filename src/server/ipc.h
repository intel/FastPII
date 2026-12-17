// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "protocol.h"

namespace pii::server {
bool write_frame_fd(int fd, const std::string& body);
bool read_frame_fd(int fd, std::string& body);
int unix_connect(const std::string& path);

} // namespace pii::server
