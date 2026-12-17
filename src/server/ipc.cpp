// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "state.h"
#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include "ipc.h"

namespace pii::server {
bool write_frame_fd(int fd, const std::string& body) {
    uint32_t n = static_cast<uint32_t>(body.size());
    unsigned char hdr[4] = {static_cast<unsigned char>(n),
                            static_cast<unsigned char>(n >> 8),
                            static_cast<unsigned char>(n >> 16),
                            static_cast<unsigned char>(n >> 24)};
    size_t off = 0;
    while (off < 4) {
        ssize_t k = ::send(fd, hdr + off, 4 - off, MSG_NOSIGNAL);
        if (k <= 0) return false;
        off += static_cast<size_t>(k);
    }
    off = 0;
    while (off < body.size()) {
        ssize_t k = ::send(fd, body.data() + off, body.size() - off, MSG_NOSIGNAL);
        if (k <= 0) return false;
        off += static_cast<size_t>(k);
    }
    return true;
}

static bool read_full_fd(int fd, char* dst, size_t n) {
    size_t off = 0;
    while (off < n) {
        ssize_t k = ::recv(fd, dst + off, n - off, 0);
        if (k <= 0) return false;
        off += static_cast<size_t>(k);
    }
    return true;
}

bool read_frame_fd(int fd, std::string& body) {
    uint32_t n = 0;
    if (!read_full_fd(fd, reinterpret_cast<char*>(&n), 4)) return false;
    if (n == 0 || n > (64u << 20)) return false;  // 64 MB frame cap
    body.resize(n);
    return read_full_fd(fd, body.data(), n);
}

int unix_connect(const std::string& path) {
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}


} // namespace pii::server
