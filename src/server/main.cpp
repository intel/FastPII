// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "app.h"
#include <exception>
#include <iostream>

int main(int argc, char** argv) {
    try {
        return pii::server::run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "pii_server: " << e.what() << '\n';
    } catch (...) {
        std::cerr << "pii_server: unknown fatal error\n";
    }
    return 1;
}
