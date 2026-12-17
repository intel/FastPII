// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "pii/safetensors.h"
#include <iostream>
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try {
        pii::SafetensorsFile f;
        f.open(argv[1]);
        std::cout << "accepted " << f.all_tensors().size() << " tensors\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
