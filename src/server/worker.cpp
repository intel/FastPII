// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "state.h"
#include <cerrno>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include "configuration.h"
#include "ipc.h"
#include "protocol.h"
#include "runtime.h"
#include "worker.h"

namespace pii::server {
int run_worker(const std::string& checkpoint, int threads,
                      const std::string& path) {
    sockaddr_un addr{};
    if (path.empty() || path.size() >= sizeof(addr.sun_path)) {
        std::cerr << "[worker] invalid socket path length\n";
        return 1;
    }
    omp_set_num_threads(threads);
    std::cerr << "[worker] loading model from " << checkpoint << " ...\n";
    try {
        runtime.engine.load(checkpoint, threads);
    } catch (const std::exception& e) {
        std::cerr << "[worker] load failed: " << e.what() << "\n";
        return 1;
    }
    // Worker engines run the forward, so the decode tables live here.
    runtime.num_labels = runtime.engine.config().num_labels;
    configure_decode_stack(checkpoint, load_id2label(checkpoint), runtime.num_labels,
                           true);
    struct stat existing{};
    if (::lstat(path.c_str(), &existing) == 0) {
        if (!S_ISSOCK(existing.st_mode)) {
            std::cerr << "[worker] refusing to replace non-socket path " << path << "\n";
            return 1;
        }
        if (::unlink(path.c_str()) != 0) {
            perror("[worker] unlink");
            return 1;
        }
    } else if (errno != ENOENT) {
        perror("[worker] lstat");
        return 1;
    }
    int ls = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (ls < 0) { perror("[worker] socket"); return 1; }
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
    // Create the socket with owner-only permissions without a pathname chmod race.
    const mode_t prev_umask = ::umask(0177);
    const int bind_rc = ::bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    const int bind_err = errno;
    ::umask(prev_umask);
    if (bind_rc != 0) {
        errno = bind_err;
        perror("[worker] bind");
        ::close(ls);
        return 1;
    }
    struct stat bound{};
    if (::lstat(path.c_str(), &bound) != 0) {
        perror("[worker] lstat bound socket");
        ::close(ls);
        return 1;
    }
    if (!S_ISSOCK(bound.st_mode) || (bound.st_mode & 0777) != 0600) {
        std::cerr << "[worker] socket path is not a private 0600 socket\n";
        ::close(ls);
        if (S_ISSOCK(bound.st_mode)) ::unlink(path.c_str());
        return 1;
    }
    if (::listen(ls, 1) != 0) {
        perror("[worker] listen");
        ::close(ls);
        ::unlink(path.c_str());
        return 1;
    }
    std::cerr << "[worker] listening on " << path
              << " (threads=" << threads << ")\n";

    for (;;) {
        int fd = ::accept(ls, nullptr, nullptr);
        if (fd < 0) continue;
        json hello = {{"vocab", runtime.engine.vocab_size()},
                      {"max_tokens", runtime.engine.max_tokens()},
                      {"num_labels", runtime.engine.config().num_labels}};
        if (!write_frame_fd(fd, hello.dump())) { ::close(fd); continue; }
        for (;;) {
            std::string body;
            if (!read_frame_fd(fd, body)) break;
            json req = json::parse(body, nullptr, false);
            if (req.is_discarded()) {
                if (!write_frame_fd(fd, json({{"error", "unparseable request"}}).dump()))
                    break;
                continue;
            }
            WorkerRequest frame;
            try {
                frame = parse_worker_request(req, exec_max_tokens(),
                                             kMaxInputBytes);
            } catch (const std::exception& e) {
                uint64_t id = 0;
                if (req.contains("id") && req["id"].is_number_integer()
                    && (req["id"].is_number_unsigned() || req["id"].get<int64_t>() >= 0))
                    id = req["id"].get<uint64_t>();
                if (!write_frame_fd(fd, json({{"id", id},
                        {"error", std::string("invalid worker request: ") + e.what()}}).dump()))
                    break;
                continue;
            }
            const uint64_t id = frame.id;
            const auto& packed = frame.packed;
            const auto& offsets = frame.offsets;
            const auto& pos_bases = frame.pos_bases;
            const auto& want_logits = frame.want_logits;
            const auto& defer_decode = frame.defer_decode;
            const int n = static_cast<int>(offsets.size() - 1);
            bool any_logits = false;
            for (uint8_t w : want_logits) any_logits = any_logits || w;
            std::vector<std::vector<float>> logits_results(n);

            auto t0 = std::chrono::high_resolution_clock::now();
            std::vector<std::vector<int32_t>> results(n);
            std::vector<std::string> errors(n);
            const int vocab = exec_vocab();
            // Per-job validation: the scheduler already checks, but a bad id
            // must never reach the engine through any path.
            for (int i = 0; i < n; ++i) {
                for (int32_t t = offsets[i]; t < offsets[i + 1]; ++t) {
                    if (packed[t] < 0 || packed[t] >= vocab) {
                        errors[i] = "token id " + std::to_string(packed[t])
                            + " outside vocabulary";
                        break;
                    }
                }
            }
            bool need_run = false;
            for (int i = 0; i < n; ++i) if (errors[i].empty()) need_run = true;
            std::vector<std::vector<float>> boost_results;
            if (need_run) {
                bool ok = true;
                std::string err;
                try {
                    results = runtime.engine.predict_packed(
                        packed.data(), offsets.data(), n,
                        pos_bases.empty() ? nullptr : pos_bases.data(),
                        decode_boost_active() ? &boost_results : nullptr,
                        any_logits ? &logits_results : nullptr,
                        want_logits.data(), defer_decode.data());
                } catch (const std::exception& e) {
                    ok = false;
                    err = e.what();
                }
                if (!ok && n > 1) {
                    // Shared-fate isolation: rerun the batch one job at a time.
                    runtime.stat_batch_fallbacks.fetch_add(1, std::memory_order_relaxed);
                    for (int i = 0; i < n; ++i) {
                        if (!errors[i].empty()) continue;
                        const int32_t solo_base =
                            pos_bases.empty() ? 0 : pos_bases[i];
                        try {
                            std::vector<std::vector<float>> solo_boost, solo_logits;
                            // Offsets are relative to this job's slice pointer.
                            const int32_t solo_rel[2] = {0, offsets[i + 1] - offsets[i]};
                            auto r = runtime.engine.predict_packed(
                                packed.data() + offsets[i], solo_rel, 1,
                                &solo_base,
                                decode_boost_active() ? &solo_boost
                                                            : nullptr,
                                &solo_logits, &want_logits[i], &defer_decode[i]);
                            results[i] = std::move(r[0]);
                            logits_results.resize(static_cast<size_t>(n));
                            logits_results[i] = std::move(solo_logits[0]);
                            if (!solo_boost.empty()) {
                                if (boost_results.size() < static_cast<size_t>(n))
                                    boost_results.resize(static_cast<size_t>(n));
                                boost_results[i] = std::move(solo_boost[0]);
                            }
                        } catch (const std::exception& e) {
                            errors[i] = e.what();
                        }
                    }
                } else if (!ok) {
                    for (int i = 0; i < n; ++i) errors[i] = err;
                }
            }
            auto t1 = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            json arr = json::array();
            for (int i = 0; i < n; ++i) {
                if (errors[i].empty()) {
                    json one = {{"labels", results[i]}};
                    if (i < boost_results.size()
                            && !boost_results[i].empty())
                        one["boost"] = boost_results[i];
                    if (i < static_cast<int>(logits_results.size())
                            && !logits_results[i].empty())
                        one["logits_b64"] = floats_to_b64(logits_results[i]);
                    arr.push_back(std::move(one));
                } else {
                    arr.push_back(json({{"error", errors[i]}}));
                }
            }
            json resp = {{"id", id}, {"ms", ms}, {"results", arr}};
            if (!write_frame_fd(fd, resp.dump())) break;
        }
        ::close(fd);
        std::cerr << "[worker] connection closed, re-accepting\n";
    }
    return 0;
}


} // namespace pii::server
