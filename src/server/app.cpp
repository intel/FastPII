// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "state.h"
#include <unistd.h>
#include "app.h"
#include "compute.h"
#include "configuration.h"
#include "distributed.h"
#include "http_api.h"
#include "ipc.h"
#include "postprocess.h"
#include "runtime.h"
#include "text_offsets.h"
#include "worker.h"
#include <httplib.h>

namespace pii::server {
static void handle_signal(int) {
    // Only async-signal-safe work here: ask httplib to stop accepting.
    if (runtime.server_for_signal) runtime.server_for_signal->stop();
}

// CLI values are external input: a malformed number must print an error and
// exit, not terminate on an uncaught std::stoi exception (the same
// malformed-input contract the other entry points enforce).
[[noreturn]] static void bad_number(const char* flag, const char* s) {
    std::cerr << "Error: " << flag << " expects a number, got '" << s << "'\n";
    std::exit(2);
}
static int cli_int(const char* flag, const char* s) try {
    return std::stoi(s);
} catch (...) { bad_number(flag, s); }
static size_t cli_size(const char* flag, const char* s) try {
    return std::stoul(s);
} catch (...) { bad_number(flag, s); }
static long long cli_ll(const char* flag, const char* s) try {
    return std::stoll(s);
} catch (...) { bad_number(flag, s); }
static double cli_double(const char* flag, const char* s) try {
    return std::stod(s);
} catch (...) { bad_number(flag, s); }

int run(int argc, char* argv[]) {
    // Cap glibc malloc arenas so per-thread arenas do not retain peak
    // document allocations across HTTP worker threads. An explicit
    // MALLOC_ARENA_MAX overrides this default.
    if (!std::getenv("MALLOC_ARENA_MAX")) mallopt(M_ARENA_MAX, 4);

    std::string checkpoint;
    std::string static_dir = ".";
    int port = 8081;
    int threads = 48;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--checkpoint" && i + 1 < argc) checkpoint = argv[++i];
        else if (arg == "--port" && i + 1 < argc) port = cli_int("--port", argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) threads = cli_int("--threads", argv[++i]);
        else if (arg == "--static" && i + 1 < argc) static_dir = argv[++i];
        else if (arg == "--max-queue-depth" && i + 1 < argc)
            runtime.batch_cfg.max_queue_depth = cli_size("--max-queue-depth", argv[++i]);
        else if (arg == "--max-batch-tokens" && i + 1 < argc)
            runtime.batch_cfg.max_batch_tokens = cli_int("--max-batch-tokens", argv[++i]);
        else if (arg == "--max-batch-size" && i + 1 < argc)
            runtime.batch_cfg.max_batch_size = cli_int("--max-batch-size", argv[++i]);
        else if (arg == "--max-wait-ms" && i + 1 < argc)
            runtime.batch_cfg.max_wait_ms = cli_double("--max-wait-ms", argv[++i]);
        else if (arg == "--no-batching") runtime.batch_cfg.enabled = false;
        else if (arg == "--http-threads" && i + 1 < argc)
            runtime.batch_cfg.http_threads = cli_int("--http-threads", argv[++i]);
        else if (arg == "--chunk-tokens" && i + 1 < argc) {
            runtime.batch_cfg.chunk_tokens = cli_int("--chunk-tokens", argv[++i]);
            runtime.chunk_tokens_set = true;
        }
        else if (arg == "--chunk-halo" && i + 1 < argc) {
            runtime.batch_cfg.chunk_halo = cli_int("--chunk-halo", argv[++i]);
            runtime.chunk_halo_set = true;
        }
        else if (arg == "--chunk-policy" && i + 1 < argc) {
            runtime.batch_cfg.chunk_policy = argv[++i];
            if (runtime.batch_cfg.chunk_policy != "balanced"
                && runtime.batch_cfg.chunk_policy != "exact") {
                std::cerr << "Error: --chunk-policy must be balanced|exact\n";
                return 1;
            }
        }
        else if (arg == "--max-doc-tokens" && i + 1 < argc)
            runtime.batch_cfg.max_doc_tokens = cli_ll("--max-doc-tokens", argv[++i]);
        else if (arg == "--no-rules") runtime.post.rules_enabled = false;
        else if (arg == "--no-merge") runtime.post.merge_enabled = false;
        else if (arg == "--no-decode-stack") runtime.decode_stack_disabled = true;
        else if (arg == "--labels-file" && i + 1 < argc)
            runtime.labels_file = argv[++i];
        else if (arg == "--worker" && i + 1 < argc)
            runtime.worker_listen = argv[++i];
        else if (arg == "--scheduler" && i + 1 < argc) {
            std::string spec = argv[++i];
            std::stringstream ss(spec);
            std::string tok;
            static const std::string prefix = "unix:";
            while (std::getline(ss, tok, ',')) {
                while (!tok.empty() && (tok.front() == ' ')) tok.erase(tok.begin());
                while (!tok.empty() && (tok.back() == ' ')) tok.pop_back();
                if (tok.rfind(prefix, 0) == 0) tok = tok.substr(prefix.size());
                if (!tok.empty()) runtime.worker_paths.push_back(tok);
            }
            if (runtime.worker_paths.empty()) {
                std::cerr << "Error: --scheduler needs at least one worker path\n";
                return 1;
            }
        }
        else if (arg == "-h" || arg == "--help") {
            std::cout <<
                "pii_server [--checkpoint PATH] [--port 8081] [--threads 48]\n"
                "           [--static DIR]\n"
                "  Request queueing / continuous batching:\n"
                "           [--max-queue-depth N]   queued jobs before 503 (default 512)\n"
                "           [--max-batch-tokens N]  tokens per packed forward (default 2048)\n"
                "           [--max-batch-size N]    requests per packed forward (default 32)\n"
                "           [--max-wait-ms F]       linger to coalesce a batch (default 2.0)\n"
                "           [--no-batching]         queue but run one request per forward\n"
                "           [--http-threads N]      HTTP worker threads (default queue depth + 16)\n"
                "           [--chunk-tokens N]      emitted tokens per chunk (default 1024, 0=off);\n"
                "                                   documents up to N tokens run as one sequence\n"
                "                                   (N is capped at PII_MAX_SEQ minus both halos)\n"
                "           [--chunk-halo N]        halo each side of a chunk (default: window 128)\n"
                "                                   0 = derive from --chunk-policy; 1024 (the 8x128\n"
                "                                   receptive field) makes chunking equivalent to an\n"
                "                                   unchunked run\n"
                "           [--chunk-policy P]      balanced (halo 128, default) | exact (halo 512)\n"
                "                                   A checkpoint's decode_config.json chunk_* values\n"
                "                                   apply unless these flags are given.\n"
                "           [--max-doc-tokens N]    document length cap, 0 = unlimited (default 0)\n"
                "  Post-processing:\n"
                "           [--no-rules]            disable the deterministic rule layer\n"
                "           [--no-merge]            disable same-category span merging\n"
                "           [--labels-file F]      whitelist of categories, one per line;\n"
                "                                   others are reset to O (default: all)\n"
                "  Distributed mode:\n"
                "           [--worker PATH]         compute process: serve packed forwards on\n"
                "                                   an AF_UNIX socket (no HTTP, no tokenizer)\n"
                "           [--scheduler LIST]      HTTP front over comma-separated worker unix\n"
                "                                   paths; batches are spread across workers, e.g.\n"
                "                                   one worker per CPU die or per NUMA node\n";
            return 0;
        }
    }

    if (checkpoint.empty()) {
        std::cerr << "Error: --checkpoint is required\n";
        return 1;
    }

    runtime.static_dir = static_dir;
    if (!runtime.static_dir.empty() && runtime.static_dir.back() != '/')
        runtime.static_dir += '/';

    // Set the OpenMP thread count before model initialization so both OpenMP
    // and TBB respect --threads.
    omp_set_num_threads(threads);

    if (!runtime.worker_listen.empty()) {
        if (!runtime.worker_paths.empty()) {
            std::cerr << "Error: --worker and --scheduler are mutually exclusive\n";
            return 1;
        }
        return run_worker(checkpoint, threads, runtime.worker_listen);
    }

    const bool distributed = !runtime.worker_paths.empty();
    if (!distributed) {
        std::cerr << "Loading model from " << checkpoint << " ..." << std::endl;
        try {
            runtime.engine.load(checkpoint, threads);
        } catch (const std::exception& e) {
            std::cerr << "Failed to load model: " << e.what() << std::endl;
            return 1;
        }
        runtime.config = runtime.engine.config();
        runtime.num_labels = runtime.config.num_labels;
    } else {
        // The scheduler never touches weights: chunk sizing, validation and
        // label post-processing need only the architecture numbers, which
        // come from config.json; vocab/ceiling arrive via worker HELLOs.
        runtime.config = load_standalone_config(checkpoint);
        runtime.num_labels = runtime.config.num_labels;
        std::cerr << "[scheduler] " << runtime.worker_paths.size()
                  << " worker(s); loading tokenizer from " << checkpoint << "\n";
    }

    // Load tokenizer
    {
        std::string tok_path = checkpoint;
        if (tok_path.back() != '/') tok_path += '/';
        std::string paths[] = {
            tok_path + "tokenizer.json",
            tok_path + "../tokenizer.json",
        };
        bool loaded = false;
        for (const auto& p : paths) {
            std::ifstream tf(p, std::ios::binary);
            if (tf.is_open()) {
                std::string blob((std::istreambuf_iterator<char>(tf)),
                                 std::istreambuf_iterator<char>());
                // A tokenizer.json exported with a `truncation` section makes
                // the tokenizer silently drop everything past max_length --
                // the service would then return a SHORTER document with the
                // tail neither scanned nor masked, which is a PII leak that
                // looks like a successful response. Long inputs are handled
                // by chunked prefill and bounded by PII_MAX_SEQ, so strip the
                // setting and say so.
                try {
                    json tj = json::parse(blob);
                    if (tj.contains("truncation") && !tj["truncation"].is_null()) {
                        int limit = tj["truncation"].value("max_length", -1);
                        tj["truncation"] = nullptr;
                        blob = tj.dump();
                        std::cerr << "Warning: tokenizer.json requested "
                                     "truncation at " << limit
                                  << " tokens; disabled (inputs would have been "
                                     "silently cut)" << std::endl;
                    }
                } catch (const std::exception& e) {
                    std::cerr << "Warning: could not inspect tokenizer.json ("
                              << e.what() << "); using it as-is" << std::endl;
                }
                runtime.tokenizer = tokenizers::Tokenizer::FromBlobJSON(blob);
                std::cerr << "Tokenizer loaded (" << p << ")" << std::endl;
                loaded = true;
                break;
            }
        }
        if (!loaded) {
            // Without a tokenizer every request would be answered with 400
            // "No input provided": a service that looks up but never masks.
            std::cerr << "Error: no tokenizer.json found next to " << checkpoint
                      << std::endl;
            return 1;
        }
        // char_ranges and the decode stack derive byte offsets from
        // IdToToken(), which is only exact for a byte-level BPE vocabulary.
        // Prove it once on text with byte-fragment tokens instead of
        // shipping silently shifted masks.
        build_token_length_table(runtime.tokenizer.get());
        {
            const std::string probe =
                "金额人民币壹佰贰拾万元整，联系人龘靐齉 Zoë, tel +86-138-0013-8000.";
            const auto ids = runtime.tokenizer->Encode(probe);
            const auto off = token_byte_offsets_exact(ids, runtime.tokenizer.get());
            if (off.back() != static_cast<int>(probe.size())) {
                std::cerr << "Error: tokenizer is not byte-level BPE (token offsets "
                          << off.back() << " != " << probe.size()
                          << " bytes); character ranges would be wrong" << std::endl;
                return 1;
            }
        }
    }

    auto id2label = load_id2label(checkpoint);
    if (id2label.empty()) {
        // decode_spans() maps every label it cannot name to "O", so an empty
        // map means the service answers normally and never reports any PII.
        std::cerr << "Error: " << checkpoint
                  << "/config.json has no id2label (and is not the 33-label "
                     "origin layout); refusing to serve a model whose labels "
                     "cannot be named" << std::endl;
        return 1;
    }
    int categories = count_categories(id2label);

    // Post-processing setup: category map, optional whitelist, rules.
    {
        std::set<std::string, std::less<>> known_cats;
        for (auto& [id, name] : id2label.items()) {
            try {
                runtime.post.label_names[std::stoi(id)] = name.get<std::string>();
            } catch (...) { continue; }
            std::string cat = label_category(name.get<std::string>());
            if (!cat.empty()) known_cats.insert(cat);
        }
        if (!runtime.labels_file.empty()) {
            std::ifstream lf(runtime.labels_file);
            if (!lf.is_open()) {
                std::cerr << "Error: cannot open --labels-file " << runtime.labels_file
                          << std::endl;
                return 1;
            }
            std::string cat;
            while (std::getline(lf, cat)) {
                // strip CR and blanks; lines starting with # are comments
                while (!cat.empty() && (cat.back() == '\r' || cat.back() == ' '))
                    cat.pop_back();
                if (cat.empty() || cat[0] == '#') continue;
                if (known_cats.count(cat)) runtime.post.label_whitelist.insert(cat);
                else std::cerr << "Warning: --labels-file category not in model: "
                               << cat << " (ignored)" << std::endl;
            }
            if (runtime.post.label_whitelist.empty()) {
                std::cerr << "Error: --labels-file matched no model categories"
                          << std::endl;
                return 1;
            }
            std::cerr << "Label whitelist active: " << runtime.post.label_whitelist.size()
                      << "/" << known_cats.size() << " categories enabled"
                      << std::endl;
        }
        runtime.rule_table = build_rules(known_cats);
        std::cerr << "Rule layer " << (runtime.post.rules_enabled ? "on" : "off")
                  << " (" << runtime.rule_table.size() << " rules), span merge "
                  << (runtime.post.merge_enabled ? "on" : "off") << std::endl;
    }

    // Per-checkpoint decode policy (Viterbi / gazetteer / guards). The
    // scheduler only needs the data for its own bookkeeping; workers and the
    // standalone engine also get the tables wired into the forward path.
    configure_decode_stack(checkpoint, id2label, runtime.num_labels, !distributed);

    // Determine display name
    std::string display_name = "C++ Engine";
    {
        std::string cfg_path = checkpoint;
        if (cfg_path.back() != '/') cfg_path += '/';
        std::ifstream cf(cfg_path + "config.json");
        if (cf.is_open()) {
            try { display_name = json::parse(cf).value("display_name", display_name); }
            catch (...) {}
        }
    }

    // Bound the HTTP pool. It must exceed max_queue_depth for backpressure to
    // be reachable (a queued request holds its worker), but the default of
    // hardware_concurrency()-1 with a 4x burst ceiling is far too large: the
    // engine runs one forward at a time, so extra threads only consume the
    // process thread budget.
    if (runtime.batch_cfg.http_threads <= 0)
        runtime.batch_cfg.http_threads =
            static_cast<int>(runtime.batch_cfg.max_queue_depth) + 16;
    const int http_threads = runtime.batch_cfg.http_threads;

    const HttpContext http_context{checkpoint, threads, distributed, id2label, categories, display_name};
    httplib::Server svr;
    install_http(svr, http_context, http_threads);

    // ── Serve static files ─────────────────────────────────
    if (!svr.set_mount_point("/", runtime.static_dir)) {
        std::cerr << "Warning: cannot mount " << runtime.static_dir << std::endl;
    }

    // max_batch_tokens can never exceed what the engine's scratch can hold.
    // This caps ONE packed forward (a batch of chunks), not document length:
    // documents of any size are split into chunks under this budget.
    if (runtime.batch_cfg.max_batch_tokens > exec_max_tokens()) {
        std::cerr << "Clamping --max-batch-tokens to engine limit "
                  << exec_max_tokens()
                  << " (per-forward budget; documents are chunked, not capped)"
                  << std::endl;
        runtime.batch_cfg.max_batch_tokens = exec_max_tokens();
    }

    // Halo policy sanity: a halo beyond half the engine ceiling cannot be
    // honoured (emit would be <= 0) and is silently shrunk per document.
    // Tell the operator once instead of leaving them with a wrong belief.
    {
        const int window = std::max(runtime.config.left_context,
                                    runtime.config.right_context);
        const int receptive_field = runtime.config.num_layers * window;
        int halo = runtime.batch_cfg.chunk_halo;
        if (halo <= 0)
            halo = (runtime.batch_cfg.chunk_policy == "exact") ? receptive_field
                                                        : window;
        const int max_halo = std::max(0,
            (runtime.engine.max_tokens() - 256) / 2);
        if (halo > max_halo) {
            std::cerr << "Warning: chunk halo " << halo
                      << " cannot fit the engine ceiling "
                      << runtime.engine.max_tokens()
                      << " with a useful emit (>=256); it will be shrunk to "
                      << max_halo
                      << " per document. Raise PII_MAX_SEQ for a true full-"
                      << "receptive-field halo." << std::endl;
        }
    }

    if (distributed) {
        // Bring the pool up BEFORE accepting HTTP traffic: validation and
        // chunk sizing need the ceilings negotiated in worker HELLOs, and a
        // front without compute would just 503 everything.
        runtime.pool.reserve(runtime.worker_paths.size());
        for (auto& p : runtime.worker_paths) {
            auto w = std::make_unique<WorkerConn>();
            w->fd = -1;
            w->path = p;
            runtime.pool.push_back(std::move(w));
        }
        auto try_connect = [&](WorkerConn& w) {
            int fd = unix_connect(w.path);
            if (fd < 0) return false;
            std::string hello;
            if (!read_frame_fd(fd, hello)) { ::close(fd); return false; }
            json h = json::parse(hello, nullptr, false);
            if (h.is_discarded() || !h.contains("vocab")) { ::close(fd); return false; }
            // A worker with a different label space (another checkpoint)
            // would decode into garbage silently; refuse it.
            const int hl = h.value("num_labels", 0);
            if (hl != runtime.num_labels) {
                std::cerr << "[scheduler] refusing worker " << w.path << ": it serves "
                          << hl << " labels, this front expects " << runtime.num_labels << "\n";
                ::close(fd);
                return false;
            }
            int hv = h.value("vocab", 0);
            int hm = h.value("max_tokens", 0);
            int v = runtime.exec_vocab.load();
            runtime.exec_vocab = (v && v < hv) ? v : hv;
            int m = runtime.exec_max.load();
            runtime.exec_max = (m && m < hm) ? m : hm;
            w.fd = fd;
            w.alive = true;
            return true;
        };
        size_t up = 0;
        for (auto& w : runtime.pool) if (try_connect(*w)) ++up;
        if (up == 0) {
            std::cerr << "Error: no worker reachable (";
            for (auto& w : runtime.pool) std::cerr << w->path << " ";
            std::cerr << ")\n";
            return 1;
        }
        std::cerr << "[scheduler] " << up << "/" << runtime.pool.size()
                  << " workers up; vocab=" << runtime.exec_vocab.load()
                  << " max_tokens=" << runtime.exec_max.load() << "\n";
        std::thread(reaper_loop).detach();
        std::thread([] {
            while (true) {
                for (size_t i = 0; i < runtime.pool.size(); ++i) {
                    WorkerConn& w = *runtime.pool[i];
                    {
                        std::lock_guard<std::mutex> lk(runtime.pool_mu);
                        if (w.alive || w.fd >= 0) continue;
                    }
                    int fd = unix_connect(w.path);
                    if (fd < 0) continue;
                    std::string hello;
                    if (!read_frame_fd(fd, hello)) { ::close(fd); continue; }
                    json h = json::parse(hello, nullptr, false);
                    if (h.is_discarded() || !h.contains("vocab")) { ::close(fd); continue; }
                    int hv = h.value("vocab", 0);
                    int hm = h.value("max_tokens", 0);
                    int v = runtime.exec_vocab.load();
                    runtime.exec_vocab = (v && v < hv) ? v : hv;
                    int m = runtime.exec_max.load();
                    runtime.exec_max = (m && m < hm) ? m : hm;
                    {
                        std::lock_guard<std::mutex> lk(runtime.pool_mu);
                        // Another path may have published or closed this worker
                        // while the blocking handshake ran without the lock.
                        if (w.alive || w.fd >= 0) {
                            ::close(fd);
                            continue;
                        }
                        w.fd = fd;
                        w.alive = true;
                        runtime.pool_cv.notify_all();
                    }
                    std::cerr << "[scheduler] worker " << w.path << " reconnected\n";
                }
                usleep(2'000'000);
            }
        }).detach();
    }

    std::thread scheduler([threads, distributed] {
        // omp_set_num_threads() is a thread-local ICV and does not propagate
        // to newly spawned threads. The scheduler thread drives dense oneDNN
        // matmuls (attention, unembedding); without this, OpenMP falls back
        // to the environment default and can oversubscribe/serialize. TBB
        // workers are unaffected: BRGeMM issues no OpenMP work, and the
        // non-BRGeMM path bounds each worker's ICV explicitly.
        omp_set_num_threads(threads);
        if (distributed) scheduler_loop_distributed();
        else scheduler_loop();
    });

    // Graceful shutdown: stop accepting, let queued work drain, then exit.
    runtime.server_for_signal = &svr;
    std::signal(SIGTERM, handle_signal);
    std::signal(SIGINT, handle_signal);

    std::cerr << "pii_server " << PII_VERSION << " listening on 0.0.0.0:" << port
              << "  batching=" << (runtime.batch_cfg.enabled ? "on" : "off")
              << " max_batch_tokens=" << runtime.batch_cfg.max_batch_tokens
              << " max_batch_size=" << runtime.batch_cfg.max_batch_size
              << " max_wait_ms=" << runtime.batch_cfg.max_wait_ms
              << " max_queue_depth=" << runtime.batch_cfg.max_queue_depth
              << " http_threads=" << http_threads
              << " chunk_tokens=" << runtime.batch_cfg.chunk_tokens
              << " chunk_halo=" << (runtime.batch_cfg.chunk_halo > 0
                    ? std::to_string(runtime.batch_cfg.chunk_halo)
                    : std::string(runtime.batch_cfg.chunk_policy))
              << " max_doc_tokens=" << (runtime.batch_cfg.max_doc_tokens > 0
                    ? std::to_string(runtime.batch_cfg.max_doc_tokens)
                    : std::string("unlimited"))
              << std::endl;
    svr.listen("0.0.0.0", port);

    std::cerr << "draining request queue ..." << std::endl;
    {
        std::lock_guard<std::mutex> lk(runtime.queue_mutex);
        runtime.shutdown = true;
    }
    runtime.queue_cv.notify_all();
    scheduler.join();
    std::cerr << "pii_server stopped" << std::endl;
    return 0;
}


} // namespace pii::server
