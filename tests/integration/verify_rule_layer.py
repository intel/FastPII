#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Post-processing and queue invariants that a refactor can silently break.

Covers four properties, all observable through the public API:

  1. `CURRENCYSYMBOL` matches the intended codepoints and not the lead bytes of
     unrelated CJK punctuation.
  2. BIC / IMEI / PIN / CVV rules need their keyword or check digit; ordinary
     words and numbers must not become identifiers.
  3. `char_ranges` are disjoint and `masked_text` is exactly the text rebuilt
     from them.
  4. A pathological long run does not kill the server, a long document does not
     stall short requests, and an abandoned document stops using the engine.

    python3 tests/integration/verify_rule_layer.py --url http://127.0.0.1:8081

Exit code 1 on any failure. The long-document latency and cancellation checks
require a chunking server (the default configuration); they are skipped when
the document fits in a single chunk.
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FAILS = []


def call(url, text, timeout=600):
    req = urllib.request.Request(url + "/api/filter",
                                 json.dumps({"text": text}).encode(),
                                 {"Content-Type": "application/json"})
    return json.loads(OPENER.open(req, timeout=timeout).read())


def spans(url, text):
    r = call(url, text)
    return [(text[a:b], m.strip("[]"))
            for a, b, m in ((c["range"][0], c["range"][1], c["mask"])
                            for c in r["char_ranges"])]


def alive(url):
    try:
        OPENER.open(url + "/api/info", timeout=5).read()
        return True
    except Exception:
        return False


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def long_runs(url, cases):
    for name, text in cases:
        t0 = time.time()
        try:
            call(url, text)
            err = None
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        dt = time.time() - t0
        time.sleep(0.5)
        check(f"{name} ({len(text)} chars) survives", err is None and alive(url),
              f"e2e={dt:.1f}s" + (f" error={err}" if err else ""))
        if not alive(url):
            print("  server is down; aborting this group")
            return


def long_document(url):
    """Short-request latency and cancellation while one long document runs."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from verify_chunk_seams import build
    text = "".join(build(500, seed)[0] for seed in range(4))

    def stats():
        return json.loads(OPENER.open(url + "/api/stats", timeout=5).read())

    lat, stop = [], [False]

    def shorts():
        while not stop[0]:
            t0 = time.time()
            try:
                call(url, "联系人张伟，电话13800138000，邮箱zhangwei@example.com。", timeout=60)
                lat.append(time.time() - t0)
            except Exception:
                lat.append(float("inf"))
            time.sleep(0.05)

    th = threading.Thread(target=shorts, daemon=True)
    th.start()
    time.sleep(0.5)
    try:
        r = call(url, text)
    finally:
        stop[0] = True
        th.join()
    if r["num_tokens"] <= 2048:
        print("  info  document fits one chunk; long-document latency and cancellation checks skipped")
        return
    worst = max(lat) if lat else float("inf")
    check(f"short requests during a {r['num_tokens']}-token document stay fast",
          worst < 2.0, f"n={len(lat)} worst={worst:.2f}s")

    b0 = stats()["batches"]
    try:
        call(url, text, timeout=1.0)
    except Exception:
        pass
    time.sleep(3.0)
    b1 = stats()["batches"]
    time.sleep(2.0)
    b2 = stats()["batches"]
    s = stats()
    check("abandoned document stops using the engine",
          b2 == b1 and s["queue_depth"] == 0,
          f"batches +{b1 - b0} in 3 s, +{b2 - b1} afterwards, queue_depth={s['queue_depth']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    a = ap.parse_args()
    url = a.url.rstrip("/")

    print("== currency symbols ==")
    t = "他说：“报价”——见附件…温度25°C。"
    cur = [s for s, m in spans(url, t) if m == "CURRENCYSYMBOL"]
    check("CJK punctuation is not CURRENCYSYMBOL", not cur, f"hits={cur}")
    for sym in ("€", "¥", "£", "$"):
        hit = [s for s, m in spans(url, f"符号{sym}。") if m == "CURRENCYSYMBOL"]
        check(f"{sym} is CURRENCYSYMBOL", hit == [sym], f"hits={hit}")

    print("== identifier rules need evidence ==")
    for name, text, cat in [
        ("uppercase words are not BIC",
         "Please sign the AGREEMENT and keep the PASSWORD and INFORMATION safe.", "BIC"),
        ("15-digit resident ID is not IMEI", "身份证号：110105491231002，请核对。", "IMEI"),
        ("'shopping 12345' is not PIN", "Spinning class at 2024 and shopping 12345 items.", "PIN"),
    ]:
        hits = [s for s, m in spans(url, text) if m == cat]
        check(name, not hits, f"hits={hits}")
    for name, text, cat, want in [
        ("BIC with keyword", "SWIFT/BIC code is DEUTDEFF", "BIC", "DEUTDEFF"),
        ("BIC with digits", "Pay to CHASUS33 today.", "BIC", "CHASUS33"),
        ("IMEI keyword", "IMEI number: 356938035643809", "IMEI", "356938035643809"),
        ("IMEI Luhn", "设备 490154203237518 已登记", "IMEI", "490154203237518"),
        ("PIN", "PIN: 4821", "PIN", "PIN: 4821"),
        ("CVV", "信用卡CVV321", "CVV", "CVV321"),
    ]:
        hits = [s for s, m in spans(url, text) if m == cat]
        check(name, want in hits, f"hits={hits}")

    print("== ranges and mask ==")
    for text in ("注册地址：广州市天河区天河路208号示例大厦3层，联系人张伟。",
                 "注册地址：广州市天河区天河路208号演示广场A座1201室，联系人张伟。"):
        r = call(url, text)
        rs = sorted(tuple(c["range"]) + (c["mask"],) for c in r["char_ranges"])
        disjoint = all(b[0] >= a[1] for a, b in zip(rs, rs[1:]))
        rebuilt, last = [], 0
        for s_, e_, m in rs:
            rebuilt.append(text[last:s_] + m)
            last = e_
        rebuilt = "".join(rebuilt) + text[last:]
        check(f"disjoint ranges match masked_text: {text[:20]}...",
              disjoint and rebuilt == r["masked_text"],
              f"ranges={[(text[a:b], m) for a, b, m in rs]} masked={r['masked_text']}")

    print("== long runs and concurrency ==")
    long_runs(url, [("masked run", "*" + "-" * 30000),
                    ("url run", "http://" + "a" * 60000),
                    ("alnum run", "a" * 20000)])
    long_document(url)

    print(f"\n{'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
