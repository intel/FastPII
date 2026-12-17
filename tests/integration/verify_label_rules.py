#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Regression for the deterministic rule + span-merge layers.

Usage:
    python3 tests/integration/verify_label_rules.py --checkpoint checkpoints/multi
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))

passed = 0
failed = 0


def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
        print(f"  PASS  {name}")
    else:
        failed += 1
        print(f"  FAIL  {name}  {detail}")


def post(url, payload, timeout=300.0):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    with _LOCAL.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def get(url, timeout=30.0):
    with _LOCAL.open(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_ready(url, proc=None, timeout=600.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            get(url + "/api/info", timeout=5)
            return True
        except Exception:
            time.sleep(1.0)
    return False


def port_in_use(port):
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


# Synthetic test vectors for the deterministic rule layer (invented placeholder
# strings and standard public format/checksum test vectors — no real personal
# or account data).
# Each entry: (text, expected category, expected substring that must be covered).
RULE_CASES = [
    ("护照号码E12345678", "PASSPORT", "E12345678"),
    ("Passport number: G87654321", "PASSPORT", "G87654321"),
    ("李雷护照号EJ1234567。", "PASSPORT", "EJ1234567"),
    ("My passport is P1234567", "PASSPORT", "P1234567"),
    ("护照：EA9876543", "PASSPORT", "EA9876543"),
    ("Masked number: ****-****-****-1234", "MASKEDNUMBER", "****-****-****-1234"),
    ("掩码号码***-**-1234", "MASKEDNUMBER", "***-**-1234"),
    ("掩码卡号6222********1234", "MASKEDNUMBER", "6222********1234"),
    ("手机masked: 138****5678", "MASKEDNUMBER", "138****5678"),
    ("账号已脱敏为****5678", "MASKEDNUMBER", "****5678"),
    ("欧元符号€，价格€50。", "CURRENCYSYMBOL", "€"),
    ("Dollar sign: $", "CURRENCYSYMBOL", "$"),
    ("人民币符号¥", "CURRENCYSYMBOL", "¥"),
    ("Pound symbol: £", "CURRENCYSYMBOL", "£"),
    ("SWIFT码是CHASUS33。", "BIC", "CHASUS33"),
    ("银行识别码COBADEFFXXX", "BIC", "COBADEFFXXX"),
    ("SWIFT/BIC code is DEUTDEFF", "BIC", "DEUTDEFF"),
    ("Transfer to ES9121000418450200051332", "IBAN", "ES9121000418450200051332"),
    ("请汇款至IBAN账号DE89370400440532013000。", "IBAN", "DE89370400440532013000"),
    ("IBAN number: GB29 NWBK 6016 1331 9268 19", "IBAN", "GB29 NWBK"),
    ("手机IMEI号490154203237518", "IMEI", "490154203237518"),
    ("IMEI number: 356938035643809", "IMEI", "356938035643809"),
    ("安全码：789", "CVV", "789"),
    ("信用卡CVV321", "CVV", "321"),
    ("信用卡背面CVV是123。", "CVV", "123"),
    ("The CVV is 012", "CVV", "012"),
    ("信用代码914403007886123456", "UNIFIEDSOCIALCREDIT", "914403007886123456"),
    ("统一社会信用代码91310000133456789X。", "UNIFIEDSOCIALCREDIT", "91310000133456789X"),
    ("USCC: 91310115789561234X", "UNIFIEDSOCIALCREDIT", "91310115789561234X"),
    ("客户端标识curl/8.4.0", "USERAGENT", "curl/8.4.0"),
    ("请求头包含Chrome/120.0.0.0 Safari/537.36", "USERAGENT", "Chrome/120.0.0.0"),
    ("User-Agent: Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
     "USERAGENT", "Mozilla/5.0"),
]

# Safety cases: synthetic placeholder names + deliberately invalid MOD 11-2 ID
# numbers + placeholder phones (18-digit CN resident IDs must stay with the
# model's SSN label and never be swallowed by the USCC rule).
SAFETY_CASES = [
    ("用户张伟完成实名认证，身份证号110101199001011234，绑定手机13800000001",
     [("SSN", "110101199001011234"), ("PHONE", "13800000001")]),
    ("姓名：李芳，证件号码：310101199102021234，手机：13800000002",
     [("SSN", "310101199102021234"), ("PHONE", "13800000002")]),
]


def find_char_span(text, needle):
    """Codepoint span of needle in text."""
    idx = text.find(needle)
    if idx < 0:
        return None
    return idx, idx + len(needle)


def covered_by(char_ranges, needle_span, category):
    """True if some range of `category` covers (part of) the needle span."""
    if needle_span is None:
        return False
    s, e = needle_span
    for r in char_ranges:
        if category not in r["mask"]:
            continue
        rs, re_ = r["range"]
        # overlap by at least half the needle
        ov = min(e, re_) - max(s, rs)
        if ov >= (e - s) * 0.5:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="./build/pii_server")
    ap.add_argument("--checkpoint", default="checkpoints/multi")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    if port_in_use(args.port):
        print(f"port {args.port} in use -- stop the stale server first",
              file=sys.stderr)
        raise SystemExit(1)
    env = os.environ.copy()
    env.setdefault("PII_MOE_BRGEMM", "1")
    static_tmp = tempfile.TemporaryDirectory(prefix="fastpii-rules-static-")
    log_f = tempfile.NamedTemporaryFile(
        prefix=f"rules_verify_server_{args.port}_", suffix=".log", mode="w", delete=False)
    log = log_f.name
    proc = subprocess.Popen(
        [args.binary, "--checkpoint", args.checkpoint, "--port",
         str(args.port), "--threads", str(args.threads),
         "--static", static_tmp.name],
        env=env, stdout=subprocess.DEVNULL, stderr=log_f)
    url = f"http://127.0.0.1:{args.port}"
    try:
        if not wait_ready(url, proc):
            print(f"server failed to start, see {log}", file=sys.stderr)
            return 1

        print("=== rule cases for categories outside the model vocabulary ===")
        n_ok = 0
        for text, cat, needle in RULE_CASES:
            r = post(url + "/api/filter", {"text": text})
            ok = covered_by(r["char_ranges"], find_char_span(text, needle), cat)
            if ok:
                n_ok += 1
            check(f"[{cat}] {text[:36]}", ok,
                  f"ranges={[(x['range'], x['mask']) for x in r['char_ranges']]}")
        print(f"  info  {n_ok}/{len(RULE_CASES)} rule cases covered")

        print("\n=== safety: model output not collateral-damaged ===")
        for text, expects in SAFETY_CASES:
            r = post(url + "/api/filter", {"text": text})
            all_ok = True
            detail = []
            for cat, needle in expects:
                ok = covered_by(r["char_ranges"],
                                find_char_span(text, needle), cat)
                all_ok &= ok
                detail.append(f"{cat}:{'ok' if ok else 'MISSING'}")
            check(f"safety: {text[:36]}", all_ok, " ".join(detail))

        print("\n" + "=" * 60)
        print(f"Results: {passed} passed, {failed} failed")
        print("=" * 60)
        return 1 if failed else 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        static_tmp.cleanup()


if __name__ == "__main__":
    sys.exit(main())
