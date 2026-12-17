#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Chunk-seam damage on a decode-stack (Viterbi) checkpoint.

A long document is split into chunks of `emit` tokens (plus halo). If each
chunk is decoded on its own, the label sequence can be BIOES-illegal exactly
at the seams (B-x | O, O | I-x, I-x | B-y ...), and an entity that straddles a
seam can be cut, split or dropped. This probe measures both, entirely through
the public API:

  1. illegal BIOES transitions in the returned `labels`, at seams vs. elsewhere
  2. entity damage (partial / miss vs. a known ground truth) for entities that
     straddle a seam vs. entities that do not

The same corpus is sent several times with a neutral prefix of different
lengths, so the seams move across the entities and every entity is measured
both on and off a seam.

  python3 tests/integration/verify_chunk_seams.py --url http://127.0.0.1:8081 \
      --checkpoint checkpoints/<custom-checkpoint> [--emit 196]

Exit code 1 when a seam is worse than the rest of the document: any illegal
transition at a seam, or entities losing coverage on a seam (vs. the same
entity off the seam) clearly more often than they gain it.
"""
import argparse
import json
import random
import sys
import urllib.request

LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))

FILLER = [
    "双方经友好协商，就下列事项达成一致意见。",
    "未尽事宜由双方另行确认后补充。",
    "任何一方不得擅自变更已经确认的内容。",
    "如遇特殊情况，双方应及时沟通并记录处理结果。",
    "本记录一式两份，双方各执一份。",
    "请按照约定的时间完成各项工作并提交成果。",
    "请在收到单据后按约定支付相应款项。",
]
SURN = list("王李张刘陈杨黄赵吴周徐孙马朱胡郭何高林罗郑梁谢宋唐许邓冯韩曹曾彭蔡潘田董袁于余叶蒋杜苏魏程吕丁沈任姚卢姜崔钟谭陆汪范金石廖贾夏韦方白邹孟熊秦邱江尹薛段雷侯龙史陶黎贺顾毛郝龚邵万钱严武戴莫孔向汤")
GIV = list("伟强磊军洋勇杰涛明超刚平辉健俊飞鑫波斌宇浩凯旭阳鹏华志建国春海峰敏静丽艳娟芳燕玲丹萍红玉兰梅琳")
CITY = ["北京市朝阳区建国路", "上海市浦东新区世纪大道", "广州市天河区天河路",
        "深圳市南山区科技园南路", "杭州市西湖区文三路", "成都市武侯区天府大道",
        "南京市鼓楼区中山路", "武汉市洪山区珞喻路"]
ORG = ["示例科技有限公司", "演示商业银行股份有限公司", "样例信息科技有限公司",
       "模拟发展银行股份有限公司", "测试软件系统有限公司",
       "样本网络技术有限公司", "示范通信集团有限公司"]
CN_DIG = "零壹贰叁肆伍陆柒捌玖"


def person(r):
    return r.choice(SURN) + "".join(r.choice(GIV) for _ in range(r.choice([1, 2])))


def phone(r):
    return "1" + r.choice("3589") + "".join(r.choice("0123456789") for _ in range(9))


def account(r):
    return "6222" + "".join(r.choice("0123456789") for _ in range(15))


def address(r):
    return r.choice(CITY) + str(r.randint(1, 999)) + "号"


def amount(r):
    return "人民币" + "".join(r.choice(CN_DIG[1:]) for _ in range(2)) + "拾万元整"


def date(r):
    return f"{r.randint(2019, 2026)}年{r.randint(1, 12)}月{r.randint(1, 28)}日"


TEMPLATES = [
    ("由{org}委托代理人{p}，联系电话{ph}。", ["org", "p", "ph"]),
    ("{p}，住所地{addr}，手机{ph}。", ["p", "addr", "ph"]),
    ("收款账户为{acct}，开户人{p}。", ["acct", "p"]),
    ("订单总价款为{amt}，于{dt}前一次性付清。", ["amt", "dt"]),
    ("项目联系人{p}，办公地址{addr}，电话{ph}。", ["p", "addr", "ph"]),
    ("本记录由{org}与{p}于{dt}确认。", ["org", "p", "dt"]),
]
CATS = {"org": "org", "p": "private_person", "ph": "private_phone", "addr": "private_address",
        "acct": "account_number", "amt": "amount", "dt": "private_date"}


def build(n_sent, seed):
    r = random.Random(seed)
    parts, gt, pos = [], [], 0
    for _ in range(n_sent):
        if r.random() < 0.5:
            f = r.choice(FILLER)
            parts.append(f)
            pos += len(f)
        tpl, keys = r.choice(TEMPLATES)
        vals = {"org": r.choice(ORG), "p": person(r), "ph": phone(r), "addr": address(r),
                "acct": account(r), "amt": amount(r), "dt": date(r)}
        sent = tpl.format(**vals)
        cur = 0
        for k in keys:
            i = sent.index(vals[k], cur)
            gt.append((pos + i, pos + i + len(vals[k]), CATS[k]))
            cur = i + len(vals[k])
        parts.append(sent)
        pos += len(sent)
    return "".join(parts), gt


def post(url, text):
    req = urllib.request.Request(url + "/api/filter", json.dumps({"text": text}).encode(),
                                 {"Content-Type": "application/json"})
    return json.loads(LOCAL.open(req, timeout=1800).read())


def tags(id2label, lid):
    name = id2label.get(str(lid), "O")
    return ("O", "") if name == "O" else (name[0], name[2:])


def legal(prev, nxt):
    pt, pc = prev
    nt, nc = nxt
    if pt in ("B", "I"):
        return nt in ("I", "E") and nc == pc
    return nt in ("O", "B", "S")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--emit", type=int, default=196, help="emitted tokens per chunk")
    ap.add_argument("--sentences", type=int, default=600)
    ap.add_argument("--shifts", default=",".join(str(x) for x in range(0, 196, 7)))
    a = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.checkpoint.rstrip("/") + "/tokenizer.json")
    tok.no_truncation()   # the server strips it too
    id2label = json.load(open(a.checkpoint.rstrip("/") + "/config.json"))["id2label"]
    body, gt0 = build(a.sentences, 11)

    seam_ill = off_ill = seam_pairs = off_pairs = 0
    stat = {True: {"n": 0, "partial": 0, "miss": 0}, False: {"n": 0, "partial": 0, "miss": 0}}
    outcome = {}   # entity index -> [(straddle, ok)] over the shifts
    examples = []
    for shift in [int(x) for x in a.shifts.split(",")]:
        prefix = ("以下为本次记录。" * 40)[:shift]
        text = prefix + body
        enc = tok.encode(text, add_special_tokens=False)
        offs = enc.offsets
        r = post(a.url, text)
        labels = r["labels"]
        if len(labels) != len(offs):
            print(f"token count mismatch: server {len(labels)} vs local {len(offs)}")
            sys.exit(2)
        n = len(labels)
        if n <= a.emit:
            print("document shorter than one chunk; nothing to measure")
            sys.exit(2)
        for t in range(1, n):
            ok = legal(tags(id2label, labels[t - 1]), tags(id2label, labels[t]))
            if t % a.emit == 0:
                seam_pairs += 1
                seam_ill += not ok
            else:
                off_pairs += 1
                off_ill += not ok
        # char -> token
        c2t = [0] * (len(text) + 1)
        for ti, (s, e) in enumerate(offs):
            for c in range(s, max(e, s + 1)):
                if c < len(c2t):
                    c2t[c] = ti
        pred = {}
        for x in r["char_ranges"]:
            pred.setdefault(x["mask"].strip("[]"), []).append(tuple(x["range"]))
        for gi, (s, e, cat) in enumerate(gt0):
            s += shift
            e += shift
            t0, t1 = c2t[s], c2t[e - 1]
            straddle = (t1 // a.emit) != (t0 // a.emit)
            rs = pred.get(cat, [])
            full = any(ps <= s and pe >= e for ps, pe in rs)
            part = any(ps < e and pe > s for ps, pe in rs)
            st = stat[straddle]
            st["n"] += 1
            outcome.setdefault(gi, []).append((straddle, full))
            if not full:
                st["partial" if part else "miss"] += 1
                if straddle and len(examples) < 12:
                    got = [text[ps:pe] for ps, pe in rs if ps < e and pe > s]
                    examples.append(f"shift={shift} {cat} '{text[s:e]}' -> {got}")

    def rate(d):
        return (d["partial"] + d["miss"]) / max(1, d["n"])

    print(f"illegal BIOES transitions: at seams {seam_ill}/{seam_pairs}, "
          f"elsewhere {off_ill}/{off_pairs}")
    for k, name in ((True, "straddling a seam"), (False, "not straddling")):
        d = stat[k]
        print(f"entities {name}: n={d['n']} partial={d['partial']} miss={d['miss']} "
              f"damage={100 * rate(d):.2f}%")
    # Paired view (the fair one: long entities straddle more often AND are
    # missed more often, so the unpaired rates above are confounded): the
    # same entity, on a seam in one shift and off it in another.
    seam_hurt = seam_help = paired = 0
    for res in outcome.values():
        on = [ok for st_, ok in res if st_]
        off = [ok for st_, ok in res if not st_]
        if not on or not off:
            continue
        paired += 1
        off_ok = sum(off) * 2 > len(off)      # majority outcome off-seam
        for ok in on:
            seam_hurt += off_ok and not ok
            seam_help += (not off_ok) and ok
    print(f"paired entities: {paired}; on a seam they lost coverage {seam_hurt}x "
          f"and gained it {seam_help}x vs. their own off-seam outcome")
    for ex in examples:
        print("   ", ex)
    bad = seam_ill > 0 or seam_hurt > seam_help + max(2, paired // 50)
    print("FAIL" if bad else "PASS")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
