"""Typed Decisions, official protocol, against a /v1/systemone endpoint (default: the TypeLLM API).

One request per case (state + all five questions), as LocalLLaMA/typed-decisions'
bench/score_with_jobs.py sends them; scored with that script's score_one and ECE, copied
verbatim. The one adaptation: a System One noul answer is {"noul": p(true)} (Jev's shape),
read here as probabilities {"true": p, "false": 1 - p}.

    TYPELLM_API_KEY=... python evals/typed-decisions/run.py OUT_DIR [--url https://api.typellm.ai] [--workers 4]
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--url", default="https://api.typellm.ai")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--model", default=None)
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)


def score_one(pred, gold):  # verbatim from bench/score_with_jobs.py
    opts = list(gold["probabilities"].keys())
    g = [float(gold["probabilities"][o]) for o in opts]
    if gold["type"] == "noul":  # engines report yes/no; gold uses true/false
        pred = dict(pred)
        pred["probabilities"] = {
            {"yes": "true", "no": "false"}.get(k, k): v for k, v in pred["probabilities"].items()
        }
    p = [float(pred["probabilities"].get(o, 0.0)) for o in opts]
    s = sum(p)
    p = [v / s for v in p] if s > 0 else [1.0 / len(opts)] * len(opts)
    am_p = p.index(max(p))
    am_g = g.index(max(g))
    kl = sum(gi * math.log(gi / max(pi, 1e-9)) for gi, pi in zip(g, p) if gi > 0)
    brier = sum((pi - gi) ** 2 for pi, gi in zip(p, g))
    return am_p == am_g, kl, brier, max(p), dict(zip(opts, p))


def as_probabilities(answer):
    if "probabilities" in answer:
        return answer
    if answer.get("type") == "noul" or "noul" in answer:
        p = float(answer["noul"])
        return {**answer, "probabilities": {"true": p, "false": 1.0 - p}}
    return {"probabilities": {}}


http = httpx.Client(timeout=120, headers={"Authorization": "Bearer " + os.environ["TYPELLM_API_KEY"]})
ds = load_dataset("LocalLLaMA/typed-decisions", "all", split="test")
rows = list(ds)[: args.limit] if args.limit else list(ds)


def ask(raw):
    payload = {"state": json.loads(raw["state"]), "questions": json.loads(raw["questions"])}
    if args.model:
        payload["model"] = args.model
    for attempt in range(6):
        t0 = time.perf_counter()
        r = http.post(args.url.rstrip("/") + "/v1/systemone", json=payload)
        if r.status_code in (429, 502, 503) and attempt < 5:
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        return raw, r.json(), time.perf_counter() - t0


accs, kls, briers, confs, preds, lats, raw_answers = [], [], [], [], [], [], []
with ThreadPoolExecutor(args.workers) as pool:
    for i, (raw, body, dt) in enumerate(pool.map(ask, rows)):
        answers = body["answers"]
        raw_answers.append({"id": raw["id"], "answers": answers, "latency_s": dt})
        lats.append(dt)
        for qid, gq in json.loads(raw["gold"]).items():
            ok, kl, brier, conf, probs = score_one(as_probabilities(answers.get(qid, {})), gq)
            preds.append({"id": raw["id"], "workflow": raw["workflow"], "question": qid, "type": gq["type"],
                          "probabilities": probs, "correct": ok})
            accs.append(ok); kls.append(kl); briers.append(brier); confs.append(conf)
        if (i + 1) % 50 == 0:
            print(f"[bench] {i + 1}/{len(rows)} cases (acc {sum(accs) / len(accs):.4f})", flush=True)

n = len(accs)
bins = [[0, 0, 0.0] for _ in range(10)]
for ok, conf in zip(accs, confs):
    b = bins[min(int(conf * 10), 9)]
    b[0] += 1; b[1] += int(ok); b[2] += conf
ece = sum(t / n * abs(h / t - c / t) for t, h, c in bins if t)
by_type = {t: round(sum(p["correct"] for p in preds if p["type"] == t) / max(1, sum(p["type"] == t for p in preds)), 4)
           for t in ("noul", "choice", "score")}
lats.sort()
summary = {"endpoint": args.url + "/v1/systemone", "model": args.model or "default", "n_cases": len(rows),
           "n_decisions": n, "accuracy": sum(accs) / n, "kl_from_gold": sum(kls) / n, "brier": sum(briers) / n,
           "ece": ece, "accuracy_by_type": by_type,
           "latency_s_per_case": {"p50": lats[len(lats) // 2], "p95": lats[int(0.95 * (len(lats) - 1))]}}
json.dump(summary, open(f"{args.out_dir}/results.json", "w"), indent=2)
with open(f"{args.out_dir}/predictions.jsonl", "w") as f:
    for p in preds:
        f.write(json.dumps({k: p[k] for k in ("id", "workflow", "question", "type", "probabilities")}) + "\n")
with open(f"{args.out_dir}/answers.jsonl", "w") as f:
    for a in raw_answers:
        f.write(json.dumps(a) + "\n")
print(json.dumps(summary, indent=2), flush=True)
