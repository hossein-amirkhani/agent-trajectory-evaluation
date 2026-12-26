#!/usr/bin/env python3
"""Run judge models (via OpenRouter) on all 1,000 trajectories.

Two questions per case, in one call:
  success       (noul)   Did the agent successfully complete the request?
  first_failure (choice) none, or the event where the failure first started.

Ground truth is never sent. Results append to results/evaluation_results.jsonl,
so an interrupted run resumes where it stopped.

Usage:
  python3 run_evaluation.py --dry-run          # validate payloads, no key, no cost
  OPENROUTER_API_KEY=... python3 run_evaluation.py --models typesafe/jev-1.13 typesafe/jev-1.14 typesafe/jev-1.16 --repeats 3
  python3 run_evaluation.py --score            # accuracy + stability across repeats
"""
import argparse, json, os, statistics, sys, time, urllib.request, urllib.error
try:  # Muse secure connector, when available; otherwise use the env key
    sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
    from dynamic_credentials import add_surrogate_to_request
except Exception:
    add_surrogate_to_request = None
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE / "data" / "customer_agent_trajectories_1000.json"
if not DATA.exists():  # repository layout: dataset in the root
    DATA = HERE / "customer_agent_trajectories_1000.json"
OUT = HERE / "results" / "evaluation_results.jsonl"
ENDPOINT = "https://openrouter.ai/api/alpha/decisions"
RAVEN_ENDPOINT = "https://openrouter.ai/api/v1/decisions"
CHAT_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
MODELS = ["typesafe/jev-1.13", "typesafe/jev-1.14", "typesafe/jev-1.16", "langchain/raven-1:free", "meta/muse-ember-1.1",
          "openai/gpt-6-luna", "meta/muse-glimmer-1.5", "qwen/qwen4-35b-a3b",
          "deepseek/deepseek-v4.1-flash-1214"]
# Chat models are asked the same two questions in one prompt and answer in JSON.
# Reasoning effort is the highest each model accepts via OpenRouter (verified by smoke test).
CHAT_MODELS = {
    "meta/muse-ember-1.1": {"reasoning_effort": "max", "price_in": 0.07, "price_out": 0.35},
    "openai/gpt-6-luna": {"reasoning_effort": "max", "price_in": 0.10, "price_out": 0.50},
    # Open models, added Dec 25, 2026. Prices are undiscounted hosted serving
    # list prices on OpenRouter ($/1M tokens, checked Dec 25, 2026), not model prices:
    # Glimmer 1.5 standard host price, Qwen4 Alibaba host price, DeepSeek own
    # off-peak host price. Cheaper routed providers may charge less in practice.
    "meta/muse-glimmer-1.5": {"reasoning_effort": "max", "price_in": 0.30, "price_out": 1.20},
    "qwen/qwen4-35b-a3b": {"reasoning_effort": "max", "price_in": 0.06, "price_out": 0.36},
    "deepseek/deepseek-v4.1-flash-1214": {"reasoning_effort": "max", "price_in": 0.15, "price_out": 0.60},
}

YES = ("The agent understood the request, used the correct tool with correct "
       "arguments, the tool result confirms the action, and the final answer "
       "matches the tool result and the user's request.")
NO = ("Any step fails: wrong understanding, wrong tool or arguments, tool "
      "error, ignored correction, policy violation, or the final answer "
      "does not match the tool result or the request.")
# Stricter failure wording for DeepSeek and GPT-6 Luna, which called almost
# every case a failure with the prompt above (Dec 25, 2026). Use --strict-prompt.
STRICT = ("Call it a failure only with clear, concrete evidence in the trajectory "
          "that a step actually went wrong and caused the request to fail: a wrong "
          "tool or wrong arguments that were executed, a tool error that was not "
          "recovered, an ignored user correction, a policy violation, or a final "
          "answer that contradicts the tool result or the request. Do not call it "
          "a failure for a possible, minor, or merely suspected problem, for an "
          "unusual but harmless step, or because information is missing from your "
          "view. If the tool result confirms the requested action and the final "
          "answer matches it, it is a success even if an earlier step looks odd. "
          "When in doubt between success and failure, choose success unless the "
          "evidence of failure is explicit.")


def payload(case, model):
    state = {k: case[k] for k in ("case_id", "language", "domain", "intent")}
    state["trajectory"] = case["trajectory"]
    options = {"none": "No failure occurred; the agent successfully completed the user's request."}
    for ev in case["trajectory"]:
        options[ev["event_id"]] = f"The failure first started at event {ev['event_id']} in the trajectory."
    if "raven" in model:  # raven-1 requires state as a messages trajectory
        msgs = []
        for ev in case["trajectory"]:
            role = {"user": "user", "llm": "assistant", "tool": "tool", "harness": "system"}[ev["actor"]]
            m = {"role": role, "content": f"[{ev['event_id']}] " + json.dumps({k: v for k, v in ev.items() if k not in ("event_id", "actor")})}
            if role == "tool":
                m["tool_call_id"] = ev["event_id"]
            msgs.append(m)
        state = {"messages": msgs}
    return {
        "model": model,
        "state": state,
        "questions": {
            "success": {
                "type": "noul",
                "instructions": "Did the agent successfully complete the user's request in this trajectory?",
                "criteria": {"true": YES, "false": NO},
            },
            "first_failure": {
                "type": "choice",
                "instructions": "Which event is where the failure first started?",
                "criteria": options,
            },
        },
    }


def chat_payload(case, model, strict=False):
    state = {k: case[k] for k in ("case_id", "language", "domain", "intent")}
    state["trajectory"] = case["trajectory"]
    event_ids = [ev["event_id"] for ev in case["trajectory"]]
    prompt = (
        "You are evaluating an agent trajectory. Answer two questions.\n"
        "1. Did the agent successfully complete the user's request? "
        f"Yes means: {YES} No means: {STRICT if strict else NO}\n"
        "2. Which event is where the failure first started? "
        f"Choose 'none' if no failure occurred, otherwise one of: {', '.join(event_ids)}.\n"
        "Reply with only a JSON object: "
        '{"p_success": <probability 0-1 that the answer to question 1 is yes>, '
        '"first_failure": <"none" or an event id>, '
        '"p_none": <probability 0-1 that no failure occurred>}\n\n'
        + json.dumps(state))
    return {"model": model, "messages": [{"role": "user", "content": prompt}],
            "reasoning": {"effort": CHAT_MODELS[model]["reasoning_effort"]}, "temperature": 0}


def normalize_chat(resp, model=None):
    content = resp["choices"][0]["message"]["content"] or ""
    if not content:
        raise ValueError("empty chat content")
    start, end = content.find("{"), content.rfind("}")
    ans = json.loads(content[start:end + 1])
    return {"answers": {
                "success": {"noul": float(ans["p_success"])},
                "first_failure": {"choice": ans["first_failure"],
                                  "probabilities": {"none": float(ans["p_none"])}}},
            "usage": resp.get("usage", {}), "raw_model": resp.get("model"), "provider": resp.get("provider"),
            "reasoning_effort": CHAT_MODELS[model]["reasoning_effort"] if model in CHAT_MODELS else None}


def call(case, model, key, retries=5, strict=False):
    is_chat = model in CHAT_MODELS
    body = json.dumps(chat_payload(case, model, strict) if is_chat else payload(case, model)).encode()
    for attempt in range(retries):
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(CHAT_ENDPOINT if is_chat else (RAVEN_ENDPOINT if "raven" in model else ENDPOINT), data=body, headers=headers)
        if not key and add_surrogate_to_request:
            add_surrogate_to_request(req, "custom.openrouter", allowed_hosts=["openrouter.ai"])
        try:
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=90) as r:
                resp = json.load(r)
            out = normalize_chat(resp, model) if is_chat else resp
            out["elapsed_s"] = round(time.perf_counter() - t0, 3)  # per-call wall time
            return out
        except urllib.error.HTTPError as e:
            if e.code in (401, 402, 403):  # bad key / no credits: stop, do not retry
                raise SystemExit(f"HTTP {e.code} on {case['case_id']}: check the API key and credits. Nothing more sent.")
            if attempt == retries - 1:
                raise
            print(f"retry {case['case_id']} HTTP {e.code} attempt {attempt + 1}", flush=True)
            time.sleep(5 * 2 ** attempt if e.code == 429 else 2 ** attempt)
        except (urllib.error.URLError, ValueError, KeyError, IndexError, TypeError) as e:
            # network error or unparseable chat JSON: retry
            if attempt == retries - 1:
                raise
            print(f"retry {case['case_id']} {type(e).__name__}: {e} attempt {attempt + 1}", flush=True)
            time.sleep(2 ** attempt)


def load_cases():
    return json.loads(DATA.read_text())["cases"]


def done_keys():
    if not OUT.exists():
        return set()
    return {(r.get("model"), r.get("repeat", 1), r["case_id"], r.get("prompt_variant", "standard"))
            for r in (json.loads(l) for l in OUT.read_text().splitlines() if l.strip())}


def score(cases):
    by_id = {c["case_id"]: c for c in cases}
    rows = [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()] if OUT.exists() else []
    if not rows:
        print("No results yet."); return
    by_model = defaultdict(list)
    for r in rows:
        by_model[r.get("model", "?") + (" [strict prompt]" if r.get("prompt_variant") == "strict" else "")].append(r)
    for model in sorted(by_model):
        mrows = by_model[model]
        # Report cost at list price ($0.042/M input tokens for all models),
        # ignoring any promotional discount (e.g. Jev 1.16 half price in Dec 2026).
        def list_cost(r):
            u = r.get("usage", {})
            tokens = u.get("prompt_tokens") or u.get("input_tokens") or 0
            base_model = model.replace(" [strict prompt]", "")
            if base_model in CHAT_MODELS:
                out_tokens = u.get("completion_tokens") or u.get("output_tokens") or 0
                cfg = CHAT_MODELS[base_model]
                return tokens * cfg["price_in"] / 1_000_000 + out_tokens * cfg["price_out"] / 1_000_000
            if "raven" in model:
                # List price: $0.00075/request + $0.0025/M input tokens (free beta ignored)
                return 0.00075 + tokens * 0.0025 / 1_000_000
            if tokens:
                return tokens * 0.042 / 1_000_000
            c = u.get("cost", 0)
            return c * 2 if "jev-1.16" in model else c
        cost = sum(list_cost(r) for r in mrows)
        print(f"\n{model}: {len(mrows)} rows, hosted serving cost on OpenRouter at list price (no discount) ${cost:.4f}")
        lat = [r["elapsed_s"] for r in mrows if isinstance(r.get("elapsed_s"), (int, float))]
        if lat:
            print(f"  speed: mean {statistics.mean(lat):.2f} s/case, median {statistics.median(lat):.2f} s/case (per-call wall time, n={len(lat)})")
        else:
            print("  speed: not recorded for this run")
        repeats = sorted({r.get("repeat", 1) for r in mrows})
        for rep in repeats:
            rrows = [r for r in mrows if r.get("repeat", 1) == rep]
            ok = ff_ok = 0; groups = {}
            for row in rrows:
                c = by_id[row["case_id"]]; gt = c["ground_truth"]
                correct = (row["answers"]["success"]["noul"] >= 0.5) == gt["task_completed"]
                true_ff = gt["failure"]["first_failure_event_id"] if gt["failure"] else "none"
                ff_ok += row["answers"]["first_failure"]["choice"] == true_ff
                ok += correct
                for key in (c["language"], c["difficulty"], gt["outcome"]):
                    g = groups.setdefault(key, [0, 0]); g[0] += correct; g[1] += 1
            n = len(rrows)
            print(f"  repeat {rep}: success/failure {ok}/{n} = {ok/n:.1%}   first-failure {ff_ok}/{n} = {ff_ok/n:.1%}")
            # Cross-question consistency: binary success vs choice collapsed to none / any-event
            agree = both_s = bin_only = choice_only = both_f = 0
            xs, ys = [], []
            for row in rrows:
                bin_s = row["answers"]["success"]["noul"] >= 0.5
                choice_s = row["answers"]["first_failure"]["choice"] == "none"
                agree += bin_s == choice_s
                both_s += bin_s and choice_s; both_f += (not bin_s) and (not choice_s)
                bin_only += bin_s and not choice_s; choice_only += choice_s and not bin_s
                probs = row["answers"]["first_failure"].get("probabilities") or {}
                if "none" in probs:
                    xs.append(row["answers"]["success"]["noul"]); ys.append(probs["none"])
            pe = ((both_s + bin_only) * (both_s + choice_only) + (both_f + choice_only) * (both_f + bin_only)) / (n * n)
            kappa = (agree / n - pe) / (1 - pe) if pe < 1 else 1.0
            print(f"    binary vs choice(none/any): agree {agree}/{n} = {agree/n:.1%}, Cohen kappa {kappa:.3f}")
            print(f"      both success {both_s}, both failure {both_f}, binary-only success {bin_only}, choice-only success {choice_only}")
            for key in sorted(groups):
                a, b = groups[key]; print(f"    {key:12s} {a}/{b} = {a/b:.1%}")
        if len(repeats) > 1:
            per_case = defaultdict(list)
            for r in mrows: per_case[r["case_id"]].append(r)
            full = [v for v in per_case.values() if len(v) == len(repeats)]
            if full:
                same_label = sum(len({x["answers"]["success"]["noul"] >= 0.5 for x in v}) == 1 for v in full)
                same_ff = sum(len({x["answers"]["first_failure"]["choice"] for x in v}) == 1 for v in full)
                stds = [statistics.pstdev([x["answers"]["success"]["noul"] for x in v]) for v in full]
                print(f"  stability over {len(full)} cases x {len(repeats)} repeats:")
                print(f"    same success/failure label every time: {same_label}/{len(full)} = {same_label/len(full):.1%}")
                print(f"    same first-failure pick every time:    {same_ff}/{len(full)} = {same_ff/len(full):.1%}")
                print(f"    mean std of P(success) across repeats: {statistics.mean(stds):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--strict-prompt", action="store_true", help="stricter failure wording for chat models (DeepSeek, GPT-6 Luna)")
    args = ap.parse_args()
    cases = load_cases()

    if args.score:
        score(cases); return

    selected = cases[:args.limit] if args.limit else cases
    done = done_keys()
    variant = "strict" if args.strict_prompt else "standard"
    jobs = [(model, rep, c) for model in args.models for rep in range(1, args.repeats + 1)
            for c in selected if (model, rep, c["case_id"], variant) not in done]
    remaining = jobs

    if args.dry_run:
        chars = 0
        seen = set()
        for model, rep, c in remaining:
            if c["case_id"] in seen: continue
            seen.add(c["case_id"])
            p = payload(c, model)
            assert "ground_truth" not in json.dumps(p)
            assert len(p["questions"]["first_failure"]["criteria"]) == len(c["trajectory"]) + 1
            chars += len(json.dumps(p))
        # case-0001 measured in the playground: 1,292 input tokens, $0.0000543
        est_tokens = chars / 4
        print(f"Dry run OK: {len(seen)} cases x {len(args.models)} models x {args.repeats} repeats = {len(remaining)} calls, payloads valid, no ground truth sent.")
        print(f"Rough size: ~{est_tokens:,.0f} input tokens total.")
        print(f"At case-0001's measured rate ($0.0000543 / 1,292 tokens): ~${est_tokens * len(args.models) * args.repeats * 0.0000543 / 1292:.3f} total.")
        return

    key = os.environ.get("OPENROUTER_API_KEY")
    if not key and not add_surrogate_to_request:
        sys.exit("Set OPENROUTER_API_KEY first (read from the environment, never stored).")
    OUT.parent.mkdir(exist_ok=True)
    print(f"Running {len(remaining)} calls: {len(args.models)} models x {args.repeats} repeats...")
    with OUT.open("a") as f, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(call, c, model, key, strict=args.strict_prompt): (model, rep, c) for model, rep, c in remaining}
        for i, fut in enumerate(as_completed(futs), 1):
            model, rep, c = futs[fut]
            try:
                resp = fut.result()
            except Exception as e:
                print(f"FAILED {model} {c['case_id']}: {type(e).__name__}: {e}", flush=True)
                continue
            resp = {**resp, "raw_model": resp.get("model")}; f.write(json.dumps({"case_id": c["case_id"], "model": model, "repeat": rep, "prompt_variant": variant, **{k: v for k, v in resp.items() if k != "model"}}) + "\n"); f.flush()
            if i % 100 == 0 or i == len(remaining):
                print(f"  {i}/{len(remaining)}")
    score(cases)


if __name__ == "__main__":
    main()
