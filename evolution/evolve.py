import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml
from langchain_openai import ChatOpenAI


def build_failure_digest(tag: str) -> str:
    trace_dir = Path(f"runs/traces/{tag}")
    lines = []
    for p in sorted(trace_dir.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        failed_tools = [
            f"{e['name']}({list(e.get('args', {}).keys())}) -> {e.get('output', '')[:120].replace(chr(10), ' ')}"
            for e in d.get("events", [])
            if e.get("type") == "tool" and e.get("failed")
        ]
        if failed_tools or d["steps"] >= 10:
            lines.append(
                f"- Task `{p.stem}`: steps={d['steps']}, total_tokens={d['total_tokens']}, "
                f"wasted_tokens={d['wasted_tokens']}, sample_failures={failed_tools[:2]}"
            )
    return "\n".join(lines[:8]) if lines else "No major failures recorded."


def propose_policy(current_policy: dict, digest: str, next_tag: str) -> tuple[dict, str, str]:
    llm = ChatOpenAI(
        model=current_policy["model"]["name"],
        base_url=current_policy["model"]["base_url"],
        api_key="EMPTY",
        temperature=0.2,
        max_tokens=1024,
    )
    meta_prompt = f"""You are an AI Agent Harness Optimizer (RRSI outer loop).
Below is the current system_prompt (version {current_policy['version']}):
---
{current_policy['agent']['system_prompt']}
---

Below is a failure & token-waste digest from running 10 coding tasks:
{digest}

Diagnose the root causes (e.g., blindly calling run_pytest on nonexistent test files, repeating identical failing commands, skipping ls/read_file).
Output ONLY a JSON object with 3 keys:
- "diagnosis": concise 1-2 sentence root cause summary
- "proposed_changes": concise 1 sentence describing what rule you added/changed
- "new_system_prompt": improved concise system_prompt (<= 120 words) that prevents these loops and enforces inspect -> edit -> test -> finish."""

    resp = llm.invoke(meta_prompt).content
    m = re.search(r"\{.*\}", resp, re.S)
    if not m:
        raise ValueError(f"Meta-optimizer did not return JSON:\n{resp}")
    data = json.loads(m.group(0))

    new_policy = json.loads(json.dumps(current_policy))
    new_policy["version"] = next_tag
    new_policy["description"] = f"RRSI evolved from {current_policy['version']}: {data['proposed_changes']}"
    new_policy["agent"]["system_prompt"] = data["new_system_prompt"].strip()
    return new_policy, data["diagnosis"], data["proposed_changes"]


def run_eval_tag(policy_path: str, tag: str) -> dict:
    subprocess.run(
        [sys.executable, "eval/run_eval.py", "--policy", policy_path, "--tag", tag],
        check=True,
    )
    return json.loads(Path(f"runs/traces/{tag}_summary.json").read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-tag", default="v0")
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()

    ledger_path = Path("evolution/ledger.jsonl")
    ledger_path.parent.mkdir(parents=True, exist_ok=True)

    current_tag = args.start_tag
    current_summary = json.loads(Path(f"runs/traces/{current_tag}_summary.json").read_text(encoding="utf-8"))

    for r in range(1, args.rounds + 1):
        next_tag = f"v{int(current_tag[1:]) + 1}" if current_tag.startswith("v") and current_tag[1:].isdigit() else f"{current_tag}_r{r}"
        current_policy_path = Path(f"configs/policy_{current_tag}.yaml")
        current_policy = yaml.safe_load(current_policy_path.read_text(encoding="utf-8"))

        print(f"\n================ RRSI Round {r}: {current_tag} -> {next_tag} ================")
        digest = build_failure_digest(current_tag)
        new_policy, diagnosis, changes = propose_policy(current_policy, digest, next_tag)

        next_policy_path = Path(f"configs/policy_{next_tag}.yaml")
        next_policy_path.write_text(yaml.safe_dump(new_policy, sort_keys=False, allow_unicode=True), encoding="utf-8")
        print(f"[Diagnosis] {diagnosis}")
        print(f"[Proposed ] {changes}")

        next_summary = run_eval_tag(str(next_policy_path), next_tag)

        # Acceptance Gate: no accuracy regression + (higher pass@1 OR >=10% token reduction)
        no_reg = next_summary["pass_at_1"] >= current_summary["pass_at_1"]
        improved = (
            next_summary["pass_at_1"] > current_summary["pass_at_1"]
            or next_summary["total_tokens"] <= current_summary["total_tokens"] * 0.90
        )
        verdict = "ACCEPTED" if (no_reg and improved) else "REJECTED"

        entry = {
            "round": r,
            "from_version": current_tag,
            "to_version": next_tag,
            "diagnosis": diagnosis,
            "proposed_changes": changes,
            "before": current_summary,
            "after": next_summary,
            "delta_pass_pp": round(next_summary["pass_at_1"] - current_summary["pass_at_1"], 1),
            "delta_tokens_pct": round((next_summary["total_tokens"] - current_summary["total_tokens"]) / max(current_summary["total_tokens"], 1) * 100, 1),
            "verdict": verdict,
        }
        with ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        print(f"[Gate Verdict] {verdict} | Pass@1: {current_summary['pass_at_1']}% -> {next_summary['pass_at_1']}% | Tokens: {current_summary['total_tokens']} -> {next_summary['total_tokens']} ({entry['delta_tokens_pct']}%)")
        if verdict == "ACCEPTED":
            current_tag = next_tag
            current_summary = next_summary


if __name__ == "__main__":
    main()
