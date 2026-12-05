import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from inspect_ai import Task, eval as inspect_eval, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer
from inspect_ai.solver import Generate, TaskState, solver

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent.graph import run_task


@solver
def evocode_solver(policy_path: str, version_tag: str):
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        tid = str(state.sample_id)
        ws_dir = Path(f"runs/eval_workspaces/{version_tag}/{tid}").resolve()
        if ws_dir.exists():
            shutil.rmtree(ws_dir)
        ws_dir.mkdir(parents=True, exist_ok=True)

        for fname, content in (state.metadata.get("setup_files") or {}).items():
            target = ws_dir / fname
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        trace_file = f"runs/traces/{version_tag}/{tid}.json"
        res = await run_task(
            task=state.input_text,
            policy_path=policy_path,
            thread_id=f"{version_tag}-{tid}",
            workspace_dir=str(ws_dir),
            trace_path=trace_file,
        )
        state.metadata["ws_dir"] = str(ws_dir)
        state.metadata["steps"] = res["steps"]
        state.metadata["total_tokens"] = res["total_tokens"]
        state.metadata["wasted_tokens"] = res["wasted_tokens"]
        state.output.completion = res["final_answer"]
        return state

    return solve


@scorer(metrics=[accuracy()])
def hidden_pytest_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        ws_dir = Path(state.metadata["ws_dir"])
        hidden_file = ws_dir / "_hidden_eval_test.py"
        hidden_file.write_text(state.metadata["hidden_tests"], encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(hidden_file)],
            cwd=str(ws_dir),
            capture_output=True,
            text=True,
            timeout=20,
        )
        passed = proc.returncode == 0
        return Score(
            value=CORRECT if passed else INCORRECT,
            answer=f"steps={state.metadata['steps']} tokens={state.metadata['total_tokens']}",
            explanation=(proc.stdout + proc.stderr).strip()[:500],
            metadata={
                "steps": state.metadata["steps"],
                "total_tokens": state.metadata["total_tokens"],
                "wasted_tokens": state.metadata["wasted_tokens"],
            },
        )

    return score


def load_samples(limit: int | None = None) -> list[Sample]:
    raw = json.loads(Path("eval/tasks.json").read_text(encoding="utf-8"))
    if limit:
        raw = raw[:limit]
    return [
        Sample(
            id=item["id"],
            input=item["prompt"],
            metadata={"setup_files": item["setup_files"], "hidden_tests": item["hidden_tests"]},
        )
        for item in raw
    ]


@task
def evocode_eval(policy_path: str = "configs/policy_v0.yaml", version_tag: str = "v0", limit: int | None = None):
    return Task(
        dataset=load_samples(limit=limit),
        solver=evocode_solver(policy_path=policy_path, version_tag=version_tag),
        scorer=hidden_pytest_scorer(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="configs/policy_v0.yaml")
    parser.add_argument("--tag", default="v0")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    logs = inspect_eval(
        evocode_eval(policy_path=args.policy, version_tag=args.tag, limit=args.limit),
        model="mockllm/model",
        log_dir="runs/inspect_logs",
    )
    log = logs[0]
    samples = log.samples or []
    scored = [list(s.scores.values())[0] for s in samples if s.scores]
    passed = sum(1 for sc in scored if sc.value == CORRECT)
    steps = [sc.metadata.get("steps", 0) for sc in scored]
    tot_tok = [sc.metadata.get("total_tokens", 0) for sc in scored]
    wst_tok = [sc.metadata.get("wasted_tokens", 0) for sc in scored]

    summary = {
        "tag": args.tag,
        "total": len(samples),
        "passed": passed,
        "pass_at_1": round(passed / max(len(samples), 1) * 100, 1),
        "avg_steps": round(sum(steps) / max(len(steps), 1), 2),
        "total_tokens": sum(tot_tok),
        "wasted_tokens": sum(wst_tok),
        "wasted_pct": round(sum(wst_tok) / max(sum(tot_tok), 1) * 100, 1),
    }
    Path(f"runs/traces/{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Inspect AI 基线成绩单 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
