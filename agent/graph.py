import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Annotated, TypedDict

import yaml
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int
    total_tokens: int
    wasted_tokens: int
    last_step_failed: bool


def load_policy(policy_path: str = "configs/policy_v0.yaml") -> dict:
    return yaml.safe_load(Path(policy_path).read_text(encoding="utf-8"))


def mcp_to_openai_tools(mcp_tools) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": t.input_schema,
            },
        }
        for t in mcp_tools
    ]


def extract_fallback_tool_calls(text: str, valid_names: set[str], step: int) -> list[dict]:
    calls = []
    for idx, block in enumerate(re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)):
        try:
            obj = json.loads(block)
        except json.JSONDecodeError:
            continue
        name, args = obj.get("name"), obj.get("arguments", {})
        if name in valid_names and isinstance(args, dict):
            calls.append({"id": f"fb_{step}_{idx}", "name": name, "args": args, "type": "tool_call"})
    return calls


def _get_callbacks() -> list:
    if os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"):
        try:
            from langfuse.langchain import CallbackHandler
            return [CallbackHandler()]
        except Exception:
            return []
    return []


async def run_task(
    task: str,
    policy_path: str = "configs/policy_v0.yaml",
    thread_id: str = "run-001",
    workspace_dir: str = "./runs/workspace",
    trace_path: str | None = None,
) -> dict:
    policy = load_policy(policy_path)
    max_steps = policy["agent"]["max_steps"]
    ws_path = Path(workspace_dir).resolve()
    ws_path.mkdir(parents=True, exist_ok=True)

    env = {
        **os.environ,
        "EVO_WORKSPACE": str(ws_path),
        "EVO_MAX_OUTPUT_CHARS": str(policy["sandbox"]["max_output_chars"]),
    }
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["mcp_servers/sandbox_mcp.py"],
        env=env,
    )

    events = []
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            openai_tools = mcp_to_openai_tools(listed.tools)
            valid_names = {t["function"]["name"] for t in openai_tools}

            extra = {}
            if policy["model"].get("enable_thinking") is False:
                extra["chat_template_kwargs"] = {"enable_thinking": False}
            llm = ChatOpenAI(
                model=policy["model"]["name"],
                base_url=policy["model"]["base_url"],
                api_key="EMPTY",
                temperature=policy["model"]["temperature"],
                max_tokens=policy["model"].get("max_tokens", 2048),
                extra_body=extra or None,
            ).bind_tools(openai_tools)

            async def call_model(state: AgentState):
                try:
                    resp = await llm.ainvoke(state["messages"])
                except Exception as e:
                    events.append({"type": "error", "step": state["steps"] + 1, "error": str(e)})
                    err_msg = AIMessage(content=f"[ABORTED: {e}]")
                    return {
                        "messages": [err_msg],
                        "steps": state["steps"] + 1,
                        "total_tokens": state["total_tokens"],
                        "wasted_tokens": state["wasted_tokens"],
                        "last_step_failed": True,
                    }
                usage = getattr(resp, "usage_metadata", None) or {}
                step_tokens = usage.get("total_tokens", 0)
                tool_calls = resp.tool_calls or []

                if not tool_calls and isinstance(resp.content, str):
                    tool_calls = extract_fallback_tool_calls(resp.content, valid_names, state["steps"] + 1)
                    if tool_calls:
                        resp = AIMessage(content=resp.content, tool_calls=tool_calls, usage_metadata=resp.usage_metadata)

                wasted = state["wasted_tokens"] + (step_tokens if state["last_step_failed"] else 0)
                events.append({"type": "llm", "step": state["steps"] + 1, "tools": [c["name"] for c in tool_calls], "tokens": step_tokens})
                return {
                    "messages": [resp],
                    "steps": state["steps"] + 1,
                    "total_tokens": state["total_tokens"] + step_tokens,
                    "wasted_tokens": wasted,
                    "last_step_failed": False,
                }

            async def call_mcp_tools(state: AgentState):
                last_msg = state["messages"][-1]
                tool_msgs = []
                step_failed = False
                for tc in last_msg.tool_calls:
                    res = await session.call_tool(tc["name"], tc["args"])
                    text = "\n".join(getattr(c, "text", str(c)) for c in res.content)
                    if any(k in text for k in ("SyntaxError", "Error:", "[TIMEOUT")) or re.search(r"returncode=(?!0\b)\d+", text):
                        step_failed = True
                    events.append({"type": "tool", "name": tc["name"], "args": tc["args"], "failed": step_failed, "output": text[:500]})
                    tool_msgs.append(ToolMessage(content=text, tool_call_id=tc["id"]))
                return {"messages": tool_msgs, "last_step_failed": step_failed}

            def route(state: AgentState):
                if state["steps"] >= max_steps:
                    return END
                if getattr(state["messages"][-1], "tool_calls", None):
                    return "tools"
                return END

            builder = StateGraph(AgentState)
            builder.add_node("llm", call_model)
            builder.add_node("tools", call_mcp_tools)
            builder.add_edge(START, "llm")
            builder.add_conditional_edges("llm", route)
            builder.add_edge("tools", "llm")

            app = builder.compile(checkpointer=MemorySaver())
            result = await app.ainvoke(
                {
                    "messages": [SystemMessage(content=policy["agent"]["system_prompt"]), HumanMessage(content=task)],
                    "steps": 0,
                    "total_tokens": 0,
                    "wasted_tokens": 0,
                    "last_step_failed": False,
                },
                config={"configurable": {"thread_id": thread_id}, "callbacks": _get_callbacks()},
            )

    summary = {
        "task": task,
        "policy_version": policy["version"],
        "steps": result["steps"],
        "total_tokens": result["total_tokens"],
        "wasted_tokens": result["wasted_tokens"],
        "final_answer": result["messages"][-1].content,
        "events": events,
    }
    if trace_path:
        tp = Path(trace_path)
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    default_task = "Write fibonacci.py with fib(n) and test_fibonacci.py with pytest tests, then run pytest to verify all tests pass."
    task_arg = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else default_task
    out = asyncio.run(run_task(task_arg, trace_path="runs/traces/manual_run.json"))
    print(out["final_answer"])
    print(f"\n=== 统计 ===\n步数: {out['steps']} | 总 Token: {out['total_tokens']} | 浪费 Token: {out['wasted_tokens']}")
