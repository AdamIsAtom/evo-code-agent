import asyncio
import json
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
    """Fallback parser when small models emit ```json blocks instead of native tool_calls."""
    calls = []
    for idx, block in enumerate(re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)):
        try:
            obj = json.loads(block)
        except json.JSONDecodeError:
            continue
        name = obj.get("name")
        args = obj.get("arguments", {})
        if name in valid_names and isinstance(args, dict):
            calls.append({"id": f"fb_{step}_{idx}", "name": name, "args": args, "type": "tool_call"})
    return calls


async def run_task(task: str, policy_path: str = "configs/policy_v0.yaml", thread_id: str = "run-001"):
    policy = load_policy(policy_path)
    max_steps = policy["agent"]["max_steps"]

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["mcp_servers/sandbox_mcp.py"],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            openai_tools = mcp_to_openai_tools(listed.tools)
            valid_names = {t["function"]["name"] for t in openai_tools}
            print(f"[MCP] 已发现工具: {list(valid_names)}")

            llm = ChatOpenAI(
                model=policy["model"]["name"],
                base_url=policy["model"]["base_url"],
                api_key="EMPTY",
                temperature=policy["model"]["temperature"],
            ).bind_tools(openai_tools)

            async def call_model(state: AgentState):
                resp = await llm.ainvoke(state["messages"])
                usage = getattr(resp, "usage_metadata", None) or {}
                step_tokens = usage.get("total_tokens", 0)
                tool_calls = resp.tool_calls or []

                if not tool_calls and isinstance(resp.content, str):
                    tool_calls = extract_fallback_tool_calls(resp.content, valid_names, state["steps"] + 1)
                    if tool_calls:
                        resp = AIMessage(content=resp.content, tool_calls=tool_calls, usage_metadata=resp.usage_metadata)

                print(f"[LLM] step={state['steps'] + 1} | tool_calls={[c['name'] for c in tool_calls]} | tokens={step_tokens}")
                return {
                    "messages": [resp],
                    "steps": state["steps"] + 1,
                    "total_tokens": state["total_tokens"] + step_tokens,
                }

            async def call_mcp_tools(state: AgentState):
                last_msg = state["messages"][-1]
                tool_msgs = []
                for tc in last_msg.tool_calls:
                    print(f"[MCP -> call_tool] {tc['name']}({list(tc['args'].keys())})")
                    res = await session.call_tool(tc["name"], tc["args"])
                    text = "\n".join(getattr(c, "text", str(c)) for c in res.content)
                    print(f"[MCP <- result]\n{text[:300]}")
                    tool_msgs.append(ToolMessage(content=text, tool_call_id=tc["id"]))
                return {"messages": tool_msgs}

            def route(state: AgentState):
                last_msg = state["messages"][-1]
                if state["steps"] >= max_steps:
                    print("[Guard] 达到最大步数限制，终止。")
                    return END
                if getattr(last_msg, "tool_calls", None):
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
                    "messages": [
                        SystemMessage(content=policy["agent"]["system_prompt"]),
                        HumanMessage(content=task),
                    ],
                    "steps": 0,
                    "total_tokens": 0,
                },
                config={"configurable": {"thread_id": thread_id}},
            )

            print("\n=== 最终回复 ===")
            print(result["messages"][-1].content)
            print(f"\n=== 统计 ===\n总步数: {result['steps']} | 总 Token: {result['total_tokens']}")
            return result


if __name__ == "__main__":
    default_task = "Write fibonacci.py with fib(n) and test_fibonacci.py with pytest tests, then run pytest to verify all tests pass."
    task_arg = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else default_task
    asyncio.run(run_task(task_arg))
