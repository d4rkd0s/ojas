# SPDX-License-Identifier: CC0-1.0
"""MCP smoke test with the official MCP Python SDK client (`pip install mcp`, any venv):
handshake, list tools, call gate and label over stdio.

    python mcp_smoke.py /path/to/python [model]   # runs `python -m ojas.cli mcp`
    python mcp_smoke.py /path/to/bin/ojas [model] # runs `ojas mcp`
"""
import asyncio
import json
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main(py, model):
    base = ["mcp"] if os.path.basename(py).startswith("ojas") else ["-m", "ojas.cli", "mcp"]
    args = base + (["--model", model] if model else [])
    params = StdioServerParameters(command=py, args=args, env=dict(os.environ))
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            init = await s.initialize()
            print("initialize:", init.protocol_version, init.server_info.name, init.server_info.version)
            tools = await s.list_tools()
            print("tools:", [t.name for t in tools.tools])
            res = await s.call_tool("gate", {"text": "Does this diff remove a public function? -def load(path): ..."})
            print("gate:", res.is_error, json.dumps(res.structured_content))
            res = await s.call_tool("label", {"text": "docs: fix typo in README", "pack": "change-type"})
            print("label pack:", res.is_error, json.dumps(res.structured_content))
            res = await s.call_tool("label", {"text": "Login page throws 500 after deploy", "labels": ["bug", "feature request", "question"]})
            print("label labels:", res.is_error, json.dumps(res.structured_content))
            res = await s.call_tool("label", {"text": "x"})
            print("bad args ->", res.is_error, res.content[0].text)

asyncio.run(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None))
