"""The ERP as an MCP server.

The Model Context Protocol (MCP) is a standard way for an AI application
(the host, such as a desktop chat app or an IDE) to find and call tools that
live in another program (the server). Messages are JSON-RPC 2.0: a request
has an id, a method and params; the answer has the same id and a result or
an error. Over stdio, each message is one line of JSON.

This module has two servers for the same tools:

- MiniMCPServer: about 80 lines written from scratch, so you can see every
  message: initialize, tools/list, tools/call.
- sdk_server: the same tools with the official MCP Python SDK (package
  "mcp", version 2), which handles the protocol details, versions and other
  transports for you. Use this one in production.

and two ways to use a server from our own Agent:

- MiniMCPClient: starts a server program and talks to it over stdio.
- mcp_toolbox(client): turns the server's tools into a ToolBox, so an Agent
  can call tools that live in another process.

Run a server for a desktop app with:
    python -m erp_agents.mcp_server          (official SDK)
    python -m erp_agents.mcp_server --mini   (the from-scratch server)
It builds Pinecrest and serves the read-only tools. Nothing it serves can
change the ERP.
"""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

from .tools import Tool, ToolBox, to_jsonable

PROTOCOL_VERSION = "2025-06-18"
JSONRPC = "2.0"


def pinecrest_read_toolbox(erp) -> ToolBox:
    """The read-only tools we are happy to share: the 13 ERP tools and 4 ledger tools."""
    from .erp_tools import erp_toolbox
    from .ledger_tools import ledger_toolbox
    box = ToolBox(list(erp_toolbox(erp).tools.values()))
    for t in ledger_toolbox(erp).tools.values():
        box.add(t)
    return box


# ---------------------------------------------------------------------- from scratch
class MiniMCPServer:
    """A small MCP server: enough of the protocol to list and call tools."""

    def __init__(self, toolbox: ToolBox, name: str = "pinecrest-erp", version: str = "0.1.0",
                 allow_writes: bool = False):
        self.toolbox = toolbox
        self.name, self.version = name, version
        self.allow_writes = allow_writes
        self.initialized = False

    def _tools(self) -> list[Tool]:
        return [t for t in self.toolbox.tools.values() if self.allow_writes or not t.writes]

    def handle(self, message: dict) -> dict | None:
        """Answer one JSON-RPC message. Notifications (no id) get no answer."""
        method, mid, params = message.get("method"), message.get("id"), message.get("params") or {}
        if mid is None:                               # a notification, e.g. notifications/initialized
            if method == "notifications/initialized":
                self.initialized = True
            return None
        try:
            if method == "initialize":
                result = {"protocolVersion": params.get("protocolVersion", PROTOCOL_VERSION),
                          "capabilities": {"tools": {"listChanged": False}},
                          "serverInfo": {"name": self.name, "version": self.version}}
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": [{"name": t.name, "description": t.schema()["description"],
                                     "inputSchema": t.parameters,
                                     "annotations": {"readOnlyHint": not t.writes}}
                                    for t in self._tools()]}
            elif method == "tools/call":
                name, args = params.get("name"), params.get("arguments") or {}
                if name not in {t.name for t in self._tools()}:
                    return self._error(mid, -32602, f"Unknown tool: {name}")
                out = self.toolbox.call(name, args)
                is_error = isinstance(out, dict) and "error" in out
                result = {"content": [{"type": "text", "text": json.dumps(out, default=str)}],
                          "isError": is_error}
            else:
                return self._error(mid, -32601, f"Method not found: {method}")
        except Exception as e:                        # never crash the server on one bad request
            return self._error(mid, -32603, f"{type(e).__name__}: {e}")
        return {"jsonrpc": JSONRPC, "id": mid, "result": result}

    @staticmethod
    def _error(mid, code: int, message: str) -> dict:
        return {"jsonrpc": JSONRPC, "id": mid, "error": {"code": code, "message": message}}

    def serve_stdio(self, stdin=None, stdout=None) -> None:
        """Read one JSON message per line, write one answer per line."""
        stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except ValueError:
                reply = self._error(None, -32700, "Parse error")
            else:
                reply = self.handle(message)
            if reply is not None:
                stdout.write(json.dumps(reply) + "\n")
                stdout.flush()


class MiniMCPClient:
    """Starts an MCP server program and talks to it over stdio, one line per message."""

    def __init__(self, command: list[str], client_name: str = "pinecrest-agents"):
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self._next = 0
        self.sent: list[dict] = []        # every message, for teaching
        self.received: list[dict] = []
        init = self.request("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                                           "clientInfo": {"name": client_name, "version": "0.1.0"}})
        self.server_info = init.get("serverInfo", {})
        self.protocol_version = init.get("protocolVersion")
        self.notify("notifications/initialized")

    def _send(self, message: dict) -> None:
        self.sent.append(message)
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()

    def notify(self, method: str, params: dict | None = None) -> None:
        msg = {"jsonrpc": JSONRPC, "method": method}
        if params:
            msg["params"] = params
        self._send(msg)

    def request(self, method: str, params: dict | None = None) -> dict:
        self._next += 1
        self._send({"jsonrpc": JSONRPC, "id": self._next, "method": method, "params": params or {}})
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("The MCP server closed the connection.")
            reply = json.loads(line)
            self.received.append(reply)
            if reply.get("id") == self._next:
                if "error" in reply:
                    raise RuntimeError(f"MCP error {reply['error']['code']}: {reply['error']['message']}")
                return reply["result"]

    def list_tools(self) -> list[dict]:
        return self.request("tools/list")["tools"]

    def call_tool(self, name: str, arguments: dict) -> Any:
        result = self.request("tools/call", {"name": name, "arguments": arguments})
        text = "".join(c.get("text", "") for c in result.get("content", []) if c.get("type") == "text")
        try:
            return json.loads(text)
        except ValueError:
            return text

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class RemoteTool(Tool):
    """A tool that lives in an MCP server. The server checks the arguments."""

    def validate(self, arguments: dict) -> dict:
        return dict(arguments or {})


def mcp_toolbox(client: MiniMCPClient, allow: list[str] | None = None) -> ToolBox:
    """Make a ToolBox whose tools call the MCP server, so an Agent can use them."""
    box = ToolBox()
    for spec in client.list_tools():
        if allow is not None and spec["name"] not in allow:
            continue
        name = spec["name"]

        def call(_name=name, **kwargs):
            return client.call_tool(_name, kwargs)

        read_only = (spec.get("annotations") or {}).get("readOnlyHint", True)
        box.add(RemoteTool(name, spec.get("description", ""), call, spec.get("inputSchema", {}),
                           writes=not read_only))
    return box


# ---------------------------------------------------------------------- the official SDK
def sdk_server(toolbox: ToolBox, name: str = "pinecrest-erp"):
    """The same tools served with the official MCP Python SDK (mcp 2.x)."""
    from mcp.server.mcpserver import MCPServer

    server = MCPServer(name)
    for t in toolbox.tools.values():
        if t.writes:
            continue                       # this server stays read-only

        def make(t=t):
            def fn(**kwargs):
                return toolbox.call(t.name, kwargs)
            fn.__name__ = t.name
            fn.__doc__ = t.description
            # the SDK reads the parameters from the function signature, with real types
            import inspect
            import typing
            hints = typing.get_type_hints(t.fn)
            sig = inspect.signature(t.fn)
            params = [p.replace(annotation=hints.get(p.name, str)) for p in sig.parameters.values()]
            fn.__signature__ = sig.replace(parameters=params, return_annotation=inspect.Signature.empty)
            fn.__annotations__ = {p.name: p.annotation for p in params}
            return fn

        server.add_tool(make(), name=t.name, description=t.schema()["description"], structured_output=False)
    return server


async def sdk_list_and_call(server, name: str | None = None, arguments: dict | None = None) -> dict:
    """Connect an SDK client to an SDK server in memory, list the tools and
    optionally call one. Run it with frameworks.run_async(...)."""
    from mcp.client.client import Client

    async with Client(server) as client:
        listed = await client.list_tools()
        out: dict[str, Any] = {"tools": [t.name for t in listed.tools]}
        if name:
            res = await client.call_tool(name, arguments or {})
            text = "".join(getattr(c, "text", "") for c in res.content)
            try:
                out["result"] = json.loads(text)
            except ValueError:
                out["result"] = text
            out["is_error"] = res.is_error
        return out


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    from .company import build_pinecrest
    box = pinecrest_read_toolbox(build_pinecrest())
    if "--mini" in argv:
        MiniMCPServer(box).serve_stdio()
    else:
        sdk_server(box).run("stdio")


if __name__ == "__main__":
    main()


__all__ = ["MiniMCPServer", "MiniMCPClient", "RemoteTool", "mcp_toolbox", "sdk_server",
           "sdk_list_and_call", "pinecrest_read_toolbox", "PROTOCOL_VERSION", "to_jsonable"]
