"""Run WebGaze MCP over stdio for local clients.

Usage:
  python -m app.mcp_stdio
"""

from __future__ import annotations

from app.mcp_server import build_mcp

mcp = build_mcp()

if __name__ == "__main__":
    mcp.run(transport="stdio")
