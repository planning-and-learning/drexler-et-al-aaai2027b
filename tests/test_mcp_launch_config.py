from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_mcp_config_exposes_only_required_roles() -> None:
    config = json.loads((ROOT / ".mcp.json").read_text(encoding="utf-8"))

    servers = config["mcpServers"]

    serialized = json.dumps(config, sort_keys=True)
    assert "../runir-mcp" not in serialized
    assert "../tyr-mcp" not in serialized
    assert "src/pyrunir_mcp" not in serialized
    assert "src/pytyr_mcp" not in serialized
    assert set(servers) == {"pytyr-planning"}

    tyr = servers["pytyr-planning"]
    assert tyr["command"] == ".venv/bin/pytyr-mcp"
    assert tyr["args"] == []
    assert tyr["env"] == {
        "PYTYR_MCP_ROLE": "planning",
        "PYTYR_MCP_WORKSPACE": "..",
        "PYTYR_MCP_OUTPUT_ROOT": "output_mcp",
    }
