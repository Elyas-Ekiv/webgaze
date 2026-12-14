/* WebGaze Agents / MCP connection panel. */
(() => {
  const els = {
    endpoint: document.getElementById("mcp-endpoint"),
    status: document.getElementById("mcp-status"),
    transport: document.getElementById("mcp-transport"),
    auth: document.getElementById("mcp-auth"),
    toolCount: document.getElementById("mcp-tool-count"),
    tools: document.getElementById("mcp-tools"),
    config: document.getElementById("mcp-config"),
    hint: document.getElementById("mcp-client-hint"),
    tokenNote: document.getElementById("mcp-token-note"),
    tabs: [...document.querySelectorAll("#mcp-client-tabs .mode-tab")],
    copyUrl: document.getElementById("mcp-copy-url"),
    copyConfig: document.getElementById("mcp-copy-config"),
    refresh: document.getElementById("mcp-refresh"),
  };

  if (!els.endpoint || !els.config) return;

  const HINTS = {
    cursor: "Add this to ~/.cursor/mcp.json, then reload MCP in Cursor Settings → MCP.",
    claude: "Merge into Claude Desktop config (claude_desktop_config.json), then restart Claude.",
    vscode: "Add under servers in .vscode/mcp.json (VS Code Copilot MCP).",
  };

  let state = {
    client: "cursor",
    info: null,
    endpoint: `${window.location.origin}/mcp/`,
  };

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function buildConfigs(endpoint, tokenRequired) {
    const headers = tokenRequired
      ? { Authorization: "Bearer YOUR_MCP_API_TOKEN" }
      : null;
    const withHeaders = (obj) => (headers ? { ...obj, headers } : obj);
    return {
      cursor: {
        mcpServers: {
          webgaze: withHeaders({ url: endpoint }),
        },
      },
      claude: {
        mcpServers: {
          webgaze: withHeaders({ type: "url", url: endpoint }),
        },
      },
      vscode: {
        servers: {
          webgaze: withHeaders({ url: endpoint }),
        },
      },
    };
  }

  function renderConfig() {
    const configs = buildConfigs(state.endpoint, Boolean(state.info?.token_required));
    const payload = configs[state.client] || configs.cursor;
    els.config.textContent = JSON.stringify(payload, null, 2);
    if (els.hint) els.hint.innerHTML = HINTS[state.client] || HINTS.cursor;
    if (els.tokenNote) els.tokenNote.hidden = !state.info?.token_required;
  }

  function renderInfo(info) {
    state.info = info;
    const publicBase = (info.public_url || window.location.origin).replace(/\/$/, "");
    state.endpoint = `${publicBase}${info.path || "/mcp/"}`;
    if (!state.endpoint.endsWith("/")) state.endpoint += "/";

    els.endpoint.textContent = state.endpoint;
    els.transport.textContent = info.transport || "streamable-http";
    els.auth.textContent = info.token_required ? "Bearer token required" : "Open on this host";
    const tools = info.tools || [];
    els.toolCount.textContent = String(tools.length);
    els.tools.innerHTML = tools
      .map(
        (tool) =>
          `<li><strong>${escapeHtml(tool.name)}</strong><span>${escapeHtml(tool.summary || "")}</span></li>`
      )
      .join("");
    els.status.textContent = info.ok
      ? "MCP is live on this deployment."
      : "MCP info unavailable.";
    renderConfig();
  }

  async function loadInfo() {
    els.status.textContent = "Checking MCP…";
    try {
      const res = await fetch("/api/mcp-info");
      const info = await res.json();
      if (!res.ok) throw new Error("mcp-info failed");
      renderInfo(info);
    } catch (err) {
      els.status.textContent = "Could not read MCP status from this server.";
      state.endpoint = `${window.location.origin}/mcp/`;
      els.endpoint.textContent = state.endpoint;
      renderConfig();
      console.warn(err);
    }
  }

  async function copyText(text, button, okLabel) {
    try {
      await navigator.clipboard.writeText(text);
      const prev = button.textContent;
      button.textContent = okLabel;
      window.setTimeout(() => {
        button.textContent = prev;
      }, 1400);
    } catch {
      button.textContent = "Copy failed";
    }
  }

  els.tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      state.client = tab.dataset.client || "cursor";
      els.tabs.forEach((other) => {
        const on = other === tab;
        other.classList.toggle("active", on);
        other.setAttribute("aria-selected", on ? "true" : "false");
      });
      renderConfig();
    });
  });

  els.copyUrl?.addEventListener("click", () => {
    copyText(state.endpoint, els.copyUrl, "Copied");
  });
  els.copyConfig?.addEventListener("click", () => {
    copyText(els.config.textContent || "", els.copyConfig, "Copied");
  });
  els.refresh?.addEventListener("click", () => {
    loadInfo();
  });

  loadInfo();
})();
