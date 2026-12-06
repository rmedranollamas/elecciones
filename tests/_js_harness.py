"""Shared Node.js (`node:vm`) DOM harness for testing dashboard inline JS."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest


def require_node() -> str:
    """Return path to `node` executable or skip the test if unavailable."""
    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("Node.js not installed in environment")
    return node_bin


def extract_inline_payload_and_js(html_text: str) -> tuple[str, str]:
    """Extract embedded `#elecciones-data` JSON string and inline `<script>` body."""
    payload_match = re.search(
        r'<script id="elecciones-data" type="application/json">(.*?)</script>',
        html_text,
        re.DOTALL,
    )
    js_match = re.search(r"<script>(.*?)</script>\s*</body>", html_text, re.DOTALL)
    assert payload_match is not None, "Missing #elecciones-data script element"
    assert js_match is not None, "Missing inline application <script> block"
    return payload_match.group(1), js_match.group(1)


def check_js_syntax(tmp_path: Path, js_code: str, filename: str = "inline_check.js") -> None:
    """Validate inline JS syntax via `node --check`."""
    node_bin = require_node()
    js_file = tmp_path / filename
    js_file.write_text(js_code, encoding="utf-8")
    proc = subprocess.run(
        [node_bin, "--check", str(js_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def unwrap_iife(js_code: str) -> str:
    """Unwrap the outer `(function () { ... })();` wrapper deterministically."""
    stripped = js_code.strip()
    prefix = "(function () {"
    suffix = "})();"
    if not (stripped.startswith(prefix) and stripped.endswith(suffix)):
        raise AssertionError("Expected inline dashboard JS to be wrapped in an IIFE")
    return stripped[len(prefix) : -len(suffix)]


_HARNESS_PREAMBLE = r"""
const assert = require("node:assert/strict");
const vm = require("node:vm");

function createClassList(initialClasses = []) {
  const set = new Set(initialClasses);
  return {
    add(...cs) { cs.forEach(c => { if (c) set.add(c); }); },
    remove(...cs) { cs.forEach(c => set.delete(c)); },
    toggle(c, force) {
      if (force === undefined) {
        if (set.has(c)) { set.delete(c); return false; }
        set.add(c);
        return true;
      }
      if (force) { set.add(c); return true; }
      set.delete(c);
      return false;
    },
    contains(c) { return set.has(c); },
    toString() { return Array.from(set).join(" "); },
  };
}

function parseSimpleCompound(part) {
  let rest = part.trim();
  let tag = null;
  let id = null;
  const classes = [];
  const attrs = [];

  rest = rest.replace(
    /\[([a-zA-Z0-9_-]+)=(?:'([^']*)'|"([^"]*)"|([^\]]*))\]/g,
    (_m, k, v1, v2, v3) => {
      attrs.push([k, v1 !== undefined ? v1 : (v2 !== undefined ? v2 : v3)]);
      return "";
    }
  );
  const tagMatch = rest.match(/^([a-zA-Z0-9_-]+)/);
  if (tagMatch) {
    tag = tagMatch[1].toLowerCase();
    rest = rest.slice(tagMatch[0].length);
  }
  const idMatch = rest.match(/#([a-zA-Z0-9_-]+)/);
  if (idMatch) {
    id = idMatch[1];
  }
  for (const cm of rest.matchAll(/\.([a-zA-Z0-9_-]+)/g)) {
    classes.push(cm[1]);
  }
  return { tag, id, classes, attrs };
}

function matchesSingleSelector(el, sel) {
  const tokens = sel.trim().split(/\s+/).filter(Boolean);
  if (!tokens.length) return false;

  function matchPart(node, parsed) {
    if (!node) return false;
    if (parsed.tag && node.tagName !== parsed.tag) return false;
    if (parsed.id && node.id !== parsed.id) return false;
    for (const c of parsed.classes) {
      if (!node.classList.contains(c)) return false;
    }
    for (const [k, v] of parsed.attrs) {
      if (node.getAttribute(k) !== v) return false;
    }
    return true;
  }

  const parsedTokens = tokens.map(parseSimpleCompound);
  if (!matchPart(el, parsedTokens[parsedTokens.length - 1])) return false;

  let cur = el.parentNode;
  for (let i = parsedTokens.length - 2; i >= 0; i--) {
    while (cur && !matchPart(cur, parsedTokens[i])) {
      cur = cur.parentNode;
    }
    if (!cur) return false;
    cur = cur.parentNode;
  }
  return true;
}

function matchesSelector(el, sel) {
  return String(sel || "")
    .split(",")
    .map(s => s.trim())
    .filter(Boolean)
    .some(part => matchesSingleSelector(el, part));
}

function decodeBasicEntities(s) {
  return String(s || "")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&amp;/g, "&");
}

function parseAttrs(rawAttrs) {
  const out = {};
  const attrRe = /([a-zA-Z0-9_:-]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>/]+)))?/g;
  for (const m of rawAttrs.matchAll(attrRe)) {
    const key = m[1];
    if (!key) continue;
    const rawVal = m[2] !== undefined ? m[2] : (m[3] !== undefined ? m[3] : m[4]);
    out[key] = decodeBasicEntities(rawVal !== undefined ? rawVal : "");
  }
  return out;
}

const VOID_TAGS = new Set([
  "input", "br", "hr", "img", "rect", "circle", "polygon", "line", "path",
]);

function createDomEnvironment(payloadStr, initialHash) {
  const byId = new Map();
  const allEls = [];

  function makeEl(tagName = "div", id = "", attrs = {}, text = "") {
    const initialCls = attrs.class
      ? String(attrs.class).split(/\s+/).filter(Boolean)
      : (attrs.cls || []);
    const cleanAttrs = Object.assign({}, attrs);
    delete cleanAttrs.cls;

    let innerHtmlValue = "";
    let textContentValue = text;
    let hasExplicitText = text !== "";
    const el = {
      tagName: String(tagName || "div").toLowerCase(),
      id: id || (cleanAttrs.id ? String(cleanAttrs.id) : ""),
      _attrs: cleanAttrs,
      parentNode: null,
      children: [],
      style: {},
      value: cleanAttrs.value !== undefined ? String(cleanAttrs.value) : "",
      offsetTop: 0,
      listeners: {},
      classList: createClassList(initialCls),
      _qsa: null,
      get innerHTML() {
        return innerHtmlValue || el._rawSlice || "";
      },
      set innerHTML(html) {
        innerHtmlValue = String(html == null ? "" : html);
        hasExplicitText = false;
        textContentValue = "";
        delete el._rawSlice;
        el.children = [];
        parseHtmlInto(el, innerHtmlValue);
      },
      get textContent() {
        if (hasExplicitText) return textContentValue;
        const raw = innerHtmlValue || el._rawSlice || "";
        if (raw) return decodeBasicEntities(raw.replace(/<[^>]+>/g, ""));
        if (el.children.length > 0) {
          return el.children.map(c => c.textContent).join("");
        }
        return "";
      },
      set textContent(v) {
        textContentValue = String(v == null ? "" : v);
        hasExplicitText = true;
        innerHtmlValue = "";
        el.children = [];
      },
      getAttribute(k) {
        if (k === "class") return el.classList.toString() || null;
        if (k === "id") return el.id || null;
        return el._attrs[k] !== undefined ? String(el._attrs[k]) : null;
      },
      setAttribute(k, v) {
        const s = String(v);
        if (k === "id") {
          el.id = s;
          byId.set(s, el);
        } else if (k === "class") {
          el.classList = createClassList(s.split(/\s+/).filter(Boolean));
        } else {
          el._attrs[k] = s;
          if (k === "value") el.value = s;
        }
      },
      setAttributeNS(_ns, k, v) {
        el.setAttribute(k, v);
      },
      addEventListener(ev, fn) {
        (el.listeners[ev] = el.listeners[ev] || []).push(fn);
      },
      dispatchEvent(evObj) {
        const evt = Object.assign(
          { type: "click", target: el, preventDefault() {} },
          evObj || {}
        );
        const fns = el.listeners[evt.type] || [];
        fns.forEach(fn => fn(evt));
      },
      click() {
        el.dispatchEvent({ type: "click" });
      },
      focus() {},
      appendChild(child) {
        child.parentNode = el;
        el.children.push(child);
        return child;
      },
      closest(sel) {
        let cur = el;
        while (cur) {
          if (matchesSelector(cur, sel)) return cur;
          cur = cur.parentNode;
        }
        return null;
      },
      querySelectorAll(sel) {
        if (el._qsa) return el._qsa;
        const found = [];
        function walk(node) {
          for (const child of node.children) {
            if (matchesSelector(child, sel)) found.push(child);
            walk(child);
          }
        }
        walk(el);
        return found;
      },
      querySelector(sel) {
        const all = el.querySelectorAll(sel);
        return all.length > 0 ? all[0] : null;
      },
    };
    if (el.id) {
      byId.set(el.id, el);
    }
    allEls.push(el);
    return el;
  }

  function parseHtmlInto(rootEl, html) {
    const tagRe = /<(\/?)([a-zA-Z0-9_-]+)([^>]*?)(\/?)>/g;
    const stack = [{ el: rootEl, openEnd: 0 }];
    let match;
    while ((match = tagRe.exec(html)) !== null) {
      const isClose = match[1] === "/";
      const tag = match[2].toLowerCase();
      const rawAttrs = match[3] || "";
      const isSelfClose = match[4] === "/" || VOID_TAGS.has(tag);

      if (isClose) {
        for (let i = stack.length - 1; i >= 1; i--) {
          if (stack[i].el.tagName === tag) {
            while (stack.length - 1 >= i) {
              const popped = stack.pop();
              popped.el._setParsedSlice = html.slice(popped.openEnd, match.index);
            }
            break;
          }
        }
      } else {
        const attrs = parseAttrs(rawAttrs);
        const node = makeEl(tag, attrs.id || "", attrs);
        stack[stack.length - 1].el.appendChild(node);
        if (!isSelfClose) {
          stack.push({ el: node, openEnd: tagRe.lastIndex });
        }
      }
    }
    // Backfill innerHtmlValue on parsed child elements without re-parsing
    function applySlice(node) {
      for (const ch of node.children) {
        if (ch._setParsedSlice !== undefined) {
          const s = ch._setParsedSlice;
          delete ch._setParsedSlice;
          Object.defineProperty(ch, "_rawSlice", { value: s, configurable: true });
        }
        applySlice(ch);
      }
    }
    applySlice(rootEl);
  }

  const root = makeEl("body", "document-root");

  function registerShell(parent, el) {
    parent.appendChild(el);
    return el;
  }

  const header = registerShell(root, makeEl("header", ""));
  const subnav = registerShell(root, makeEl("nav", "subnav", { class: "subnav" }));
  const subnavLinks = registerShell(subnav, makeEl("div", "subnav-links"));
  ["resumen", "escenarios", "mapa", "simulador", "encuestas"].forEach((tab, i) => {
    registerShell(
      subnavLinks,
      makeEl("button", "tab-" + tab, {
        class: "tab-btn" + (i === 0 ? " active" : ""),
        "data-tab": tab,
      })
    );
  });

  const main = registerShell(root, makeEl("main", "main"));
  ["resumen", "escenarios", "mapa", "simulador", "encuestas"].forEach((tab, i) => {
    registerShell(
      main,
      makeEl("div", "panel-" + tab, {
        class: "tab-panel" + (i === 0 ? " active" : ""),
        "data-tab-panel": tab,
      })
    );
  });

  // Static control bar elements
  const engToggle = registerShell(header, makeEl("div", "engine-toggle"));
  ["ensemble", "kernel", "state_space"].forEach((eng, i) => {
    registerShell(
      engToggle,
      makeEl("button", "eb-" + eng, {
        class: "seg-btn" + (i === 0 ? " active" : ""),
        "data-engine": eng,
      })
    );
  });

  const cisToggle = registerShell(header, makeEl("div", "cis-toggle"));
  ["with", "without"].forEach((cVal, i) => {
    registerShell(
      cisToggle,
      makeEl("button", "cb-" + cVal, {
        class: "seg-btn" + (i === 0 ? " active" : ""),
        "data-cis": cVal,
      })
    );
  });

  const histToggle = registerShell(main, makeEl("div", "hist-mode-toggle"));
  ["scenarios", "vote"].forEach((hm, i) => {
    registerShell(
      histToggle,
      makeEl("button", "hm-" + hm, {
        class: "seg-btn" + (i === 0 ? " active" : ""),
        "data-histmode": hm,
      })
    );
  });

  const mapToggle = registerShell(main, makeEl("div", "map-mode-toggle"));
  ["winner", "margin", "en_juego"].forEach((mm, i) => {
    registerShell(
      mapToggle,
      makeEl("button", "mm-" + mm, {
        class: "seg-btn" + (i === 0 ? " active" : ""),
        "data-mapmode": mm,
      })
    );
  });

  const btToggle = registerShell(main, makeEl("div", "bt-horizon-toggle"));
  ["global", "T-15d", "T-6d", "T-1d"].forEach((hor, i) => {
    registerShell(
      btToggle,
      makeEl("button", "bh-" + hor, {
        class: "seg-btn" + (i === 0 ? " active" : ""),
        "data-hor": hor,
      })
    );
  });

  const pactPresets = registerShell(main, makeEl("div", "pact-presets"));
  ["pp_vox", "pp_minority", "prog_sin_junts", "plurinacional", "gran_coalicion"].forEach(pk => {
    registerShell(pactPresets, makeEl("button", "preset-" + pk, { "data-preset": pk }));
  });

  // Static tables with <tbody> and sortable headers
  [
    "national-table",
    "battlegrounds-table",
    "insp-party-table",
    "whatif-table",
    "investiture-mc-table",
    "bt-models-table",
    "bt-elections-table",
  ].forEach(tblId => {
    const tbl = registerShell(main, makeEl("table", tblId));
    registerShell(tbl, makeEl("tbody", tblId + "-tbody"));
  });

  const pollTable = registerShell(main, makeEl("table", "pollster-table"));
  const pollThead = registerShell(pollTable, makeEl("thead", ""));
  const pollTr = registerShell(pollThead, makeEl("tr", ""));
  [
    "pollster", "grade", "n_elections", "n_polls_2026",
    "shrunk_mae", "herding_ratio", "delta_PP", "delta_PSOE",
    "delta_VOX", "delta_FA", "delta_PODEMOS",
  ].forEach(col => {
    registerShell(
      pollTr,
      makeEl("th", "th-" + col, { class: "sortable", "data-sort": col })
    );
  });
  registerShell(pollTable, makeEl("tbody", "pollster-table-tbody"));

  // Remaining static containers referenced by ID
  [
    "blackout-badge", "archival-banner", "countdown-badge", "tooltip",
    "freshness-age", "mode-notice", "mode-notice-text", "btn-reset-mode",
    "hero-kpis", "hemicycle-svg", "majority-bar", "t-seg", "t-prob", "t-juego",
    "nat-table-subtitle", "nat-delta-hdr", "cis-diff-strip",
    "hist-view-scenarios", "hist-view-vote",
    "scenario-hist-svg", "btn-scen-clear-focus", "scenario-breakdown", "scenario-insight",
    "scenario-filter-bar", "scenario-cards-grid",
    "majority-hist-svg", "btn-hist-clear-focus", "majority-breakdown", "majority-insight",
    "district-select", "cartogram-grid", "insp-ccaa", "insp-title", "insp-meta",
    "insp-battle-box", "insp-quotients",
    "whatif-sliders", "whatif-summary", "btn-reset-sliders",
    "pact-builder-rows", "custom-pact-result",
    "trend-toggles", "trend-svg", "pollster-search", "bt-cal-params", "bt-tiers-bars",
  ].forEach(id => {
    if (!byId.has(id)) {
      registerShell(main, makeEl("div", id));
    }
  });

  const dataEl = registerShell(root, makeEl("script", "elecciones-data", {}, payloadStr));
  dataEl.textContent = payloadStr;

  const doc = {
    _allEls: allEls,
    getElementById(id) {
      if (!byId.has(id)) {
        registerShell(main, makeEl("div", id));
      }
      return byId.get(id);
    },
    createElement(tag) {
      return makeEl(tag);
    },
    createElementNS(_ns, tag) {
      return makeEl(tag);
    },
    querySelectorAll(sel) {
      return root.querySelectorAll(sel);
    },
    querySelector(sel) {
      return root.querySelector(sel);
    },
  };

  return { doc, byId, root };
}
"""


def run_dashboard_vm(
    tmp_path: Path,
    payload_str: str,
    js_code: str,
    assertions_js: str,
    *,
    fake_now_iso: str | None = None,
    initial_hash: str = "",
    filename: str = "dashboard_vm_check.js",
) -> str:
    """Syntax-check `js_code`, unwrap its outer IIFE, and execute `assertions_js` in `node:vm`."""
    node_bin = require_node()
    check_js_syntax(tmp_path, js_code, filename=f"{filename}.syntax.js")
    body_js = unwrap_iife(js_code)
    combined_js = body_js + "\n{\n" + assertions_js + "\n}\n"

    date_expr = (
        f"""class FakeDate extends Date {{
          constructor(...args) {{
            if (args.length === 0) super({json.dumps(fake_now_iso)});
            else super(...args);
          }}
          static now() {{ return Date.parse({json.dumps(fake_now_iso)}); }}
        }}"""
        if fake_now_iso is not None
        else "const FakeDate = Date;"
    )

    runner = tmp_path / filename
    runner.write_text(
        _HARNESS_PREAMBLE
        + f"""
const payloadStr = {json.dumps(payload_str)};
const combinedCode = {json.dumps(combined_js)};
const {{ doc }} = createDomEnvironment(payloadStr, {json.dumps(initial_hash)});
{date_expr}

const ctx = {{
  document: doc,
  window: {{
    innerWidth: 1280,
    innerHeight: 800,
    scrollY: 0,
    location: {{ hash: {json.dumps(initial_hash)} }},
    history: {{ replaceState() {{}} }},
    addEventListener() {{}},
    scrollTo() {{}},
  }},
  console,
  assert,
  Map, Set, Array, Object, Number, String, Boolean, Math, JSON,
  Date: FakeDate, Intl, RegExp, parseInt, parseFloat, isNaN,
}};
vm.runInNewContext(combinedCode, ctx);
""",
        encoding="utf-8",
    )
    proc = subprocess.run([node_bin, str(runner)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    return proc.stdout
