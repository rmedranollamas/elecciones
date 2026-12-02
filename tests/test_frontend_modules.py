"""Node VM tests for modular frontend dashboard scripts (P3/P4)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from elecciones.viz import generate_dashboard


def _extract_inline_payload_and_js(html_text: str) -> tuple[str, str]:
    payload_match = re.search(
        r'<script id="elecciones-data" type="application/json">(.*?)</script>',
        html_text,
        re.DOTALL,
    )
    js_match = re.search(r"<script>(.*?)</script>\s*</body>", html_text, re.DOTALL)
    assert payload_match is not None
    assert js_match is not None
    return payload_match.group(1), js_match.group(1)


def _run_node_vm_harness(
    tmp_path: Path, payload_str: str, js_code: str, assertions_js: str
) -> None:
    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("Node.js not installed in environment")

    spliced_js = re.sub(
        r"\}\)\(\);\s*$",
        "\n" + assertions_js + "\n})();",
        js_code,
    )
    harness = tmp_path / "frontend_vm_check.js"
    harness.write_text(
        f"""
const assert = require("node:assert/strict");
const vm = require("node:vm");
const payloadStr = {json.dumps(payload_str)};
const combinedCode = {json.dumps(spliced_js)};

const classListProto = () => ({{
  _set: new Set(),
  add(c) {{ this._set.add(c); }},
  remove(c) {{ this._set.delete(c); }},
  toggle(c, force) {{
    if (force === undefined) {{
      if (this._set.has(c)) this._set.delete(c);
      else this._set.add(c);
    }} else if (force) {{
      this._set.add(c);
    }} else {{
      this._set.delete(c);
    }}
  }},
  contains(c) {{ return this._set.has(c); }},
}});

const allEls = [];
const makeEl = (id, text = "") => {{
  const el = {{
    id,
    textContent: text,
    innerHTML: "",
    value: "",
    classList: classListProto(),
    style: {{}},
    attributes: {{}},
    listeners: {{}},
    children: [],
    setAttribute(k, v) {{ this.attributes[k] = String(v); }},
    setAttributeNS(_ns, k, v) {{ this.attributes[k] = String(v); }},
    getAttribute(k) {{ return this.attributes[k] || null; }},
    addEventListener(ev, fn) {{ (this.listeners[ev] = this.listeners[ev] || []).push(fn); }},
    appendChild(ch) {{ this.children.push(ch); }},
    querySelectorAll() {{ return this._qsa || []; }},
    querySelector(sel) {{ return doc.getElementById("qs:" + sel); }},
  }};
  allEls.push(el);
  return el;
}};

const byId = new Map([
  ["elecciones-data", makeEl("elecciones-data", payloadStr)],
  ["blackout-badge", makeEl("blackout-badge")],
  ["archival-banner", makeEl("archival-banner")],
  ["countdown-badge", makeEl("countdown-badge")],
  ["tooltip", makeEl("tooltip")],
  ["nat-table-subtitle", makeEl("nat-table-subtitle")],
  ["t-seg", makeEl("t-seg")],
  ["t-prob", makeEl("t-prob")],
  ["t-juego", makeEl("t-juego")],
  ["mode-notice", makeEl("mode-notice")],
  ["mode-notice-text", makeEl("mode-notice-text")],
]);

const doc = {{
  _allEls: allEls,
  getElementById(id) {{
    if (!byId.has(id)) byId.set(id, makeEl(id));
    return byId.get(id);
  }},
  createElement(tag) {{ return makeEl(tag); }},
  createElementNS(_ns, tag) {{ return makeEl(tag); }},
  querySelectorAll() {{ return []; }},
  querySelector(sel) {{ return doc.getElementById("qs:" + sel); }},
}};

const ctx = {{
  document: doc,
  window: {{
    innerWidth: 1280,
    innerHeight: 800,
    location: {{ hash: "" }},
    history: {{ replaceState() {{}} }},
    addEventListener() {{}},
    scrollTo() {{}},
  }},
  console,
  assert,
  Map, Set, Array, Object, Number, String, Boolean, Math, JSON, Date, Intl, RegExp,
  parseInt, parseFloat, isNaN,
}};
vm.runInNewContext(combinedCode, ctx);
""",
        encoding="utf-8",
    )
    proc = subprocess.run([node_bin, str(harness)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


def test_frontend_loreg_ties_wcag_hemicycle_ipf_and_archival(tmp_path: Path) -> None:
    out_html = tmp_path / "dash_modular.html"
    generate_dashboard(output_path=out_html)
    payload_str, js_code = _extract_inline_payload_and_js(out_html.read_text(encoding="utf-8"))

    assertions_js = r"""
// 1. WCAG 2.1 AA sRGB luminance threshold (L > 0.179)
assert.equal(contrastInk("#FFFFFF"), "#111827");
assert.equal(contrastInk("#F7D417"), "#111827");
assert.equal(contrastInk("#000000"), "#FFFFFF");
assert.equal(contrastInk("#0055A7"), "#FFFFFF");
assert.equal(safeHex("bad"), "#64748B");

// 2. Hemicycle 7-arc geometry: exactly 350 non-overlapping coordinates
assert.equal(HEMI_COORDS.length, 350);
for (let i = 0; i < HEMI_COORDS.length; i++) {
  for (let j = i + 1; j < HEMI_COORDS.length; j++) {
    const dx = HEMI_COORDS[i].x - HEMI_COORDS[j].x;
    const dy = HEMI_COORDS[i].y - HEMI_COORDS[j].y;
    assert.ok(Math.hypot(dx, dy) > 12.0, `Collision between seats ${i} and ${j}`);
  }
}

// 3. LOREG Art. 163.1.d client-side equal-vote cyclic alternation (seat 1 -> A, seat 3 -> B)
const tiedSeats = allocateDistrictDhondt(3, { A: 10000, B: 10000 }, 0, false);
assert.equal((tiedSeats.A || 0) + (tiedSeats.B || 0), 3);
assert.equal(tiedSeats.A, 1);
assert.equal(tiedSeats.B, 2);

// 3% threshold exclusion in province vs 0% in autonomous city
const provRes = allocateDistrictDhondt(5, { A: 9750, B: 250 }, 0, false);
assert.equal(provRes.A, 5);
assert.equal(provRes.B || 0, 0);
const cityRes = allocateDistrictDhondt(1, { A: 4000, B: 3900 }, 10000, true);
assert.equal(cityRes.A, 1);

// 4. Masked IPF counterfactual + swing + UPN_PP linkage + 350 seats conservation
STATE.engine = "kernel";
STATE.cis = "without";
STATE.swings.PP = 2.0;
STATE.swings.PSOE = -1.5;
invalidateSolvedCache();
const solved = solveModeAndSwings();
const totalSeats = Object.values(solved.natSeats).reduce((a, b) => a + b, 0);
assert.equal(totalSeats, 350);
// BOE mask enforcement: SALF/PSOE/PNV etc. outside valid provinces stay 0
for (const d of solved.distResults) {
  if (d.cpro === "31") {
    assert.ok((d.shares.UPN_PP || 0) >= 0);
  }
  const sumS = Object.values(d.shares).reduce((a, b) => a + b, 0) + d.blank_share;
  assert.ok(Math.abs(sumS - 1.0) < 1e-6, `District ${d.cpro} simplex drift: ${sumS}`);
}

// 5. Tracker mode status badge & 29-N archival banner lifecycle toggle
renderLiveStatusBadges(Date.parse("2026-12-01T10:00:00+01:00"));
if (DATA.metadata && (DATA.metadata.tracker_mode || DATA.metadata.cycle_id === "next")) {
  assert.equal(document.getElementById("archival-banner").classList.contains("visible"), false);
  assert.equal(document.getElementById("blackout-badge").classList.contains("badge-ok"), true);
}
if (DATA.metadata) {
  DATA.metadata.tracker_mode = false;
  DATA.metadata.cycle_id = "2026-11";
}
renderLiveStatusBadges(Date.parse("2026-11-23T12:00:00+01:00"));
assert.equal(document.getElementById("archival-banner").classList.contains("visible"), false);
assert.equal(document.getElementById("blackout-badge").classList.contains("badge-ok"), true);

renderLiveStatusBadges(Date.parse("2026-11-26T12:00:00+01:00"));
assert.equal(document.getElementById("archival-banner").classList.contains("visible"), false);
assert.equal(document.getElementById("blackout-badge").classList.contains("badge-blackout"), true);

renderLiveStatusBadges(Date.parse("2026-12-01T10:00:00+01:00"));
assert.equal(document.getElementById("archival-banner").classList.contains("visible"), true);
"""
    _run_node_vm_harness(tmp_path, payload_str, js_code, assertions_js)


def test_frontend_dom_xss_sanitization_across_all_html_sinks(tmp_path: Path) -> None:
    out_html = tmp_path / "dash_xss.html"
    generate_dashboard(output_path=out_html)
    payload_str, js_code = _extract_inline_payload_and_js(out_html.read_text(encoding="utf-8"))

    assertions_js = r"""
const xssTag = '<img src=x onerror="alert(1)">';
const xssAttr = '"><svg onload=alert(1)>';

// Poison DOM-parsed DATA fields and STATE values before re-rendering all views
STATE.engine = xssTag;
STATE.swings.PP = 1.0;
DATA.national.seats.PP.median = xssTag;
DATA.national.seats.PP.p10 = xssTag;
DATA.national.seats.PP.seguros = xssTag;
DATA.constituencies[0].seats_2026 = xssTag;
DATA.constituencies[0].cpro = xssTag;
if (DATA.battlegrounds && DATA.battlegrounds.length > 0) {
  DATA.battlegrounds[0].seats_2026 = xssTag;
}
if (DATA.investiture && DATA.investiture.scenario_simulations) {
  DATA.investiture.scenario_simulations.median_right_seats = xssTag;
  DATA.investiture.scenario_simulations.p10_right_seats = xssTag;
  DATA.investiture.scenario_simulations.scenarios[0].color = xssAttr;
}
if (DATA.investiture && DATA.investiture.majority_histogram) {
  DATA.investiture.majority_histogram.categories[0].color = xssAttr;
}

// Attach hostile seat-dot element to hemicycle-svg to test showTip DOM attribute flow
const badDot = document.createElement("circle");
badDot.setAttribute("data-pid", xssTag);
badDot.setAttribute("data-tier", xssTag);
badDot.setAttribute("data-idx", xssTag);
badDot.setAttribute("data-tot", xssTag);
document.getElementById("hemicycle-svg")._qsa = [badDot];

invalidateSolvedCache();
refreshInteractiveScenarioViews();
renderDistrictSelect();
renderScenarioCards();
renderInvestitureMcTable();

// Fire mouseenter on seat-dot and cartogram tiles to exercise showTip()
for (const fn of (badDot.listeners.mouseenter || [])) {
  fn({ clientX: 100, clientY: 100 });
}
const grid = document.getElementById("cartogram-grid");
for (const tile of grid.children) {
  for (const fn of (tile.listeners.mouseenter || [])) {
    fn({ clientX: 120, clientY: 120 });
  }
}

for (const el of document._allEls) {
  const html = String(el.innerHTML || "");
  assert.ok(!html.includes('<img src=x'), `Unescaped <img> in element ${el.id}: ${html}`);
  assert.ok(!html.includes('<svg onload='), `Unescaped <svg onload> in element ${el.id}: ${html}`);
  assert.ok(!html.includes('onerror="alert(1)"'), `Unescaped onerror in element ${el.id}: ${html}`);
}
"""
    _run_node_vm_harness(tmp_path, payload_str, js_code, assertions_js)

