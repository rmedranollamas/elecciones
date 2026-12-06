"""Node VM tests for modular frontend dashboard scripts."""

from __future__ import annotations

from pathlib import Path

from _js_harness import extract_inline_payload_and_js, run_dashboard_vm
from elecciones.config import get_outputs_dir
from elecciones.viz import generate_dashboard


def _build_29n_payload_and_js(tmp_path: Path, name: str) -> tuple[str, str]:
    out_html = tmp_path / name
    generate_dashboard(
        forecast_path=get_outputs_dir() / "forecast_29n.json",
        output_path=out_html,
    )
    return extract_inline_payload_and_js(out_html.read_text(encoding="utf-8"))


def test_frontend_loreg_ties_wcag_hemicycle_ipf_and_archival(tmp_path: Path) -> None:
    out_html = tmp_path / "dash_modular.html"
    generate_dashboard(output_path=out_html)
    payload_str, js_code = extract_inline_payload_and_js(out_html.read_text(encoding="utf-8"))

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
    run_dashboard_vm(tmp_path, payload_str, js_code, assertions_js, filename="loreg_wcag_vm.js")


def test_frontend_dom_xss_sanitization_across_all_html_sinks(tmp_path: Path) -> None:
    out_html = tmp_path / "dash_xss.html"
    generate_dashboard(output_path=out_html)
    payload_str, js_code = extract_inline_payload_and_js(out_html.read_text(encoding="utf-8"))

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

DATA.pollster_scorecard = DATA.pollster_scorecard || [];
if (DATA.pollster_scorecard.length < 2) {
  DATA.pollster_scorecard.push(
    {
      pollster: "Fallback1", grade: "A", n_elections: 2, n_polls_2026: 5,
      shrunk_mae: 1.4, herding_ratio: 0.9, delta_PP: 0.1, delta_PSOE: -0.1,
      delta_VOX: 0.2, delta_FA: 0.0, delta_PODEMOS: 0.0,
    },
    {
      pollster: "Fallback2", grade: "B", n_elections: 1, n_polls_2026: 3,
      shrunk_mae: 1.6, herding_ratio: 1.0, delta_PP: 0.0, delta_PSOE: 0.0,
      delta_VOX: 0.0, delta_FA: 0.0, delta_PODEMOS: 0.0,
    },
  );
}
DATA.pollster_scorecard[0].pollster = xssTag;
DATA.pollster_scorecard[0].grade = xssAttr;
DATA.pollster_scorecard[1].pollster = xssAttr;
DATA.pollster_scorecard[1].grade = "A evil-injected-class";

DATA.trend_series = DATA.trend_series || {
  dates: ["2026-11-29", "2026-12-05"],
  parties: { PP: { mean: [0.33, 0.33], p10: [0.30, 0.30], p90: [0.36, 0.36] } },
  polls: [],
};
const sampleTrendDate = (DATA.trend_series.dates && DATA.trend_series.dates[0]) || "2026-11-29";
DATA.trend_series.polls = [
  { date: sampleTrendDate, pollster: xssTag, is_cis: false, shares: { PP: 0.33 } },
  { date: xssAttr, pollster: xssAttr, is_cis: true, shares: { PP: 0.31 } },
];

DATA.metadata.latest_poll = {
  pollster: xssTag,
  media: xssAttr,
  fieldwork_start: xssTag,
  fieldwork_end: xssAttr,
  effective_date: xssTag,
  same_day_others: [xssTag, xssAttr],
};

if (DATA.backtest && DATA.backtest.per_election) {
  const sampleElectionMetrics = Object.values(DATA.backtest.per_election)[0] || {
    vote_mae_provincial: 1.0, vote_mae_national: 1.1,
    seat_mae_provincial: 0.5, seat_mae_national: 1.2,
    brier_score: 0.05, coverage_80_provincial_votes: 0.8,
    coverage_95_provincial_votes: 0.95, coverage_80_national_seats: 0.8,
    coverage_95_national_seats: 0.95,
  };
  DATA.backtest.per_election[xssTag] = sampleElectionMetrics;
  DATA.backtest.per_election[xssAttr] = sampleElectionMetrics;
}

const badDot = document.createElement("circle");
badDot.setAttribute("data-pid", xssTag);
badDot.setAttribute("data-tier", xssTag);
badDot.setAttribute("data-idx", xssTag);
badDot.setAttribute("data-tot", xssTag);
document.getElementById("hemicycle-svg")._qsa = [badDot];

const badPollPt = document.createElement("circle");
badPollPt.setAttribute("data-date", xssTag);
badPollPt.setAttribute("data-pollster", xssAttr);
badPollPt.setAttribute("data-pid", xssTag);
badPollPt.setAttribute("data-val", "0.33");
badPollPt.setAttribute("data-cis", "1");
document.getElementById("trend-svg")._qsa = [badPollPt];

invalidateSolvedCache();
refreshInteractiveScenarioViews();
renderDistrictSelect();
renderScenarioCards();
renderInvestitureMcTable();
renderTrendToggles();
renderTrendChart();
renderPollsterTable();
renderBacktest();
renderFreshnessAge();
renderLiveStatusBadges();

for (const fn of (badDot.listeners.mouseenter || [])) {
  fn({ clientX: 100, clientY: 100 });
}
for (const fn of (badPollPt.listeners.mouseenter || [])) {
  fn({ clientX: 110, clientY: 110 });
}
const grid = document.getElementById("cartogram-grid");
for (const tile of grid.children) {
  for (const fn of (tile.listeners.mouseenter || [])) {
    fn({ clientX: 120, clientY: 120 });
  }
}

const trendSvgHtml = document.getElementById("trend-svg").innerHTML;
assert.ok(trendSvgHtml.includes("&lt;img src=x"), "renderTrendChart did not escape pollster");
const pollsterTbodyHtml = document.querySelector("#pollster-table tbody").innerHTML;
assert.ok(
  pollsterTbodyHtml.includes("&lt;img src=x"),
  "renderPollsterTable did not escape pollster",
);
assert.ok(
  !pollsterTbodyHtml.includes("evil-injected-class"),
  "Unallowlisted grade CSS class leaked",
);
assert.ok(pollsterTbodyHtml.includes('class="grade-pill grade-C"'));
assert.ok(pollsterTbodyHtml.includes('class="grade-pill grade-A"'));
const btElecHtml = document.querySelector("#bt-elections-table tbody").innerHTML;
assert.ok(btElecHtml.includes("&lt;img src=x"), "renderBacktest did not escape per_election key");

for (const el of document._allEls) {
  const html = String(el.innerHTML || "");
  assert.ok(!html.includes("<img src=x"), `Unescaped <img> in ${el.id}: ${html}`);
  assert.ok(!html.includes("<svg onload="), `Unescaped <svg onload> in ${el.id}: ${html}`);
  assert.ok(!html.includes('onerror="alert(1)"'), `Unescaped onerror in ${el.id}: ${html}`);
}
"""
    run_dashboard_vm(tmp_path, payload_str, js_code, assertions_js, filename="xss_vm.js")


def test_frontend_simulator_pacts_presets_controls_and_whatif_margins(tmp_path: Path) -> None:
    payload_str, js_code = _build_29n_payload_and_js(tmp_path, "dash_pacts.html")

    assertions_js = r"""
function parsePactBox() {
  const html = document.getElementById("custom-pact-result").innerHTML;
  const firstM = html.match(/(\d+)\s+S[ií]\s+<span/);
  const marginM = html.match(/2\.ª Vuelta[\s\S]*?>([+-]?\d+)\s+<span[^>]*>\(\d+%\s+MC\)<\/span>/);
  const splitM = html.match(/S[ií]\s+(\d+)\s+·\s+Abst\s+(\d+)\s+·\s+No\s+(\d+)/);
  assert.ok(firstM && marginM && splitM, "Malformed pact box: " + html);
  return {
    yes: Number(splitM[1]),
    abs: Number(splitM[2]),
    no: Number(splitM[3]),
    firstYes: Number(firstM[1]),
    secondMargin: Number(marginM[1]),
  };
}

// 1. Click real preset button (pp_minority) and verify 1st/2nd ballot pact math
const minBtn = document.querySelector("#pact-presets button[data-preset='pp_minority']");
assert.ok(minBtn);
minBtn.click();
assert.equal(STATE.pactVotes.PP, "yes");
assert.equal(STATE.pactVotes.VOX, "abs");
assert.equal(STATE.pactVotes.PSOE, "no");

const solved0 = solveModeAndSwings();
const expectedMinYes = (solved0.natSeats.PP || 0)
  + (solved0.natSeats.UPN_PP || 0)
  + (solved0.natSeats.CCA || 0);
const minRes = parsePactBox();
assert.equal(minRes.firstYes, expectedMinYes);
assert.equal(minRes.secondMargin, minRes.yes - minRes.no);
assert.equal(minRes.yes + minRes.abs + minRes.no, 350);

// 2. Apply progressive preset via applyPactPreset
applyPactPreset("prog_sin_junts");
assert.equal(STATE.pactVotes.PSOE, "yes");
assert.equal(STATE.pactVotes.JUNTS, "abs");
assert.equal(STATE.pactVotes.PP, "no");
const progRes = parsePactBox();
assert.equal(progRes.yes + progRes.abs + progRes.no, 350);
assert.notEqual(progRes.yes, minRes.yes);

// 3. Click individual pact tri-btn controls (JUNTS Abst -> Sí, PP No -> Abst)
const juntsRow = document.querySelector("#pact-builder-rows .pact-row[data-pid='JUNTS']");
assert.ok(juntsRow, "Missing JUNTS pact row");
const juntsYesBtn = juntsRow.querySelector(".tri-btn[data-v='yes']");
juntsYesBtn.click();
assert.equal(STATE.pactVotes.JUNTS, "yes");
assert.ok(juntsYesBtn.classList.contains("active"));
assert.ok(!juntsRow.querySelector(".tri-btn[data-v='abs']").classList.contains("active"));

const afterJunts = parsePactBox();
const juntsSeats = solved0.natSeats.JUNTS || 0;
assert.equal(afterJunts.yes, progRes.yes + juntsSeats);
assert.equal(afterJunts.abs, progRes.abs - juntsSeats);
assert.equal(afterJunts.secondMargin, afterJunts.yes - afterJunts.no);

const ppRow = document.querySelector("#pact-builder-rows .pact-row[data-pid='PP']");
ppRow.querySelector(".tri-btn[data-v='abs']").click();
assert.equal(STATE.pactVotes.PP, "abs");
const afterPpAbs = parsePactBox();
const ppSeats = solved0.natSeats.PP || 0;
assert.equal(afterPpAbs.no, afterJunts.no - ppSeats);
assert.equal(afterPpAbs.abs, afterJunts.abs + ppSeats);
assert.equal(afterPpAbs.secondMargin, afterPpAbs.yes - afterPpAbs.no);

// 4. Configure PP+UPN+Vox via preset + tri-btn click, then apply What-If swings
minBtn.click();
document.querySelector("#pact-builder-rows .pact-row[data-pid='VOX'] .tri-btn[data-v='yes']")
  .click();
const beforeSwing = parsePactBox();
const ppSlider = document.querySelector("#whatif-sliders input[data-pid='PP']");
const psoeSlider = document.querySelector("#whatif-sliders input[data-pid='PSOE']");
ppSlider.value = "5.0";
ppSlider.dispatchEvent({ type: "input" });
psoeSlider.value = "-4.0";
psoeSlider.dispatchEvent({ type: "input" });

const solvedSwing = solveModeAndSwings();
assert.equal(Object.values(solvedSwing.natSeats).reduce((a, b) => a + b, 0), 350);
const afterSwing = parsePactBox();
assert.ok(
  afterSwing.yes > beforeSwing.yes,
  `Expected PP+5/PSOE-4 to boost right seats: ${beforeSwing.yes} -> ${afterSwing.yes}`,
);
assert.equal(afterSwing.secondMargin, afterSwing.yes - afterSwing.no);
assert.ok(document.getElementById("whatif-summary").textContent.includes("2 partidos ajustados"));
"""
    run_dashboard_vm(tmp_path, payload_str, js_code, assertions_js, filename="pacts_vm.js")


def test_frontend_cartogram_inspector_and_dhondt_quotients(tmp_path: Path) -> None:
    payload_str, js_code = _build_29n_payload_and_js(tmp_path, "dash_carto.html")

    assertions_js = r"""
// 1. Click a non-selected tile in the 52-province cartogram
const grid = document.getElementById("cartogram-grid");
assert.equal(grid.children.length, 52);
const initialCpro = STATE.selectedCpro;
const targetTile = grid.children.find(t => !t.classList.contains("selected"));
assert.ok(targetTile);
targetTile.click();
assert.notEqual(STATE.selectedCpro, initialCpro);
const selectedAfterTile = STATE.selectedCpro;
const tileCon = DATA.constituencies.find(c => c.cpro === selectedAfterTile);
assert.ok(tileCon);
assert.ok(document.getElementById("insp-ccaa").textContent.includes(`CPRO ${selectedAfterTile}`));
assert.ok(document.getElementById("insp-title").textContent.includes(tileCon.name));
const qWonCount = document.querySelectorAll("#insp-quotients .q-won").length;
assert.equal(qWonCount, tileCon.seats_2026);

// 2. Click a battlegrounds table row -> updates District Inspector & district-select
const bgRows = document.querySelectorAll("#battlegrounds-table tbody tr.clickable");
assert.ok(bgRows.length >= 2);
const altBgRow = bgRows.find(r => r.getAttribute("data-cpro") !== STATE.selectedCpro) || bgRows[0];
const bgCpro = altBgRow.getAttribute("data-cpro");
altBgRow.click();
assert.equal(STATE.selectedCpro, bgCpro);
assert.equal(document.getElementById("district-select").value, bgCpro);
assert.ok(document.getElementById("insp-ccaa").textContent.includes(`CPRO ${bgCpro}`));

// 3. Change district-select to Ceuta (51) -> 0% threshold & 1 quotient, then Madrid (28)
const sel = document.getElementById("district-select");
sel.value = "51";
sel.dispatchEvent({ type: "change" });
assert.equal(STATE.selectedCpro, "51");
assert.equal(document.getElementById("insp-title").textContent, "Ceuta — 1 escaño");
assert.ok(document.getElementById("insp-meta").innerHTML.includes("Ciudad Autónoma"));
assert.equal(document.querySelectorAll("#insp-quotients .q-won").length, 1);

sel.value = "28";
sel.dispatchEvent({ type: "change" });
assert.equal(STATE.selectedCpro, "28");
assert.equal(document.getElementById("insp-title").textContent, "Madrid — 38 escaños");
assert.ok(document.getElementById("insp-meta").innerHTML.includes("3,0%"));
assert.equal(document.querySelectorAll("#insp-quotients .q-won").length, 38);

// 4. Switch cartogram map modes (margin & en_juego)
const mapBtns = document.querySelectorAll("#map-mode-toggle .seg-btn");
mapBtns[1].click(); // margin
assert.equal(STATE.mapMode, "margin");
assert.ok(document.getElementById("cartogram-grid").children[0].innerHTML.includes("%"));
mapBtns[2].click(); // en_juego
assert.equal(STATE.mapMode, "en_juego");
assert.ok(document.getElementById("cartogram-grid").children[0].innerHTML.includes("jg"));
"""
    run_dashboard_vm(tmp_path, payload_str, js_code, assertions_js, filename="carto_vm.js")


def test_frontend_histograms_focus_filtering_and_draw_cycler(tmp_path: Path) -> None:
    payload_str, js_code = _build_29n_payload_and_js(tmp_path, "dash_hist.html")

    assertions_js = r"""
// 1. Majority vote-share histogram focus filtering & clear button
toggleHistFocus("pp_vox");
assert.equal(STATE.histFocusCat, "pp_vox");
assert.ok(document.getElementById("btn-hist-clear-focus").classList.contains("visible"));
const focusSegs = document.querySelectorAll("#majority-hist-svg .hist-seg");
assert.ok(
  focusSegs.some(
    s => s.getAttribute("data-cat") === "pp_vox" && s.getAttribute("fill-opacity") === "0.97",
  ),
);
assert.ok(
  focusSegs.some(
    s => s.getAttribute("data-cat") !== "pp_vox" && s.getAttribute("fill-opacity") === "0.16",
  ),
);

// Clear via clear button click
document.getElementById("btn-hist-clear-focus").click();
assert.equal(STATE.histFocusCat, null);
assert.ok(!document.getElementById("btn-hist-clear-focus").classList.contains("visible"));
const clearedSegs = document.querySelectorAll("#majority-hist-svg .hist-seg");
assert.ok(clearedSegs.every(s => s.getAttribute("fill-opacity") === "0.97"));

// 2. Scenario focus filtering via breakdown row & toggleScenarioFocus
toggleScenarioFocus("decide_junts");
assert.equal(STATE.scenFocusKey, "decide_junts");
assert.equal(STATE.scenFilterKey, "decide_junts");
assert.ok(document.getElementById("btn-scen-clear-focus").classList.contains("visible"));
const filteredCards = document.querySelectorAll("#scenario-cards-grid article.scen-card");
assert.equal(filteredCards.length, 1);
assert.equal(filteredCards[0].getAttribute("data-scen-card"), "decide_junts");

// Clear via second toggleScenarioFocus call -> restores all 5 scenario cards + guide card
toggleScenarioFocus("decide_junts");
assert.equal(STATE.scenFocusKey, null);
assert.equal(STATE.scenFilterKey, "all");
assert.equal(document.querySelectorAll("#scenario-cards-grid article.scen-card").length, 6);

// 3. Click "Otra simulación" draw switcher -> updates draw index & coalition bars
const cycleBtn = document.querySelector("#scenario-cards-grid .scen-cycle-btn");
assert.ok(cycleBtn, "Expected at least one scenario card with >1 draws");
const targetScenKey = cycleBtn.getAttribute("data-cycle-scen");
const cardSel = `#scenario-cards-grid article[data-scen-card='${targetScenKey}']`;
const cardBefore = document.querySelector(cardSel).innerHTML;
assert.ok(cardBefore.includes("Otra simulación (1/"));

cycleBtn.click();
assert.equal(STATE.scenDrawIdx[targetScenKey], 1);
const cardAfter = document.querySelector(cardSel).innerHTML;
assert.ok(cardAfter.includes("Otra simulación (2/"), "Draw switcher did not advance to 2/N");
assert.ok(cardAfter.includes("Tirada alternativa 2/"), "Footer draw tag did not update");
assert.ok(cardAfter.includes("scen-bars-svg"));
assert.notEqual(cardAfter, cardBefore);
"""
    run_dashboard_vm(tmp_path, payload_str, js_code, assertions_js, filename="hist_vm.js")


def test_frontend_trend_toggles_cis_and_pollster_sorting(tmp_path: Path) -> None:
    payload_str, js_code = _build_29n_payload_and_js(tmp_path, "dash_trend.html")

    assertions_js = r"""
// 1. Trend party toggle buttons hide & restore party series/points
const ppToggle = document.querySelector("#trend-toggles .party-toggle[data-pid='PP']");
assert.ok(ppToggle);
assert.equal(ppToggle.getAttribute("aria-pressed"), "true");
assert.ok(document.querySelectorAll("#trend-svg .poll-pt[data-pid='PP']").length > 0);

ppToggle.click();
assert.ok(STATE.hiddenTrendParties.has("PP"));
const ppToggleOff = document.querySelector("#trend-toggles .party-toggle[data-pid='PP']");
assert.ok(ppToggleOff.classList.contains("off"));
assert.equal(ppToggleOff.getAttribute("aria-pressed"), "false");
assert.equal(document.querySelectorAll("#trend-svg .poll-pt[data-pid='PP']").length, 0);

ppToggleOff.click();
assert.ok(!STATE.hiddenTrendParties.has("PP"));
assert.ok(document.querySelectorAll("#trend-svg .poll-pt[data-pid='PP']").length > 0);

// 2. CIS diamond points vs non-CIS circles on trend chart + tooltip
const cisPts = document.querySelectorAll("#trend-svg .poll-pt[data-cis='1']");
const nonCisPts = document.querySelectorAll("#trend-svg .poll-pt[data-cis='0']");
assert.ok(cisPts.length > 0, "Expected CIS polygon points in 29-N trend chart");
assert.ok(nonCisPts.length > 0, "Expected non-CIS circle points in 29-N trend chart");
assert.equal(cisPts[0].tagName, "polygon");
assert.equal(nonCisPts[0].tagName, "circle");
cisPts[0].click();
assert.ok(document.getElementById("tooltip").innerHTML.includes("CIS"));

// 3. Pollster scorecard numeric sorting & search filtering
function getColNumbers(colIdx) {
  const rows = document.querySelectorAll("#pollster-table tbody tr");
  return rows.map(tr => {
    const tds = tr.querySelectorAll("td");
    return Number(tds[colIdx].textContent.trim());
  });
}

// Default sort is shrunk_mae ascending (col index 4)
const maeAsc = getColNumbers(4);
assert.ok(maeAsc.length >= 5);
for (let i = 1; i < maeAsc.length; i++) {
  assert.ok(maeAsc[i] >= maeAsc[i - 1], `Expected asc shrunk_mae: ${maeAsc}`);
}
// Click shrunk_mae header -> reverses to descending
const thMae = document.querySelector("#pollster-table th[data-sort='shrunk_mae']");
thMae.click();
const maeDesc = getColNumbers(4);
for (let i = 1; i < maeDesc.length; i++) {
  assert.ok(maeDesc[i] <= maeDesc[i - 1], `Expected desc shrunk_mae: ${maeDesc}`);
}

// Click n_polls_2026 header (col index 3) -> numeric descending, then ascending
const thPolls = document.querySelector("#pollster-table th[data-sort='n_polls_2026']");
thPolls.click();
const pollsDesc = getColNumbers(3);
for (let i = 1; i < pollsDesc.length; i++) {
  assert.ok(pollsDesc[i] <= pollsDesc[i - 1], `Expected desc n_polls_2026: ${pollsDesc}`);
}
thPolls.click();
const pollsAsc = getColNumbers(3);
for (let i = 1; i < pollsAsc.length; i++) {
  assert.ok(pollsAsc[i] >= pollsAsc[i - 1], `Expected asc n_polls_2026: ${pollsAsc}`);
}

// Search filter
const firstPollster = DATA.pollster_scorecard[0].pollster;
const prefix = firstPollster.slice(0, 4).toLowerCase();
const searchBox = document.getElementById("pollster-search");
searchBox.value = prefix;
searchBox.dispatchEvent({ type: "input", target: searchBox });
const filteredRows = document.querySelectorAll("#pollster-table tbody tr");
assert.ok(filteredRows.length >= 1 && filteredRows.length < maeAsc.length);
assert.ok(filteredRows.every(r => r.textContent.toLowerCase().includes(prefix)));

// 4. Backtest horizon toggle
const horBtn = document.querySelector("#bt-horizon-toggle .seg-btn[data-hor='T-15d']");
horBtn.click();
assert.equal(STATE.btHorizon, "T-15d");
assert.ok(horBtn.classList.contains("active"));
assert.ok(document.querySelector("#bt-models-table tbody").innerHTML.includes("Ensemble"));
"""
    run_dashboard_vm(tmp_path, payload_str, js_code, assertions_js, filename="trend_vm.js")


def test_frontend_cis_toggle_updates_table_and_conserves_350_seats(tmp_path: Path) -> None:
    payload_str, js_code = _build_29n_payload_and_js(tmp_path, "dash_cis.html")

    assertions_js = r"""
const baseCis = BASE_CIS;
const altCis = baseCis === "with" ? "without" : "with";
const baseBtn = document.querySelector(`#cis-toggle .seg-btn[data-cis='${baseCis}']`);
const altBtn = document.querySelector(`#cis-toggle .seg-btn[data-cis='${altCis}']`);
assert.ok(baseBtn && altBtn);

const baseTableHtml = document.querySelector("#national-table tbody").innerHTML;
assert.equal(document.querySelectorAll("#hemicycle-svg .seat-dot").length, 350);
const baseSeg = Number(document.getElementById("t-seg").textContent);
assert.ok(baseSeg > 0 && baseSeg < 350);

// Switch CIS mode -> counterfactual national table & hemicycle update while conserving 350 seats
altBtn.click();
assert.equal(STATE.cis, altCis);
assert.ok(altBtn.classList.contains("active"));
assert.ok(!baseBtn.classList.contains("active"));
assert.ok(document.getElementById("mode-notice").classList.contains("visible"));
assert.notEqual(document.querySelector("#national-table tbody").innerHTML, baseTableHtml);
const subTxt = document.getElementById("nat-table-subtitle").textContent;
assert.ok(subTxt.includes("D'Hondt determinista"));
assert.equal(document.querySelectorAll("#hemicycle-svg .seat-dot").length, 350);

const altTierSum = Number(document.getElementById("t-seg").textContent)
  + Number(document.getElementById("t-prob").textContent)
  + Number(document.getElementById("t-juego").textContent);
assert.equal(altTierSum, 350);
assert.equal(Number(document.getElementById("t-prob").textContent), 0);
assert.equal(Number(document.getElementById("t-juego").textContent), 0);

// Switch back to base CIS mode -> restores Monte Carlo view & 350 seats
baseBtn.click();
assert.equal(STATE.cis, baseCis);
assert.ok(!document.getElementById("mode-notice").classList.contains("visible"));
assert.equal(document.querySelector("#national-table tbody").innerHTML, baseTableHtml);
assert.equal(document.querySelectorAll("#hemicycle-svg .seat-dot").length, 350);
"""
    run_dashboard_vm(tmp_path, payload_str, js_code, assertions_js, filename="cis_vm.js")
