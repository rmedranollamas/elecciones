      // Live What-If Sliders & Art. 99 CE Pact Builder (using backend canonical presets + masked IPF)
      const FALLBACK_PACT_PRESETS = {
        pp_vox: { yes: ["PP", "UPN_PP", "VOX"], abs: ["CCA"] },
        pp_minority: { yes: ["PP", "UPN_PP", "CCA"], abs: ["VOX", "SALF", "PNV", "JUNTS"] },
        prog_sin_junts: { yes: ["PSOE", "FA", "PODEMOS", "COMPROMIS_FV", "ADELANTE", "ERC", "EH_BILDU", "PNV", "BNG", "UPC", "ARA_MES"], abs: ["JUNTS", "CCA"] },
        plurinacional: { yes: ["PSOE", "FA", "PODEMOS", "COMPROMIS_FV", "ADELANTE", "ERC", "EH_BILDU", "PNV", "BNG", "JUNTS", "UPC", "ARA_MES"], abs: ["CCA"] },
        gran_coalicion: { yes: ["PP", "UPN_PP", "PSOE"], abs: [] },
      };

      function resolvePactPresets() {
        const pre = DATA.investiture && DATA.investiture.pact_presets;
        return (pre && typeof pre === "object" && Object.keys(pre).length > 0) ? pre : FALLBACK_PACT_PRESETS;
      }

      function computeActiveElectorateFrac() {
        const totV = DATA.constituencies.reduce((acc, c) => acc + Number(c.validos_prior || 0), 0);
        const actV = {};
        for (const con of DATA.constituencies) {
          const w = Number(con.validos_prior || 0);
          for (const [p, sh] of Object.entries(con.final_shares || {})) {
            if (Number(sh) > 0) actV[p] = (actV[p] || 0) + w;
          }
        }
        const frac = {};
        for (const pid of DATA.party_order) {
          frac[pid] = totV > 0 ? Math.min(1.0, (actV[pid] || 0) / totV) : 1.0;
        }
        return frac;
      }

      function renderWhatIfSliders() {
        const modeShares = solveModeAndSwings().modeNatShares || {};
        const vsMap = DATA.national.vote_shares || {};
        const activeFrac = computeActiveElectorateFrac();
        const container = document.getElementById("whatif-sliders");
        if (!container) return;
        const boundsByPid = {};

        container.innerHTML = SLIDER_PARTIES.map(pid => {
          const basePct = Number(modeShares[pid] !== undefined ? modeShares[pid] : ((vsMap[pid] || {}).mean || 0)) * 100;
          const cov = Math.max(0.03, activeFrac[pid] !== undefined ? activeFrac[pid] : 1.0);
          const maxUp = cov >= 0.90 ? 8.0 : Math.min(8.0, Math.max(0.8, Math.round(Math.max(0.8, cov * 30.0) * 5) / 5));
          const maxDown = Math.min(8.0, Math.max(0.4, Math.round(Math.max(0.4, basePct * 0.9) * 5) / 5));
          const dVal = Math.max(-maxDown, Math.min(maxUp, Number(STATE.swings[pid] || 0)));
          STATE.swings[pid] = dVal;
          boundsByPid[pid] = { basePct };
          const curShown = Math.max(0.1, basePct + dVal);
          return `
            <div class="slider-item">
              <div class="slider-top">
                <span class="party-chip"><span class="dot" style="background:${pColor(pid)}"></span>${esc(pShort(pid))}</span>
                <span class="tabular" id="sl-lbl-${esc(pid)}">${curShown.toFixed(1)}% (${dVal >= 0 ? "+" : ""}${dVal.toFixed(1)} pp)</span>
              </div>
              <input type="range" min="${-maxDown}" max="${maxUp}" step="0.2" value="${dVal}" data-pid="${esc(pid)}" aria-label="Desplazamiento para ${esc(pShort(pid))}" />
            </div>
          `;
        }).join("");

        container.querySelectorAll("input[type='range']").forEach(inp => {
          inp.addEventListener("input", () => {
            const pid = inp.getAttribute("data-pid");
            STATE.swings[pid] = Number(inp.value);
            const basePct = (boundsByPid[pid] || {}).basePct || 0;
            const lblEl = document.getElementById("sl-lbl-" + pid);
            if (lblEl) {
              lblEl.textContent = `${Math.max(0.1, basePct + STATE.swings[pid]).toFixed(1)}% (${STATE.swings[pid] >= 0 ? "+" : ""}${STATE.swings[pid].toFixed(1)} pp)`;
            }
            refreshInteractiveScenarioViews();
          });
        });
      }

      let lastPactPartiesKey = "";
      function getActivePactParties(solved) {
        const seatsMap = DATA.national.seats;
        const simSeats = (solved && solved.natSeats) || {};
        return DATA.party_order.filter(
          pid => (seatsMap[pid] && seatsMap[pid].p95 > 0) || (simSeats[pid] || 0) > 0 || pid === "SALF"
        );
      }

      function renderPactBuilderRows(solved = null) {
        const activePactParties = getActivePactParties(solved);
        lastPactPartiesKey = activePactParties.join(",");
        const box = document.getElementById("pact-builder-rows");
        if (!box) return;
        box.innerHTML = activePactParties.map(pid => {
          const st = STATE.pactVotes[pid] || "no";
          return `
            <div class="pact-row" data-pid="${esc(pid)}">
              <span class="party-chip"><span class="dot" style="background:${pColor(pid)}"></span>${esc(pShort(pid))}</span>
              <span class="muted tabular pact-seat-cnt" id="pact-seat-cnt-${esc(pid)}">—</span>
              <div class="tri-pill">
                <button type="button" class="tri-btn yes ${st === "yes" ? "active" : ""}" data-v="yes">Sí</button>
                <button type="button" class="tri-btn abs ${st === "abs" ? "active" : ""}" data-v="abs">Abst</button>
                <button type="button" class="tri-btn no ${st === "no" ? "active" : ""}" data-v="no">No</button>
              </div>
            </div>
          `;
        }).join("");

        box.querySelectorAll(".tri-btn").forEach(btn => {
          btn.addEventListener("click", () => {
            const row = btn.closest(".pact-row");
            const pid = row.getAttribute("data-pid");
            const v = btn.getAttribute("data-v");
            STATE.pactVotes[pid] = (v === "yes" || v === "abs") ? v : "no";
            row.querySelectorAll(".tri-btn").forEach(b => b.classList.remove("active"));
            btn.classList.add("active");
            updateWhatIfAndPact();
          });
        });
      }

      function applyPactPreset(presetKey) {
        const presets = resolvePactPresets();
        const cfg = presets[presetKey] || FALLBACK_PACT_PRESETS[presetKey] || { yes: [], abs: [] };
        const yesSet = new Set(cfg.yes || []);
        const absSet = new Set(cfg.abs || []);
        DATA.party_order.forEach(pid => {
          if (yesSet.has(pid)) STATE.pactVotes[pid] = "yes";
          else if (absSet.has(pid)) STATE.pactVotes[pid] = "abs";
          else STATE.pactVotes[pid] = "no";
        });
        renderPactBuilderRows(solveModeAndSwings());
        updateWhatIfAndPact();
      }

      function updateWhatIfAndPact() {
        const vsMap = DATA.national.vote_shares;
        const seatsMap = DATA.national.seats;
        const solvedState = solveModeAndSwings();
        const cf = solvedState.isCounterfactual;
        const movedCount = solvedState.movedCount;
        const nextPactKey = getActivePactParties(solvedState).join(",");
        if (nextPactKey !== lastPactPartiesKey) renderPactBuilderRows(solvedState);

        const summaryEl = document.getElementById("whatif-summary");
        if (summaryEl) {
          const modePrefix = cf ? `Modo ${STATE.engine.toUpperCase()} (${STATE.cis === "with" ? "con CIS" : "sin CIS"}) · ` : "";
          summaryEl.textContent = movedCount === 0
            ? (cf ? `${modePrefix}0 variaciones adicionales` : "Escenario base determinista (0 variaciones)")
            : `${modePrefix}${movedCount} partidos ajustados · IPF 20 iters · 350 escaños LOREG`;
        }

        const wiRows = DATA.party_order.filter(pid => (solvedState.natSeats[pid] || 0) > 0 || (seatsMap[pid] && seatsMap[pid].p95 > 0) || Math.abs(STATE.swings[pid] || 0) > 0.05);
        wiRows.sort((a, b) => (solvedState.natSeats[b] || 0) - (solvedState.natSeats[a] || 0) || (solvedState.natShares[b] || 0) - (solvedState.natShares[a] || 0));

        const wiTbody = document.querySelector("#whatif-table tbody");
        if (wiTbody) {
          wiTbody.innerHTML = wiRows.slice(0, 14).map(pid => {
            const bVs = Number((vsMap[pid] || {}).mean || 0);
            const sVs = Number(solvedState.natShares[pid] || 0);
            const bSeats = Number((seatsMap[pid] || {}).median || 0);
            const sSeats = Number(solvedState.natSeats[pid] || 0);
            const diff = sSeats - bSeats;
            const diffStr = diff > 0 ? `+${diff}` : String(diff);
            const diffCol = diff > 0 ? "#15803d" : diff < 0 ? "#b91c1c" : "#5f5a55";
            return `
              <tr>
                <td><span class="party-chip"><span class="dot" style="background:${pColor(pid)}"></span>${esc(pShort(pid))}</span></td>
                <td class="num">${fmtPct(bVs, 1)}</td>
                <td class="num"><strong>${fmtPct(sVs, 1)}</strong></td>
                <td class="num"><strong>${sSeats}</strong></td>
                <td class="num" style="color:${diffCol};font-weight:700;">${diffStr}</td>
              </tr>
            `;
          }).join("");
        }

        let yesDet = 0, absDet = 0, noDet = 0;
        const totalDet = Object.values(solvedState.natSeats).reduce((a, b) => a + b, 0) || 350;
        for (const pid of DATA.party_order) {
          const sc = solvedState.natSeats[pid] || 0;
          const v = STATE.pactVotes[pid] || "no";
          if (v === "yes") yesDet += sc;
          else if (v === "abs") absDet += sc;
          else noDet += sc;
          const cntEl = document.getElementById("pact-seat-cnt-" + pid);
          if (cntEl) cntEl.textContent = `${sc} esc.`;
        }

        const detShiftSeats = {};
        DATA.party_order.forEach(p => {
          detShiftSeats[p] = (solvedState.natSeats[p] || 0) - Number((seatsMap[p] || {}).median || 0);
        });

        let pass1 = 0, pass2 = 0;
        const sample = DATA.sim_sample || [];
        for (const draw of sample) {
          const rawAdj = {};
          let adjSum = 0;
          for (const [pid, rawS] of Object.entries(draw.seats || {})) {
            const v = Math.max(0, Number(rawS) + (detShiftSeats[pid] || 0));
            if (v > 0) { rawAdj[pid] = v; adjSum += v; }
          }
          let remDiff = 350 - adjSum;
          if (remDiff !== 0 && adjSum > 0) {
            const posKeys = Object.keys(rawAdj).sort((a, b) => rawAdj[b] - rawAdj[a] || a.localeCompare(b));
            for (let k = 0; remDiff !== 0 && posKeys.length > 0 && k < 700; k++) {
              const pKey = posKeys[k % posKeys.length];
              if (remDiff > 0) { rawAdj[pKey] += 1; remDiff -= 1; }
              else if (rawAdj[pKey] > 0) { rawAdj[pKey] -= 1; remDiff += 1; }
            }
          }
          let sy = 0, sn = 0;
          for (const [pid, sAdj] of Object.entries(rawAdj)) {
            const v = STATE.pactVotes[pid] || "no";
            if (v === "yes") sy += sAdj;
            else if (v === "no") sn += sAdj;
          }
          if (sy >= 176) pass1 += 1;
          if (sy > sn) pass2 += 1;
        }
        const nS = Math.max(1, sample.length);
        const prob1 = (pass1 / nS) * 100, prob2 = (pass2 / nS) * 100, margin2 = yesDet - noDet;

        const pactResEl = document.getElementById("custom-pact-result");
        if (pactResEl) {
          pactResEl.innerHTML = `
            <div style="border:1px solid var(--border);border-radius:5px;padding:10px;background:${yesDet >= 176 ? "#f0fdf4" : "#faf9f5"};">
              <div style="font-size:11px;font-weight:700;text-transform:uppercase;color:var(--ink-muted);">1.ª Vuelta (&ge; 176 de ${totalDet})</div>
              <div class="serif tabular" style="font-size:1.35rem;font-weight:700;margin:2px 0;color:${yesDet >= 176 ? "#15803d" : "#121212"};">${yesDet} Sí <span style="font-size:12px;font-weight:600;">(${prob1.toFixed(0)}% MC)</span></div>
              <div class="muted tabular" style="font-size:11.5px;">${yesDet >= 176 ? "Supera mayoría absoluta" : `Faltan ${176 - yesDet} escaños`}</div>
            </div>
            <div style="border:1px solid var(--border);border-radius:5px;padding:10px;background:${margin2 > 0 ? "#f0fdf4" : "#fef2f2"};">
              <div style="font-size:11px;font-weight:700;text-transform:uppercase;color:var(--ink-muted);">2.ª Vuelta (Sí &gt; No)</div>
              <div class="serif tabular" style="font-size:1.35rem;font-weight:700;margin:2px 0;color:${margin2 > 0 ? "#15803d" : "#b91c1c"};">${margin2 >= 0 ? "+" : ""}${margin2} <span style="font-size:12px;font-weight:600;">(${prob2.toFixed(0)}% MC)</span></div>
              <div class="muted tabular" style="font-size:11.5px;">Sí ${yesDet} · Abst ${absDet} · No ${noDet}</div>
            </div>
          `;
        }
      }

      function renderInvestitureMcTable() {
        const tbody = document.querySelector("#investiture-mc-table tbody");
        if (!tbody) return;
        const inv = DATA.investiture || { first_ballot: {}, second_ballot: {} };
        const rows = [];
        for (const p of Object.values(inv.first_ballot || {})) {
          const med = Number(p.median_seats || 0);
          const p10 = Number(p.p10 || 0);
          const p90 = Number(p.p90 || 0);
          rows.push(`<tr><td class="mc-ballot-cell"><span class="badge mc-round-badge mc-round-1">1.ª &ge;176</span></td><td class="mc-scen-cell"><strong>${esc(p.label)}</strong></td><td class="num mc-prob-cell"><strong>${(Number(p.prob || 0) * 100).toFixed(1)}%</strong></td><td class="num mc-med-cell"><strong>${med}</strong> <span class="mc-range">(${p10}–${p90})</span></td></tr>`);
        }
        for (const s of Object.values(inv.second_ballot || {})) {
          const medMargin = Number(s.median_margin || 0);
          rows.push(`<tr><td class="mc-ballot-cell"><span class="badge mc-round-badge mc-round-2">2.ª Sí&gt;No</span></td><td class="mc-scen-cell">${esc(s.label)}</td><td class="num mc-prob-cell"><strong>${(Number(s.prob || 0) * 100).toFixed(1)}%</strong></td><td class="num mc-med-cell"><strong>${medMargin >= 0 ? "+" : ""}${medMargin}</strong></td></tr>`);
        }
        tbody.innerHTML = rows.join("");
      }
