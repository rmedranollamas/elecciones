      // 7-arc non-overlapping 350-seat hemicycle: [36, 42, 46, 50, 54, 58, 64] = 350
      const HEMI_COORDS = (function () {
        const counts = [36, 42, 46, 50, 54, 58, 64];
        const radii = [142, 166, 190, 214, 238, 262, 286];
        const cx = 380, cy = 368;
        const pts = [];
        for (let row = 0; row < counts.length; row++) {
          const n = counts[row];
          const r = radii[row];
          for (let i = 0; i < n; i++) {
            const theta = n > 1 ? Math.PI - (Math.PI * i) / (n - 1) : Math.PI / 2;
            pts.push({
              x: cx + r * Math.cos(theta),
              y: cy - r * Math.sin(theta),
              theta,
              row,
            });
          }
        }
        pts.sort((a, b) => b.theta - a.theta || a.row - b.row);
        return pts;
      })();

      function renderHemicycleAndNational() {
        const solvedState = solveModeAndSwings();
        const cf = solvedState.isModified;
        const noticeEl = document.getElementById("mode-notice");
        const noticeText = document.getElementById("mode-notice-text");
        if (noticeEl && noticeText) {
          if (cf) {
            const swingTxt = solvedState.movedCount > 0 ? ` + ${solvedState.movedCount} ajustes IPF` : "";
            const stage2Note = solvedState.isExactStage2 && solvedState.movedCount === 0
              ? "usando la matriz provincial Stage 2 exacta precalculada y D'Hondt sobre las 52 circunscripciones"
              : "recalculados con IPF provincial enmascarado (20 iters.) y D'Hondt sobre las 52 circunscripciones";
            noticeText.innerHTML =
              `<strong>Vista contrafactual activa</strong> (${esc(STATE.engine.toUpperCase())}, ${STATE.cis === "with" ? "Con CIS" : "Sin CIS"}${esc(swingTxt)}): escaños ${stage2Note}.`;
            noticeEl.classList.add("visible");
          } else {
            noticeEl.classList.remove("visible");
          }
        }

        const seatsMap = DATA.national.seats;
        const vsMap = DATA.national.vote_shares;
        let displayRows = [];
        let tierSums = { seg: 0, prob: 0, jue: 0 };

        if (!cf) {
          for (const pid of DATA.party_order) {
            const sObj = seatsMap[pid];
            const vs = vsMap[pid];
            if (!sObj || (sObj.p95 === 0 && vs.mean < 0.004)) continue;
            tierSums.seg += Number(sObj.seguros || 0);
            tierSums.prob += Number(sObj.probables || 0);
            tierSums.jue += Number(sObj.en_juego || 0);
            displayRows.push({
              pid,
              vsMean: Number(vs.mean || 0),
              vsP10: Number(vs.p10 || 0),
              vsP90: Number(vs.p90 || 0),
              sMean: Number(sObj.mean || 0),
              sMed: Number(sObj.median || 0),
              sP10: Number(sObj.p10 || 0),
              sP90: Number(sObj.p90 || 0),
              seg: Number(sObj.seguros || 0),
              prob: Number(sObj.probables || 0),
              jue: Number(sObj.en_juego || 0),
            });
          }
          document.getElementById("nat-table-subtitle").textContent =
            `Monte Carlo ${fmtInt(DATA.metadata.n_sims)} tiradas · ${DATA.metadata.engine}`;
        } else {
          for (const pid of DATA.party_order) {
            const sh = Number(solvedState.natShares[pid] || 0);
            const sc = Number(solvedState.natSeats[pid] || 0);
            if (sc === 0 && sh < 0.004) continue;
            tierSums.seg += sc;
            displayRows.push({
              pid,
              vsMean: sh,
              vsP10: sh,
              vsP90: sh,
              sMean: sc,
              sMed: sc,
              sP10: sc,
              sP90: sc,
              seg: sc,
              prob: 0,
              jue: 0,
            });
          }
          displayRows.sort((a, b) => b.sMean - a.sMean || b.vsMean - a.vsMean);
          document.getElementById("nat-table-subtitle").textContent =
            `Reparto D'Hondt determinista (${STATE.engine}, ${STATE.cis === "with" ? "con CIS" : "sin CIS"}${solvedState.movedCount > 0 ? ", +What-If" : ""})`;
        }

        document.getElementById("t-seg").textContent = tierSums.seg;
        document.getElementById("t-prob").textContent = tierSums.prob;
        document.getElementById("t-juego").textContent = tierSums.jue;

        const baseRes = (DATA.national && DATA.national.baseline_results) || {};
        const baseSeatsMap = baseRes.national_seats || {};
        const hasBaseSeats = Object.keys(baseSeatsMap).length > 0;
        const deltaHdr = document.getElementById("nat-delta-hdr");
        if (deltaHdr && baseRes.election_id) {
          deltaHdr.textContent = baseRes.election_id === "2026-11" ? "vs 29-N" : "vs 23-J";
        }
        const tbody = document.querySelector("#national-table tbody");
        const maxVs = Math.max(0.35, ...displayRows.map(r => r.vsP90));
        tbody.innerHTML = displayRows.map(r => {
          const col = pColor(r.pid);
          const lPct = Math.min(100, (r.vsP10 / maxVs) * 100);
          const wPct = Math.max(3, Math.min(100 - lPct, ((r.vsP90 - r.vsP10) / maxVs) * 100));
          const mPct = Math.min(98, (r.vsMean / maxVs) * 100);
          let deltaHtml = "—";
          if (hasBaseSeats) {
            const baseS = Number(baseSeatsMap[r.pid] || 0);
            const curS = cf ? r.sMed : r.sMean;
            const diffS = curS - baseS;
            const dCol = diffS >= 0.45 ? "#15803d" : diffS <= -0.45 ? "#b91c1c" : "#57534e";
            const dStr = Math.abs(diffS) < 0.05 ? "=" : (diffS > 0 ? `+${cf ? Math.round(diffS) : fmtNum(diffS, 1)}` : (cf ? String(Math.round(diffS)) : fmtNum(diffS, 1)));
            deltaHtml = `<span style="color:${dCol};font-weight:${Math.abs(diffS) >= 0.45 ? 700 : 500};" title="Base: ${baseS} escaños">${dStr}</span>`;
          }
          return `
            <tr>
              <td><span class="party-chip"><span class="dot" style="background:${col}"></span>${esc(pShort(r.pid))}</span></td>
              <td class="num">
                <strong>${fmtPct(r.vsMean, 1)}</strong>
                <span class="vote-range-sub">(${fmtPct(r.vsP10, 1)}–${fmtPct(r.vsP90, 1)})</span>
                <span class="range-track" title="80%: ${fmtPct(r.vsP10, 1)} – ${fmtPct(r.vsP90, 1)}">
                  <span class="range-band" style="left:${lPct}%;width:${wPct}%;background:${col}"></span>
                  <span class="range-mid" style="left:${mPct}%;background:${col}"></span>
                </span>
              </td>
              <td class="num"><strong>${cf ? r.sMed : fmtNum(r.sMean, 1)}</strong></td>
              <td class="num">${deltaHtml}</td>
              <td class="num">${r.sP10 === r.sP90 ? r.sMed : `${r.sP10}–${r.sP90}`}</td>
              <td class="num">${r.seg}</td>
              <td class="num">${cf ? "—" : r.prob}</td>
              <td class="num">${cf ? "—" : r.jue}</td>
            </tr>
          `;
        }).join("");

        const strip = document.getElementById("cis-diff-strip");
        const wCis = (CIS_SENS.with_cis || {}).mean_shares || {};
        const woCis = (CIS_SENS.without_cis || {}).mean_shares || {};
        const keyP = ["PP", "PSOE", "VOX", "FA", "PODEMOS", "SALF"];
        const wPctCis = CIS_SENS.cis_weight_pct !== undefined ? Number(CIS_SENS.cis_weight_pct) : null;
        const heCis = CIS_SENS.cis_house_effect_pp || {};
        let heNote = "";
        if (wPctCis !== null || Object.keys(heCis).length > 0) {
          const wTxt = wPctCis !== null ? `Peso efectivo CIS en Etapa 1: <strong>${wPctCis.toFixed(2)}%</strong>` : "";
          const heTxt = ["PP", "PSOE", "VOX"].filter(p => p in heCis).map(p => `${esc(pShort(p))} ${heCis[p] >= 0 ? "+" : ""}${Number(heCis[p]).toFixed(2)} pp`).join(", ");
          const stage2CisNote = DATA.metadata && DATA.metadata.tracker_mode
            ? " (en Etapa 2 se parte directamente de los resultados provinciales del 29-N)."
            : (DATA.metadata.as_of_date ? " (el barómetro #3584 aporta principalmente estructura geográfica en Etapa 2)." : "");
          heNote = `<div class="muted" style="margin-top:5px;font-size:11px;">${wTxt}${wTxt && heTxt ? " · " : ""}${heTxt ? `Sesgo de casa Jackman descontado al CIS: ${heTxt}` : ""}${stage2CisNote}</div>`;
        }
        const cisChipsHtml = keyP.filter(p => p in wCis && p in woCis).map(p => {
          const diff = (wCis[p] - woCis[p]) * 100;
          const sign = diff >= 0 ? "+" : "";
          return `<span class="cis-chip">${esc(pShort(p))}: <strong class="tabular">${sign}${diff.toFixed(2)} pp</strong></span>`;
        }).join(" ");
        strip.innerHTML = `<div><strong>Impacto CIS en Etapa 1 (Con CIS vs Sin CIS):</strong></div><div class="cis-chips">${cisChipsHtml}</div>${heNote}`;

        const heroEl = document.getElementById("hero-kpis");
        if (heroEl) {
          const byId = Object.fromEntries(displayRows.map(r => [r.pid, r]));
          const ppR = byId.PP || { sMed: 0, sMean: 0, vsMean: 0, sP10: 0, sP90: 0 };
          const psR = byId.PSOE || { sMed: 0, sMean: 0, vsMean: 0, sP10: 0, sP90: 0 };
          const vxR = byId.VOX || { sMed: 0, sMean: 0, vsMean: 0, sP10: 0, sP90: 0 };
          const upnR = byId.UPN_PP || { sMed: 0 };
          const rightMed = (ppR.sMed || 0) + (vxR.sMed || 0) + (upnR.sMed || 0);
          const ppVxProb = ((((DATA.investiture || {}).first_ballot || {}).pp_vox || {}).prob || 0) * 100;
          const deadProb = ((DATA.investiture || {}).deadlock_prob || 0) * 100;
          const cards = [
            [
              cf ? "PP (Contrafactual)" : "PP (Mediana simulada)",
              `${ppR.sMed} escaños`,
              `${fmtPct(ppR.vsMean, 1)} voto · ${cf ? "D'Hondt determinista" : `Media ${fmtNum(ppR.sMean, 1)} · 80%: ${ppR.sP10}–${ppR.sP90}`}`,
              pColor("PP"),
            ],
            [
              cf ? "PSOE (Contrafactual)" : "PSOE (Mediana simulada)",
              `${psR.sMed} escaños`,
              `${fmtPct(psR.vsMean, 1)} voto · ${cf ? "D'Hondt determinista" : `Media ${fmtNum(psR.sMean, 1)} · 80%: ${psR.sP10}–${psR.sP90}`}`,
              pColor("PSOE"),
            ],
            [
              cf ? "Vox (Contrafactual)" : "Vox (Mediana simulada)",
              `${vxR.sMed} escaños`,
              `${fmtPct(vxR.vsMean, 1)} voto · ${cf ? "D'Hondt determinista" : `Media ${fmtNum(vxR.sMean, 1)} · 80%: ${vxR.sP10}–${vxR.sP90}`}`,
              pColor("VOX"),
            ],
            [
              cf ? "PP + UPN + Vox (Contrafactual)" : "PP + Vox (≥ 176) · Bloqueo Art. 99.5",
              cf ? `${rightMed} escaños` : `${ppVxProb.toFixed(1)}%`,
              cf
                ? (rightMed >= 176 ? "Alcanza mayoría absoluta (≥176)" : `A ${176 - rightMed} escaños de mayoría`)
                : `Bloqueo institucional: ${deadProb.toFixed(1)}%`,
              null,
            ],
          ];
          heroEl.innerHTML = cards.map(([lbl, val, sub, dotCol]) => `
            <div class="kpi-card">
              <div class="kpi-label">${dotCol ? `<span class="dot" style="background:${dotCol};"></span>` : ""}${esc(lbl)}</div>
              <div class="kpi-val tabular">${esc(val)}</div>
              <div class="kpi-sub tabular">${esc(sub)}</div>
            </div>
          `).join("");
        }

        drawHemicycleFromRows(displayRows, cf);
      }

      function drawHemicycleFromRows(rows, isDeterministic) {
        const svg = document.getElementById("hemicycle-svg");
        const hemiCounts = hamiltonSeats350(rows.map(r => [r.pid, r.sMean]));
        const orderedParties = [...HEMICYCLE_ORDER];
        rows.forEach(r => { if (!orderedParties.includes(r.pid)) orderedParties.push(r.pid); });

        const rowLookup = {};
        rows.forEach(r => { rowLookup[r.pid] = r; });

        const seatTokens = [];
        for (const pid of orderedParties) {
          const n = hemiCounts[pid] || 0;
          if (n <= 0) continue;
          const info = rowLookup[pid] || { seg: n, prob: 0, jue: 0 };
          const col = pColor(pid);
          if (isDeterministic) {
            for (let i = 0; i < n; i++) seatTokens.push({ pid, col, tier: "Simulado", idx: i + 1, tot: n });
          } else {
            const nSeg = Math.min(n, info.seg || 0);
            const nProb = Math.min(n - nSeg, info.prob || 0);
            const isRight = RIGHT_PARTIES.has(pid);
            const arr = [];
            for (let i = 0; i < n; i++) {
              let tier = "En juego";
              if (i < nSeg) tier = "Seguro";
              else if (i < nSeg + nProb) tier = "Probable";
              arr.push({ pid, col, tier, idx: i + 1, tot: n });
            }
            if (isRight) arr.reverse();
            seatTokens.push(...arr);
          }
        }

        let html = `<line x1="380" y1="54" x2="380" y2="375" stroke="#1c1917" stroke-width="1.5" stroke-dasharray="4 4" opacity="0.55" />`;
        html += `<text x="380" y="44" text-anchor="middle" font-size="11" font-weight="700" fill="#57534e">176</text>`;

        for (let i = 0; i < HEMI_COORDS.length; i++) {
          const pt = HEMI_COORDS[i];
          const tok = seatTokens[i] || { pid: "OTROS", col: "#9ca3af", tier: "Seguro", idx: 1, tot: 1 };
          let fillOp = "0.96";
          let stroke = "none";
          let sw = "0";
          if (tok.tier === "Probable") {
            fillOp = "0.62";
            stroke = tok.col;
            sw = "1.1";
          } else if (tok.tier === "En juego") {
            fillOp = "0.22";
            stroke = tok.col;
            sw = "1.6";
          }
          html += `<circle class="seat-dot" data-pid="${esc(tok.pid)}" data-tier="${esc(tok.tier)}" data-idx="${tok.idx}" data-tot="${tok.tot}" cx="${pt.x.toFixed(1)}" cy="${pt.y.toFixed(1)}" r="5.4" fill="${tok.col}" fill-opacity="${fillOp}" stroke="${stroke}" stroke-width="${sw}" />`;
        }

        const totalShown = seatTokens.length;
        const chamberLbl = (DATA.metadata && DATA.metadata.tracker_mode) ? "escaños · Congreso (Hoy)" : "escaños · Congreso 29-N";
        html += `<text x="380" y="340" text-anchor="middle" font-family="Georgia,serif" font-size="30" font-weight="700" fill="#121212">${totalShown}</text>`;
        html += `<text x="380" y="362" text-anchor="middle" font-size="12" fill="#57534e">${chamberLbl}</text>`;
        svg.innerHTML = html;

        svg.querySelectorAll(".seat-dot").forEach(el => {
          el.addEventListener("mouseenter", evt => {
            const pid = el.getAttribute("data-pid");
            const tier = el.getAttribute("data-tier");
            const idx = Number(el.getAttribute("data-idx") || 0);
            const tot = Number(el.getAttribute("data-tot") || 0);
            showTip(evt, `<strong>${esc(pShort(pid))}</strong> (${esc(pMeta(pid).name)})<br>Escaño ${idx} de ${tot} · Nivel: <strong>${esc(tier)}</strong>`);
          });
          el.addEventListener("mouseleave", hideTip);
        });

        const bar = document.getElementById("majority-bar");
        bar.innerHTML = orderedParties.map(pid => {
          const n = hemiCounts[pid] || 0;
          if (!n) return "";
          const w = (n / 350) * 100;
          return `<div style="width:${w.toFixed(2)}%;background:${pColor(pid)};height:100%;" title="${esc(pShort(pid))}: ${n}"></div>`;
        }).join("");
      }
