      // 100-Day Trend Chart, Pollster Scorecard & LOOCV Backtest Diagnostics
      const ES_MONTHS_SHORT = ["", "ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"];

      function fmtShortEsDate(isoStr) {
        const parts = String(isoStr || "").split("-");
        if (parts.length !== 3) return String(isoStr || "");
        const m = Number(parts[1]), d = Number(parts[2]);
        return `${d} ${ES_MONTHS_SHORT[m] || parts[1]}`;
      }

      function renderTrendToggles() {
        const parties = Object.keys((DATA.trend_series && DATA.trend_series.parties) || {});
        const wrap = document.getElementById("trend-toggles");
        if (!wrap) return;
        wrap.innerHTML = parties.map(pid => `
          <button type="button" class="party-toggle ${STATE.hiddenTrendParties.has(pid) ? "off" : ""}" data-pid="${esc(pid)}" aria-pressed="${STATE.hiddenTrendParties.has(pid) ? "false" : "true"}">
            <span class="dot" style="background:${pColor(pid)}"></span>${esc(pShort(pid))}
          </button>
        `).join("");
        wrap.querySelectorAll(".party-toggle").forEach(btn => {
          btn.addEventListener("click", () => {
            const pid = btn.getAttribute("data-pid");
            if (STATE.hiddenTrendParties.has(pid)) STATE.hiddenTrendParties.delete(pid);
            else STATE.hiddenTrendParties.add(pid);
            renderTrendToggles();
            renderTrendChart();
          });
        });
      }

      function renderTrendChart() {
        const ts = DATA.trend_series || {};
        const dates = ts.dates || [], partyData = ts.parties || {}, polls = ts.polls || [];
        const svg = document.getElementById("trend-svg");
        if (!svg) return;
        const isCompact = (typeof window !== "undefined" && Number(window.innerWidth || 1280) <= 620);
        const W = isCompact ? 540 : 920, H = isCompact ? 300 : 330;
        const padL = isCompact ? 42 : 46, padR = isCompact ? 16 : 24, padT = 18, padB = 34;
        const axisFont = isCompact ? 14 : 11;
        if (typeof svg.setAttribute === "function") svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
        if (!dates.length) {
          svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="#5f5a55">Sin serie histórica suficiente</text>`;
          return;
        }
        const plotW = W - padL - padR, plotH = H - padT - padB;
        const parseD = dStr => new Date(dStr + "T12:00:00Z").getTime();
        const tMin = parseD(dates[0]), tMax = parseD(dates[dates.length - 1]), tSpan = Math.max(86400000, tMax - tMin);
        let yMax = 0.36;
        for (const [pid, ser] of Object.entries(partyData)) {
          if (STATE.hiddenTrendParties.has(pid)) continue;
          (ser.p90 || ser.mean || []).forEach(v => { if (v + 0.03 > yMax) yMax = Math.min(0.55, v + 0.03); });
        }
        const xPos = t => padL + ((t - tMin) / tSpan) * plotW;
        const yPos = v => padT + plotH * (1 - Math.max(0, Math.min(yMax, v)) / yMax);

        let html = "";
        for (let tick = 0; tick <= Math.floor(yMax * 100); tick += 5) {
          if (tick % 10 !== 0 && yMax > 0.32) continue;
          const y = yPos(tick / 100);
          html += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#e7e3da" stroke-width="1" />`;
          html += `<text x="${padL - 7}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="${axisFont}" fill="#5f5a55">${tick}%</text>`;
        }
        const tickIdxs = isCompact
          ? [0, Math.floor(dates.length / 2), dates.length - 1]
          : [0, Math.floor(dates.length / 3), Math.floor((2 * dates.length) / 3), dates.length - 1];
        const uniqueTicks = [...new Set(tickIdxs)];
        uniqueTicks.forEach((i, pos) => {
          const x = xPos(parseD(dates[i]));
          const anchor = pos === 0 ? "start" : pos === uniqueTicks.length - 1 ? "end" : "middle";
          html += `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${H - padB}" stroke="#f3f0e8" stroke-width="1" />`;
          html += `<text x="${x.toFixed(1)}" y="${H - 10}" text-anchor="${anchor}" font-size="${axisFont}" fill="#5f5a55">${esc(isCompact ? fmtShortEsDate(dates[i]) : dates[i])}</text>`;
        });

        for (const [pid, ser] of Object.entries(partyData)) {
          if (STATE.hiddenTrendParties.has(pid)) continue;
          const col = pColor(pid), mean = ser.mean || [], p10 = ser.p10 || mean, p90 = ser.p90 || mean;
          if (mean.length !== dates.length) continue;
          const topPts = dates.map((d, i) => `${xPos(parseD(d)).toFixed(1)},${yPos(p90[i]).toFixed(1)}`);
          const botPts = dates.map((d, i) => `${xPos(parseD(d)).toFixed(1)},${yPos(p10[i]).toFixed(1)}`).reverse();
          html += `<polygon points="${topPts.concat(botPts).join(" ")}" fill="${col}" fill-opacity="0.12" />`;
          const lineD = dates.map((d, i) => `${i === 0 ? "M" : "L"}${xPos(parseD(d)).toFixed(1)},${yPos(mean[i]).toFixed(1)}`).join(" ");
          html += `<path d="${lineD}" fill="none" stroke="${col}" stroke-width="${isCompact ? 2.6 : 2.4}" stroke-linejoin="round" stroke-linecap="round" />`;
          html += `<circle cx="${xPos(parseD(dates[dates.length - 1])).toFixed(1)}" cy="${yPos(mean[mean.length - 1]).toFixed(1)}" r="3.6" fill="${col}" />`;
        }

        for (const p of polls) {
          const px = xPos(parseD(p.date));
          if (px < padL || px > W - padR) continue;
          for (const [pid, val] of Object.entries(p.shares || {})) {
            if (STATE.hiddenTrendParties.has(pid) || !(pid in partyData)) continue;
            const py = yPos(val), col = pColor(pid);
            if (p.is_cis) {
              html += `<polygon class="poll-pt" data-date="${esc(p.date)}" data-pollster="${esc(p.pollster)}" data-pid="${esc(pid)}" data-val="${Number(val || 0)}" data-cis="1" points="${px.toFixed(1)},${(py - 4.2).toFixed(1)} ${(px + 4.2).toFixed(1)},${py.toFixed(1)} ${px.toFixed(1)},${(py + 4.2).toFixed(1)} ${(px - 4.2).toFixed(1)},${py.toFixed(1)}" fill="${col}" stroke="#111" stroke-width="0.9" fill-opacity="0.9" />`;
            } else {
              html += `<circle class="poll-pt" data-date="${esc(p.date)}" data-pollster="${esc(p.pollster)}" data-pid="${esc(pid)}" data-val="${Number(val || 0)}" data-cis="0" cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${isCompact ? 2.9 : 2.7}" fill="${col}" fill-opacity="0.58" />`;
            }
          }
        }

        svg.innerHTML = html;
        svg.querySelectorAll(".poll-pt").forEach(pt => {
          const onShow = evt => {
            const dStr = pt.getAttribute("data-date"), pol = pt.getAttribute("data-pollster"), pid = pt.getAttribute("data-pid"), val = Number(pt.getAttribute("data-val"));
            const cisTag = pt.getAttribute("data-cis") === "1" ? " · <em>CIS</em>" : "";
            showTip(evt, `<strong>${esc(pol)}</strong> (${esc(dStr)}${cisTag})<br>${esc(pShort(pid))}: <strong>${fmtPct(val, 1)}</strong>`);
          };
          pt.addEventListener("mouseenter", onShow);
          pt.addEventListener("click", onShow);
          pt.addEventListener("mouseleave", hideTip);
        });
      }

      function renderPollsterTable() {
        const tbody = document.querySelector("#pollster-table tbody");
        if (!tbody) return;
        const q = STATE.pollsterFilter.trim().toLowerCase(), key = STATE.pollsterSortKey, asc = STATE.pollsterSortAsc;
        const list = (DATA.pollster_scorecard || []).filter(r => !q || String(r.pollster).toLowerCase().includes(q));
        list.sort((a, b) => {
          const va = a[key], vb = b[key];
          if (typeof va === "string" || typeof vb === "string") return asc ? String(va).localeCompare(String(vb)) : String(vb).localeCompare(String(va));
          return asc ? Number(va) - Number(vb) : Number(vb) - Number(va);
        });
        const fmtHouse = v => {
          const x = Number(v || 0);
          const col = x > 0.35 ? "#15803d" : x < -0.35 ? "#b91c1c" : "#57534e";
          return `<span style="color:${col};font-weight:${Math.abs(x) > 0.35 ? 700 : 400};">${x >= 0 ? "+" : ""}${x.toFixed(2)}</span>`;
        };
        tbody.innerHTML = list.map(r => {
          const safeGrade = ["A", "B", "C"].includes(r.grade) ? r.grade : "C";
          return `
          <tr>
            <td><strong>${esc(r.pollster)}</strong></td>
            <td><span class="grade-pill grade-${safeGrade}">${esc(safeGrade)}</span></td>
            <td class="num">${Number(r.n_elections || 0)}</td>
            <td class="num">${Number(r.n_polls_2026 || 0)}</td>
            <td class="num"><strong>${Number(r.shrunk_mae).toFixed(2)}</strong></td>
            <td class="num">${Number(r.herding_ratio).toFixed(2)}</td>
            <td class="num">${fmtHouse(r.delta_PP)}</td>
            <td class="num">${fmtHouse(r.delta_PSOE)}</td>
            <td class="num">${fmtHouse(r.delta_VOX)}</td>
            <td class="num">${fmtHouse(r.delta_FA)}</td>
            <td class="num">${fmtHouse(r.delta_PODEMOS)}</td>
          </tr>
        `;
        }).join("");
      }

      function renderBacktest() {
        const bt = DATA.backtest;
        if (!bt) return;
        const srcModels = STATE.btHorizon === "global" ? bt.models : ((bt.horizons || {})[STATE.btHorizon] || bt.models);
        const labels = { kernel: "Stage 1A Kernel", state_space: "Stage 1B Espacio-Estado", ensemble: "Ensemble Calibrado" };

        const modelsTbody = document.querySelector("#bt-models-table tbody");
        if (modelsTbody) {
          modelsTbody.innerHTML = ["ensemble", "state_space", "kernel"]
            .filter(k => k in srcModels)
            .map(k => {
              const m = srcModels[k];
              const c80pv = m.coverage_80_provincial_votes !== undefined ? m.coverage_80_provincial_votes : m.coverage_80_provincial_seats;
              const c95pv = m.coverage_95_provincial_votes !== undefined ? m.coverage_95_provincial_votes : m.coverage_95_provincial_seats;
              const c80nv = m.coverage_80_national_votes !== undefined ? m.coverage_80_national_votes : m.coverage_80_national_seats;
              const c95nv = m.coverage_95_national_votes !== undefined ? m.coverage_95_national_votes : m.coverage_95_national_seats;
              return `
                <tr style="${k === "ensemble" ? "background:#f8f6f0;font-weight:600;" : ""}">
                  <td><strong>${esc(labels[k] || k)}</strong></td>
                  <td class="num">${Number(m.vote_mae_provincial || 0).toFixed(2)} / ${Number(m.vote_mae_national).toFixed(2)} pp</td>
                  <td class="num">${Number(m.seat_mae_provincial).toFixed(2)} / ${Number(m.seat_mae_national).toFixed(1)}</td>
                  <td class="num">${Number(m.brier_score).toFixed(4)} / ${Number(m.log_score).toFixed(3)}</td>
                  <td class="num">${(Number(c80pv) * 100).toFixed(1)}% / ${(Number(c95pv) * 100).toFixed(1)}%</td>
                  <td class="num">${(Number(c80nv) * 100).toFixed(1)}% / ${(Number(c95nv) * 100).toFixed(1)}%</td>
                  <td class="num">${(Number(m.coverage_80_national_seats) * 100).toFixed(1)}% / ${(Number(m.coverage_95_national_seats) * 100).toFixed(1)}%</td>
                </tr>
              `;
            }).join("");
        }

        const cp = bt.calibrated_parameters || {}, cov = cp.covariance || {};
        const paramsEl = document.getElementById("bt-cal-params");
        if (paramsEl) {
          paramsEl.innerHTML = `<strong>Parámetros calibrados:</strong> Pesos K/EE = <strong>${Number(cp.ensemble_weight_kernel || 0)} / ${Number(cp.ensemble_weight_state_space || 0)}</strong> · Student-t df = <strong>${Number(cov.student_t_df || 0)}</strong> · &sigma;<sub>nac</sub> = <strong>${Number(cov.nat_scale || 0)}</strong> · &sigma;<sub>CCAA</sub> = <strong>${Number(cov.ccaa_scale || 0)}</strong> · &sigma;<sub>prov</sub> = <strong>${Number(cov.prov_scale || 0)}</strong>`;
        }

        const tiersEl = document.getElementById("bt-tiers-bars");
        if (tiersEl) {
          const tierInfo = [
            ["seguro", "Seguro (≥99%)", "#15803d"], ["probable", "Probable (75–99%)", "#0284c7"],
            ["en_juego", "En juego (25–75%)", "#d97706"], ["remoto", "Remoto (5–25%)", "#64748b"],
          ];
          tiersEl.innerHTML = tierInfo.map(([k, lbl, col]) => {
            const tb = (bt.tier_calibration || {})[k] || { hits: 0, total: 0, hit_rate: 0 };
            const pct = Number(tb.hit_rate || 0) * 100;
            return `<div style="margin-bottom:8px;"><div style="display:flex;justify-content:space-between;font-size:12px;"><span><strong>${esc(lbl)}</strong></span><span class="tabular"><strong>${pct.toFixed(1)}%</strong> empírico (${Number(tb.hits || 0)} / ${Number(tb.total || 0)})</span></div><div style="height:10px;background:#ece8df;border-radius:999px;overflow:hidden;margin-top:3px;"><div style="width:${pct.toFixed(1)}%;height:100%;background:${safeHex(col)};border-radius:999px;"></div></div></div>`;
          }).join("");
        }

        const elecTbody = document.querySelector("#bt-elections-table tbody");
        if (elecTbody) {
          elecTbody.innerHTML = Object.entries(bt.per_election || {}).map(([eid, m]) => {
            const c80pv = m.coverage_80_provincial_votes !== undefined ? m.coverage_80_provincial_votes : m.coverage_80_provincial_seats;
            const c95pv = m.coverage_95_provincial_votes !== undefined ? m.coverage_95_provincial_votes : m.coverage_95_provincial_seats;
            const c80ns = m.coverage_80_national_seats !== undefined ? m.coverage_80_national_seats : m.coverage_80_provincial_seats;
            const c95ns = m.coverage_95_national_seats !== undefined ? m.coverage_95_national_seats : m.coverage_95_provincial_seats;
            return `
              <tr>
                <td><strong>${esc(eid)}</strong></td>
                <td class="num">${Number(m.vote_mae_provincial || 0).toFixed(2)} / ${Number(m.vote_mae_national).toFixed(2)} pp</td>
                <td class="num">${Number(m.seat_mae_provincial).toFixed(2)} / ${Number(m.seat_mae_national).toFixed(1)}</td>
                <td class="num">${Number(m.brier_score).toFixed(4)}</td>
                <td class="num">${(Number(c80pv) * 100).toFixed(1)}% / ${(Number(c95pv) * 100).toFixed(1)}%</td>
                <td class="num">${(Number(c80ns) * 100).toFixed(1)}% / ${(Number(c95ns) * 100).toFixed(1)}%</td>
              </tr>
            `;
          }).join("");
        }
      }
