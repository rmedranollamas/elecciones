      // 52-Province Cartogram, Battlegrounds & Client D'Hondt Inspector
      function computeBaselineDistrictQuotients(con) {
        if (con.dhondt_quotients && Object.keys(con.dhondt_quotients).length > 0) {
          return con.dhondt_quotients;
        }
        const isCity = con.cpro === "51" || con.cpro === "52";
        const w = Number(con.validos_prior || 100000);
        const seatVotes = {};
        let effBlank = Number(con.blank_share || 0) * w;
        for (const [p, s] of Object.entries(con.final_shares || {})) {
          const sv = Number(s || 0) * w;
          if (sv <= 0) continue;
          if (p === "OTROS") effBlank += sv;
          else seatVotes[p] = sv;
        }
        return allocateDistrictDhondtDetailed(con.seats_2026, seatVotes, effBlank, isCity).quotients;
      }

      function getDistrictEnJuegoCount(con) {
        if (typeof con.en_juego_count === "number") return Number(con.en_juego_count);
        if (Array.isArray(con.seat_slots)) {
          return con.seat_slots.filter(s => s.tier === "en_juego").length;
        }
        return Object.values(con.party_projections || {}).reduce((acc, pr) => acc + Number(pr.en_juego || 0), 0);
      }

      function getActiveDistrictState() {
        const solvedState = solveModeAndSwings();
        if (!solvedState.isModified) {
          return {
            isModified: false,
            constituencies: DATA.constituencies,
            byCpro: Object.fromEntries(DATA.constituencies.map(c => [c.cpro, c])),
            battlegrounds: DATA.battlegrounds || [],
          };
        }

        const baseByCpro = Object.fromEntries(DATA.constituencies.map(c => [c.cpro, c]));
        const synthConsts = [];
        const synthBgs = [];
        for (const dr of solvedState.distResults) {
          const baseCon = baseByCpro[dr.cpro];
          if (!baseCon) continue;
          const pp = {};
          const keys = new Set([
            ...Object.keys(baseCon.party_projections || {}),
            ...Object.keys(dr.shares || {}).filter(p => p !== "OTROS"),
          ]);
          for (const pid of keys) {
            const sh = Number((dr.shares || {})[pid] || 0);
            if (sh <= 0) continue;
            const sc = Number((dr.seats || {})[pid] || 0);
            pp[pid] = {
              vote_share_mean: sh, vote_share_p10: sh, vote_share_p90: sh,
              seats_mean: sc, seats_median: sc, seats_p10: sc, seats_p90: sc,
              seguros: sc, probables: 0, en_juego: 0,
            };
          }
          synthConsts.push({
            cpro: baseCon.cpro, name: baseCon.name, codauto: baseCon.codauto,
            seats_2026: baseCon.seats_2026, turnout_mean: baseCon.turnout_mean,
            blank_share: dr.blank_share !== undefined ? dr.blank_share : baseCon.blank_share,
            validos_prior: baseCon.validos_prior,
            final_shares: dr.shares, party_projections: pp, en_juego_count: 0,
            dhondt_quotients: dr.quotients || {}, last_seat_battle: dr.lastSeatBattle,
          });
          const lsb = dr.lastSeatBattle;
          if (lsb && lsb.runners_up && lsb.runners_up.length > 0) {
            synthBgs.push({
              cpro: baseCon.cpro, name: baseCon.name, seats_2026: baseCon.seats_2026,
              holder: lsb.holder, challenger: lsb.runners_up[0].party,
              vote_gap_pp: lsb.runners_up[0].vote_gap_pp, vote_gap_abs: lsb.runners_up[0].vote_gap_abs,
            });
          }
        }
        synthBgs.sort((a, b) => (a.vote_gap_pp - b.vote_gap_pp) || a.cpro.localeCompare(b.cpro));
        return {
          isModified: true,
          constituencies: synthConsts,
          byCpro: Object.fromEntries(synthConsts.map(c => [c.cpro, c])),
          battlegrounds: synthBgs,
        };
      }

      function renderCartogram() {
        const grid = document.getElementById("cartogram-grid");
        if (!grid) return;
        grid.innerHTML = "";
        const activeState = getActiveDistrictState();
        const sorted = [...activeState.constituencies].sort((a, b) => a.cpro.localeCompare(b.cpro));

        for (const con of sorted) {
          const meta = CONST_META[con.cpro] || { cartogram_row: 0, cartogram_col: 0, short_name: con.name };
          const div = document.createElement("div");
          div.className = "tile" + (con.cpro === STATE.selectedCpro ? " selected" : "");
          div.setAttribute("role", "button");
          div.setAttribute("tabindex", "0");
          div.setAttribute("aria-pressed", con.cpro === STATE.selectedCpro ? "true" : "false");
          div.style.gridRow = String(Number(meta.cartogram_row) + 1);
          div.style.gridColumn = String(Number(meta.cartogram_col) + 1);

          const topParty = Object.entries(con.party_projections || {})
            .filter(([pid]) => pid !== "OTROS")
            .sort((a, b) => b[1].seats_mean - a[1].seats_mean || b[1].vote_share_mean - a[1].vote_share_mean)[0];
          const winnerId = topParty ? topParty[0] : "PSOE";
          const gapPp = con.last_seat_battle && con.last_seat_battle.runners_up && con.last_seat_battle.runners_up[0]
            ? Number(con.last_seat_battle.runners_up[0].vote_gap_pp) : 5.0;
          const enJuego = getDistrictEnJuegoCount(con);

          let bg = pColor(winnerId);
          let ink = contrastInk(bg);
          let tagText = pShort(winnerId);

          if (STATE.mapMode === "margin") {
            const heat = Math.max(0, Math.min(1, 1 - gapPp / 3.5));
            bg = gapPp < 0.8 ? "#b91c1c" : gapPp < 2.0 ? "#ea580c" : gapPp < 3.5 ? "#f59e0b" : "#cbd5e1";
            ink = contrastInk(bg);
            tagText = `${gapPp.toFixed(1)}%`;
            div.style.opacity = String(0.7 + 0.3 * heat);
          } else if (STATE.mapMode === "en_juego") {
            bg = enJuego >= 3 ? "#7c2d12" : enJuego === 2 ? "#c2410c" : enJuego === 1 ? "#f97316" : "#e2e8f0";
            ink = contrastInk(bg);
            tagText = activeState.isModified ? "det." : `${enJuego} jg`;
          }

          div.style.background = bg;
          div.style.color = ink;
          div.innerHTML = `
            <div class="tile-name">${esc(meta.short_name || con.name)}</div>
            <div class="tile-bottom">
              <span class="tile-seats">${Number(con.seats_2026 || 0)}</span>
              <span class="tile-tag">${esc(tagText)}</span>
            </div>
          `;
          const selectDist = () => {
            STATE.selectedCpro = con.cpro;
            renderCartogram();
            renderDistrictInspector();
          };
          div.addEventListener("click", selectDist);
          div.addEventListener("keydown", evt => {
            if (evt.key === "Enter" || evt.key === " ") {
              evt.preventDefault();
              selectDist();
            }
          });
          div.addEventListener("mouseenter", evt => {
            showTip(evt, `<strong>${esc(con.name)} (${esc(con.cpro)})</strong> · ${Number(con.seats_2026 || 0)} escaños<br>Líder: <strong>${esc(pShort(winnerId))}</strong> (${fmtPct(topParty ? topParty[1].vote_share_mean : 0, 1)})<br>Margen último escaño: ${gapPp.toFixed(2)} pp${activeState.isModified ? " · Simulado" : ` · ${Number(enJuego || 0)} en juego`}`);
          });
          div.addEventListener("mouseleave", hideTip);
          grid.appendChild(div);
        }
      }

      function renderBattlegrounds() {
        const tbody = document.querySelector("#battlegrounds-table tbody");
        if (!tbody) return;
        const activeState = getActiveDistrictState();
        const rows = (activeState.battlegrounds || []).slice(0, 8);
        tbody.innerHTML = rows.map(b => `
          <tr class="clickable" data-cpro="${esc(b.cpro)}" tabindex="0" role="button">
            <td><strong>${esc(b.name)}</strong></td>
            <td class="num">${Number(b.seats_2026 || 0)}</td>
            <td><span class="party-chip"><span class="dot" style="background:${pColor(b.holder)}"></span>${esc(pShort(b.holder))}</span></td>
            <td><span class="party-chip"><span class="dot" style="background:${pColor(b.challenger)}"></span>${esc(pShort(b.challenger))}</span></td>
            <td class="num"><strong>+${Number(b.vote_gap_pp).toFixed(2)}</strong></td>
            <td class="num">${fmtInt(b.vote_gap_abs)}</td>
          </tr>
        `).join("");
        tbody.querySelectorAll("tr.clickable").forEach(tr => {
          const onSel = () => {
            STATE.selectedCpro = tr.getAttribute("data-cpro");
            renderCartogram();
            renderDistrictInspector();
          };
          tr.addEventListener("click", onSel);
          tr.addEventListener("keydown", evt => {
            if (evt.key === "Enter" || evt.key === " ") { evt.preventDefault(); onSel(); }
          });
        });
      }

      function renderDistrictSelect() {
        const sel = document.getElementById("district-select");
        if (!sel) return;
        const sorted = [...(DATA.constituencies || [])].sort((a, b) => a.name.localeCompare(b.name, "es"));
        sel.innerHTML = sorted.map(c =>
          `<option value="${esc(c.cpro)}"${c.cpro === STATE.selectedCpro ? " selected" : ""}>${esc(c.name)} (${Number(c.seats_2026 || 0)} esc.)</option>`
        ).join("");
        sel.value = STATE.selectedCpro;
      }

      function renderDistrictInspector() {
        const activeState = getActiveDistrictState();
        const con = activeState.byCpro[STATE.selectedCpro] || activeState.constituencies[0];
        if (!con) return;
        const sel = document.getElementById("district-select");
        if (sel && sel.value !== con.cpro) sel.value = con.cpro;
        const det = activeState.isModified;
        const meta = CONST_META[con.cpro] || {};
        const isCity = con.cpro === "51" || con.cpro === "52";

        document.getElementById("insp-ccaa").textContent = `${meta.ccaa_name || "Comunidad Autónoma"} · CPRO ${con.cpro}${det ? " · ESCENARIO SIMULADO" : ""}`;
        document.getElementById("insp-title").textContent = `${con.name} — ${con.seats_2026} ${con.seats_2026 === 1 ? "escaño" : "escaños"}`;
        document.getElementById("insp-meta").innerHTML = `
          Participación est.: <strong>${fmtPct(con.turnout_mean, 1)}</strong> · En blanco: <strong>${fmtPct(con.blank_share, 2)}</strong><br>
          ${isCity ? "Ciudad Autónoma: 0% mayoría simple" : "Barrera legal LOREG Art. 163: <strong>3,0%</strong> s/ voto válido"}${det ? " · <em>D'Hondt determinista</em>" : ""}
        `;

        const lsb = con.last_seat_battle || { holder: "", cutoff_quotient: 0, runners_up: [] };
        const runnersHtml = (lsb.runners_up || []).map(r => `
          <span class="runner-chip">
            <span class="dot" style="background:${pColor(r.party)}"></span>
            <strong>${esc(pShort(r.party))}</strong>: +${Number(r.vote_gap_pp).toFixed(2)} pp (${fmtInt(r.vote_gap_abs)} votos)
          </span>
        `).join(" ") || "<span>Sin aspirantes próximos</span>";

        document.getElementById("insp-battle-box").innerHTML = `
          <div><strong>Último escaño (corte):</strong> <span class="party-chip"><span class="dot" style="background:${pColor(lsb.holder)}"></span>${esc(pShort(lsb.holder))}</span> · Cifra de reparto: <strong class="tabular">${fmtInt(lsb.cutoff_quotient)}</strong></div>
          <div class="runners-list"><strong>Aspirantes:</strong> ${runnersHtml}</div>
        `;

        const entries = Object.entries(con.party_projections || {}).sort(
          (a, b) => b[1].seats_mean - a[1].seats_mean || b[1].vote_share_mean - a[1].vote_share_mean
        );
        const tbody = document.querySelector("#insp-party-table tbody");
        tbody.innerHTML = entries.map(([pid, pr]) => {
          const belowBarrier = !isCity && pr.vote_share_mean < 0.03;
          const sMed = Number(pr.seats_median || 0);
          const sP10 = Number(pr.seats_p10 || 0);
          const sP90 = Number(pr.seats_p90 || 0);
          const sSeg = Number(pr.seguros || 0);
          const sProb = Number(pr.probables || 0);
          const sJue = Number(pr.en_juego || 0);
          return `
            <tr style="${belowBarrier ? "opacity:0.65;" : ""}">
              <td>
                <span class="party-chip"><span class="dot" style="background:${pColor(pid)}"></span>${esc(pShort(pid))}</span>
                ${belowBarrier ? '<span class="muted" style="font-size:10.5px;">(&lt;3%)</span>' : ""}
              </td>
              <td class="num">${det ? `<strong>${fmtPct(pr.vote_share_mean, 1)}</strong> <span class="vote-range-sub">(sim.)</span>` : `<strong>${fmtPct(pr.vote_share_mean, 1)}</strong> <span class="vote-range-sub">(${fmtPct(pr.vote_share_p10, 1)}–${fmtPct(pr.vote_share_p90, 1)})</span>`}</td>
              <td class="num"><strong>${det ? sMed : fmtNum(pr.seats_mean, 2)}</strong></td>
              <td class="num">${det ? sMed : `${sP10}–${sP90}`}</td>
              <td class="num">${det ? `${sSeg} / — / —` : `${sSeg} / ${sProb} / ${sJue}`}</td>
            </tr>
          `;
        }).join("");

        const qSource = computeBaselineDistrictQuotients(con);
        const qList = [];
        for (const [pid, vals] of Object.entries(qSource || {})) {
          (vals || []).forEach((qVal, dIdx) => {
            qList.push({ pid, div: dIdx + 1, qVal: Number(qVal) });
          });
        }
        qList.sort((a, b) => b.qVal - a.qVal || a.pid.localeCompare(b.pid));
        const topQ = qList.slice(0, Math.min(qList.length, con.seats_2026 + 4));
        const maxQ = Math.max(1, ...topQ.map(x => x.qVal));
        const qContainer = document.getElementById("insp-quotients");
        qContainer.innerHTML = topQ.map((q, rank) => {
          const won = rank < con.seats_2026;
          const pct = Math.max(2, (q.qVal / maxQ) * 100);
          return `
            <div class="q-row">
              <div style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
                <span style="color:${won ? "#111" : "#5f5a55"};font-weight:${won ? 700 : 400};">${rank + 1}. ${esc(pShort(q.pid))}/${q.div}</span>
              </div>
              <div class="q-track" title="Cociente ${fmtInt(q.qVal)} (${won ? "Conseguido" : "Fuera"})">
                <div class="q-fill ${won ? "q-won" : "q-lost"}" style="width:${pct.toFixed(1)}%;background:${pColor(q.pid)}"></div>
              </div>
              <div class="num tabular" style="font-size:11.5px;color:${won ? "#111" : "#5f5a55"};">${fmtInt(q.qVal)}</div>
            </div>
          `;
        }).join("");
      }
