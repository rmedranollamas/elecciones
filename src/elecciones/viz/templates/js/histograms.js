      // Unified Stacked Histogram Renderer + Scenario Cards
      const HIST_STACK_FALLBACK = ["pp_solo", "pp_sin_vox", "pp_vox", "en_el_aire", "psoe_socios"];
      const HIST_DISPLAY_ORDER = ["psoe_socios", "en_el_aire", "pp_vox", "pp_sin_vox", "pp_solo"];
      const HIST_CAT_DEFAULTS = {
        pp_solo: { key: "pp_solo", label: "PP solo", sublabel: "PP (+UPN) ≥176", color: "#0c2c5c" },
        pp_sin_vox: { key: "pp_sin_vox", label: "PP sin Vox", sublabel: "con PNV y CCa", color: "#7ea9d4" },
        pp_vox: { key: "pp_vox", label: "PP y Vox", sublabel: "mayoría absoluta", color: "#0055a7" },
        en_el_aire: { key: "en_el_aire", label: "En el aire", sublabel: "depende de Junts", color: "#9ca3af" },
        psoe_socios: { key: "psoe_socios", label: "Aliados de 2023", sublabel: "PSOE y socios, sin Junts", color: "#dc2626" },
      };

      const SCENARIO_STACK_FALLBACK = [
        "victoria_izquierda", "decide_junts", "no_hay_sorpresas", "gana_psoe_gobierna_pp", "ola_derecha",
      ];
      const SCENARIO_DISPLAY_ORDER = [
        "victoria_izquierda", "decide_junts", "gana_psoe_gobierna_pp", "no_hay_sorpresas", "ola_derecha",
      ];
      const SCENARIO_DEFAULTS = {
        victoria_izquierda: {
          key: "victoria_izquierda", label: "Victoria de la izquierda",
          card_title: "Escenario 1. Un Gobierno de la izquierda",
          sublabel: "PP + Vox < 176 y PSOE + socios sin Junts ≥ 176", color: "#e11d2e",
        },
        decide_junts: {
          key: "decide_junts", label: "Decide Junts",
          card_title: "Escenario 2. Decide Junts",
          sublabel: "Ni PP + Vox ni PSOE + socios sin Junts llegan a 176", color: "#9ca3af",
        },
        gana_psoe_gobierna_pp: {
          key: "gana_psoe_gobierna_pp", label: "Gana el PSOE, gobierna el PP",
          card_title: "Escenario 3. Gana el PSOE, gobierna el PP",
          sublabel: "PSOE supera en escaños al PP, pero PP + Vox suma 176–199", color: "#85addb",
        },
        no_hay_sorpresas: {
          key: "no_hay_sorpresas", label: "No hay sorpresas",
          card_title: "Escenario 4. No hay sorpresas",
          sublabel: "PP supera o iguala al PSOE y PP + Vox suma 176–199", color: "#0055a7",
        },
        ola_derecha: {
          key: "ola_derecha", label: "Ola de la derecha",
          card_title: "Escenario 5. Ola de la derecha",
          sublabel: "PP + Vox alcanza o supera los 200 escaños", color: "#08244b",
        },
      };
      const SCENARIO_PARTNER_ORDER = [
        "FA", "ADELANTE", "COMPROMIS_FV", "PODEMOS", "CUP", "UPC", "ARA_MES",
        "BNG", "ERC", "EH_BILDU", "PNV", "GEROA_BAI", "CCA", "TERUEL_EXISTE", "SORIA_YA", "UPL", "JUNTS",
      ];

      function fmtHistBigPct(prob) {
        const pct = Number(prob || 0) * 100;
        if (pct <= 0) return "0%";
        if (pct < 0.95) return "<1%";
        return Math.round(pct) + "%";
      }

      function qOfSorted(sortedArr, q) {
        if (!sortedArr.length) return null;
        return sortedArr[Math.min(sortedArr.length - 1, Math.max(0, Math.floor((sortedArr.length - 1) * q)))];
      }

      // Shared geometry & stacked SVG builders for both histogram sub-views
      function computeHistGeometry(svg, bins) {
        const isCompact = (typeof window !== "undefined" && Number(window.innerWidth || 1280) <= 620);
        const W = isCompact ? 400 : 680;
        const H = isCompact ? 470 : 435;
        const padL = isCompact ? 14 : 26;
        const padR = isCompact ? 14 : 26;
        const plotTop = isCompact ? 96 : 84;
        const plotBottom = isCompact ? 396 : 366;
        const plotW = W - padL - padR;
        const plotH = plotBottom - plotTop;
        if (typeof svg.setAttribute === "function") {
          svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
        }
        const maxTotal = Math.max(1, ...bins.map(b => Number(b.total || 0)));
        return {
          isCompact, W, H, padL, padR, plotTop, plotBottom, plotW, plotH, maxTotal,
          rawBarW: plotW / bins.length,
          drawBarW: plotW / bins.length + 0.35,
          barTopY: tot => plotBottom - (Number(tot || 0) / maxTotal) * plotH,
        };
      }

      function buildStackedBarsSvg(geom, bins, stackOrder, getItem, focus, segClass, dataAttr, layerId) {
        let html = `<g id="${layerId}">`;
        for (let i = 0; i < bins.length; i++) {
          const b = bins[i];
          const bx = geom.padL + i * geom.rawBarW;
          let curY = geom.plotBottom;
          const counts = b.counts || {};
          for (const k of stackOrder) {
            const cnt = Number(counts[k] || 0);
            if (cnt <= 0) continue;
            const segH = (cnt / geom.maxTotal) * geom.plotH;
            const segY = curY - segH;
            const item = getItem(k);
            const op = !focus || focus === k ? "0.97" : "0.16";
            html += `<rect class="${segClass}" ${dataAttr}="${esc(k)}" x="${bx.toFixed(2)}" y="${segY.toFixed(2)}" width="${geom.drawBarW.toFixed(2)}" height="${Math.max(0.6, segH + 0.25).toFixed(2)}" fill="${safeHex(item.color)}" fill-opacity="${op}" />`;
            curY = segY;
          }
        }
        html += `</g>`;
        return html;
      }

      function buildHitTargetsSvg(geom, bins, bandId, hitClass, layerId) {
        let html = `<rect id="${bandId}" x="0" y="${geom.plotTop}" width="${geom.rawBarW.toFixed(2)}" height="${geom.plotH}" fill="#1c1917" fill-opacity="0.09" style="display:none;pointer-events:none;" />`;
        html += `<g id="${layerId}">`;
        for (let i = 0; i < bins.length; i++) {
          const b = bins[i];
          if ((b.total || 0) <= 0) continue;
          const bx = geom.padL + i * geom.rawBarW;
          const bTop = Math.min(geom.plotBottom - 24, geom.barTopY(b.total) - 8);
          html += `<rect class="${hitClass}" data-bin="${i}" x="${bx.toFixed(2)}" y="${Math.max(geom.plotTop, bTop).toFixed(2)}" width="${geom.rawBarW.toFixed(2)}" height="${(geom.plotBottom - Math.max(geom.plotTop, bTop)).toFixed(2)}" fill="transparent" />`;
        }
        html += `</g>`;
        return html;
      }

      function minBarTopNear(geom, bins, cx, halfSpan) {
        let bestTop = geom.plotBottom;
        for (let i = 0; i < bins.length; i++) {
          const bMid = geom.padL + (i + 0.5) * geom.rawBarW;
          if (bMid >= cx - halfSpan && bMid <= cx + halfSpan) {
            const t = geom.barTopY(bins[i].total);
            if (t < bestTop) bestTop = t;
          }
        }
        return bestTop;
      }

      function wireBinHoverTooltips(svg, geom, bins, hitSelector, bandId, stackOrder, getItem, nSimsRaw, headerFn) {
        const hoverBand = document.getElementById(bandId);
        const nSims = Math.max(1, Number(nSimsRaw || 1));
        svg.querySelectorAll(hitSelector).forEach(rect => {
          const onShow = evt => {
            const idx = Number(rect.getAttribute("data-bin"));
            const b = bins[idx];
            if (!b) return;
            if (hoverBand && typeof hoverBand.setAttribute === "function") {
              hoverBand.setAttribute("x", (geom.padL + idx * geom.rawBarW).toFixed(2));
              hoverBand.style.display = "block";
            }
            const bTot = Number(b.total || 0);
            const bShare = (bTot / nSims) * 100;
            const rowsHtml = [...stackOrder].reverse().map(k => {
              const cnt = Number((b.counts || {})[k] || 0);
              if (cnt <= 0) return "";
              const item = getItem(k);
              const pctInBin = bTot > 0 ? (cnt / bTot) * 100 : 0;
              return `<div style="display:flex;justify-content:space-between;gap:10px;margin-top:2px;"><span><span style="display:inline-block;width:8px;height:8px;border-radius:2px;background:${safeHex(item.color)};margin-right:5px;"></span>${esc(item.label)}</span><strong class="tabular">${pctInBin.toFixed(0)}% (${fmtInt(cnt)})</strong></div>`;
            }).join("");
            showTip(
              evt,
              `<div><strong>${esc(headerFn(b))}</strong></div>` +
              `<div style="opacity:0.85;font-size:11px;margin-bottom:4px;">${fmtInt(bTot)} simulaciones (${bShare.toFixed(2)}% del total)</div>` +
              rowsHtml
            );
          };
          rect.addEventListener("mouseenter", onShow);
          rect.addEventListener("mousemove", onShow);
          rect.addEventListener("click", onShow);
          rect.addEventListener("mouseleave", () => {
            if (hoverBand) hoverBand.style.display = "none";
            hideTip();
          });
        });
      }

      function wireBreakdownList(listEl, order, getItem, focus, dataAttr, sublineFn, rightMetaFn, onToggle) {
        if (!listEl) return;
        listEl.innerHTML = order.map(k => {
          const item = getItem(k);
          const itemCol = safeHex(item.color);
          const pct = Number(item.prob || 0) * 100;
          const pctLabel = pct > 0 && pct < 0.1 ? "<0.1%" : pct.toFixed(1) + "%";
          const cls = focus ? (focus === k ? "maj-row active" : "maj-row dimmed") : "maj-row";
          return `
            <div class="${cls}" ${dataAttr}="${esc(k)}" role="button" tabindex="0">
              <div class="maj-row-top">
                <span class="maj-row-title">
                  <span class="maj-swatch" style="background:${itemCol};"></span>
                  <span>${esc(item.label)}</span>
                  ${sublineFn(item)}
                </span>
                <span class="maj-row-prob">${pctLabel}</span>
              </div>
              <div class="maj-row-bar">
                <div class="maj-row-fill" style="width:${Math.min(100, Math.max(pct > 0 ? 1.2 : 0, pct)).toFixed(1)}%;background:${itemCol};"></div>
              </div>
              <div class="maj-row-meta tabular">
                ${rightMetaFn(item)}
              </div>
            </div>
          `;
        }).join("");

        listEl.querySelectorAll(".maj-row").forEach(row => {
          const activate = () => onToggle(row.getAttribute(dataAttr));
          row.addEventListener("click", activate);
          row.addEventListener("keydown", evt => {
            if (evt.key === "Enter" || evt.key === " ") {
              evt.preventDefault();
              activate();
            }
          });
        });
      }

      function resolveMajorityHistogram() {
        const pre = DATA.investiture && DATA.investiture.majority_histogram;
        if (pre && Array.isArray(pre.bins) && pre.bins.length > 0 && Array.isArray(pre.categories)) {
          return pre;
        }
        const sample = DATA.sim_sample || [];
        if (!sample.length) return null;
        const psoeAllies = [
          "PSOE", "FA", "PODEMOS", "COMPROMIS_FV", "UPC", "ARA_MES", "ADELANTE",
          "ERC", "EH_BILDU", "PNV", "GEROA_BAI", "BNG", "CCA", "TERUEL_EXISTE", "SORIA_YA", "UPL"
        ];
        const draws = sample.map(d => {
          const sh = d.shares || {};
          const st = d.seats || {};
          const x = Number(sh.PP || 0) + Number(sh.UPN_PP || 0) + Number(sh.VOX || 0);
          const sPp = Number(st.PP || 0) + Number(st.UPN_PP || 0);
          const sNoVox = sPp + Number(st.PNV || 0) + Number(st.CCA || 0);
          const sRight = sPp + Number(st.VOX || 0);
          const sLeft = psoeAllies.reduce((acc, p) => acc + Number(st[p] || 0), 0);
          let cat = "en_el_aire";
          if (sPp >= 176) cat = "pp_solo";
          else if (sNoVox >= 176) cat = "pp_sin_vox";
          else if (sRight >= 176) cat = "pp_vox";
          else if (sLeft >= 176) cat = "psoe_socios";
          return { x, cat };
        });
        const xs = draws.map(d => d.x).sort((a, b) => a - b);
        const bw = 1.0;
        const xMin = Math.max(0, Math.floor(xs[0] / bw) * bw);
        const xMax = Math.min(100, Math.ceil(xs[xs.length - 1] / bw) * bw);
        const nBins = Math.max(4, Math.round((xMax - xMin) / bw));
        const bins = Array.from({ length: nBins }, (_, b) => ({
          x0: xMin + b * bw, x1: xMin + (b + 1) * bw, total: 0,
          counts: { pp_solo: 0, pp_sin_vox: 0, pp_vox: 0, en_el_aire: 0, psoe_socios: 0 },
        }));
        const catVals = { pp_solo: [], pp_sin_vox: [], pp_vox: [], en_el_aire: [], psoe_socios: [] };
        for (const dr of draws) {
          catVals[dr.cat].push(dr.x);
          const idx = Math.min(nBins - 1, Math.max(0, Math.floor((dr.x - xMin) / bw)));
          bins[idx].counts[dr.cat] += 1;
          bins[idx].total += 1;
        }
        const qNum = (arr, q) => {
          const s = [...arr].sort((a, b) => a - b);
          const v = qOfSorted(s, q);
          return v === null ? null : Number(v.toFixed(2));
        };
        const categories = HIST_STACK_FALLBACK.map(k => {
          const def = HIST_CAT_DEFAULTS[k];
          const arr = catVals[k];
          return {
            key: k, label: def.label, sublabel: def.sublabel, color: def.color,
            count: arr.length, prob: arr.length / draws.length,
            median_vote_pct: qNum(arr, 0.5), p10_vote_pct: qNum(arr, 0.1), p90_vote_pct: qNum(arr, 0.9),
          };
        });
        return {
          n_sims: draws.length, bin_width: bw, x_min: xMin, x_max: xMax,
          x_label: "Voto de PP y Vox, en %",
          mean_x: Number((xs.reduce((a, b) => a + b, 0) / xs.length).toFixed(2)),
          median_x: qNum(xs, 0.5), p10_x: qNum(xs, 0.1), p90_x: qNum(xs, 0.9),
          threshold_50_x: null, stack_order: [...HIST_STACK_FALLBACK], categories, bins,
        };
      }

      function toggleHistFocus(catKey) {
        STATE.histFocusCat = STATE.histFocusCat === catKey ? null : catKey;
        renderMajorityHistogram();
      }

      function renderMajorityHistogram() {
        const svg = document.getElementById("majority-hist-svg");
        const clearBtn = document.getElementById("btn-hist-clear-focus");
        if (!svg) return;

        const hist = resolveMajorityHistogram();
        if (!hist || !hist.bins || !hist.bins.length) {
          svg.innerHTML = `<text x="340" y="210" text-anchor="middle" fill="#78716c" font-size="13">Sin datos de histograma disponibles</text>`;
          return;
        }

        const focus = STATE.histFocusCat;
        if (clearBtn && clearBtn.classList) clearBtn.classList.toggle("visible", Boolean(focus));

        const stackOrder = hist.stack_order || HIST_STACK_FALLBACK;
        const catByKey = {};
        (hist.categories || []).forEach(c => { catByKey[c.key] = c; });
        const getCat = k => catByKey[k] || Object.assign({ count: 0, prob: 0 }, HIST_CAT_DEFAULTS[k] || { key: k, label: k, sublabel: "", color: "#64748b" });

        const bins = hist.bins;
        const geom = computeHistGeometry(svg, bins);
        const xMin = Number(hist.x_min);
        const xMax = Number(hist.x_max);
        const xSpan = Math.max(1e-6, xMax - xMin);
        const xPx = val => geom.padL + ((val - xMin) / xSpan) * geom.plotW;

        const solvedState = solveModeAndSwings();
        const isScenarioModified = solvedState.isModified;
        const curRightPct = isScenarioModified
          ? ((Number((solvedState.natShares || {}).PP || 0) + Number((solvedState.natShares || {}).UPN_PP || 0) + Number((solvedState.natShares || {}).VOX || 0)) * 100)
          : null;

        let html = "";
        const dirFont = geom.isCompact ? 11.5 : 12;
        const leftDirX = geom.padL + 4;
        const rightDirX = geom.W - geom.padR - 4;
        const arrowLen = geom.isCompact ? 56 : 74;
        const arrowY = geom.isCompact ? 54 : 52;
        html += `<g fill="#5f5a55" stroke="#b8b1a7" font-size="${dirFont}">`;
        html += `<text x="${leftDirX}" y="24" stroke="none" font-weight="500">Menos voto</text>`;
        html += `<text x="${leftDirX}" y="39" stroke="none" font-weight="500">PP y Vox</text>`;
        html += `<line x1="${leftDirX + arrowLen}" y1="${arrowY}" x2="${leftDirX + 2}" y2="${arrowY}" stroke-width="1.2" />`;
        html += `<polyline points="${leftDirX + 7},${arrowY - 3.5} ${leftDirX + 1.5},${arrowY} ${leftDirX + 7},${arrowY + 3.5}" fill="none" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round" />`;
        html += `<text x="${rightDirX}" y="24" text-anchor="end" stroke="none" font-weight="500">Más voto</text>`;
        html += `<text x="${rightDirX}" y="39" text-anchor="end" stroke="none" font-weight="500">PP y Vox</text>`;
        html += `<line x1="${rightDirX - arrowLen}" y1="${arrowY}" x2="${rightDirX - 2}" y2="${arrowY}" stroke-width="1.2" />`;
        html += `<polyline points="${rightDirX - 7},${arrowY - 3.5} ${rightDirX - 1.5},${arrowY} ${rightDirX - 7},${arrowY + 3.5}" fill="none" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round" />`;
        html += `</g>`;

        let peakBinIdx = 0;
        for (let i = 1; i < bins.length; i++) {
          if ((bins[i].total || 0) > (bins[peakBinIdx].total || 0)) peakBinIdx = i;
        }

        html += buildStackedBarsSvg(geom, bins, stackOrder, getCat, focus, "hist-seg", "data-cat", "hist-bars-layer");
        html += `<line x1="${geom.padL}" y1="${geom.plotBottom}" x2="${geom.W - geom.padR}" y2="${geom.plotBottom}" stroke="#d6d0c4" stroke-width="1" />`;

        const tickStep = xSpan > 32 ? 6 : 4;
        const firstTick = Math.ceil((xMin + 0.6) / tickStep) * tickStep;
        const tickFont = geom.isCompact ? 12 : 12.5;
        for (let tv = firstTick; tv <= xMax - 0.5; tv += tickStep) {
          html += `<text x="${xPx(tv).toFixed(1)}" y="${(geom.plotBottom + 20).toFixed(1)}" text-anchor="middle" font-size="${tickFont}" fill="#5f5a55" class="tabular">${tv}%</text>`;
        }
        html += `<text x="${(geom.W / 2).toFixed(1)}" y="${(geom.plotBottom + (geom.isCompact ? 48 : 46)).toFixed(1)}" text-anchor="middle" font-size="${geom.isCompact ? 13 : 13.2}" font-weight="500" fill="#292524">${esc(hist.x_label || "Voto de PP y Vox, en %")}</text>`;

        if (isScenarioModified && curRightPct !== null) {
          const mx = xPx(Math.max(xMin, Math.min(xMax, curRightPct)));
          const pillW = geom.isCompact ? 96 : 114;
          const pillX = Math.max(geom.padL + 2, Math.min(geom.W - geom.padR - pillW - 2, mx - pillW / 2));
          const pillY = geom.plotTop + 4;
          html += `<g class="hist-cf-marker" pointer-events="none">`;
          html += `<line x1="${mx.toFixed(1)}" y1="${(pillY + 18).toFixed(1)}" x2="${mx.toFixed(1)}" y2="${geom.plotBottom}" stroke="#1c1917" stroke-width="1.8" stroke-dasharray="4 3" />`;
          html += `<rect x="${pillX.toFixed(1)}" y="${pillY}" width="${pillW}" height="20" rx="4" fill="#1c1917" />`;
          html += `<text x="${(pillX + pillW / 2).toFixed(1)}" y="${pillY + 13.5}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff" class="tabular">Sim: ${curRightPct.toFixed(1)}%</text>`;
          html += `</g>`;
        }

        let riseLeftPx = geom.padL + geom.plotW * 0.34;
        for (let i = 0; i < bins.length; i++) {
          if ((bins[i].total || 0) >= geom.maxTotal * 0.44) { riseLeftPx = geom.padL + i * geom.rawBarW; break; }
        }
        let fallRightPx = geom.padL + geom.plotW * 0.68;
        for (let i = bins.length - 1; i >= 0; i--) {
          if ((bins[i].total || 0) >= geom.maxTotal * 0.44) { fallRightPx = geom.padL + (i + 1) * geom.rawBarW; break; }
        }

        const peakBin = bins[peakBinIdx];
        const peakX = Math.max(geom.isCompact ? 132 : 215, Math.min(geom.isCompact ? geom.W - 132 : geom.W - 215, xPx(0.5 * (Number(peakBin.x0) + Number(peakBin.x1)))));
        const leftMinX = geom.padL + (geom.isCompact ? 56 : 74);
        const leftMaxX = Math.max(leftMinX, riseLeftPx - (geom.isCompact ? 52 : 70));
        const leftX = Math.max(leftMinX, Math.min(leftMaxX, (leftMinX + leftMaxX) * 0.55));
        const leftClearY = minBarTopNear(geom, bins, leftX, geom.isCompact ? 42 : 58);

        const rightMaxX = geom.W - geom.padR - (geom.isCompact ? 54 : 70);
        const rightMinX = Math.min(rightMaxX, fallRightPx + (geom.isCompact ? 50 : 68));
        const rightX = Math.min(rightMaxX, Math.max(rightMinX, (rightMinX + rightMaxX) * 0.48));
        const rightClearY = minBarTopNear(geom, bins, rightX, geom.isCompact ? 40 : 56);

        const renderCallout = (catKey, cx, baseY, lines, opts = {}) => {
          const cat = getCat(catKey);
          const catCol = safeHex(cat.color);
          const pctStr = fmtHistBigPct(cat.prob);
          const op = !focus || focus === catKey ? "1" : "0.28";
          const dashW = opts.dashW || (geom.isCompact ? 26 : 30);
          const pctFont = opts.pctFont || (geom.isCompact ? 22 : 23.5);
          const titleFont = opts.titleFont || (geom.isCompact ? 12.5 : 13);
          const subFont = opts.subFont || (geom.isCompact ? 10.5 : 11);
          const textCol = catKey === "en_el_aire" ? "#5f5a55" : catCol;
          let g = `<g class="hist-callout" data-cat="${esc(catKey)}" opacity="${op}">`;
          g += `<rect x="${(cx - dashW / 2).toFixed(1)}" y="${baseY.toFixed(1)}" width="${dashW}" height="4.2" rx="1.5" fill="${catCol}" />`;
          g += `<text x="${cx.toFixed(1)}" y="${(baseY + pctFont + 4).toFixed(1)}" text-anchor="middle" font-size="${pctFont}" font-weight="800" fill="${textCol}" class="tabular hist-callout-halo">${esc(pctStr)}</text>`;
          let curY = baseY + pctFont + 20;
          lines.forEach(item => {
            g += `<text x="${cx.toFixed(1)}" y="${curY.toFixed(1)}" text-anchor="middle" font-size="${item.bold ? titleFont : subFont}" font-weight="${item.bold ? "700" : "500"}" fill="${item.muted ? "#5f5a55" : textCol}" class="hist-callout-halo">${esc(item.text)}</text>`;
            curY += item.bold ? (geom.isCompact ? 14.5 : 15.5) : (geom.isCompact ? 13 : 14);
          });
          g += `</g>`;
          return g;
        };

        html += buildHitTargetsSvg(geom, bins, "hist-hover-band", "hist-bin-hit", "hist-hits-layer");
        html += renderCallout("pp_vox", peakX, 14, [{ text: "PP y Vox", bold: true }], { pctFont: geom.isCompact ? 24 : 25 });

        const aireY = Math.min(geom.isCompact ? 148 : 138, Math.max(geom.plotTop + 12, leftClearY - (geom.isCompact ? 174 : 158) - 12));
        const psoeY = aireY + (geom.isCompact ? 86 : 78);
        html += renderCallout("en_el_aire", leftX, aireY, geom.isCompact ? [{ text: "En el aire", bold: true }, { text: "depende de", muted: true }, { text: "Junts", muted: true }] : [{ text: "En el aire", bold: true }, { text: "depende de Junts", muted: true }]);
        html += renderCallout("psoe_socios", leftX, psoeY, geom.isCompact ? [{ text: "Aliados de", bold: true }, { text: "2023", bold: true }, { text: "PSOE y socios,", bold: false }, { text: "sin Junts", bold: false }] : [{ text: "Aliados de 2023", bold: true }, { text: "PSOE y socios, sin Junts", bold: false }]);

        const sinVoxY = Math.min(geom.isCompact ? 212 : 186, Math.max(geom.plotTop + 28, rightClearY - (geom.isCompact ? 142 : 134) - 12));
        html += renderCallout("pp_sin_vox", rightX, sinVoxY, [{ text: "PP sin Vox", bold: true }, { text: "con PNV y CCa", bold: false }]);
        html += renderCallout("pp_solo", rightX, sinVoxY + (geom.isCompact ? 76 : 74), [{ text: "PP solo", bold: true }]);

        svg.innerHTML = html;
        svg.querySelectorAll(".hist-callout").forEach(el => {
          el.addEventListener("click", () => toggleHistFocus(el.getAttribute("data-cat")));
        });
        wireBinHoverTooltips(svg, geom, bins, ".hist-bin-hit", "hist-hover-band", stackOrder, getCat, hist.n_sims, b => `PP + Vox: ${Number(b.x0).toFixed(1)}% – ${Number(b.x1).toFixed(1)}%`);

        wireBreakdownList(
          document.getElementById("majority-breakdown"), HIST_DISPLAY_ORDER, getCat, focus, "data-cat",
          cat => cat.sublabel ? `<span class="muted" style="font-weight:500;font-size:11.5px;">· ${esc(cat.sublabel)}</span>` : "",
          cat => {
            const voteSpan = (cat.p10_vote_pct != null && cat.p90_vote_pct != null)
              ? `Voto PP+Vox: ${Number(cat.p10_vote_pct).toFixed(1)}–${Number(cat.p90_vote_pct).toFixed(1)}%` : "Sin tiradas en rango";
            return `<span>${fmtInt(cat.count || 0)} de ${fmtInt(hist.n_sims || 0)} sims</span><span>${voteSpan}</span>`;
          },
          toggleHistFocus
        );

        const insightEl = document.getElementById("majority-insight");
        if (insightEl) {
          const rightTotal = (Number(getCat("pp_solo").prob || 0) + Number(getCat("pp_sin_vox").prob || 0) + Number(getCat("pp_vox").prob || 0)) * 100;
          const threshTxt = hist.threshold_50_x != null ? `El bloque <strong>PP + Vox</strong> cruza el 50% de probabilidad de alcanzar mayoría absoluta (&ge;176) a partir del <strong>${Number(hist.threshold_50_x).toFixed(1)}%</strong> de voto combinado. ` : "";
          const medTxt = hist.median_x != null ? `Mediana simulada de PP + Vox: <strong>${Number(hist.median_x).toFixed(1)}%</strong> (80%: ${Number(hist.p10_x).toFixed(1)}–${Number(hist.p90_x).toFixed(1)}%), con mayoría de derechas en el <strong>${rightTotal.toFixed(1)}%</strong> de las tiradas.` : "";
          const cfHtml = isScenarioModified && curRightPct !== null ? `<div class="maj-insight-cf tabular">Escenario activo (${esc(STATE.engine.toUpperCase())}, ${STATE.cis === "with" ? "con CIS" : "sin CIS"}): PP + Vox suma ${curRightPct.toFixed(1)}% (marcado en el histograma).</div>` : "";
          insightEl.innerHTML = `<div>${threshTxt}${medTxt}</div><div style="margin-top:5px;font-size:11px;">PP incluye UPN-PP en Navarra. Las cinco categorías particionan el 100% de las simulaciones de forma excluyente (<em>PP solo</em> &rarr; <em>PP sin Vox</em> &rarr; <em>PP y Vox</em> &rarr; <em>Aliados de 2023</em> &rarr; <em>En el aire</em>).</div>${cfHtml}`;
        }
      }

      function resolveScenarioSimulations() {
        const pre = DATA.investiture && DATA.investiture.scenario_simulations;
        if (pre && Array.isArray(pre.bins) && pre.bins.length > 0 && Array.isArray(pre.scenarios)) {
          return pre;
        }
        const sample = DATA.sim_sample || [];
        if (!sample.length) return null;
        const alliesNoJunts = [
          "PSOE", "FA", "PODEMOS", "COMPROMIS_FV", "UPC", "ARA_MES", "ADELANTE",
          "ERC", "EH_BILDU", "PNV", "GEROA_BAI", "BNG", "CCA", "TERUEL_EXISTE", "SORIA_YA", "UPL"
        ];
        const parsed = sample.map((d, idx) => {
          const sh = d.shares || {}, st = d.seats || {};
          const ppSeats = Number(st.PP || 0) + Number(st.UPN_PP || 0);
          const voxSeats = Number(st.VOX || 0);
          const rightSeats = ppSeats + voxSeats;
          const psoeSeats = Number(st.PSOE || 0);
          const leftNoJ = alliesNoJunts.reduce((acc, p) => acc + Number(st[p] || 0), 0);
          const rightVote = Number(sh.PP || 0) + Number(sh.UPN_PP || 0) + Number(sh.VOX || 0);
          let key = "no_hay_sorpresas";
          if (rightSeats < 176) key = leftNoJ >= 176 ? "victoria_izquierda" : "decide_junts";
          else if (rightSeats >= 200) key = "ola_derecha";
          else key = psoeSeats > ppSeats ? "gana_psoe_gobierna_pp" : "no_hay_sorpresas";
          return {
            key, sim_index: idx, right_vote_pct: Number(rightVote.toFixed(2)),
            pp_seats: ppSeats, vox_seats: voxSeats, right_seats: rightSeats, psoe_seats: psoeSeats,
            left_no_junts_seats: leftNoJ, left_with_junts_seats: leftNoJ + Number(st.JUNTS || 0),
            seats: st, shares: sh,
          };
        });
        const baseRightVote = Number((parsed.reduce((acc, r) => acc + r.right_vote_pct, 0) / parsed.length).toFixed(2));
        parsed.forEach(r => { r.delta_right_vote_pp = Number((r.right_vote_pct - baseRightVote).toFixed(2)); });
        const rsAll = parsed.map(r => r.right_seats).sort((a, b) => a - b);
        const bw = 2;
        const xMin = Math.max(0, Math.floor(rsAll[0] / bw) * bw);
        const xMax = Math.min(350, (Math.floor(rsAll[rsAll.length - 1] / bw) + 1) * bw);
        const nBins = Math.max(4, Math.round((xMax - xMin) / bw));
        const bins = Array.from({ length: nBins }, (_, b) => ({
          x0: xMin + b * bw, x1: xMin + (b + 1) * bw, total: 0,
          counts: Object.fromEntries(SCENARIO_STACK_FALLBACK.map(k => [k, 0])),
        }));
        const byKey = Object.fromEntries(SCENARIO_DISPLAY_ORDER.map(k => [k, []]));
        parsed.forEach(r => {
          byKey[r.key].push(r);
          const bi = Math.min(nBins - 1, Math.max(0, Math.floor((r.right_seats - xMin) / bw)));
          bins[bi].counts[r.key] += 1;
          bins[bi].total += 1;
        });
        const scenarios = SCENARIO_DISPLAY_ORDER.map(k => {
          const def = SCENARIO_DEFAULTS[k];
          const lst = byKey[k];
          const sortedRs = lst.map(x => x.right_seats).sort((a, b) => a - b);
          const sortedDv = lst.map(x => x.delta_right_vote_pp).sort((a, b) => a - b);
          const sortedLst = [...lst].sort((a, b) => Math.abs(a.right_seats - (qOfSorted(sortedRs, 0.5) || 0)) - Math.abs(b.right_seats - (qOfSorted(sortedRs, 0.5) || 0)));
          return {
            key: k, label: def.label, card_title: def.card_title, sublabel: def.sublabel, color: def.color,
            count: lst.length, prob: lst.length / parsed.length,
            p10_right_seats: qOfSorted(sortedRs, 0.1), p90_right_seats: qOfSorted(sortedRs, 0.9),
            median_right_seats: qOfSorted(sortedRs, 0.5), median_delta_right_vote_pp: qOfSorted(sortedDv, 0.5),
            draws: sortedLst.slice(0, 5),
          };
        });
        return {
          n_sims: parsed.length, bin_width: bw, x_min: xMin, x_max: xMax,
          majority_threshold: 176, wave_threshold: 200,
          baseline_right_vote_pct: baseRightVote,
          median_right_seats: qOfSorted(rsAll, 0.5), p10_right_seats: qOfSorted(rsAll, 0.1), p90_right_seats: qOfSorted(rsAll, 0.9),
          stack_order: [...SCENARIO_STACK_FALLBACK], psoe_allies_no_junts: alliesNoJunts, scenarios, bins,
        };
      }

      function toggleScenarioFocus(scenKey) {
        STATE.scenFocusKey = STATE.scenFocusKey === scenKey ? null : scenKey;
        STATE.scenFilterKey = STATE.scenFocusKey || "all";
        renderScenarioHistogram();
        renderScenarioCards();
      }

      function renderScenarioHistogram() {
        const svg = document.getElementById("scenario-hist-svg");
        const clearBtn = document.getElementById("btn-scen-clear-focus");
        if (!svg) return;
        const data = resolveScenarioSimulations();
        if (!data || !data.bins || !data.bins.length) {
          svg.innerHTML = `<text x="340" y="210" text-anchor="middle" fill="#78716c" font-size="13">Sin datos de escenarios disponibles</text>`;
          return;
        }
        const focus = STATE.scenFocusKey;
        if (clearBtn && clearBtn.classList) clearBtn.classList.toggle("visible", Boolean(focus));

        const stackOrder = data.stack_order || SCENARIO_STACK_FALLBACK;
        const scenByKey = {};
        (data.scenarios || []).forEach(s => { scenByKey[s.key] = s; });
        const getScen = k => scenByKey[k] || Object.assign({ count: 0, prob: 0, draws: [] }, SCENARIO_DEFAULTS[k] || { key: k, label: k, sublabel: "", color: "#64748b" });

        const bins = data.bins;
        const geom = computeHistGeometry(svg, bins);
        const xMin = Number(data.x_min), xMax = Number(data.x_max), xSpan = Math.max(1e-6, xMax - xMin);
        const majSeat = Number(data.majority_threshold || 176), waveSeat = Number(data.wave_threshold || 200);
        const xPx = val => geom.padL + ((val - xMin) / xSpan) * geom.plotW;

        const solvedState = solveModeAndSwings();
        const isScenarioModified = solvedState.isModified;
        const curRightSeats = isScenarioModified
          ? (Number((solvedState.natSeats || {}).PP || 0) + Number((solvedState.natSeats || {}).UPN_PP || 0) + Number((solvedState.natSeats || {}).VOX || 0))
          : null;

        let html = buildStackedBarsSvg(geom, bins, stackOrder, getScen, focus, "hist-seg scen-seg", "data-scen", "scen-bars-layer");
        const majInRange = majSeat >= xMin && majSeat <= xMax;
        const majPx = xPx(Math.max(xMin, Math.min(xMax, majSeat)));
        if (majInRange) {
          html += `<line x1="${majPx.toFixed(1)}" y1="${(geom.plotTop - 54).toFixed(1)}" x2="${majPx.toFixed(1)}" y2="${(geom.plotBottom + 2).toFixed(1)}" stroke="#1c1917" stroke-width="1.35" />`;
        }
        html += `<line x1="${geom.padL}" y1="${geom.plotBottom}" x2="${geom.W - geom.padR}" y2="${geom.plotBottom}" stroke="#d6d0c4" stroke-width="1" />`;

        const tickStep = xSpan > 60 ? 20 : 10;
        const firstTick = Math.ceil((xMin + 2) / tickStep) * tickStep;
        const tickFont = geom.isCompact ? 11.5 : 12.5;
        for (let tv = firstTick; tv <= xMax - 2; tv += tickStep) {
          if (majInRange && Math.abs(tv - majSeat) < (geom.isCompact ? 13 : 10)) continue;
          html += `<text x="${xPx(tv).toFixed(1)}" y="${(geom.plotBottom + 20).toFixed(1)}" text-anchor="middle" font-size="${tickFont}" fill="#5f5a55" class="tabular">${tv}</text>`;
        }
        if (majInRange) {
          html += `<text x="${majPx.toFixed(1)}" y="${(geom.plotBottom + 20).toFixed(1)}" text-anchor="middle" font-size="${tickFont + 0.5}" font-weight="800" fill="#141311" class="tabular">${majSeat}</text>`;
        }
        html += `<text x="${(geom.W / 2).toFixed(1)}" y="${(geom.plotBottom + (geom.isCompact ? 47 : 46)).toFixed(1)}" text-anchor="middle" font-size="${geom.isCompact ? 12.2 : 13}" font-weight="500" fill="#292524">&larr; Escaños de PP y Vox (${majSeat}, mayoría) &rarr;</text>`;

        if (isScenarioModified && curRightSeats !== null) {
          const mx = xPx(Math.max(xMin, Math.min(xMax, curRightSeats)));
          const pillW = geom.isCompact ? 98 : 112;
          const pillX = Math.max(geom.padL + 2, Math.min(geom.W - geom.padR - pillW - 2, mx - pillW / 2));
          const pillY = geom.plotTop + 4;
          html += `<g class="scen-cf-marker" pointer-events="none">`;
          html += `<line x1="${mx.toFixed(1)}" y1="${(pillY + 18).toFixed(1)}" x2="${mx.toFixed(1)}" y2="${geom.plotBottom}" stroke="#1c1917" stroke-width="1.8" stroke-dasharray="4 3" />`;
          html += `<rect x="${pillX.toFixed(1)}" y="${pillY}" width="${pillW}" height="20" rx="4" fill="#1c1917" />`;
          html += `<text x="${(pillX + pillW / 2).toFixed(1)}" y="${pillY + 13.5}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff" class="tabular">Sim: ${curRightSeats} esc.</text>`;
          html += `</g>`;
        }

        html += buildHitTargetsSvg(geom, bins, "scen-hover-band", "hist-bin-hit scen-bin-hit", "scen-hits-layer");

        const renderScenLabel = (scenKey, anchor, xPos, yPos, lines, opts = {}) => {
          const sc = getScen(scenKey);
          const pctStr = fmtHistBigPct(sc.prob);
          const op = !focus || focus === scenKey ? "1" : "0.26";
          const txtCol = safeHex(opts.color || (scenKey === "decide_junts" ? "#5f5a55" : (scenKey === "gana_psoe_gobierna_pp" ? "#3b6ba5" : sc.color)));
          const titleFont = opts.titleFont || (geom.isCompact ? 12.2 : 13.5);
          const pctFont = opts.pctFont || (geom.isCompact ? 14.5 : 16);
          const haloCls = opts.noHalo ? "" : "hist-callout-halo";
          let g = `<g class="hist-callout scen-callout" data-scen="${esc(scenKey)}" opacity="${op}">`;
          let curY = yPos;
          lines.forEach((line, idx) => {
            g += `<text x="${xPos.toFixed(1)}" y="${curY.toFixed(1)}" text-anchor="${anchor}" font-size="${titleFont}" font-weight="800" fill="${txtCol}" class="${haloCls}">${esc(idx === 0 && opts.inlinePct ? `${line} (${pctStr})` : line)}</text>`;
            curY += geom.isCompact ? 15 : 16.5;
          });
          if (!opts.inlinePct) {
            g += `<text x="${xPos.toFixed(1)}" y="${(curY + 1).toFixed(1)}" text-anchor="${anchor}" font-size="${pctFont}" font-weight="800" fill="${txtCol}" class="tabular ${haloCls}">${esc(pctStr)}</text>`;
          }
          g += `</g>`;
          return g;
        };

        const ganaX = majInRange ? Math.min(geom.W - geom.padR - (geom.isCompact ? 105 : 160), majPx + 10) : (geom.padL + geom.plotW * 0.42);
        html += renderScenLabel("gana_psoe_gobierna_pp", "start", ganaX, geom.isCompact ? 34 : 36, ["Gana el PSOE,", "gobierna el PP"]);

        const juntsX = Math.max(geom.padL + (geom.isCompact ? 70 : 92), majInRange ? (majPx - 10) : (geom.padL + geom.plotW * 0.34));
        const juntsY = Math.max(geom.plotTop + 14, Math.min(geom.isCompact ? 154 : 144, minBarTopNear(geom, bins, juntsX - 30, 42) - 70));
        html += renderScenLabel("decide_junts", "end", juntsX, juntsY, ["Decide Junts"]);

        const izqX = geom.padL + (geom.isCompact ? 4 : 8);
        const izqY = Math.max(juntsY + (geom.isCompact ? 62 : 66), Math.min(geom.plotBottom - 84, minBarTopNear(geom, bins, izqX + 55, 52) - 46));
        html += renderScenLabel("victoria_izquierda", "start", izqX, izqY, ["Victoria de la", "izquierda"]);

        const midLeftPx = xPx(Math.max(xMin, majSeat)), midRightPx = xPx(Math.min(xMax, waveSeat));
        const midCenterPx = 0.5 * (midLeftPx + midRightPx);
        if ((midRightPx - midLeftPx) >= (geom.isCompact ? 56 : 74) && (getScen("no_hay_sorpresas").prob || 0) >= 0.08) {
          html += renderScenLabel("no_hay_sorpresas", "middle", midCenterPx, geom.plotBottom - (geom.isCompact ? 48 : 54), ["No hay", "sorpresas"], { color: "#ffffff", noHalo: true, titleFont: geom.isCompact ? 11.2 : 12.8, pctFont: geom.isCompact ? 13 : 14.5 });
        } else {
          html += renderScenLabel("no_hay_sorpresas", "middle", midCenterPx, geom.plotTop + 26, ["No hay sorpresas"]);
        }

        const olaX = geom.W - geom.padR - (geom.isCompact ? 4 : 8);
        const olaY = Math.max(geom.plotTop + 34, Math.min(geom.isCompact ? 174 : 162, minBarTopNear(geom, bins, olaX - 54, 48) - 46));
        html += renderScenLabel("ola_derecha", "end", olaX, olaY, ["Ola de la", "derecha"]);

        svg.innerHTML = html;
        svg.querySelectorAll(".scen-callout").forEach(el => {
          el.addEventListener("click", () => toggleScenarioFocus(el.getAttribute("data-scen")));
        });
        wireBinHoverTooltips(
          svg, geom, bins, ".scen-bin-hit", "scen-hover-band", stackOrder, getScen, data.n_sims,
          b => `PP + Vox: ${Number(b.x1) - Number(b.x0) <= 1 ? `${Number(b.x0)} escaños` : `${Number(b.x0)}–${Number(b.x1) - 1} escaños`}`
        );

        wireBreakdownList(
          document.getElementById("scenario-breakdown"), SCENARIO_DISPLAY_ORDER, getScen, focus, "data-scen",
          () => "",
          sc => {
            const seatSpan = (sc.p10_right_seats != null && sc.p90_right_seats != null)
              ? `PP+Vox: ${Number(sc.p10_right_seats)}–${Number(sc.p90_right_seats)} esc.` : "Sin tiradas en rango";
            const deltaTxt = sc.median_delta_right_vote_pp != null
              ? `Δ voto: ${Number(sc.median_delta_right_vote_pp) >= 0 ? "+" : ""}${Number(sc.median_delta_right_vote_pp).toFixed(1)} pp` : "";
            return `<span>${fmtInt(sc.count || 0)} sims · ${seatSpan}</span><span>${deltaTxt}</span>`;
          },
          toggleScenarioFocus
        );

        const insightEl = document.getElementById("scenario-insight");
        if (insightEl) {
          const rightMajProb = (Number(getScen("gana_psoe_gobierna_pp").prob || 0) + Number(getScen("no_hay_sorpresas").prob || 0) + Number(getScen("ola_derecha").prob || 0)) * 100;
          const baseVote = Number(data.baseline_right_vote_pct || 0);
          const cfHtml = isScenarioModified && curRightSeats !== null ? `<div class="maj-insight-cf tabular">Escenario activo (${esc(STATE.engine.toUpperCase())}, ${STATE.cis === "with" ? "con CIS" : "sin CIS"}): PP + Vox obtiene ${Number(curRightSeats)} escaños (marcado en el histograma).</div>` : "";
          insightEl.innerHTML =
            `<div>Mediana simulada de <strong>PP + Vox</strong>: <strong>${Number(data.median_right_seats || 0)} escaños</strong> (80%: ${Number(data.p10_right_seats || 0)}–${Number(data.p90_right_seats || 0)}) con promedio de encuestas en <strong>${baseVote.toFixed(1)}%</strong>. Alcanzan mayoría (&ge;176) en el <strong>${rightMajProb.toFixed(1)}%</strong> de las tiradas.</div>` +
            `<div style="margin-top:5px;font-size:11px;">En <em>Gana el PSOE, gobierna el PP</em>, el PSOE supera en escaños al PP (+UPN-PP), pero PP + Vox suma entre 176 y 199 diputados.</div>${cfHtml}`;
        }
      }

      function buildDumbbellSvg(scenVotePct, baseVotePct, accentColor) {
        const safeAccent = safeHex(accentColor);
        const W = 460, H = 60, trackL = 144, trackR = 442;
        const minV = Math.min(37, Math.floor(Math.min(scenVotePct, baseVotePct)) - 3);
        const maxV = Math.max(58, Math.ceil(Math.max(scenVotePct, baseVotePct)) + 3);
        const xOf = v => trackL + ((v - minV) / Math.max(8, maxV - minV)) * (trackR - trackL);
        const sx = xOf(scenVotePct), bx = xOf(baseVotePct), midY = 39;
        const closeDots = Math.abs(sx - bx) < 82, scenOnLeft = sx <= bx;
        const scenTxtAnchor = closeDots ? (scenOnLeft ? "end" : "start") : "middle";
        const baseTxtAnchor = closeDots ? (scenOnLeft ? "start" : "end") : "middle";
        const scenLblX = closeDots ? (scenOnLeft ? sx - 9 : sx + 9) : Math.max(trackL + 24, Math.min(trackR - 24, sx));
        const baseLblX = closeDots ? (scenOnLeft ? bx + 9 : bx - 9) : Math.max(trackL + 24, Math.min(trackR - 24, bx));

        let html = `<svg class="scen-dumbbell-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Comparativa de voto PP y Vox: escenario ${scenVotePct.toFixed(1)}% frente a encuestas ${baseVotePct.toFixed(1)}%">`;
        html += `<text x="0" y="${midY + 4}" font-size="13.5" font-weight="800" fill="#141311">PP y Vox <tspan font-weight="500" fill="#57534e">(voto)</tspan></text>`;
        html += `<line x1="${trackL}" y1="${midY}" x2="${trackR}" y2="${midY}" stroke="#ebe6dc" stroke-width="2" stroke-linecap="round" />`;
        html += `<line x1="${Math.min(sx, bx).toFixed(1)}" y1="${midY}" x2="${Math.max(sx, bx).toFixed(1)}" y2="${midY}" stroke="${safeAccent}" stroke-opacity="0.5" stroke-width="3.5" stroke-linecap="round" />`;
        html += `<text x="${scenLblX.toFixed(1)}" y="13" text-anchor="${scenTxtAnchor}" font-size="11.5" font-weight="700" fill="#141311">escenario</text>`;
        html += `<text x="${scenLblX.toFixed(1)}" y="27" text-anchor="${scenTxtAnchor}" font-size="13" font-weight="800" fill="${safeAccent}" class="tabular">${scenVotePct.toFixed(1)}%</text>`;
        html += `<text x="${baseLblX.toFixed(1)}" y="13" text-anchor="${baseTxtAnchor}" font-size="11.5" font-weight="600" fill="#5f5a55">encuestas</text>`;
        html += `<text x="${baseLblX.toFixed(1)}" y="27" text-anchor="${baseTxtAnchor}" font-size="12.5" font-weight="700" fill="#57534e" class="tabular">${baseVotePct.toFixed(1)}%</text>`;
        html += `<circle cx="${bx.toFixed(1)}" cy="${midY}" r="5.5" fill="#ffffff" stroke="#57534e" stroke-width="2.2" />`;
        html += `<circle cx="${sx.toFixed(1)}" cy="${midY}" r="6" fill="${safeAccent}" stroke="#ffffff" stroke-width="1.5" />`;
        html += `</svg>`;
        return html;
      }

      function buildCoalitionBarsSvg(draw, alliesNoJunts) {
        const W = 460, H = 180, barX = 0, maxBarW = 398;
        const rightSeats = Number(draw.right_seats || 0), leftNoJ = Number(draw.left_no_junts_seats || 0), leftWithJ = Number(draw.left_with_junts_seats || 0);
        const maxSeats = Math.max(218, rightSeats + 14, leftWithJ + 14);
        const sToPx = s => (Math.max(0, Number(s || 0)) / maxSeats) * maxBarW;
        const majX = barX + sToPx(176);
        const seatsMap = draw.seats || {}, sharesMap = draw.shares || {};
        const segAttr = (pid, label, sCnt) => {
          const sh = sharesMap[pid];
          return `class="scen-bar-seg" data-party="${esc(label)}" data-seats="${Number(sCnt || 0)}" data-share="${esc(sh !== undefined ? `${Number(sh).toFixed(1)}% voto` : "")}"`;
        };
        const partnerIds = SCENARIO_PARTNER_ORDER.filter(pid => pid !== "JUNTS" && alliesNoJunts.includes(pid) && Number(seatsMap[pid] || 0) > 0);
        const juntsSeats = Number(seatsMap.JUNTS || 0);
        const partnerSegs = partnerIds.map(pid => ({ pid, label: pShort(pid), seats: Number(seatsMap[pid] || 0), color: pColor(pid), showNum: false }));
        const rows = [
          {
            label: "PP y Vox", yLabel: 22, yBar: 28, total: rightSeats,
            segments: [
              { pid: "VOX", label: "Vox", seats: Number(draw.vox_seats || 0), color: pColor("VOX"), showNum: true },
              { pid: "PP", label: "PP (+UPN-PP)", seats: Number(draw.pp_seats || 0), color: pColor("PP"), showNum: true },
            ].filter(seg => seg.seats > 0),
          },
          {
            label: "PSOE y socios, sin Junts", yLabel: 78, yBar: 84, total: leftNoJ,
            segments: [{ pid: "PSOE", label: "PSOE", seats: Number(draw.psoe_seats || 0), color: pColor("PSOE"), showNum: true }, ...partnerSegs].filter(seg => seg.seats > 0),
          },
          {
            label: "PSOE y socios, con Junts", yLabel: 134, yBar: 140, total: leftWithJ,
            segments: [
              { pid: "PSOE", label: "PSOE", seats: Number(draw.psoe_seats || 0), color: pColor("PSOE"), showNum: true }, ...partnerSegs,
              ...(juntsSeats > 0 ? [{ pid: "JUNTS", label: "Junts", seats: juntsSeats, color: "#6b7280", showNum: false }] : []),
            ].filter(seg => seg.seats > 0),
          },
        ];

        const barH = 26;
        let html = `<svg class="scen-bars-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Comparativa de coaliciones frente a la mayoría de 176 escaños">`;
        html += `<text x="${(majX - 5).toFixed(1)}" y="18" text-anchor="end" font-size="11.5" font-weight="800" fill="#141311" class="tabular">Mayoría: 176</text>`;
        const totalsHtml = [];
        rows.forEach(row => {
          html += `<text x="0" y="${row.yLabel}" font-size="12.5" font-weight="700" fill="#141311">${esc(row.label)}</text>`;
          html += `<rect x="${barX}" y="${row.yBar}" width="${(majX - barX).toFixed(1)}" height="${barH}" rx="2" fill="#f3f0e8" />`;
          let cx = barX;
          row.segments.forEach(seg => {
            const segCol = safeHex(seg.color);
            const segSeats = Number(seg.seats || 0);
            const sw = sToPx(segSeats);
            html += `<rect ${segAttr(seg.pid, seg.label, segSeats)} x="${cx.toFixed(2)}" y="${row.yBar}" width="${Math.max(1.2, sw).toFixed(2)}" height="${barH}" fill="${segCol}" stroke="#ffffff" stroke-width="0.9" />`;
            if (seg.showNum && sw >= 24) {
              html += `<text x="${(cx + sw / 2).toFixed(1)}" y="${row.yBar + 17.5}" text-anchor="middle" font-size="12.5" font-weight="800" fill="${contrastInk(segCol)}" pointer-events="none" class="tabular">${segSeats}</text>`;
            }
            cx += sw;
          });
          const totX = Math.min(W - 4, cx + 8);
          const totAnchor = totX > W - 26 ? "end" : "start";
          totalsHtml.push(`<text x="${(totAnchor === "end" ? W - 2 : totX).toFixed(1)}" y="${row.yBar + 18}" text-anchor="${totAnchor}" font-size="14" font-weight="800" fill="${row.total >= 176 ? "#141311" : "#57534e"}" class="tabular hist-callout-halo">${Number(row.total || 0)}</text>`);
        });
        html += `<line x1="${majX.toFixed(1)}" y1="8" x2="${majX.toFixed(1)}" y2="${H - 6}" stroke="#1c1917" stroke-width="1.5" pointer-events="none" />`;
        html += totalsHtml.join("") + `</svg>`;
        return html;
      }

      function renderScenarioCards() {
        const filterEl = document.getElementById("scenario-filter-bar");
        const gridEl = document.getElementById("scenario-cards-grid");
        if (!gridEl) return;
        const data = resolveScenarioSimulations();
        if (!data || !Array.isArray(data.scenarios) || !data.scenarios.length) {
          gridEl.innerHTML = `<div class="card"><p class="muted" style="margin:0;">Sin simulaciones de escenario disponibles en este snapshot.</p></div>`;
          return;
        }
        const scenarios = data.scenarios;
        const alliesNoJunts = data.psoe_allies_no_junts || [];
        const baseVotePct = Number(data.baseline_right_vote_pct || 0);

        if (filterEl) {
          let fHtml = `<button type="button" class="scen-filter-pill ${STATE.scenFilterKey === "all" ? "active" : ""}" data-filter="all">Todos los escenarios (${scenarios.length})</button>`;
          scenarios.forEach((sc, idx) => {
            fHtml += `<button type="button" class="scen-filter-pill ${STATE.scenFilterKey === sc.key ? "active" : ""}" data-filter="${esc(sc.key)}"><span class="scen-filter-swatch" style="background:${safeHex(sc.color)};"></span>${idx + 1}. ${esc(sc.label)} <span class="tabular" style="opacity:0.8;">(${esc(fmtHistBigPct(sc.prob))})</span></button>`;
          });
          filterEl.innerHTML = fHtml;
          filterEl.querySelectorAll(".scen-filter-pill").forEach(btn => {
            btn.addEventListener("click", () => {
              const fk = btn.getAttribute("data-filter");
              STATE.scenFilterKey = fk;
              STATE.scenFocusKey = fk === "all" ? null : fk;
              renderScenarioHistogram();
              renderScenarioCards();
            });
          });
        }

        const visible = STATE.scenFilterKey === "all" ? scenarios : scenarios.filter(s => s.key === STATE.scenFilterKey);
        if (gridEl.classList) gridEl.classList.toggle("single-focus", visible.length === 1);

        let cardsHtml = visible.map(sc => {
          const scCol = safeHex(sc.color);
          const draws = Array.isArray(sc.draws) ? sc.draws : [];
          const drawIdx = draws.length ? ((STATE.scenDrawIdx[sc.key] || 0) % draws.length) : 0;
          const draw = draws[drawIdx];
          const probPct = Number(sc.prob || 0) * 100;
          const probLabel = probPct > 0 && probPct < 0.1 ? "<0.1%" : probPct.toFixed(1) + "%";
          const isFocused = STATE.scenFocusKey === sc.key;
          if (!draw) {
            return `<article class="scen-card ${isFocused ? "focused" : ""}" data-scen-card="${esc(sc.key)}"><div class="scen-card-head"><div class="scen-card-title-wrap"><h3 class="scen-card-title"><span class="scen-title-bar" style="background:${scCol};"></span><span>${esc(sc.card_title || sc.label)}</span></h3><p class="scen-card-sub">${esc(sc.sublabel || "")}</p></div><span class="scen-prob-pill" style="background:${scCol};">${esc(probLabel)}</span></div><p class="muted" style="margin:6px 0 0;font-size:13px;">Ninguna de las ${fmtInt(data.n_sims)} simulaciones cae en este escenario con los datos actuales.</p></article>`;
          }
          const delta = Number(draw.delta_right_vote_pp || 0);
          const absDelta = Math.abs(delta).toFixed(1);
          const deltaPhrase = delta <= -0.35
            ? `bajan <strong>${absDelta} puntos</strong> frente al promedio de encuestas`
            : delta >= 0.35
              ? `suben <strong>${absDelta} puntos</strong> frente al promedio de encuestas`
              : `se sitúan <strong>en línea (${delta >= 0 ? "+" : ""}${delta.toFixed(1)} pp)</strong> con el promedio de encuestas`;
          const seatsMap = draw.seats || {}, sharesMap = draw.shares || {};
          const legendHtml = SCENARIO_PARTNER_ORDER.filter(pid => Number(seatsMap[pid] || 0) > 0)
            .map(pid => `<span class="scen-partner-chip"><span class="scen-partner-sq" style="background:${pid === "JUNTS" ? "#6b7280" : pColor(pid)};"></span>${esc(pShort(pid))}</span>`).join("");
          const ppVote = Number(sharesMap.PP || 0) + Number(sharesMap.UPN_PP || 0);
          const drawTag = drawIdx === 0 ? `Simulación típica (medoide) · #${fmtInt(Number(draw.sim_index || 0) + 1)}` : `Tirada alternativa ${drawIdx + 1}/${draws.length} · #${fmtInt(Number(draw.sim_index || 0) + 1)}`;
          const cycleBtnHtml = draws.length > 1 ? `<button type="button" class="scen-cycle-btn tabular" data-cycle-scen="${esc(sc.key)}" title="Cambiar a otra simulación real de este escenario">Otra simulación (${drawIdx + 1}/${draws.length}) &#8635;</button>` : "";
          return `
            <article class="scen-card ${isFocused ? "focused" : ""}" data-scen-card="${esc(sc.key)}">
              <div class="scen-card-head">
                <div class="scen-card-title-wrap">
                  <h3 class="scen-card-title"><span class="scen-title-bar" style="background:${scCol};"></span><span>${esc(sc.card_title || sc.label)}</span></h3>
                  <p class="scen-card-sub">Escaños de una simulación del modelo en la que <strong>PP y Vox</strong> ${deltaPhrase}.</p>
                </div>
                <div class="scen-card-actions">
                  <span class="scen-prob-pill" style="background:${scCol};" title="${fmtInt(sc.count)} de ${fmtInt(data.n_sims)} simulaciones">${esc(probLabel)}</span>
                  ${cycleBtnHtml}
                </div>
              </div>
              <div class="scen-dumbbell-wrap">${buildDumbbellSvg(Number(draw.right_vote_pct || 0), baseVotePct, scCol)}</div>
              <div class="scen-partner-legend">${legendHtml}</div>
              <div>${buildCoalitionBarsSvg(draw, alliesNoJunts)}</div>
              <div class="scen-card-foot tabular">
                <span>Voto tirada: PP ${ppVote.toFixed(1)}% · PSOE ${Number(sharesMap.PSOE || 0).toFixed(1)}% · Vox ${Number(sharesMap.VOX || 0).toFixed(1)}%</span>
                <span>${esc(drawTag)}</span>
              </div>
            </article>
          `;
        }).join("");

        if (STATE.scenFilterKey === "all" && visible.length === 5) {
          cardsHtml += `
            <article class="scen-card scen-guide-card">
              <div>
                <h3 class="scen-card-title"><span class="scen-title-bar" style="background:#1c1917;"></span><span>Cómo se eligen estas simulaciones</span></h3>
                <ul class="scen-guide-list">
                  <li><strong>Tiradas reales de 350 escaños:</strong> cada tarjeta muestra una elección completa salida del simulador Monte Carlo jerárquico (Student-<em>t</em>, 52 circunscripciones LOREG Art. 163), preservando correlaciones territoriales y de bloque.</li>
                  <li><strong>Medoide típico por defecto:</strong> la primera simulación (1/5) es la tirada real más cercana a la mediana condicional de ese escenario.</li>
                  <li><strong>Explora variaciones:</strong> pulsa <em>Otra simulación</em> en cualquier tarjeta para recorrer 5 tiradas reales distintas dentro del mismo escenario, o pasa el cursor por cualquier bloque de color para ver sus escaños y voto exactos.</li>
                </ul>
              </div>
              <div class="scen-card-foot tabular">
                <span>Promedio encuestas PP + Vox: ${baseVotePct.toFixed(1)}%</span>
                <span>Base: ${fmtInt(data.n_sims)} simulaciones</span>
              </div>
            </article>
          `;
        }

        gridEl.innerHTML = cardsHtml;
        gridEl.querySelectorAll(".scen-cycle-btn").forEach(btn => {
          btn.addEventListener("click", () => {
            const k = btn.getAttribute("data-cycle-scen");
            const sc = scenarios.find(s => s.key === k);
            const len = sc && Array.isArray(sc.draws) ? sc.draws.length : 1;
            STATE.scenDrawIdx[k] = ((STATE.scenDrawIdx[k] || 0) + 1) % Math.max(1, len);
            renderScenarioCards();
          });
        });
        gridEl.querySelectorAll(".scen-bar-seg").forEach(seg => {
          const onShow = evt => {
            const party = seg.getAttribute("data-party") || "", seats = seg.getAttribute("data-seats") || "0", share = seg.getAttribute("data-share") || "";
            showTip(evt, `<strong>${esc(party)}</strong><br>${esc(seats)} escaños${share ? ` · ${esc(share)}` : ""}`);
          };
          seg.addEventListener("mouseenter", onShow);
          seg.addEventListener("mousemove", onShow);
          seg.addEventListener("click", onShow);
          seg.addEventListener("mouseleave", hideTip);
        });
      }
