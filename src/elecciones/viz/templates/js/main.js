      // Application Bootstrap, Reactive Sync, Tabs, Live Blackout & Archival Lifecycle
      const TAB_KEYS = ["resumen", "escenarios", "mapa", "simulador", "encuestas"];
      const LEGACY_HASH_TO_TAB = {
        "resumen": "resumen", "sec-resumen": "resumen",
        "escenarios": "escenarios", "sec-escenarios": "escenarios", "sec-escenarios-cards": "escenarios",
        "sec-mayorias": "escenarios", "mayorias": "escenarios",
        "mapa": "mapa", "sec-cartograma": "mapa",
        "simulador": "simulador", "sec-whatif": "simulador",
        "encuestas": "encuestas", "sec-tendencia": "encuestas", "sec-encuestadoras": "encuestas", "sec-backtest": "encuestas",
      };

      function setHistogramMode(mode) {
        STATE.histMode = mode === "vote" ? "vote" : "scenarios";
        document.querySelectorAll("#hist-mode-toggle .seg-btn").forEach(b => {
          b.classList.toggle("active", b.getAttribute("data-histmode") === STATE.histMode);
        });
        const vScen = document.getElementById("hist-view-scenarios");
        const vVote = document.getElementById("hist-view-vote");
        if (vScen && vScen.classList) vScen.classList.toggle("active", STATE.histMode === "scenarios");
        if (vVote && vVote.classList) vVote.classList.toggle("active", STATE.histMode === "vote");
        hideTip();
      }

      function activateTab(tabKey, opts = {}) {
        const resolved = TAB_KEYS.includes(tabKey) ? tabKey : "resumen";
        STATE.activeTab = resolved;
        document.querySelectorAll("#subnav-links .tab-btn").forEach(btn => {
          const isAct = btn.getAttribute("data-tab") === resolved;
          btn.classList.toggle("active", isAct);
          if (typeof btn.setAttribute === "function") btn.setAttribute("aria-selected", isAct ? "true" : "false");
        });
        document.querySelectorAll(".tab-panel").forEach(panel => {
          panel.classList.toggle("active", panel.getAttribute("data-tab-panel") === resolved);
        });
        hideTip();
        if (opts.updateHash && typeof window !== "undefined" && window.history && typeof window.history.replaceState === "function") {
          try { window.history.replaceState(null, "", "#" + resolved); } catch (_) { /* ignore */ }
        }
        if (opts.scrollTop && typeof window !== "undefined" && typeof window.scrollTo === "function") {
          const subnav = document.querySelector(".subnav");
          const topY = subnav && typeof subnav.offsetTop === "number" ? Math.max(0, subnav.offsetTop - 4) : 0;
          if (typeof window.scrollY === "number" && window.scrollY > topY + 20) {
            window.scrollTo({ top: topY, behavior: "smooth" });
          }
        }
      }

      function resolveTabFromHash() {
        if (typeof window === "undefined" || !window.location || !window.location.hash) return null;
        const raw = String(window.location.hash).replace(/^#/, "").trim().toLowerCase();
        if (raw === "sec-mayorias" || raw === "mayorias") setHistogramMode("vote");
        return LEGACY_HASH_TO_TAB[raw] || null;
      }

      function syncModeButtons() {
        document.querySelectorAll("#engine-toggle .seg-btn").forEach(b => b.classList.toggle("active", b.getAttribute("data-engine") === STATE.engine));
        document.querySelectorAll("#cis-toggle .seg-btn").forEach(b => b.classList.toggle("active", b.getAttribute("data-cis") === STATE.cis));
      }

      function refreshInteractiveScenarioViews() {
        invalidateSolvedCache();
        renderHemicycleAndNational();
        updateWhatIfAndPact();
        renderScenarioHistogram();
        renderMajorityHistogram();
        renderCartogram();
        renderBattlegrounds();
        renderDistrictInspector();
      }

      const tabBtns = Array.from(document.querySelectorAll("#subnav-links .tab-btn"));
      tabBtns.forEach((btn, idx) => {
        btn.addEventListener("click", () => activateTab(btn.getAttribute("data-tab"), { updateHash: true, scrollTop: true }));
        btn.addEventListener("keydown", evt => {
          if (evt.key === "ArrowRight" || evt.key === "ArrowLeft") {
            evt.preventDefault();
            const target = tabBtns[(idx + (evt.key === "ArrowRight" ? 1 : -1) + tabBtns.length) % tabBtns.length];
            if (target) {
              activateTab(target.getAttribute("data-tab"), { updateHash: true, scrollTop: false });
              if (typeof target.focus === "function") target.focus();
            }
          }
        });
      });

      document.querySelectorAll("#hist-mode-toggle .seg-btn").forEach(btn => {
        btn.addEventListener("click", () => setHistogramMode(btn.getAttribute("data-histmode")));
      });

      const scenClearBtn = document.getElementById("btn-scen-clear-focus");
      if (scenClearBtn) {
        scenClearBtn.addEventListener("click", () => {
          STATE.scenFocusKey = null;
          STATE.scenFilterKey = "all";
          renderScenarioHistogram();
          renderScenarioCards();
        });
      }

      const histClearBtn = document.getElementById("btn-hist-clear-focus");
      if (histClearBtn) {
        histClearBtn.addEventListener("click", () => {
          STATE.histFocusCat = null;
          renderMajorityHistogram();
        });
      }

      document.querySelectorAll("#engine-toggle .seg-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          const eng = btn.getAttribute("data-engine");
          if (!ALLOWED_ENGINES.has(eng)) return;
          STATE.engine = eng;
          syncModeButtons();
          invalidateSolvedCache();
          renderWhatIfSliders();
          refreshInteractiveScenarioViews();
        });
      });

      document.querySelectorAll("#cis-toggle .seg-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          STATE.cis = btn.getAttribute("data-cis") === "without" ? "without" : "with";
          syncModeButtons();
          invalidateSolvedCache();
          renderWhatIfSliders();
          refreshInteractiveScenarioViews();
        });
      });

      const resetModeBtn = document.getElementById("btn-reset-mode");
      if (resetModeBtn) {
        resetModeBtn.addEventListener("click", () => {
          STATE.engine = BASE_ENGINE;
          STATE.cis = BASE_CIS;
          SLIDER_PARTIES.forEach(p => { STATE.swings[p] = 0.0; });
          syncModeButtons();
          invalidateSolvedCache();
          renderWhatIfSliders();
          refreshInteractiveScenarioViews();
        });
      }

      document.querySelectorAll("#map-mode-toggle .seg-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          const mm = btn.getAttribute("data-mapmode");
          STATE.mapMode = (mm === "margin" || mm === "en_juego") ? mm : "winner";
          document.querySelectorAll("#map-mode-toggle .seg-btn").forEach(b => b.classList.toggle("active", b === btn));
          renderCartogram();
        });
      });

      const resetSlidersBtn = document.getElementById("btn-reset-sliders");
      if (resetSlidersBtn) {
        resetSlidersBtn.addEventListener("click", () => {
          SLIDER_PARTIES.forEach(p => { STATE.swings[p] = 0.0; });
          invalidateSolvedCache();
          renderWhatIfSliders();
          refreshInteractiveScenarioViews();
        });
      }

      document.querySelectorAll("#pact-presets button").forEach(btn => {
        btn.addEventListener("click", () => applyPactPreset(btn.getAttribute("data-preset")));
      });

      const pollSearchEl = document.getElementById("pollster-search");
      if (pollSearchEl) {
        pollSearchEl.addEventListener("input", evt => {
          STATE.pollsterFilter = evt.target.value || "";
          renderPollsterTable();
        });
      }

      document.querySelectorAll("#pollster-table th.sortable").forEach(th => {
        const onSort = () => {
          const k = th.getAttribute("data-sort");
          if (STATE.pollsterSortKey === k) STATE.pollsterSortAsc = !STATE.pollsterSortAsc;
          else {
            STATE.pollsterSortKey = k;
            STATE.pollsterSortAsc = (k === "pollster" || k === "shrunk_mae" || k === "grade");
          }
          renderPollsterTable();
        };
        th.addEventListener("click", onSort);
        th.addEventListener("keydown", evt => {
          if (evt.key === "Enter" || evt.key === " ") { evt.preventDefault(); onSort(); }
        });
      });

      document.querySelectorAll("#bt-horizon-toggle .seg-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          STATE.btHorizon = btn.getAttribute("data-hor");
          document.querySelectorAll("#bt-horizon-toggle .seg-btn").forEach(b => b.classList.toggle("active", b === btn));
          renderBacktest();
        });
      });

      const districtSel = document.getElementById("district-select");
      if (districtSel) {
        districtSel.addEventListener("change", () => {
          STATE.selectedCpro = districtSel.value;
          renderCartogram();
          renderDistrictInspector();
        });
      }

      function renderFreshnessAge() {
        const ageEl = document.getElementById("freshness-age");
        const genIso = DATA.metadata && DATA.metadata.generated_at;
        if (!ageEl || !genIso) return;
        const ts = new Date(genIso).getTime();
        if (Number.isNaN(ts)) return;
        const diffMs = Date.now() - ts;
        if (diffMs < 0) { ageEl.textContent = "recién generado"; return; }
        const mins = Math.floor(diffMs / 60000), hrs = Math.floor(mins / 60), days = Math.floor(hrs / 24);
        if (mins < 2) ageEl.textContent = "hace un momento";
        else if (mins < 60) ageEl.textContent = `hace ${mins} min`;
        else if (hrs < 24) ageEl.textContent = `hace ${hrs} h`;
        else {
          ageEl.textContent = days === 1 ? "hace 1 día" : `hace ${days} días`;
          if (ageEl.classList && typeof ageEl.classList.add === "function") ageEl.classList.add("stale");
        }
      }

      if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
        let lastCompact = Number(window.innerWidth || 1280) <= 620;
        let resizeTimer = null;
        window.addEventListener("resize", () => {
          const nowCompact = Number(window.innerWidth || 1280) <= 620;
          if (nowCompact === lastCompact) return;
          lastCompact = nowCompact;
          const redraw = () => { renderScenarioHistogram(); renderMajorityHistogram(); renderTrendChart(); };
          if (typeof setTimeout === "function") {
            if (resizeTimer) clearTimeout(resizeTimer);
            resizeTimer = setTimeout(redraw, 120);
          } else redraw();
        });
        window.addEventListener("hashchange", () => {
          const fromHash = resolveTabFromHash();
          if (fromHash) activateTab(fromHash, { updateHash: false, scrollTop: false });
        });
        window.addEventListener("scroll", hideTip, { passive: true });
      }

      function getMadridCalendarDate(tsMs) {
        if (typeof Intl !== "undefined" && typeof Intl.DateTimeFormat === "function") {
          try {
            const parts = new Intl.DateTimeFormat("en-US", {
              timeZone: "Europe/Madrid", year: "numeric", month: "2-digit", day: "2-digit",
            }).formatToParts(new Date(tsMs));
            const byType = Object.fromEntries(parts.map(p => [p.type, p.value]));
            const y = Number(byType.year), m = Number(byType.month), d = Number(byType.day);
            if (y && m && d) return { year: y, month: m, day: d };
          } catch (_) { /* fallback */ }
        }
        const cet = new Date(tsMs + 3600000);
        return { year: cet.getUTCFullYear(), month: cet.getUTCMonth() + 1, day: cet.getUTCDate() };
      }

      function renderLiveStatusBadges(nowMs) {
        const ts = typeof nowMs === "number" ? nowMs : Date.now();
        const badge = document.getElementById("blackout-badge");
        const cdBadge = document.getElementById("countdown-badge");
        const archivalBanner = document.getElementById("archival-banner");
        if (DATA.metadata && (DATA.metadata.tracker_mode || DATA.metadata.cycle_id === "next")) {
          if (badge) {
            badge.classList.remove("badge-blackout");
            badge.classList.add("badge-ok");
            badge.textContent = "Si hubiera elecciones hoy · Calibración 29-N";
          }
          if (cdBadge) {
            cdBadge.textContent = "Nowcast continuo · Base 29-N";
            cdBadge.style.display = "";
          }
          if (archivalBanner && archivalBanner.classList) {
            archivalBanner.classList.toggle("visible", false);
          }
          return;
        }
        const startIso = (DATA.metadata && DATA.metadata.blackout_start_cet) || "2026-11-24T00:00:00+01:00";
        const endIso = (DATA.metadata && DATA.metadata.blackout_end_cet) || "2026-11-29T20:00:00+01:00";
        const startMs = Date.parse(startIso), endMs = Date.parse(endIso);
        if (!Number.isNaN(startMs) && !Number.isNaN(endMs)) {
          const isBlackout = ts >= startMs && ts < endMs;
          const isPre = ts < startMs;
          const isPost = ts >= endMs;
          if (badge) {
            badge.classList.toggle("badge-blackout", isBlackout);
            badge.classList.toggle("badge-ok", isPre);
            if (isBlackout) badge.textContent = "Veda Electoral Art. 69.7 LOREG activa";
            else if (isPre) badge.textContent = "Ventana pre-veda activa (hasta 23-N)";
            else badge.textContent = "Veda finalizada · Urnas cerradas (29-N 20:00 CET)";
          }
          if (archivalBanner && archivalBanner.classList) {
            archivalBanner.classList.toggle("visible", isPost);
          }
        }

        const elecIso = (DATA.metadata && DATA.metadata.election_date) || "2026-11-29";
        const elecMatch = /^(\d{4})-(\d{2})-(\d{2})$/.exec(elecIso);
        if (cdBadge && elecMatch) {
          const today = getMadridCalendarDate(ts);
          const todayUtc = Date.UTC(today.year, today.month - 1, today.day);
          const elecUtc = Date.UTC(Number(elecMatch[1]), Number(elecMatch[2]) - 1, Number(elecMatch[3]));
          const daysLeft = Math.round((elecUtc - todayUtc) / 86400000);
          if (daysLeft > 1) { cdBadge.textContent = `Faltan ${daysLeft} días`; cdBadge.style.display = ""; }
          else if (daysLeft === 1) { cdBadge.textContent = "Falta 1 día"; cdBadge.style.display = ""; }
          else if (daysLeft === 0) { cdBadge.textContent = "Hoy es jornada electoral (29-N)"; cdBadge.style.display = ""; }
          else cdBadge.style.display = "none";
        }
      }

      // INITIAL RENDER
      renderLiveStatusBadges();
      renderFreshnessAge();
      syncModeButtons();
      renderHemicycleAndNational();
      renderScenarioHistogram();
      renderScenarioCards();
      renderMajorityHistogram();
      renderDistrictSelect();
      renderCartogram();
      renderBattlegrounds();
      renderDistrictInspector();
      renderTrendToggles();
      renderTrendChart();
      renderWhatIfSliders();
      renderPactBuilderRows();
      updateWhatIfAndPact();
      renderInvestitureMcTable();
      renderPollsterTable();
      renderBacktest();
      const initialTab = resolveTabFromHash();
      if (initialTab) activateTab(initialTab, { updateHash: false, scrollTop: false });
