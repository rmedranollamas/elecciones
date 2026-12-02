      const DATA = JSON.parse(document.getElementById("elecciones-data").textContent);
      const PARTY_META = DATA.national.party_meta || {};
      const CONST_META = DATA.national.constituency_meta || {};
      const STAGE1_CMP = DATA.national.stage1_comparison || {};
      const STAGE1_BY_MODE = DATA.national.stage1_by_mode || {};
      const CF_STAGE2 = DATA.national.counterfactual_stage2 || {};
      const CIS_SENS = DATA.national.cis_sensitivity || {};

      const RIGHT_PARTIES = new Set(["PP", "UPN_PP", "VOX", "SALF", "AC"]);
      const LEFT_PARTIES = new Set([
        "ADELANTE", "PODEMOS", "CUP", "EH_BILDU", "FA", "COMPROMIS_FV",
        "ARA_MES", "UPC", "BNG", "ERC", "PSOE"
      ]);
      const HEMICYCLE_ORDER = [
        "ADELANTE", "PODEMOS", "CUP", "EH_BILDU", "FA", "COMPROMIS_FV", "ARA_MES", "UPC",
        "BNG", "ERC", "PSOE", "TERUEL_EXISTE", "SORIA_YA", "UPL", "GEROA_BAI",
        "PACMA", "FO", "ALHORA", "OTROS", "PNV", "JUNTS", "CCA", "UPN_PP", "PP", "VOX", "SALF", "AC"
      ];

      const ALLOWED_ENGINES = new Set(["ensemble", "kernel", "state_space"]);
      const BASE_ENGINE = ALLOWED_ENGINES.has(DATA.metadata.engine) ? DATA.metadata.engine : "ensemble";
      const BASE_CIS = DATA.metadata.exclude_cis_headline ? "without" : "with";
      const SLIDER_PARTIES = [
        "PP", "PSOE", "VOX", "FA", "PODEMOS", "SALF",
        "COMPROMIS_FV", "ADELANTE", "ERC", "JUNTS", "PNV", "EH_BILDU"
      ];

      const STATE = {
        activeTab: "resumen",
        histMode: "scenarios",
        engine: BASE_ENGINE,
        cis: BASE_CIS,
        mapMode: "winner",
        selectedCpro: (DATA.battlegrounds && DATA.battlegrounds.length > 0) ? DATA.battlegrounds[0].cpro : "28",
        histFocusCat: null,
        scenFocusKey: null,
        scenFilterKey: "all",
        scenDrawIdx: {},
        hiddenTrendParties: new Set(),
        pollsterFilter: "",
        pollsterSortKey: "shrunk_mae",
        pollsterSortAsc: true,
        btHorizon: "global",
        swings: Object.fromEntries(SLIDER_PARTIES.map(p => [p, 0.0])),
        pactVotes: {
          PP: "yes", UPN_PP: "yes", VOX: "yes", CCA: "abs", SALF: "no",
          PSOE: "no", FA: "no", PODEMOS: "no", ERC: "no", JUNTS: "no",
          PNV: "no", EH_BILDU: "no", BNG: "no", COMPROMIS_FV: "no", ADELANTE: "no", UPC: "no", OTROS: "no"
        }
      };

      const tooltip = document.getElementById("tooltip");
      function showTip(evt, html) {
        if (!tooltip) return;
        tooltip.innerHTML = html;
        tooltip.style.display = "block";
        const winW = Number(window.innerWidth || 1280);
        const winH = Number(window.innerHeight || 800);
        const tipW = Math.min(280, winW - 16);
        const cx = evt && typeof evt.clientX === "number" ? evt.clientX : winW / 2;
        const cy = evt && typeof evt.clientY === "number" ? evt.clientY : 120;
        const x = Math.min(winW - tipW - 8, cx + 12);
        const y = Math.min(winH - 120, cy + 12);
        tooltip.style.left = Math.max(8, x) + "px";
        tooltip.style.top = Math.max(8, y) + "px";
      }
      function hideTip() {
        if (tooltip) tooltip.style.display = "none";
      }

      function esc(str) {
        return String(str == null ? "" : str)
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;")
          .replace(/'/g, "&#39;");
      }
      function safeHex(hex, fallback = "#64748B") {
        const s = String(hex || "").trim();
        return /^#[0-9A-Fa-f]{6}$/.test(s) ? esc(s) : fallback;
      }
      function pMeta(pid) {
        return PARTY_META[pid] || { short_name: pid, name: pid, color: "#64748B", bloc: "other" };
      }
      function pColor(pid) { return safeHex(pMeta(pid).color); }
      function pShort(pid) { return pMeta(pid).short_name || pid; }

      // WCAG 2.1 relative sRGB luminance contrast selection (L > 0.179 -> dark ink)
      function contrastInk(hex) {
        const h = safeHex(hex, "#64748B").slice(1);
        const toLin = hexPair => {
          const v = parseInt(hexPair, 16) / 255;
          return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
        };
        const r = toLin(h.slice(0, 2));
        const g = toLin(h.slice(2, 4));
        const b = toLin(h.slice(4, 6));
        const L = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        return L > 0.179 ? "#111827" : "#FFFFFF";
      }

      function fmtPct(unitVal, digits = 1) { return (Number(unitVal || 0) * 100).toFixed(digits) + "%"; }
      function fmtNum(val, digits = 1) { return Number(val || 0).toFixed(digits); }
      function fmtInt(val) { return Math.round(Number(val || 0)).toLocaleString("es-ES"); }
