      // Unified counterfactual + 20-iter masked provincial IPF reactive store
      let _solvedCacheKey = "";
      let _solvedCacheVal = null;

      function cisStateKey(cisVal) {
        return cisVal === "without" ? "without_cis" : "with_cis";
      }

      function isCounterfactualMode() {
        return STATE.engine !== BASE_ENGINE || STATE.cis !== BASE_CIS;
      }

      function resolveStageMeanShares(engName, cisVal = STATE.cis) {
        const cKey = cisStateKey(cisVal);
        if (STAGE1_BY_MODE[cKey] && STAGE1_BY_MODE[cKey][engName]) {
          return STAGE1_BY_MODE[cKey][engName];
        }
        if (cisVal === BASE_CIS && STAGE1_CMP[engName] && STAGE1_CMP[engName].mean_shares) {
          return STAGE1_CMP[engName].mean_shares;
        }
        if (engName === "ensemble" && STAGE1_CMP.kernel && STAGE1_CMP.state_space) {
          const w = STAGE1_CMP.weights || { kernel: 0.45, state_space: 0.55 };
          const wk = Number(w.kernel || 0.45);
          const ws = Number(w.state_space || 0.55);
          const wt = Math.max(1e-12, wk + ws);
          const ks = STAGE1_CMP.kernel.mean_shares || {};
          const ss = STAGE1_CMP.state_space.mean_shares || {};
          const out = {};
          for (const pid of DATA.party_order) {
            const kv = Number(ks[pid] || 0);
            const sv = Number(ss[pid] !== undefined ? ss[pid] : kv);
            out[pid] = (wk * kv + ws * sv) / wt;
          }
          return out;
        }
        return Object.fromEntries(
          DATA.party_order.map(p => [p, Number(((DATA.national.vote_shares || {})[p] || {}).mean || 0)])
        );
      }

      function computeEngineCisMultipliers() {
        const mult = {};
        const baseShares = resolveStageMeanShares(BASE_ENGINE, BASE_CIS);
        const curShares = resolveStageMeanShares(STATE.engine, STATE.cis);
        const cisBase = CIS_SENS[cisStateKey(BASE_CIS)] || { mean_shares: {} };
        const cisCur = CIS_SENS[cisStateKey(STATE.cis)] || cisBase;
        const hasFullMode = Boolean(STAGE1_BY_MODE[cisStateKey(STATE.cis)] && STAGE1_BY_MODE[cisStateKey(STATE.cis)][STATE.engine]);

        for (const pid of DATA.party_order) {
          const bE = Number(baseShares[pid] || 0);
          const cE = Number(curShares[pid] !== undefined ? curShares[pid] : bE);
          let ratio = bE > 1e-5 ? cE / bE : 1.0;
          if (!hasFullMode) {
            const bC = Number((cisBase.mean_shares || {})[pid] || 0);
            const cC = Number((cisCur.mean_shares || {})[pid] || bC);
            const rC = bC > 1e-5 ? cC / bC : 1.0;
            ratio *= rC;
          }
          mult[pid] = Math.max(0.25, Math.min(3.0, ratio));
        }
        return mult;
      }

      function getModeBaseDistrictMap() {
        const cKey = cisStateKey(STATE.cis);
        const pre = (CF_STAGE2[cKey] && CF_STAGE2[cKey][STATE.engine]) || null;
        if (pre) {
          return { map: pre, isExactStage2: true };
        }
        const mult = computeEngineCisMultipliers();
        const fallback = {};
        for (const con of DATA.constituencies) {
          const row = { _blank: Number(con.blank_share || 0) };
          let sumCand = 0;
          for (const [p, s] of Object.entries(con.final_shares || {})) {
            if (s <= 0) continue;
            const adj = Math.max(1e-5, Number(s) * (mult[p] !== undefined ? mult[p] : 1.0));
            row[p] = adj;
            sumCand += adj;
          }
          const targetCand = Math.max(0.85, 1.0 - row._blank);
          if (sumCand > 0) {
            for (const p of Object.keys(row)) {
              if (p !== "_blank") row[p] = (row[p] / sumCand) * targetCand;
            }
          }
          fallback[con.cpro] = row;
        }
        return { map: fallback, isExactStage2: false };
      }

      // 20-iteration masked IPF matching target national shares while preserving BOE M_{c,p} zeros and linking UPN_PP -> PP
      function solveModeAndSwings() {
        const key = `${STATE.engine}|${STATE.cis}|${SLIDER_PARTIES.map(p => Number(STATE.swings[p] || 0).toFixed(2)).join(",")}`;
        if (_solvedCacheKey === key && _solvedCacheVal) return _solvedCacheVal;

        const { map: baseDistMap, isExactStage2 } = getModeBaseDistrictMap();
        const movedParties = SLIDER_PARTIES.filter(p => Math.abs(Number(STATE.swings[p] || 0)) > 1e-6);
        const movedCount = movedParties.length;

        const W_list = [];
        const baseBlankList = [];
        const A = [];
        const modeNatVotes = {};
        let totValid = 0;

        for (const con of DATA.constituencies) {
          const w = Number(con.validos_prior || 100000);
          totValid += w;
          W_list.push(w);
          const rawRow = baseDistMap[con.cpro] || con.final_shares || {};
          const blk = Number(rawRow._blank !== undefined ? rawRow._blank : (con.blank_share || 0));
          baseBlankList.push(blk);
          const seedRow = {};
          for (const [p, shRaw] of Object.entries(rawRow)) {
            if (p === "_blank") continue;
            const sh = Number(shRaw || 0);
            if (sh <= 0) continue;
            seedRow[p] = sh * w;
            modeNatVotes[p] = (modeNatVotes[p] || 0) + sh * w;
          }
          A.push(seedRow);
        }

        const modeNatShares = {};
        for (const [p, vw] of Object.entries(modeNatVotes)) {
          modeNatShares[p] = totValid > 0 ? vw / totValid : 0;
        }

        if (movedCount > 0) {
          // Build target national share vector respecting UPN_PP <-> PP linkage & total valid candidate mass
          const totalBlankVotes = baseBlankList.reduce((acc, b, idx) => acc + b * W_list[idx], 0);
          const totalCandMass = Math.max(0.80, 1.0 - (totValid > 0 ? totalBlankVotes / totValid : 0));
          const movedSet = new Set(movedParties);
          const targetNatShares = {};
          let movedSum = 0;
          for (const p of movedParties) {
            const baseS = Number(modeNatShares[p] || 0);
            const deltaS = Number(STATE.swings[p] || 0) / 100.0;
            const tS = Math.max(0.0002, baseS + deltaS);
            targetNatShares[p] = tS;
            movedSum += tS;
          }
          // Link UPN_PP swing proportionally to PP swing
          if (movedSet.has("PP") && (modeNatShares.UPN_PP || 0) > 0 && (modeNatShares.PP || 0) > 1e-5) {
            const ppRatio = targetNatShares.PP / modeNatShares.PP;
            targetNatShares.UPN_PP = Math.max(0.0001, modeNatShares.UPN_PP * ppRatio);
            movedSet.add("UPN_PP");
            movedSum += targetNatShares.UPN_PP;
          }
          if (movedSum > totalCandMass * 0.96 && movedSum > 0) {
            const clampScale = (totalCandMass * 0.96) / movedSum;
            for (const p of movedSet) targetNatShares[p] *= clampScale;
            movedSum = totalCandMass * 0.96;
          }
          const remCand = Math.max(0.01, totalCandMass - movedSum);
          let unmovedBaseSum = 0;
          for (const [p, s] of Object.entries(modeNatShares)) {
            if (!movedSet.has(p)) unmovedBaseSum += s;
          }
          const unmovedScale = unmovedBaseSum > 1e-9 ? remCand / unmovedBaseSum : 1.0;
          for (const [p, s] of Object.entries(modeNatShares)) {
            if (!movedSet.has(p)) targetNatShares[p] = s * unmovedScale;
          }

          const colTargetVotes = {};
          for (const [p, s] of Object.entries(targetNatShares)) {
            colTargetVotes[p] = s * totValid;
          }
          const activeParties = Object.keys(modeNatVotes);
          const rowTargetVotes = W_list.map((w, idx) => w * Math.max(0.85, 1.0 - baseBlankList[idx]));

          // 20-iteration masked Iterative Proportional Fitting (strict mask M_{c,p} preservation)
          for (let it = 0; it < 20; it++) {
            for (const p of activeParties) {
              let cSum = 0;
              for (let i = 0; i < A.length; i++) {
                if (A[i][p]) cSum += A[i][p];
              }
              const tgt = colTargetVotes[p] || 0;
              if (cSum > 0 && tgt >= 0) {
                const fac = tgt / cSum;
                for (let i = 0; i < A.length; i++) {
                  if (A[i][p]) A[i][p] *= fac;
                }
              }
            }
            for (let i = 0; i < A.length; i++) {
              const row = A[i];
              let rSum = 0;
              for (const p of Object.keys(row)) rSum += row[p];
              if (rSum > 0) {
                const fac = rowTargetVotes[i] / rSum;
                for (const p of Object.keys(row)) row[p] *= fac;
              }
            }
          }
        }

        const natSeats = {};
        const natVotes = {};
        const distResults = [];
        for (let i = 0; i < DATA.constituencies.length; i++) {
          const con = DATA.constituencies[i];
          const w = W_list[i];
          const blk = baseBlankList[i];
          const rowVotes = A[i];
          const normShares = {};
          const seatVotes = {};
          let effBlank = blk * w;
          for (const [p, v] of Object.entries(rowVotes)) {
            normShares[p] = w > 0 ? v / w : 0;
            if (p === "OTROS") effBlank += v;
            else seatVotes[p] = v;
            natVotes[p] = (natVotes[p] || 0) + v;
          }
          const isCity = con.cpro === "51" || con.cpro === "52";
          const dRes = allocateDistrictDhondtDetailed(con.seats_2026, seatVotes, effBlank, isCity);
          for (const [p, sc] of Object.entries(dRes.seats)) {
            natSeats[p] = (natSeats[p] || 0) + sc;
          }
          distResults.push({
            cpro: con.cpro,
            blank_share: blk,
            seats: dRes.seats,
            shares: normShares,
            quotients: dRes.quotients,
            lastSeatBattle: dRes.lastSeatBattle,
          });
        }

        const natShares = {};
        for (const [p, vw] of Object.entries(natVotes)) {
          natShares[p] = totValid > 0 ? vw / totValid : 0;
        }
        _solvedCacheKey = key;
        _solvedCacheVal = {
          natSeats,
          natShares,
          modeNatShares,
          distResults,
          movedCount,
          isExactStage2,
          isCounterfactual: isCounterfactualMode(),
          isModified: isCounterfactualMode() || movedCount > 0,
        };
        return _solvedCacheVal;
      }

      function invalidateSolvedCache() {
        _solvedCacheKey = "";
        _solvedCacheVal = null;
      }
