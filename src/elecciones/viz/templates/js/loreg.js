      // LOREG Art. 163 exact client-side D'Hondt solver (including Art. 163.1.d equal-vote alternation)
      const PARTY_RANK_IDX = new Map(
        (DATA.party_order || []).map((pid, idx) => [pid, idx])
      );
      function canonicalCmp(a, b) {
        const ra = PARTY_RANK_IDX.has(a) ? PARTY_RANK_IDX.get(a) : 1e6;
        const rb = PARTY_RANK_IDX.has(b) ? PARTY_RANK_IDX.get(b) : 1e6;
        return (ra - rb) || String(a).localeCompare(String(b));
      }

      function allocateDistrictDhondtDetailed(seats, partyVotesObj, blankVotes, isCity) {
        let valid = Number(blankVotes || 0);
        const entries = [];
        for (const [p, vRaw] of Object.entries(partyVotesObj)) {
          const v = Number(vRaw || 0);
          if (v > 0) {
            valid += v;
            entries.push([p, v]);
          }
        }
        const alloc = {};
        const quotients = {};
        if (valid <= 0 || entries.length === 0) {
          return { seats: alloc, quotients, lastSeatBattle: null };
        }
        const elig = entries.filter(([, v]) => (isCity ? v > 0 : (v / valid) >= 0.03));
        if (elig.length === 0) {
          return { seats: alloc, quotients, lastSeatBattle: null };
        }
        elig.sort((a, b) => canonicalCmp(a[0], b[0]));

        let lastHolder = elig[0][0];
        let cutoffQuotient = 0;
        let equalVoteTies = 0;
        if (isCity) {
          elig.sort((a, b) => (b[1] - a[1]) || canonicalCmp(a[0], b[0]));
          lastHolder = elig[0][0];
          alloc[lastHolder] = seats;
          cutoffQuotient = elig[0][1];
        } else {
          for (const [p] of elig) alloc[p] = 0;
          for (let k = 0; k < seats; k++) {
            let bestP = elig[0][0];
            let bestQ = -1;
            let bestV = -1;
            let exactTies = [];
            for (const [p, v] of elig) {
              const q = v / (alloc[p] + 1);
              if (q > bestQ + 1e-12 || (Math.abs(q - bestQ) <= 1e-12 && v > bestV + 1e-12)) {
                bestQ = q;
                bestV = v;
                bestP = p;
                exactTies = [p];
              } else if (Math.abs(q - bestQ) <= 1e-12 && Math.abs(v - bestV) <= 1e-12) {
                exactTies.push(p);
              }
            }
            if (exactTies.length > 1) {
              exactTies.sort(canonicalCmp);
              bestP = exactTies[equalVoteTies % exactTies.length];
              equalVoteTies += 1;
            }
            alloc[bestP] += 1;
            lastHolder = bestP;
            cutoffQuotient = bestQ;
          }
        }

        for (const [p, v] of elig) {
          const maxD = isCity ? 1 : Math.min(seats, (alloc[p] || 0) + 1);
          const arr = [];
          for (let d = 1; d <= maxD; d++) arr.push(v / d);
          quotients[p] = arr;
        }

        const threshVotes = isCity ? 0 : 0.03 * valid;
        const runners = [];
        for (const [p, vp] of entries) {
          if (p === lastHolder) continue;
          if (vp <= 0 && entries.length > 10) continue;
          const nextD = isCity ? 1 : ((alloc[p] || 0) + 1);
          const reqVotes = Math.max(threshVotes, nextD * cutoffQuotient);
          const gapRaw = Math.max(0, reqVotes - vp);
          const gapPp = (100.0 * gapRaw) / valid;
          const gapAbs = valid > 10.0 ? Math.ceil(gapRaw) : 0;
          runners.push({ party: p, vote_gap_pp: gapPp, vote_gap_abs: gapAbs });
        }
        runners.sort((a, b) => (a.vote_gap_pp - b.vote_gap_pp) || (a.vote_gap_abs - b.vote_gap_abs) || canonicalCmp(a.party, b.party));
        return {
          seats: alloc,
          quotients,
          lastSeatBattle: {
            holder: lastHolder,
            cutoff_quotient: cutoffQuotient,
            runners_up: runners.slice(0, 3),
          },
        };
      }

      function allocateDistrictDhondt(seats, partyVotesObj, blankVotes, isCity) {
        return allocateDistrictDhondtDetailed(seats, partyVotesObj, blankVotes, isCity).seats;
      }

      function hamiltonSeats350(seatEntries) {
        const filtered = seatEntries.filter(([, v]) => v > 0);
        const total = filtered.reduce((acc, [, v]) => acc + v, 0);
        if (total <= 0) return {};
        const scale = 350 / total;
        const floors = {};
        const rems = [];
        let sumFloor = 0;
        for (const [pid, v] of filtered) {
          const exact = v * scale;
          const fl = Math.floor(exact);
          floors[pid] = fl;
          sumFloor += fl;
          rems.push({ pid, rem: exact - fl, val: v });
        }
        rems.sort((a, b) => b.rem - a.rem || b.val - a.val || canonicalCmp(a.pid, b.pid));
        let remSeats = 350 - sumFloor;
        for (let i = 0; i < remSeats && i < rems.length; i++) {
          floors[rems[i].pid] += 1;
        }
        return floors;
      }
