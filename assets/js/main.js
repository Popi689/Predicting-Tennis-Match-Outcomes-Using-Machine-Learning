document.addEventListener("DOMContentLoaded", () => {
  // 1. Theme toggle
  const root = document.documentElement;
  const themeBtn = document.getElementById("themeToggle");
  const savedTheme = localStorage.getItem("tennis-blog-theme");
  if (savedTheme === "dark") {
    root.setAttribute("data-theme", "dark");
    if (themeBtn) themeBtn.textContent = "Light Mode";
  }

  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const isDark = root.getAttribute("data-theme") === "dark";
      if (isDark) {
        root.removeAttribute("data-theme");
        localStorage.setItem("tennis-blog-theme", "light");
        themeBtn.textContent = "Dark Mode";
      } else {
        root.setAttribute("data-theme", "dark");
        localStorage.setItem("tennis-blog-theme", "dark");
        themeBtn.textContent = "Light Mode";
      }
    });
  }

  // 2. Reading progress bar
  const progressBar = document.getElementById("progressBar");
  const updateProgress = () => {
    if (!progressBar) return;
    const scrollTop = window.scrollY;
    const docHeight = document.documentElement.scrollHeight - window.innerHeight;
    const pct = docHeight > 0 ? Math.min(100, Math.max(0, (scrollTop / docHeight) * 100)) : 0;
    progressBar.style.width = `${pct.toFixed(1)}%`;
  };
  window.addEventListener("scroll", updateProgress, { passive: true });
  updateProgress();

  // 3. Scrollspy for TOC
  const tocLinks = Array.from(document.querySelectorAll(".toc-list a"));
  const sections = tocLinks
    .map((link) => document.querySelector(link.getAttribute("href")))
    .filter(Boolean);

  if (sections.length > 0 && "IntersectionObserver" in window) {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            const id = entry.target.getAttribute("id");
            tocLinks.forEach((l) => {
              l.classList.toggle("active", l.getAttribute("href") === `#${id}`);
            });
          }
        });
      },
      { rootMargin: "-20% 0px -65% 0px" }
    );
    sections.forEach((sec) => observer.observe(sec));
  }

  // 4. Interactive Validation vs. Holdout Test metrics switcher
  const metricsData = {
    test: [
      { model: "Logistic Regression", type: "Linear (C=0.01)", acc: "65.57%", auc: "0.7187", loss: "0.6136", brier: "0.2134", best: true },
      { model: "HistGradientBoosting", type: "Gradient Boosting (depth=3)", acc: "65.57%", auc: "0.7156", loss: "0.6168", brier: "0.2145", best: false },
      { model: "MLP Neural Net", type: "Neural Network (64-32)", acc: "64.83%", auc: "0.7173", loss: "0.6159", brier: "0.2143", best: false },
      { model: "Random Forest", type: "Bagged Trees (depth=8)", acc: "64.97%", auc: "0.7138", loss: "0.6174", brier: "0.2149", best: false },
      { model: "Baseline: Pure Elo", type: "Rating Baseline", acc: "63.94%", auc: "0.6968", loss: "0.6317", brier: "0.2209", best: false },
      { model: "Baseline: ATP Rank", type: "Heuristic Baseline", acc: "63.98%", auc: "0.6970", loss: "0.6455", brier: "0.2249", best: false },
    ],
    val: [
      { model: "Logistic Regression", type: "Linear (C=0.01)", acc: "65.78%", auc: "0.7267", loss: "0.6061", brier: "0.2103", best: true },
      { model: "HistGradientBoosting", type: "Gradient Boosting (depth=3)", acc: "65.68%", auc: "0.7260", loss: "0.6082", brier: "0.2107", best: false },
      { model: "Random Forest", type: "Bagged Trees (depth=8)", acc: "65.55%", auc: "0.7241", loss: "0.6086", brier: "0.2113", best: false },
      { model: "MLP Neural Net", type: "Neural Network (64-32)", acc: "65.55%", auc: "0.7238", loss: "0.6088", brier: "0.2117", best: false },
      { model: "Baseline: Pure Elo", type: "Rating Baseline", acc: "64.08%", auc: "0.7025", loss: "0.6237", brier: "0.2181", best: false },
      { model: "Baseline: ATP Rank", type: "Heuristic Baseline", acc: "63.98%", auc: "0.6932", loss: "0.6463", brier: "0.2260", best: false },
    ],
  };

  const metricsBody = document.getElementById("metricsTableBody");
  const splitButtons = document.querySelectorAll("[data-split-btn]");
  const splitCaption = document.getElementById("splitCaption");

  const renderMetrics = (splitKey) => {
    if (!metricsBody) return;
    const rows = metricsData[splitKey] || metricsData.test;
    metricsBody.innerHTML = rows
      .map(
        (r) => `
      <tr class="${r.best ? "row-best" : ""}">
        <td>${r.model}${r.best ? ' <span class="pill pill-hit">Best</span>' : ""}</td>
        <td>${r.type}</td>
        <td>${r.acc}</td>
        <td>${r.auc}</td>
        <td>${r.loss}</td>
        <td>${r.brier}</td>
      </tr>`
      )
      .join("");
    if (splitCaption) {
      splitCaption.textContent =
        splitKey === "test"
          ? "Showing 2025–2026 Holdout Test Set (4,359 played ATP matches)"
          : "Showing 2024 Validation Set (3,054 played ATP matches)";
    }
  };

  splitButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      splitButtons.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderMetrics(btn.getAttribute("data-split-btn"));
    });
  });
  renderMetrics("test");

  // 5. Lightbox for figures
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightboxImg");
  const lightboxCaption = document.getElementById("lightboxCaption");
  const lightboxClose = document.getElementById("lightboxClose");

  document.querySelectorAll(".figure-card img").forEach((img) => {
    img.addEventListener("click", () => {
      if (!lightbox || !lightboxImg || !lightboxCaption) return;
      lightboxImg.src = img.src;
      lightboxImg.alt = img.alt;
      const figCap = img.closest(".figure-card")?.querySelector(".figure-caption");
      lightboxCaption.textContent = figCap ? figCap.textContent : img.alt;
      lightbox.classList.add("open");
    });
  });

  const closeLightbox = () => {
    if (lightbox) lightbox.classList.remove("open");
  };

  if (lightboxClose) lightboxClose.addEventListener("click", closeLightbox);
  if (lightbox) {
    lightbox.addEventListener("click", (e) => {
      if (e.target === lightbox) closeLightbox();
    });
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeLightbox();
  });

  // 6. Interactive Matchup Predictor & Head-to-Head Explorer
  const predData = window.TENNIS_PREDICTOR_DATA;
  const selectA = document.getElementById("selectPlayerA");
  const selectB = document.getElementById("selectPlayerB");
  const searchA = document.getElementById("searchPlayerA");
  const searchB = document.getElementById("searchPlayerB");
  const swapBtn = document.getElementById("swapPlayersBtn");
  const selectSurface = document.getElementById("selectSurface");
  const selectBestOf = document.getElementById("selectBestOf");
  const selectTier = document.getElementById("selectTier");

  if (predData && selectA && selectB) {
    const players = predData.players || [];
    const h2hMap = predData.h2h || {};
    const model = predData.model;
    const playerById = new Map(players.map((p) => [String(p.id), p]));

    const findPlayerByName = (name) =>
      players.find((p) => p.name.toLowerCase() === name.toLowerCase()) ||
      players.find((p) => p.name.toLowerCase().includes(name.toLowerCase()));

    const populateSelect = (selectEl, filterText, selectedId) => {
      const q = (filterText || "").trim().toLowerCase();
      const filtered = q
        ? players.filter((p) => p.name.toLowerCase().includes(q) || (p.ioc || "").toLowerCase().includes(q))
        : players;
      const list = filtered.length > 0 ? filtered : players;
      selectEl.innerHTML = list
        .map((p) => `<option value="${p.id}">#${p.rank} ${p.name} (${p.ioc || "ATP"} · Elo ${Math.round(p.elo)})</option>`)
        .join("");
      if (selectedId && list.some((p) => String(p.id) === String(selectedId))) {
        selectEl.value = String(selectedId);
      }
    };

    const defaultA = findPlayerByName("Jannik Sinner") || players[0];
    const defaultB = findPlayerByName("Novak Djokovic") || players[1];
    populateSelect(selectA, "", defaultA ? defaultA.id : "");
    populateSelect(selectB, "", defaultB ? defaultB.id : "");

    const getH2H = (idA, idB) => {
      if (idA === idB) return [0, 0];
      if (idA < idB) {
        const pair = h2hMap[`${idA}_${idB}`];
        return pair ? [pair[0], pair[1]] : [0, 0];
      }
      const pair = h2hMap[`${idB}_${idA}`];
      return pair ? [pair[1], pair[0]] : [0, 0];
    };

    const computePrediction = (pa, pb, surface, bestOf, tier) => {
      const [h2hA, h2hB] = getH2H(pa.id, pb.id);
      const rankA = Math.max(1, Number(pa.rank));
      const rankB = Math.max(1, Number(pb.rank));
      const ptsA = Math.max(0, Number(pa.rank_pts));
      const ptsB = Math.max(0, Number(pb.rank_pts));
      const eloDiff = pa.elo - pb.elo;
      const surfEloDiff = pa.surf_elo[surface] - pb.surf_elo[surface];
      const ageDiff = pa.age !== null && pb.age !== null ? pa.age - pb.age : null;
      const htDiff = pa.ht !== null && pb.ht !== null ? pa.ht - pb.ht : null;

      const featMap = {
        elo_diff: eloDiff,
        surf_elo_diff: surfEloDiff,
        blended_elo_diff: 0.6 * eloDiff + 0.4 * surfEloDiff,
        log_rank_diff: Math.log(rankB) - Math.log(rankA),
        log_pts_diff: Math.log1p(ptsA) - Math.log1p(ptsB),
        career_wr_diff: pa.career_wr - pb.career_wr,
        wr_10_diff: pa.wr_10 - pb.wr_10,
        wr_25_diff: pa.wr_25 - pb.wr_25,
        surf_wr_15_diff: pa.surf_wr_15[surface] - pb.surf_wr_15[surface],
        ace_rate_diff: pa.ace_rate - pb.ace_rate,
        df_rate_diff: pa.df_rate - pb.df_rate,
        first_in_diff: pa.first_in - pb.first_in,
        first_won_diff: pa.first_won - pb.first_won,
        second_won_diff: pa.second_won - pb.second_won,
        bp_saved_diff: pa.bp_saved - pb.bp_saved,
        ret_won_diff: pa.ret_won - pb.ret_won,
        h2h_diff: h2hA - h2hB,
        exp_diff: Math.log1p(pa.matches_played) - Math.log1p(pb.matches_played),
        tourney_load_diff: 0,
        recent_21d_load_diff: 0,
        age_diff: ageDiff,
        ht_diff: htDiff,
        a_is_lefty: (pa.hand === "L" ? 1 : 0) - (pb.hand === "L" ? 1 : 0),
        is_best_of_5: bestOf === 5 ? 1 : 0,
        is_clay: surface === "Clay" ? 1 : 0,
        is_grass: surface === "Grass" ? 1 : 0,
        is_grand_slam: tier === "G" ? 1 : 0,
        is_masters: tier === "M" ? 1 : 0,
      };

      let zLogit = model.intercept;
      const contribs = [];
      for (let i = 0; i < model.feature_cols.length; i += 1) {
        const col = model.feature_cols[i];
        const rawVal = featMap[col];
        const val = rawVal === null || rawVal === undefined || Number.isNaN(rawVal) ? model.medians[i] : rawVal;
        const z = (val - model.scaler_mean[i]) / model.scaler_scale[i];
        const contrib = model.coef[i] * z;
        zLogit += contrib;
        contribs.push({ label: model.feature_labels[i], contrib });
      }
      const probA = 1 / (1 + Math.exp(-zLogit));
      contribs.sort((x, y) => Math.abs(y.contrib) - Math.abs(x.contrib));
      return { probA, probB: 1 - probA, h2hA, h2hB, topDrivers: contribs.slice(0, 6) };
    };

    const renderPredictor = () => {
      const pa = playerById.get(selectA.value) || players[0];
      const pb = playerById.get(selectB.value) || players[1];
      if (!pa || !pb) return;

      const surface = selectSurface.value;
      const bestOf = Number(selectBestOf.value);
      const tier = selectTier.value;

      const res = computePrediction(pa, pb, surface, bestOf, tier);
      const pctA = (res.probA * 100).toFixed(1);
      const pctB = (res.probB * 100).toFixed(1);

      document.getElementById("nameA").textContent = pa.name;
      document.getElementById("metaA").textContent = `Rank #${pa.rank} · ${pa.ioc || "ATP"} · ${pa.hand}-handed`;
      document.getElementById("nameB").textContent = pb.name;
      document.getElementById("metaB").textContent = `Rank #${pb.rank} · ${pb.ioc || "ATP"} · ${pb.hand}-handed`;
      document.getElementById("h2hPill").textContent = `2018–2026 H2H: ${res.h2hA} – ${res.h2hB}`;

      document.getElementById("probBarA").style.width = `${pctA}%`;
      document.getElementById("probTextA").textContent = `${pa.name}: ${pctA}%`;
      document.getElementById("probTextB").textContent = `${pb.name}: ${pctB}%`;

      const summaryEl = document.getElementById("predSummary");
      if (pa.id === pb.id) {
        summaryEl.textContent = "Select two different players to compare distinct profiles (identical players yield an exact 50.0% / 50.0% split).";
      } else {
        const fav = res.probA >= 0.5 ? pa.name : pb.name;
        const favPct = Math.max(res.probA, res.probB) * 100;
        summaryEl.innerHTML = `Model favors <strong>${fav}</strong> at <strong>${favPct.toFixed(1)}%</strong> on <strong>${surface}</strong> (Best-of-${bestOf}).`;
      }

      document.getElementById("driversGrid").innerHTML = res.topDrivers
        .map((d) => {
          const pos = d.contrib >= 0;
          const sign = pos ? "+" : "";
          return `<div class="driver-chip"><span>${d.label}</span><span class="${pos ? "driver-pos" : "driver-neg"}">${sign}${d.contrib.toFixed(3)}</span></div>`;
        })
        .join("");

      document.getElementById("thPlayerA").textContent = pa.name;
      document.getElementById("thPlayerB").textContent = pb.name;

      const statRows = [
        ["ATP Rank (Points)", `#${pa.rank} (${pa.rank_pts.toLocaleString()} pts)`, `#${pb.rank} (${pb.rank_pts.toLocaleString()} pts)`],
        ["Overall Elo Rating", pa.elo.toFixed(1), pb.elo.toFixed(1)],
        [`${surface} Elo Rating`, pa.surf_elo[surface].toFixed(1), pb.surf_elo[surface].toFixed(1)],
        ["2018–2026 Record (Matches)", `${pa.wins}W / ${pa.matches_played}M (${(pa.career_wr * 100).toFixed(1)}%)`, `${pb.wins}W / ${pb.matches_played}M (${(pb.career_wr * 100).toFixed(1)}%)`],
        ["Last-25 Match Win Rate", `${(pa.wr_25 * 100).toFixed(1)}%`, `${(pb.wr_25 * 100).toFixed(1)}%`],
        [`${surface} Form (Last 15)`, `${(pa.surf_wr_15[surface] * 100).toFixed(1)}%`, `${(pb.surf_wr_15[surface] * 100).toFixed(1)}%`],
        ["1st Serve In % / Won %", `${(pa.first_in * 100).toFixed(1)}% / ${(pa.first_won * 100).toFixed(1)}%`, `${(pb.first_in * 100).toFixed(1)}% / ${(pb.first_won * 100).toFixed(1)}%`],
        ["2nd Serve Won % / BP Saved %", `${(pa.second_won * 100).toFixed(1)}% / ${(pa.bp_saved * 100).toFixed(1)}%`, `${(pb.second_won * 100).toFixed(1)}% / ${(pb.bp_saved * 100).toFixed(1)}%`],
        ["Ace Rate / Return Pts Won %", `${(pa.ace_rate * 100).toFixed(1)}% / ${(pa.ret_won * 100).toFixed(1)}%`, `${(pb.ace_rate * 100).toFixed(1)}% / ${(pb.ret_won * 100).toFixed(1)}%`],
        ["Age / Height", `${pa.age ?? "—"} yrs · ${pa.ht ?? "—"} cm`, `${pb.age ?? "—"} yrs · ${pb.ht ?? "—"} cm`],
      ];

      document.getElementById("compareTableBody").innerHTML = statRows
        .map(([label, valA, valB]) => `<tr><td><strong>${label}</strong></td><td>${valA}</td><td>${valB}</td></tr>`)
        .join("");
    };

    searchA.addEventListener("input", () => {
      populateSelect(selectA, searchA.value, selectA.value);
      renderPredictor();
    });
    searchB.addEventListener("input", () => {
      populateSelect(selectB, searchB.value, selectB.value);
      renderPredictor();
    });
    [selectA, selectB, selectSurface, selectBestOf, selectTier].forEach((el) => {
      el.addEventListener("change", renderPredictor);
    });

    swapBtn.addEventListener("click", () => {
      const prevA = selectA.value;
      const prevB = selectB.value;
      searchA.value = "";
      searchB.value = "";
      populateSelect(selectA, "", prevB);
      populateSelect(selectB, "", prevA);
      renderPredictor();
    });

    document.querySelectorAll("[data-preset-a]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const pa = findPlayerByName(btn.getAttribute("data-preset-a"));
        const pb = findPlayerByName(btn.getAttribute("data-preset-b"));
        searchA.value = "";
        searchB.value = "";
        if (pa) populateSelect(selectA, "", pa.id);
        if (pb) populateSelect(selectB, "", pb.id);
        selectSurface.value = btn.getAttribute("data-surface") || "Hard";
        selectBestOf.value = btn.getAttribute("data-bestof") || "5";
        selectTier.value = btn.getAttribute("data-tier") || "G";
        renderPredictor();
      });
    });

    renderPredictor();
  }
});
