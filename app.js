/* ==========================================================================
   CLV Intelligence Studio — Client-Side OLS Engine & Interactive UI
   ========================================================================== */

(function () {
  "use strict";

  const META = window.CLV_MODEL_META;
  const CUSTOMERS = window.CLV_CUSTOMERS || [];
  const STORAGE_KEY_PROFILE = "clv_studio_profile_v1";
  const STORAGE_KEY_SCENARIOS = "clv_studio_scenarios_v1";
  const STORAGE_KEY_SLIDERS = "clv_studio_sliders_v1";

  const ROLE_OPTIONS = [
    "AI & Data Science Engineer",
    "Growth Product Manager",
    "Customer Retention Analyst",
    "VP of E-Commerce Strategy",
  ];

  const PRESETS = {
    vip: { name: "💎 Platinum Mobile VIP", sLen: 36.0, appT: 15.0, webT: 35.0, memL: 5.5 },
    omni: { name: "🚀 Loyal Omnichannel", sLen: 34.5, appT: 13.5, webT: 37.5, memL: 4.5 },
    new: { name: "🌱 New Web Visitor", sLen: 31.0, appT: 9.5, webT: 39.5, memL: 1.2 },
    base: { name: "🔄 Dataset Baseline", sLen: 33.0, appT: 12.0, webT: 37.0, memL: 3.5 },
  };

  function formatNow() {
    const d = new Date();
    return d.toLocaleString("en-GB", {
      day: "2-digit",
      month: "short",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
      hour12: true,
    });
  }

  function loadJson(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch {
      return fallback;
    }
  }

  function saveJson(key, val) {
    try {
      localStorage.setItem(key, JSON.stringify(val));
    } catch {
      // Ignore storage quota / private-mode errors
    }
  }

  const state = {
    profile: loadJson(STORAGE_KEY_PROFILE, {
      signedIn: true,
      name: "Yash Saini",
      email: "yash.saini@analytics.io",
      role: "AI & Data Science Engineer",
      loginTime: formatNow(),
    }),
    sliders: loadJson(STORAGE_KEY_SLIDERS, {
      sessionLength: 34.0,
      timeOnApp: 12.0,
      timeOnWeb: 36.0,
      membershipLength: 3.5,
      discountRate: 85,
      activePreset: "Custom Live Configuration",
    }),
    scenarios: loadJson(STORAGE_KEY_SCENARIOS, []),
  };

  /* ------------------------------------------------------------------------
     OLS Prediction & Helper Math (matches scikit-learn StandardScaler + OLS)
     ------------------------------------------------------------------------ */
  function predictCLV(sLen, appT, webT, memL) {
    const vals = [sLen, appT, webT, memL];
    const means = META.scaler_mean;
    const scales = META.scaler_scale;
    const coefs = META.feature_cols.map((c) => META.scaled_coefficients[c]);
    let pred = META.intercept;
    for (let i = 0; i < 4; i++) {
      pred += ((vals[i] - means[i]) / scales[i]) * coefs[i];
    }
    return pred;
  }

  function getContributions(sLen, appT, webT, memL) {
    const vals = [sLen, appT, webT, memL];
    const means = META.scaler_mean;
    const scales = META.scaler_scale;
    const coefs = META.feature_cols.map((c) => META.scaled_coefficients[c]);
    return vals.map((v, i) => ((v - means[i]) / scales[i]) * coefs[i]);
  }

  function getCustomerTier(clv) {
    if (clv >= 600) return { label: "💎 Platinum VIP", color: "#34d399" };
    if (clv >= 520) return { label: "🥇 Gold Growth", color: "#fbbf24" };
    if (clv >= 440) return { label: "🥈 Silver Core", color: "#38bdf8" };
    return { label: "🌱 Bronze Starter", color: "#f87171" };
  }

  function getPercentileRank(pred) {
    if (!CUSTOMERS.length) {
      return Math.min(99.9, Math.max(1.0, 50 + (pred - META.intercept) * 0.35));
    }
    let below = 0;
    for (let i = 0; i < CUSTOMERS.length; i++) {
      if (CUSTOMERS[i]["Yearly Amount Spent"] < pred) below++;
    }
    return (below / CUSTOMERS.length) * 100;
  }

  function fmtCurrency(n, decimals = 2) {
    return (
      "$" +
      Number(n).toLocaleString("en-US", {
        minimumFractionDigits: decimals,
        maximumFractionDigits: decimals,
      })
    );
  }

  function fmtSignedCurrency(n, decimals = 2) {
    const sign = n >= 0 ? "+" : "-";
    return sign + fmtCurrency(Math.abs(n), decimals);
  }

  function clip(v, lo, hi) {
    return Math.min(hi, Math.max(lo, v));
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  let toastTimer = null;
  function showToast(msg) {
    const el = document.getElementById("toast");
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 2800);
  }

  /* ------------------------------------------------------------------------
     Sidebar Account Rendering
     ------------------------------------------------------------------------ */
  function renderAccount() {
    const container = document.getElementById("sidebarAccountArea");
    const heroPill = document.getElementById("heroUserPill");
    const p = state.profile;

    heroPill.textContent = p.signedIn ? `👤 ${p.name}` : "👤 Guest Mode";

    if (p.signedIn) {
      const initials =
        p.name
          .trim()
          .split(/\s+/)
          .slice(0, 2)
          .map((w) => w[0]?.toUpperCase() || "")
          .join("") || "YS";

      const roleOpts = ROLE_OPTIONS.map(
        (r) => `<option value="${escapeHtml(r)}" ${r === p.role ? "selected" : ""}>${escapeHtml(r)}</option>`
      ).join("");

      container.innerHTML = `
        <div class="sidebar-profile">
          <div class="avatar-circle">${escapeHtml(initials)}</div>
          <div class="profile-name">${escapeHtml(p.name)}</div>
          <div class="profile-role">${escapeHtml(p.role)}</div>
          <div class="profile-email">${escapeHtml(p.email)}</div>
        </div>
        <details class="expander" style="margin-top:0.65rem;">
          <summary>⚙️ Edit Profile / Switch Account</summary>
          <div class="expander-body">
            <div class="control-group" style="margin-bottom:0.6rem;">
              <label class="sidebar-caption" style="display:block;margin-bottom:3px;">Full Name</label>
              <input type="text" id="editProfileName" value="${escapeHtml(p.name)}" />
            </div>
            <div class="control-group" style="margin-bottom:0.6rem;">
              <label class="sidebar-caption" style="display:block;margin-bottom:3px;">Email Address</label>
              <input type="email" id="editProfileEmail" value="${escapeHtml(p.email)}" />
            </div>
            <div class="control-group" style="margin-bottom:0.75rem;">
              <label class="sidebar-caption" style="display:block;margin-bottom:3px;">Workspace Role</label>
              <select id="editProfileRole">${roleOpts}</select>
            </div>
            <div class="preset-grid">
              <button class="btn btn-primary btn-sm" id="saveProfileBtn" type="button">Save Profile</button>
              <button class="btn btn-sm" id="signOutBtn" type="button">Sign Out</button>
            </div>
          </div>
        </details>
      `;

      document.getElementById("saveProfileBtn").addEventListener("click", () => {
        state.profile.name = document.getElementById("editProfileName").value.trim() || "User";
        state.profile.email = document.getElementById("editProfileEmail").value.trim() || "user@company.com";
        state.profile.role = document.getElementById("editProfileRole").value;
        saveJson(STORAGE_KEY_PROFILE, state.profile);
        renderAccount();
        renderSavedScenarios();
        showToast("Profile updated!");
      });

      document.getElementById("signOutBtn").addEventListener("click", () => {
        state.profile.signedIn = false;
        saveJson(STORAGE_KEY_PROFILE, state.profile);
        renderAccount();
        renderSavedScenarios();
      });
    } else {
      const roleOpts = ROLE_OPTIONS.map((r) => `<option value="${escapeHtml(r)}">${escapeHtml(r)}</option>`).join("");
      container.innerHTML = `
        <p class="sidebar-caption" style="color:#93c5fd;">Sign in to unlock personalized workspace attribution.</p>
        <div class="control-group" style="margin-bottom:0.55rem;">
          <input type="text" id="loginName" placeholder="Full Name (e.g., Yash Saini)" />
        </div>
        <div class="control-group" style="margin-bottom:0.55rem;">
          <input type="email" id="loginEmail" placeholder="Email (name@domain.com)" />
        </div>
        <div class="control-group" style="margin-bottom:0.65rem;">
          <select id="loginRole">${roleOpts}</select>
        </div>
        <button class="btn btn-primary btn-full btn-sm" id="signInBtn" type="button">🔐 Sign In to Studio</button>
      `;

      document.getElementById("signInBtn").addEventListener("click", () => {
        state.profile = {
          signedIn: true,
          name: document.getElementById("loginName").value.trim() || "Yash Saini",
          email: document.getElementById("loginEmail").value.trim() || "yash.saini@analytics.io",
          role: document.getElementById("loginRole").value,
          loginTime: formatNow(),
        };
        saveJson(STORAGE_KEY_PROFILE, state.profile);
        renderAccount();
        renderSavedScenarios();
        showToast(`Signed in as ${state.profile.name}`);
      });
    }
  }

  /* ------------------------------------------------------------------------
     SVG Charts (Zero External Dependencies, Crisp Retina Rendering)
     ------------------------------------------------------------------------ */
  function renderContributionChart(contributions, labels) {
    const W = 640;
    const H = 220;
    const padL = 160;
    const padR = 78;
    const padT = 14;
    const padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxAbs = Math.max(25, ...contributions.map((v) => Math.abs(v))) * 1.18;
    const zeroX = padL + plotW / 2;
    const rowH = plotH / contributions.length;

    let barsSvg = "";
    contributions.forEach((val, idx) => {
      const cy = padT + idx * rowH + rowH / 2;
      const barH = Math.min(26, rowH * 0.58);
      const barW = (Math.abs(val) / maxAbs) * (plotW / 2);
      const x = val >= 0 ? zeroX : zeroX - barW;
      const color = val >= 0 ? "#10b981" : "#f43f5e";
      const labelX = val >= 0 ? zeroX + barW + 7 : zeroX - barW - 7;
      const anchor = val >= 0 ? "start" : "end";

      barsSvg += `
        <text x="${padL - 10}" y="${cy + 4}" text-anchor="end" fill="#e2e8f0" font-size="11.5">${escapeHtml(labels[idx])}</text>
        <rect x="${x.toFixed(1)}" y="${(cy - barH / 2).toFixed(1)}" width="${Math.max(1.5, barW).toFixed(1)}" height="${barH.toFixed(1)}" rx="4" fill="${color}" />
        <text x="${labelX.toFixed(1)}" y="${cy + 4}" text-anchor="${anchor}" fill="#f8fafc" font-size="11" font-weight="700">${fmtSignedCurrency(val)}</text>
      `;
    });

    const ticks = [-maxAbs * 0.8, -maxAbs * 0.4, 0, maxAbs * 0.4, maxAbs * 0.8];
    let ticksSvg = "";
    ticks.forEach((t) => {
      const tx = zeroX + (t / maxAbs) * (plotW / 2);
      ticksSvg += `
        <line x1="${tx.toFixed(1)}" y1="${padT}" x2="${tx.toFixed(1)}" y2="${H - padB}" stroke="${t === 0 ? "#64748b" : "#1e293b"}" stroke-dasharray="${t === 0 ? "4,3" : "2,3"}" stroke-width="${t === 0 ? 1.2 : 1}" />
        <text x="${tx.toFixed(1)}" y="${H - padB + 15}" text-anchor="middle" fill="#94a3b8" font-size="10">${t === 0 ? "$0" : (t > 0 ? "+" : "-") + "$" + Math.round(Math.abs(t))}</text>
      `;
    });

    document.getElementById("contribChartContainer").innerHTML = `
      <svg class="svg-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Feature contribution chart">
        ${ticksSvg}
        ${barsSvg}
        <text x="${zeroX}" y="${H - 4}" text-anchor="middle" fill="#94a3b8" font-size="10.5">Dollar Contribution Relative to Average Customer ($)</text>
      </svg>
    `;
  }

  function renderSensitivityChart(sLen, appT, webT, memL, basePred, postAppT, postPred) {
    const W = 760;
    const H = 270;
    const padL = 62;
    const padR = 26;
    const padT = 22;
    const padB = 42;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const appMin = 6.0;
    const appMax = 18.0;
    const steps = 36;
    const tenures = [
      { val: 2.0, color: "#38bdf8", label: "Tenure = 2.0 yrs" },
      { val: memL, color: "#10b981", label: `Current (${memL.toFixed(1)} yrs)` },
      { val: 6.0, color: "#f59e0b", label: "Tenure = 6.0 yrs" },
    ];

    const series = tenures.map((t) => {
      const pts = [];
      for (let i = 0; i <= steps; i++) {
        const a = appMin + ((appMax - appMin) * i) / steps;
        pts.push({ x: a, y: predictCLV(sLen, a, webT, t.val) });
      }
      return { ...t, pts };
    });

    const allY = series.flatMap((s) => s.pts.map((p) => p.y)).concat([basePred, postPred]);
    const yMin = Math.floor((Math.min(...allY) - 25) / 50) * 50;
    const yMax = Math.ceil((Math.max(...allY) + 25) / 50) * 50;

    const mapX = (x) => padL + ((x - appMin) / (appMax - appMin)) * plotW;
    const mapY = (y) => padT + plotH - ((y - yMin) / Math.max(1, yMax - yMin)) * plotH;

    let gridSvg = "";
    for (let i = 0; i <= 4; i++) {
      const yv = yMin + ((yMax - yMin) * i) / 4;
      const py = mapY(yv);
      gridSvg += `
        <line x1="${padL}" y1="${py.toFixed(1)}" x2="${W - padR}" y2="${py.toFixed(1)}" stroke="#1e293b" stroke-dasharray="3,3" />
        <text x="${padL - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" fill="#94a3b8" font-size="10">$${Math.round(yv)}</text>
      `;
    }
    for (let x = 6; x <= 18; x += 2) {
      const px = mapX(x);
      gridSvg += `
        <line x1="${px.toFixed(1)}" y1="${padT}" x2="${px.toFixed(1)}" y2="${H - padB}" stroke="#1e293b" stroke-dasharray="3,3" />
        <text x="${px.toFixed(1)}" y="${H - padB + 15}" text-anchor="middle" fill="#94a3b8" font-size="10">${x}m</text>
      `;
    }

    const linesSvg = series
      .map((s) => {
        const d = s.pts
          .map((p, idx) => `${idx === 0 ? "M" : "L"}${mapX(p.x).toFixed(1)},${mapY(p.y).toFixed(1)}`)
          .join(" ");
        return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.4" />`;
      })
      .join("");

    const bx = mapX(clip(appT, appMin, appMax));
    const by = mapY(basePred);
    const px = mapX(clip(postAppT, appMin, appMax));
    const py = mapY(postPred);

    const legendItems = [
      ...tenures.map((t) => ({ color: t.color, text: t.label, dot: false })),
      { color: "#ffffff", text: "Baseline", dot: true },
      { color: "#f43f5e", text: "Post-Campaign", dot: true },
    ];
    let legendSvg = "";
    let lx = padL + 8;
    legendItems.forEach((it) => {
      if (it.dot) {
        legendSvg += `<circle cx="${lx + 5}" cy="11" r="4" fill="${it.color}" />`;
      } else {
        legendSvg += `<line x1="${lx}" y1="11" x2="${lx + 12}" y2="11" stroke="${it.color}" stroke-width="2.6" />`;
      }
      legendSvg += `<text x="${lx + 17}" y="14.5" fill="#e2e8f0" font-size="10">${escapeHtml(it.text)}</text>`;
      lx += it.text.length * 6.1 + 34;
    });

    document.getElementById("sensitivityChartContainer").innerHTML = `
      <svg class="svg-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="CLV sensitivity curve">
        ${gridSvg}
        <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#334155" />
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#334155" />
        ${linesSvg}
        <circle cx="${bx.toFixed(1)}" cy="${by.toFixed(1)}" r="5.5" fill="#ffffff" stroke="#0f172a" stroke-width="1.5" />
        <circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="6.5" fill="#f43f5e" stroke="#ffffff" stroke-width="1.5" />
        ${legendSvg}
        <text x="${padL + plotW / 2}" y="${H - 6}" text-anchor="middle" fill="#94a3b8" font-size="10.5">Time Spent on Mobile App (Minutes)</text>
      </svg>
    `;
  }

  function renderDiagnosticCharts() {
    const pts = META.test_actual_vs_pred || [];
    if (!pts.length) return;

    // 1. Actual vs Predicted Scatter
    const W = 460;
    const H = 280;
    const padL = 54;
    const padR = 20;
    const padT = 18;
    const padB = 42;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const vals = pts.flatMap((p) => [p.actual, p.predicted]);
    const lo = Math.min(...vals) - 15;
    const hi = Math.max(...vals) + 15;
    const mapX = (v) => padL + ((v - lo) / (hi - lo)) * plotW;
    const mapY = (v) => padT + plotH - ((v - lo) / (hi - lo)) * plotH;

    let ticks = "";
    for (let i = 0; i <= 4; i++) {
      const v = lo + ((hi - lo) * i) / 4;
      const px = mapX(v);
      const py = mapY(v);
      ticks += `
        <line x1="${padL}" y1="${py.toFixed(1)}" x2="${W - padR}" y2="${py.toFixed(1)}" stroke="#1e293b" stroke-dasharray="2,3" />
        <text x="${padL - 7}" y="${(py + 3).toFixed(1)}" text-anchor="end" fill="#94a3b8" font-size="9.5">$${Math.round(v)}</text>
        <text x="${px.toFixed(1)}" y="${H - padB + 15}" text-anchor="middle" fill="#94a3b8" font-size="9.5">$${Math.round(v)}</text>
      `;
    }

    const dots = pts
      .map(
        (p) =>
          `<circle cx="${mapX(p.actual).toFixed(1)}" cy="${mapY(p.predicted).toFixed(1)}" r="3.6" fill="#38bdf8" fill-opacity="0.82" stroke="#0284c7" stroke-width="0.9"><title>Actual: $${p.actual.toFixed(2)} | Predicted: $${p.predicted.toFixed(2)}</title></circle>`
      )
      .join("");

    document.getElementById("actualVsPredContainer").innerHTML = `
      <svg class="svg-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Actual versus Predicted CLV scatter plot">
        ${ticks}
        <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#334155" />
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#334155" />
        <line x1="${mapX(lo).toFixed(1)}" y1="${mapY(lo).toFixed(1)}" x2="${mapX(hi).toFixed(1)}" y2="${mapY(hi).toFixed(1)}" stroke="#10b981" stroke-width="1.8" stroke-dasharray="5,4" />
        ${dots}
        <text x="${padL + plotW / 2}" y="${H - 6}" text-anchor="middle" fill="#94a3b8" font-size="10">Actual Yearly Spend ($)</text>
      </svg>
    `;

    // 2. Residual Histogram (16 bins)
    const residuals = pts.map((p) => p.residual);
    const rMin = Math.min(...residuals);
    const rMax = Math.max(...residuals);
    const numBins = 16;
    const binW = (rMax - rMin) / numBins || 1;
    const counts = new Array(numBins).fill(0);
    residuals.forEach((r) => {
      let b = Math.floor((r - rMin) / binW);
      if (b >= numBins) b = numBins - 1;
      counts[b]++;
    });
    const maxCount = Math.max(1, ...counts);

    const mapRX = (v) => padL + ((v - rMin) / (rMax - rMin || 1)) * plotW;
    const mapRY = (c) => padT + plotH - (c / maxCount) * plotH;

    let bars = "";
    counts.forEach((c, i) => {
      const x0 = mapRX(rMin + i * binW);
      const x1 = mapRX(rMin + (i + 1) * binW);
      const y = mapRY(c);
      const h = padT + plotH - y;
      bars += `<rect x="${x0.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(1, x1 - x0 - 1.5).toFixed(1)}" height="${h.toFixed(1)}" fill="#10b981" fill-opacity="0.85" stroke="#064e3b" stroke-width="1"><title>Count: ${c}</title></rect>`;
    });

    const zeroX = mapRX(0);
    let rTicks = "";
    for (let i = 0; i <= 4; i++) {
      const rv = rMin + ((rMax - rMin) * i) / 4;
      const rx = mapRX(rv);
      rTicks += `<text x="${rx.toFixed(1)}" y="${H - padB + 15}" text-anchor="middle" fill="#94a3b8" font-size="9.5">${rv >= 0 ? "+" : ""}${rv.toFixed(0)}</text>`;
    }
    for (let i = 0; i <= 4; i++) {
      const cv = Math.round((maxCount * i) / 4);
      const cy = mapRY(cv);
      rTicks += `
        <line x1="${padL}" y1="${cy.toFixed(1)}" x2="${W - padR}" y2="${cy.toFixed(1)}" stroke="#1e293b" stroke-dasharray="2,3" />
        <text x="${padL - 7}" y="${(cy + 3).toFixed(1)}" text-anchor="end" fill="#94a3b8" font-size="9.5">${cv}</text>
      `;
    }

    document.getElementById("residualHistContainer").innerHTML = `
      <svg class="svg-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Residual error histogram">
        ${rTicks}
        <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#334155" />
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#334155" />
        ${bars}
        <line x1="${zeroX.toFixed(1)}" y1="${padT}" x2="${zeroX.toFixed(1)}" y2="${H - padB}" stroke="#f43f5e" stroke-width="1.8" stroke-dasharray="5,4" />
        <text x="${padL + plotW / 2}" y="${H - 6}" text-anchor="middle" fill="#94a3b8" font-size="10">Prediction Residual ($)</text>
      </svg>
    `;
  }

  /* ------------------------------------------------------------------------
     Tab 1 & Tab 2 Live Updates
     ------------------------------------------------------------------------ */
  function updateSimulatorAndROI() {
    const sLen = parseFloat(document.getElementById("sessionLength").value);
    const appT = parseFloat(document.getElementById("timeOnApp").value);
    const webT = parseFloat(document.getElementById("timeOnWeb").value);
    const memL = parseFloat(document.getElementById("membershipLength").value);
    const disc = parseInt(document.getElementById("discountRate").value, 10);

    state.sliders.sessionLength = sLen;
    state.sliders.timeOnApp = appT;
    state.sliders.timeOnWeb = webT;
    state.sliders.membershipLength = memL;
    state.sliders.discountRate = disc;
    saveJson(STORAGE_KEY_SLIDERS, state.sliders);

    document.getElementById("sessionLengthVal").textContent = `${sLen.toFixed(1)} min`;
    document.getElementById("timeOnAppVal").textContent = `${appT.toFixed(2)} min`;
    document.getElementById("timeOnWebVal").textContent = `${webT.toFixed(1)} min`;
    document.getElementById("membershipLengthVal").textContent = `${memL.toFixed(1)} yrs`;
    document.getElementById("discountRateVal").textContent = `${disc}%`;
    document.getElementById("activePresetLabel").textContent = state.sliders.activePreset;

    const pred = predictCLV(sLen, appT, webT, memL);
    const baseline = META.intercept;
    const delta = pred - baseline;
    const deltaPct = (delta / baseline) * 100;
    const appWebRatio = appT / Math.max(webT, 0.1);
    const engScore = sLen * memL;
    const r = disc / 100;
    const threeYr = pred * (1 + r + r * r);
    const tier = getCustomerTier(pred);
    const pctRank = getPercentileRank(pred);

    document.getElementById("forecastValue").innerHTML = `${fmtCurrency(pred)} <span>/ year</span>`;
    const tierEl = document.getElementById("tierBadge");
    tierEl.textContent = tier.label;
    tierEl.style.border = `1px solid ${tier.color}`;

    const sign = delta >= 0 ? "+" : "";
    document.getElementById("forecastDeltaText").innerHTML = `📊 <b>${fmtSignedCurrency(delta)} (${sign}${deltaPct.toFixed(1)}%)</b> vs. Dataset Mean (${fmtCurrency(baseline)})`;
    document.getElementById("forecastPercentileText").innerHTML = `🏆 Outperforms <b>${pctRank.toFixed(1)}%</b> of customer cohort`;

    document.getElementById("kpiMonthly").textContent = fmtCurrency(pred / 12);
    document.getElementById("kpiThreeYr").textContent = fmtCurrency(threeYr);
    document.getElementById("kpiThreeYrSub").textContent = `@ ${disc}% annual retention`;
    document.getElementById("kpiAppWeb").textContent = `${appWebRatio.toFixed(2)}x`;
    document.getElementById("kpiAppWebSub").textContent = `${appT.toFixed(1)}m App vs ${webT.toFixed(1)}m Web`;
    document.getElementById("kpiEngScore").textContent = engScore.toFixed(1);

    // Insight Recommendation
    const insightTitle = document.getElementById("insightTitle");
    const insightBody = document.getElementById("insightBody");
    if (appT < 11.5 && webT > 35.0) {
      insightTitle.textContent = "📲 High-Priority Mobile App Migration Opportunity";
      insightBody.innerHTML = `This user spends heavily on Desktop Web (<strong>-$0.42/min</strong> impact) but under-utilizes the Mobile App (<strong>+$38.99/min</strong> impact). Offering an app-exclusive checkout reward that shifts just <strong>+3 minutes</strong> to the mobile app will boost yearly CLV by <strong>+${fmtCurrency(3 * 38.99)}</strong>.`;
    } else if (memL < 2.5) {
      insightTitle.textContent = "🔒 Early-Tenure Loyalty Retention Trigger";
      insightBody.innerHTML = `Membership duration is the #1 revenue driver (<strong>+$60.52/year</strong>). Enrolling this customer in an annual VIP loyalty tier to extend retention by <strong>+2 years</strong> projects an additional <strong>+${fmtCurrency(2 * 60.52)}/year</strong> in spending.`;
    } else {
      insightTitle.textContent = "🌟 High-Value Omnichannel Champion";
      insightBody.textContent =
        "Strong mobile app usage and membership tenure place this profile in the upper spending distribution. Prioritize early-access product drops and referral rewards to maximize 3-year LTV.";
    }

    // Contribution Chart
    const contribs = getContributions(sLen, appT, webT, memL);
    renderContributionChart(contribs, [
      `Avg. Session (${sLen.toFixed(1)}m)`,
      `Mobile App (${appT.toFixed(2)}m)`,
      `Website (${webT.toFixed(1)}m)`,
      `Membership (${memL.toFixed(1)}y)`,
    ]);

    // Update Tab 2 (Campaign & ROI Lab)
    const cohortSize = Math.max(50, parseInt(document.getElementById("cohortSize").value, 10) || 1000);
    const costPerUser = parseFloat(document.getElementById("campaignCost").value);
    const liftApp = parseFloat(document.getElementById("liftApp").value);
    const liftSession = parseFloat(document.getElementById("liftSession").value);
    const liftMem = parseFloat(document.getElementById("liftMembership").value);
    const webShift = parseFloat(document.getElementById("webShift").value);

    document.getElementById("campaignCostVal").textContent = fmtCurrency(costPerUser);
    document.getElementById("liftAppVal").textContent = `+${liftApp.toFixed(2)} m`;
    document.getElementById("liftSessionVal").textContent = `+${liftSession.toFixed(1)} m`;
    document.getElementById("liftMembershipVal").textContent = `+${liftMem.toFixed(1)} y`;
    document.getElementById("webShiftVal").textContent = `${webShift >= 0 ? "+" : ""}${webShift.toFixed(1)} m`;

    const postApp = clip(appT + liftApp, 1.0, 30.0);
    const newPred = predictCLV(
      clip(sLen + liftSession, 10.0, 60.0),
      postApp,
      clip(webT + webShift, 5.0, 60.0),
      clip(memL + liftMem, 0.0, 15.0)
    );
    const perUserLift = newPred - pred;
    const baseCohortRev = pred * cohortSize;
    const grossLift = perUserLift * cohortSize;
    const totalCost = costPerUser * cohortSize;
    const netProfit = grossLift - totalCost;
    const roiPct = totalCost > 0 ? (netProfit / totalCost) * 100 : null;

    document.getElementById("roiNewClv").textContent = fmtCurrency(newPred);
    const liftEl = document.getElementById("roiPerUserLift");
    liftEl.textContent = `${fmtSignedCurrency(perUserLift)} / user`;
    liftEl.className = `kpi-sub ${perUserLift >= 0 ? "pos" : "neg"}`;

    document.getElementById("roiGrossLift").textContent = fmtCurrency(grossLift, 0);
    document.getElementById("roiBaseRev").textContent = `From ${fmtCurrency(baseCohortRev, 0)} base`;
    document.getElementById("roiNetProfit").textContent = fmtCurrency(netProfit, 0);
    document.getElementById("roiTotalCost").textContent = `Cost: ${fmtCurrency(totalCost, 0)}`;
    document.getElementById("roiPct").textContent = roiPct === null ? "Infinite" : `${roiPct.toFixed(1)}%`;
    const statusEl = document.getElementById("roiStatus");
    statusEl.textContent = netProfit >= 0 ? "Positive Return" : "Negative Return";
    statusEl.className = `kpi-sub ${netProfit >= 0 ? "pos" : "neg"}`;

    renderSensitivityChart(sLen, appT, webT, memL, pred, postApp, newPred);
  }

  /* ------------------------------------------------------------------------
     Tab 3: Customer Directory
     ------------------------------------------------------------------------ */
  let filteredCustomers = [];

  function renderDirectory() {
    const q = document.getElementById("dirSearch").value.trim().toLowerCase();
    const minSpend = parseFloat(document.getElementById("dirMinSpend").value);
    const sortCol = document.getElementById("dirSort").value;
    document.getElementById("dirMinSpendVal").textContent = `$${Math.round(minSpend)}`;

    filteredCustomers = CUSTOMERS.filter((c) => {
      if (c["Yearly Amount Spent"] < minSpend) return false;
      if (!q) return true;
      return (
        c.Email.toLowerCase().includes(q) ||
        (c.Address && c.Address.toLowerCase().includes(q))
      );
    }).sort((a, b) => b[sortCol] - a[sortCol]);

    document.getElementById("dirCountCaption").innerHTML = `Showing <strong>${Math.min(50, filteredCustomers.length)}</strong> of <strong>${filteredCustomers.length}</strong> matching records (${CUSTOMERS.length} total).`;

    const tbody = document.getElementById("dirTableBody");
    tbody.innerHTML = filteredCustomers
      .slice(0, 50)
      .map(
        (c) => `
      <tr>
        <td>${escapeHtml(c.Email)}</td>
        <td>${escapeHtml(c.Address || "")}</td>
        <td class="num-col">${c["Avg. Session Length"].toFixed(2)}</td>
        <td class="num-col">${c["Time on App"].toFixed(2)}</td>
        <td class="num-col">${c["Time on Website"].toFixed(2)}</td>
        <td class="num-col">${c["Length of Membership"].toFixed(2)}</td>
        <td class="num-col"><strong>${fmtCurrency(c["Yearly Amount Spent"])}</strong></td>
        <td class="num-col">${c.Engagement_Score.toFixed(1)}</td>
      </tr>
    `
      )
      .join("");

    const sel = document.getElementById("dirSelectCustomer");
    const list = filteredCustomers.length ? filteredCustomers.slice(0, 100) : CUSTOMERS.slice(0, 50);
    const prev = sel.value;
    sel.innerHTML = list.map((c) => `<option value="${escapeHtml(c.Email)}">${escapeHtml(c.Email)}</option>`).join("");
    if (list.some((c) => c.Email === prev)) sel.value = prev;
    updateCustomerInspector();
  }

  function updateCustomerInspector() {
    const email = document.getElementById("dirSelectCustomer").value;
    const cust = CUSTOMERS.find((c) => c.Email === email);
    if (!cust) return;
    const pred = predictCLV(
      cust["Avg. Session Length"],
      cust["Time on App"],
      cust["Time on Website"],
      cust["Length of Membership"]
    );
    const actual = cust["Yearly Amount Spent"];
    const err = actual - pred;

    document.getElementById("inspActual").textContent = fmtCurrency(actual);
    document.getElementById("inspPred").textContent = fmtCurrency(pred);
    document.getElementById("inspErr").textContent = fmtSignedCurrency(err);
  }

  /* ------------------------------------------------------------------------
     Tab 5: Saved Scenarios
     ------------------------------------------------------------------------ */
  function renderSavedScenarios() {
    const count = state.scenarios.length;
    document.getElementById("savedTabBtn").textContent = `🔖 Saved Scenarios (${count})`;
    document.getElementById("savedAnalystMeta").innerHTML = `<strong>Active Analyst:</strong> ${escapeHtml(state.profile.signedIn ? state.profile.name : "Guest")} (${escapeHtml(state.profile.role)}) • <strong>Session Started:</strong> ${escapeHtml(state.profile.loginTime)}`;

    const wrap = document.getElementById("savedScenariosContent");
    if (!count) {
      wrap.innerHTML = `
        <div class="empty-state">
          No scenarios bookmarked yet. Use the <strong>📌 Bookmark Scenario</strong> button in the <strong>Real-Time Simulator</strong> tab to save and compare customer configurations here.
        </div>
      `;
      return;
    }

    const rows = state.scenarios
      .map(
        (s, idx) => `
      <tr>
        <td>${escapeHtml(s.Timestamp)}</td>
        <td><strong>${escapeHtml(s.Scenario)}</strong></td>
        <td>${escapeHtml(s.User)}</td>
        <td>${escapeHtml(s.Tier)}</td>
        <td class="num-col">${s["Avg Session (m)"].toFixed(1)}</td>
        <td class="num-col">${s["Mobile App (m)"].toFixed(2)}</td>
        <td class="num-col">${s["Website (m)"].toFixed(1)}</td>
        <td class="num-col">${s["Membership (yr)"].toFixed(1)}</td>
        <td class="num-col"><strong>${fmtCurrency(s["Predicted Yearly CLV ($)"])}</strong></td>
        <td class="num-col">${fmtCurrency(s["3-Yr Projected LTV ($)"])}</td>
        <td>
          <button class="btn btn-sm" data-load-scenario="${idx}" type="button">Load</button>
          <button class="btn btn-danger btn-sm" data-del-scenario="${idx}" type="button">✕</button>
        </td>
      </tr>
    `
      )
      .join("");

    wrap.innerHTML = `
      <div class="table-wrap" style="margin-bottom:1rem;">
        <table class="data-table">
          <thead>
            <tr>
              <th>Time</th>
              <th>Scenario</th>
              <th>User</th>
              <th>Tier</th>
              <th class="num-col">Session</th>
              <th class="num-col">App</th>
              <th class="num-col">Web</th>
              <th class="num-col">Tenure</th>
              <th class="num-col">Yearly CLV</th>
              <th class="num-col">3-Yr LTV</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
      <div class="grid-2">
        <button class="btn btn-primary btn-full" id="downloadCsvBtn" type="button">📥 Download Bookmarked Scenarios (CSV)</button>
        <button class="btn btn-danger btn-full" id="clearScenariosBtn" type="button">🗑️ Clear All Saved Scenarios</button>
      </div>
    `;

    wrap.querySelectorAll("[data-load-scenario]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sc = state.scenarios[parseInt(btn.dataset.loadScenario, 10)];
        if (!sc) return;
        applyPresetValues(sc.Scenario, sc["Avg Session (m)"], sc["Mobile App (m)"], sc["Website (m)"], sc["Membership (yr)"]);
        switchTab("sim");
        showToast(`Loaded '${sc.Scenario}' into simulator`);
      });
    });

    wrap.querySelectorAll("[data-del-scenario]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.scenarios.splice(parseInt(btn.dataset.delScenario, 10), 1);
        saveJson(STORAGE_KEY_SCENARIOS, state.scenarios);
        renderSavedScenarios();
      });
    });

    document.getElementById("downloadCsvBtn").addEventListener("click", exportScenariosCsv);
    document.getElementById("clearScenariosBtn").addEventListener("click", () => {
      state.scenarios = [];
      saveJson(STORAGE_KEY_SCENARIOS, state.scenarios);
      renderSavedScenarios();
      showToast("Cleared all saved scenarios");
    });
  }

  function exportScenariosCsv() {
    if (!state.scenarios.length) return;
    const headers = Object.keys(state.scenarios[0]);
    const lines = [headers.join(",")];
    state.scenarios.forEach((row) => {
      lines.push(
        headers
          .map((h) => {
            const val = String(row[h]).replace(/"/g, '""');
            return /[",\n]/.test(val) ? `"${val}"` : val;
          })
          .join(",")
      );
    });
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "clv_bookmarked_scenarios.csv";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  /* ------------------------------------------------------------------------
     Presets, Tabs & Event Wiring
     ------------------------------------------------------------------------ */
  function applyPresetValues(name, sLen, appT, webT, memL) {
    state.sliders.activePreset = name;
    document.getElementById("sessionLength").value = clip(sLen, 20, 50);
    document.getElementById("timeOnApp").value = clip(appT, 5, 20);
    document.getElementById("timeOnWeb").value = clip(webT, 10, 50);
    document.getElementById("membershipLength").value = clip(memL, 0, 10);
    updateSimulatorAndROI();
  }

  function switchTab(tabId) {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tabId);
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${tabId}`);
    });
  }

  function init() {
    // Restore saved sliders
    document.getElementById("sessionLength").value = state.sliders.sessionLength;
    document.getElementById("timeOnApp").value = state.sliders.timeOnApp;
    document.getElementById("timeOnWeb").value = state.sliders.timeOnWeb;
    document.getElementById("membershipLength").value = state.sliders.membershipLength;
    document.getElementById("discountRate").value = state.sliders.discountRate;
    document.getElementById("scenarioTagInput").value = `Scenario #${state.scenarios.length + 1}`;

    // Diagnostics KPIs
    document.getElementById("diagR2").textContent = `${(META.r2 * 100).toFixed(2)}%`;
    document.getElementById("diagMae").textContent = fmtCurrency(META.mae);
    document.getElementById("diagRmse").textContent = fmtCurrency(META.rmse);
    document.getElementById("diagClean").textContent = `${META.clean_rows} records`;
    document.getElementById("modelStatusCaption").innerHTML = `Model Status: <strong>OLS Linear Regression</strong> (<code>R² = ${(META.r2 * 100).toFixed(2)}%</code>)`;

    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    // Presets
    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = PRESETS[btn.dataset.preset];
        if (!p) return;
        applyPresetValues(p.name, p.sLen, p.appT, p.webT, p.memL);
        closeMobileSidebar();
      });
    });

    // Sliders & ROI inputs
    [
      "sessionLength",
      "timeOnApp",
      "timeOnWeb",
      "membershipLength",
      "discountRate",
      "cohortSize",
      "campaignCost",
      "liftApp",
      "liftSession",
      "liftMembership",
      "webShift",
    ].forEach((id) => {
      document.getElementById(id).addEventListener("input", () => {
        if (["sessionLength", "timeOnApp", "timeOnWeb", "membershipLength"].includes(id)) {
          state.sliders.activePreset = "Custom Live Configuration";
        }
        updateSimulatorAndROI();
      });
    });

    // Bookmark Scenario
    document.getElementById("bookmarkScenarioBtn").addEventListener("click", () => {
      const sLen = state.sliders.sessionLength;
      const appT = state.sliders.timeOnApp;
      const webT = state.sliders.timeOnWeb;
      const memL = state.sliders.membershipLength;
      const pred = predictCLV(sLen, appT, webT, memL);
      const r = state.sliders.discountRate / 100;
      const threeYr = pred * (1 + r + r * r);
      const tagInput = document.getElementById("scenarioTagInput");
      const label = tagInput.value.trim() || `Scenario #${state.scenarios.length + 1}`;

      state.scenarios.unshift({
        Timestamp: new Date().toLocaleTimeString("en-GB", { hour12: false }),
        Scenario: label,
        User: state.profile.signedIn ? state.profile.name : "Guest",
        Tier: getCustomerTier(pred).label,
        "Avg Session (m)": sLen,
        "Mobile App (m)": appT,
        "Website (m)": webT,
        "Membership (yr)": memL,
        "Predicted Yearly CLV ($)": Number(pred.toFixed(2)),
        "3-Yr Projected LTV ($)": Number(threeYr.toFixed(2)),
      });
      saveJson(STORAGE_KEY_SCENARIOS, state.scenarios);
      tagInput.value = `Scenario #${state.scenarios.length + 1}`;
      renderSavedScenarios();
      showToast(`Saved '${label}' to your bookmarks!`);
    });

    // Customer Directory Controls
    ["dirSearch", "dirMinSpend", "dirSort"].forEach((id) => {
      document.getElementById(id).addEventListener("input", renderDirectory);
    });
    document.getElementById("dirSelectCustomer").addEventListener("change", updateCustomerInspector);
    document.getElementById("loadCustomerBtn").addEventListener("click", () => {
      const email = document.getElementById("dirSelectCustomer").value;
      const cust = CUSTOMERS.find((c) => c.Email === email);
      if (!cust) return;
      applyPresetValues(
        `Customer: ${email}`,
        Number(cust["Avg. Session Length"].toFixed(1)),
        Number(cust["Time on App"].toFixed(2)),
        Number(cust["Time on Website"].toFixed(1)),
        Number(cust["Length of Membership"].toFixed(1))
      );
      switchTab("sim");
      showToast(`Loaded ${email} into simulator!`);
    });

    // Mobile Sidebar Drawer
    const sidebar = document.getElementById("sidebar");
    const overlay = document.getElementById("sidebarOverlay");
    function closeMobileSidebar() {
      sidebar.classList.remove("open");
      overlay.classList.remove("open");
    }
    document.getElementById("mobileMenuBtn").addEventListener("click", () => {
      sidebar.classList.toggle("open");
      overlay.classList.toggle("open");
    });
    overlay.addEventListener("click", closeMobileSidebar);

    // Initial Renders
    renderAccount();
    updateSimulatorAndROI();
    renderDirectory();
    renderDiagnosticCharts();
    renderSavedScenarios();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
