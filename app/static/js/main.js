(function () {
  "use strict";
  const $ = (s) => document.querySelector(s);
  const fmtPct = (v) => Number(v).toFixed(1).replace(".", ",") + "%";
  const fmtDec = (v) => Number(v).toFixed(3).replace(".", ",");
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  let toastTimer = null;
  function showToast(msg) {
    const el = $("#toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 2800);
  }

  function updateHeader(settings) {
    if (!settings) return;
    if ($("#hdr-model")) $("#hdr-model").textContent = settings.active_model.toUpperCase();
    if ($("#hdr-med")) $("#hdr-med").textContent = fmtPct(settings.thresholds.med);
    if ($("#hdr-high")) $("#hdr-high").textContent = fmtPct(settings.thresholds.high);
  }

  function riskLevel(score, th) {
    if (score >= th.high) return { key: "HIGH", label: "Tinggi", cls: "high", badge: "badge-high" };
    if (score >= th.med) return { key: "MED", label: "Sedang", cls: "med", badge: "badge-med" };
    return { key: "LOW", label: "Rendah", cls: "low", badge: "badge-low" };
  }

  function recommendation(levelKey, b) {
    if (levelKey === "HIGH") {
      return {
        title: "Hubungi tamu & minta deposit",
        desc: "Konfirmasi ulang rencana kedatangan secara langsung dan tawarkan deposit agar kamar aman.",
      };
    }
    if (levelKey === "MED") {
      return {
        title: "Kirim pengingat & minta konfirmasi",
        desc: "Kirim pengingat H-7/H-3 via WhatsApp atau email dengan tautan konfirmasi kehadiran.",
      };
    }
    return {
      title: "Kirim pengingat standar",
      desc: "Cukup kirim pengingat otomatis menjelang hari kedatangan.",
    };
  }

  function buildSimpleFactors(b) {
    const out = [];
    if (b.previous_cancellations > 0) out.push({ tone: "up", text: `Riwayat ${b.previous_cancellations} pembatalan sebelumnya.` });
    if (b.lead_time >= 75) out.push({ tone: "up", text: `Jarak pemesanan panjang (${b.lead_time} hari).` });
    else if (b.lead_time >= 35) out.push({ tone: "mid", text: `Jarak pemesanan menengah (${b.lead_time} hari).` });
    if (b.total_of_special_requests === 0) out.push({ tone: "mid", text: "Tidak ada permintaan khusus pada reservasi." });
    else out.push({ tone: "down", text: `Ada ${b.total_of_special_requests} permintaan khusus dari tamu.` });
    if (b.market_segment === "Online TA" || b.market_segment === "Groups") out.push({ tone: "mid", text: `Segmen ${b.market_segment} cenderung lebih fluktuatif.` });
    if (b.is_repeated_guest) out.push({ tone: "down", text: "Tamu berulang dengan rekam jejak baik." });
    while (out.length < 3) out.push({ tone: "mid", text: `Tipe pelanggan ${b.customer_type} di ${b.hotel}.` });
    return out.slice(0, 3);
  }

  function setBar(prefix, score, th) {
    if ($("#" + prefix + "-tb-low")) $("#" + prefix + "-tb-low").style.width = th.med + "%";
    if ($("#" + prefix + "-tb-med")) $("#" + prefix + "-tb-med").style.width = (th.high - th.med) + "%";
    if ($("#" + prefix + "-tb-high")) $("#" + prefix + "-tb-high").style.width = (100 - th.high) + "%";
    if ($("#" + prefix + "-tb-marker") && typeof score === "number") {
      $("#" + prefix + "-tb-marker").style.left = clamp(score, 0, 100) + "%";
    }
    if ($("#" + prefix + "-tb-lbl-med")) $("#" + prefix + "-tb-lbl-med").textContent = fmtPct(th.med);
    if ($("#" + prefix + "-tb-lbl-high")) $("#" + prefix + "-tb-lbl-high").textContent = fmtPct(th.high);
  }


  /* Theme toggle */
  const applyTheme = (t) => {
    const dark = t === "dark";
    document.documentElement.setAttribute("data-theme", dark ? "dark" : "light");
    if ($("#btn-theme-toggle")) $("#btn-theme-toggle").textContent = dark ? "Mode Terang" : "Mode Gelap";
    if (typeof Chart !== "undefined") {
      Chart.defaults.color = dark ? "#D8E2EA" : "#435361";
      Chart.defaults.borderColor = dark ? "#2C3F50" : "#E4E8E4";
    }
    try { localStorage.setItem("hotel_theme", t); } catch (_) {}
    if (typeof window.__rerenderAnalystCharts === "function") window.__rerenderAnalystCharts();
  };
  try { applyTheme(localStorage.getItem("hotel_theme") || "light"); } catch (_) { applyTheme("light"); }
  if ($("#btn-theme-toggle")) {
    $("#btn-theme-toggle").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
      applyTheme(cur === "dark" ? "light" : "dark");
    });
  }

  /* ==================== OPERATOR PAGE ==================== */
  if ($("#op-panel-list")) {
    let bookings = [];
    let settings = { active_model: "fnn", thresholds: { med: 36.1, high: 60.0 } };
    let selectedId = null;
    let lastNewPayload = null;

    const switchOpTab = (tab) => {
      const isList = tab === "list";
      $("#op-panel-list").classList.toggle("hidden", !isList);
      $("#op-panel-new").classList.toggle("hidden", isList);
      $("#op-tab-list").classList.toggle("active", isList);
      $("#op-tab-new").classList.toggle("active", !isList);
    };
    $("#op-tab-list").addEventListener("click", () => switchOpTab("list"));
    $("#op-tab-new").addEventListener("click", () => switchOpTab("new"));

    function calcScore(b) {
      const bias = settings.active_model === "tabnet" ? 2.0 : settings.active_model === "xgb" ? -1.5 : 0;
      return clamp(Number((b.base_risk + bias).toFixed(1)), 2.5, 96.5);
    }

    function renderBookings() {
      const riskF = $("#filter-risk").value;
      const fromF = $("#filter-date-from").value;
      const toF = $("#filter-date-to").value;
      const q = $("#filter-search").value.trim().toLowerCase();

      const rows = bookings
        .map((b) => {
          const risk = calcScore(b);
          return { ...b, risk, level: riskLevel(risk, settings.thresholds) };
        })
        .filter((b) => {
          if (riskF !== "ALL" && b.level.key !== riskF) return false;
          if (fromF && b.arrival_date < fromF) return false;
          if (toF && b.arrival_date > toF) return false;
          if (q && !b.id.toLowerCase().includes(q) && !b.guest_name.toLowerCase().includes(q)) return false;
          return true;
        })
        .sort((a, b) => b.risk - a.risk);

      $("#kpi-total").textContent = rows.length;
      $("#kpi-high").textContent = rows.filter((r) => r.level.key === "HIGH").length;
      $("#kpi-high-meta").textContent = `Skor ≥ ${fmtPct(settings.thresholds.high)}`;
      $("#kpi-pending").textContent = rows.filter((r) => r.status === "Belum ditindaklanjuti").length;

      const tbody = $("#bookings-tbody");
      if (!rows.length) {
        tbody.innerHTML = '<tr><td colspan="7" class="empty-state">Tidak ada reservasi sesuai filter.</td></tr>';
        return;
      }
      if (!rows.some((r) => r.id === selectedId)) selectedId = rows[0].id;
      tbody.innerHTML = rows.map((b) => {
        const nights = (b.stays_in_week_nights || 0) + (b.stays_in_weekend_nights || 0);
        const sel = b.id === selectedId ? "selected" : "";
        const stCls = b.status === "Belum ditindaklanjuti" ? "badge-status" : "badge-status done";
        return `<tr class="row-selectable ${sel}" data-id="${b.id}">
          <td class="tabular"><strong>${b.id}</strong></td>
          <td>${b.guest_name}</td>
          <td class="tabular">${b.arrival_date}</td>
          <td class="tabular">${nights} malam</td>
          <td>${b.market_segment}</td>
          <td><div class="risk-cell"><strong class="tabular">${fmtPct(b.risk)}</strong><span class="badge ${b.level.badge}">${b.level.label}</span></div></td>
          <td><span class="badge ${stCls}">${b.status}</span></td>
        </tr>`;
      }).join("");

      tbody.querySelectorAll("tr.row-selectable").forEach((tr) => {
        tr.addEventListener("click", () => { selectedId = tr.dataset.id; renderBookings(); });
      });

      const cur = rows.find((r) => r.id === selectedId) || rows[0];
      $("#detail-guest-name").textContent = cur.guest_name;
      $("#detail-booking-sub").textContent = `${cur.id} · ${cur.hotel} · ${cur.market_segment}`;
      $("#detail-status-badge").textContent = cur.status;
      $("#detail-status-badge").className = cur.status === "Belum ditindaklanjuti" ? "badge badge-status" : "badge badge-status done";
      $("#detail-pct").textContent = fmtPct(cur.risk);
      $("#detail-pct").className = "detail-pct tabular " + cur.level.cls;
      $("#detail-risk-badge").textContent = "Risiko " + cur.level.label;
      $("#detail-risk-badge").className = "badge " + cur.level.badge;
      setBar("detail", cur.risk, settings.thresholds);
      $("#detail-factors").innerHTML = buildSimpleFactors(cur).map((f) => `<li class="factor-item"><span class="factor-dot ${f.tone}"></span><span>${f.text}</span></li>`).join("");
      const rec = recommendation(cur.level.key, cur);
      $("#detail-action-box").className = "action-box " + cur.level.cls;
      $("#detail-action-title").textContent = rec.title;
      $("#detail-action-desc").textContent = rec.desc;
      $("#detail-followup-select").value = cur.status;
      $("#detail-followup-note").value = cur.note || "";
    }

    $("#btn-save-followup").addEventListener("click", async () => {
      if (!selectedId) return;
      const status = $("#detail-followup-select").value;
      const note = $("#detail-followup-note").value.trim();
      const res = await fetch(`/api/bookings/${selectedId}/followup`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status, note }),
      });
      if (res.ok) {
        const b = bookings.find((x) => x.id === selectedId);
        if (b) { b.status = status; b.note = note; }
        renderBookings();
        showToast(`Tindak lanjut ${selectedId} disimpan.`);
      }
    });

    ["filter-risk", "filter-date-from", "filter-date-to", "filter-search"].forEach((id) => {
      $("#" + id).addEventListener("input", renderBookings);
      $("#" + id).addEventListener("change", renderBookings);
    });
    $("#btn-reset-filters").addEventListener("click", () => {
      $("#filter-risk").value = "ALL";
      $("#filter-date-from").value = "";
      $("#filter-date-to").value = "";
      $("#filter-search").value = "";
      renderBookings();
    });

    const leadDays = () => {
      const a = $("#nb-booking-date").value;
      const b = $("#nb-arrival-date").value;
      if (!a || !b) return 0;
      return Math.max(0, Math.round((new Date(b + "T00:00:00") - new Date(a + "T00:00:00")) / 86400000));
    };
    const updateLead = () => { $("#lead-time-display").textContent = `Jarak pemesanan: ${leadDays()} hari`; };
    $("#nb-booking-date").addEventListener("change", updateLead);
    $("#nb-arrival-date").addEventListener("change", updateLead);

    const fillSel = (el, vals, pref) => {
      el.replaceChildren(...vals.map((v) => new Option(v, v)));
      if (pref && vals.includes(pref)) el.value = pref;
    };

    $("#new-booking-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      $("#nb-error").textContent = "";
      const form = $("#new-booking-form");
      const rec = { lead_time: leadDays() };
      for (const el of form.elements) { if (el.name) rec[el.name] = el.value; }
      const body = { model: settings.active_model, record: rec };
      try {
        const res = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Gagal memprediksi.");
        const pct = data.probability * 100;
        const lv = riskLevel(pct, settings.thresholds);
        $("#nb-result-empty").classList.add("hidden");
        $("#nb-result-content").classList.remove("hidden");
        $("#nb-result-sub").textContent = `Model aktif: ${settings.active_model.toUpperCase()} · Lead time ${rec.lead_time} hari`;
        $("#nb-res-pct").textContent = fmtPct(pct);
        $("#nb-res-pct").className = "detail-pct tabular " + lv.cls;
        $("#nb-res-badge").textContent = "Risiko " + lv.label;
        $("#nb-res-badge").className = "badge " + lv.badge;
        setBar("nb", pct, settings.thresholds);
        const rAct = recommendation(lv.key, rec);
        $("#nb-res-action-box").className = "action-box " + lv.cls;
        $("#nb-res-action-title").textContent = rAct.title;
        $("#nb-res-action-desc").textContent = rAct.desc;

        lastNewPayload = { ...rec, guest_name: $("#nb-guest-name").value.trim(), base_risk: pct };

        const expRes = await fetch("/api/explain", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
        if (expRes.ok) {
          const exp = await expRes.json();
          const top3 = (exp.drivers || []).slice(0, 3);
          $("#nb-res-factors").innerHTML = top3.map((d) => `<li class="factor-item"><span class="factor-dot ${d.shap >= 0 ? "up" : "down"}"></span><span>${d.label} (${d.value}) ${d.shap >= 0 ? "menaikkan" : "menurunkan"} risiko.</span></li>`).join("");
        }
      } catch (err) {
        $("#nb-error").textContent = err.message;
      }
    });

    $("#btn-add-to-list").addEventListener("click", async () => {
      if (!lastNewPayload) return;
      const res = await fetch("/api/bookings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(lastNewPayload) });
      if (res.ok) {
        const d = await res.json();
        bookings.unshift(d.booking);
        selectedId = d.booking.id;
        lastNewPayload = null;
        switchOpTab("list");
        renderBookings();
        showToast("Reservasi baru ditambahkan ke Daftar Reservasi.");
      }
    });

    (async () => {
      const today = new Date();
      $("#nb-booking-date").value = today.toISOString().slice(0, 10);
      const arr = new Date(); arr.setDate(arr.getDate() + 30);
      $("#nb-arrival-date").value = arr.toISOString().slice(0, 10);
      updateLead();

      const [bRes, oRes] = await Promise.all([fetch("/api/bookings"), fetch("/api/options")]);
      if (bRes.ok) {
        const bData = await bRes.json();
        bookings = bData.bookings || [];
        settings = bData.settings || settings;
        updateHeader(settings);
        renderBookings();
      }
      if (oRes.ok) {
        const oData = await oRes.json();
        const o = oData.options || {};
        if (o.hotel) fillSel($("#nb-hotel"), o.hotel);
        if (o.reserved_room_type) fillSel($("#nb-room"), o.reserved_room_type);
        if (o.meal) fillSel($("#nb-meal"), o.meal);
        if (o.customer_type) fillSel($("#nb-customer-type"), o.customer_type);
        if (o.market_segment) fillSel($("#nb-market-segment"), o.market_segment);
        if (o.distribution_channel) fillSel($("#nb-dist-channel"), o.distribution_channel);
        if (o.agent) fillSel($("#nb-agent"), o.agent, "None");
        if (o.company) fillSel($("#nb-company"), o.company, "None");
      }
    })();
  }

  /* ==================== ANALYST PAGE ==================== */
  if ($("#an-panel-models")) {
    let metricsData = { models: { val: [], test: [] }, features: [] };
    let settings = { active_model: "fnn", thresholds: { med: 36.1, high: 60.0 } };
    let presets = {};
    let modelsList = [];
    let draftModel = "fnn";
    let split = "val";
    let cfgMetric = "pr_auc";
    let metricsChart = null;
    let brierChart = null;
    let configChart = null;

    const getChartPalette = () => {
      const dark = document.documentElement.getAttribute("data-theme") === "dark";
      return dark
        ? { fnn: "#3BB39B", tabnet: "#E0B95C", xgb: "#7FB3E6", grid: "#2C3F50", tick: "#C8D4DE", label: "#F0F4F8", legend: "#D8E2EA" }
        : { fnn: "#1E5B4F", tabnet: "#A8822F", xgb: "#172A3A", grid: "#E4E8E4", tick: "#52606D", label: "#172A3A", legend: "#435361" };
    };
    const COLORS = { fnn: "#1E5B4F", tabnet: "#A8822F", xgb: "#172A3A" };
    let datasetChart = null;
    const renderDatasetChart = () => {
      const c = $("#dataset-split-chart");
      if (!c || typeof Chart === "undefined") return;
      if (datasetChart) datasetChart.destroy();
      const pal = getChartPalette();
      datasetChart = new Chart(c.getContext("2d"), {
        type: "bar",
        data: {
          labels: ["Train (36,22% batal)", "Validation (36,53% batal)", "Test (40,57% batal)"],
          datasets: [{
            label: "Jumlah Baris",
            data: [78589, 18442, 22177],
            backgroundColor: [pal.fnn, pal.tabnet, pal.xgb],
            borderRadius: 4,
            barThickness: 40,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            y: { beginAtZero: true, grid: { color: pal.grid }, ticks: { color: pal.tick } },
            x: { grid: { display: false }, ticks: { color: pal.label, font: { weight: "600" } } },
          },
          plugins: { legend: { display: false } },
        },
      });
    };

    let tuningData = { FNN: [], TabNet: [], XGBoost: [] };
    let tuningChart = null;
    let tuneFilter = "ALL";
    const fmtParams = (obj) => Object.entries(obj || {}).map(([k, v]) => `${k}=${Array.isArray(v) ? "[" + v.join(",") + "]" : v}`).join(", ");


    let shapData = { FNN: [], TabNet: [], XGBoost: [] };
    let shapModel = "FNN";
    let shapKind = "summary";
    let shapChart = null;
    const SHAP_ID = { FNN: "fnn", TabNet: "tabnet", XGBoost: "xgb" };

    function renderShap() {
      const rows = (shapData[shapModel] || []).slice(0, 15);
      const top10 = rows.slice(0, 10);
      if ($("#shap-table-model")) $("#shap-table-model").textContent = shapModel;
      if ($("#shap-fig-model")) $("#shap-fig-model").textContent = shapModel;
      if ($("#shap-tbody")) {
        $("#shap-tbody").innerHTML = rows.length
          ? rows.map((r, i) => `<tr><td class="tabular">${i + 1}</td><td><strong>${r.feature}</strong></td><td class="tabular">${Number(r.mean_abs_shap).toFixed(4).replace(".", ",")}</td></tr>`).join("")
          : '<tr><td colspan="3" class="empty-state">Data SHAP belum tersedia.</td></tr>';
      }
      if ($("#shap-figure-img")) {
        $("#shap-figure-img").src = `/api/shap-figure/${shapKind}/${SHAP_ID[shapModel]}`;
      }
      const c = $("#shap-chart");
      if (c && typeof Chart !== "undefined" && top10.length) {
        if (shapChart) shapChart.destroy();
        const isDark = document.documentElement.getAttribute("data-theme") === "dark";
        shapChart = new Chart(c.getContext("2d"), {
          type: "bar",
          data: {
            labels: top10.map((r) => r.feature),
            datasets: [{
              label: `Mean |SHAP| (${shapModel})`,
              data: top10.map((r) => r.mean_abs_shap),
              backgroundColor: getChartPalette()[SHAP_ID[shapModel]] || getChartPalette().fnn,
              borderRadius: 3,
            }],
          },
          options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            scales: {
              x: { grid: { color: isDark ? "#2A3B4A" : "#E4E8E4" }, ticks: { color: isDark ? "#B9C6D0" : "#52606D" } },
              y: { grid: { display: false }, ticks: { color: isDark ? "#E8EEF2" : "#172A3A", font: { weight: "600" } } },
            },
            plugins: { legend: { display: false } },
          },
        });
      }
    }

    document.querySelectorAll("[data-shap-model]").forEach((btn) => {
      btn.addEventListener("click", () => {
        shapModel = btn.dataset.shapModel;
        document.querySelectorAll("[data-shap-model]").forEach((b) => b.classList.toggle("active", b === btn));
        renderShap();
      });
    });
    document.querySelectorAll("[data-shap-kind]").forEach((btn) => {
      btn.addEventListener("click", () => {
        shapKind = btn.dataset.shapKind;
        document.querySelectorAll("[data-shap-kind]").forEach((b) => b.classList.toggle("active", b === btn));
        renderShap();
      });
    });

    function renderTuning() {
      const models = ["FNN", "TabNet", "XGBoost"];
      const cards = $("#tuning-summary-cards");
      if (cards) {
        cards.innerHTML = models.map((m) => {
          const arr = tuningData[m] || [];
          if (!arr.length) return `<div class="kpi-card"><span class="kpi-label">${m}</span><span class="kpi-meta">Log belum ditemukan.</span></div>`;
          const best = arr.reduce((a, b) => (b.val_pr_auc > a.val_pr_auc ? b : a), arr[0]);
          const minV = Math.min(...arr.map((t) => t.val_pr_auc));
          const maxV = Math.max(...arr.map((t) => t.val_pr_auc));
          return `<div class="kpi-card">
            <span class="kpi-label">Arsitektur Terbaik · ${m} (Trial ${best.trial})</span>
            <span class="kpi-value tabular" style="font-size:24px;">${Number(best.val_pr_auc).toFixed(4).replace(".", ",")}</span>
            <span class="kpi-meta tabular">Rentang 10 trial: ${minV.toFixed(4).replace(".", ",")} – ${maxV.toFixed(4).replace(".", ",")}</span>
            <div class="param-code" style="margin-top:6px;">${fmtParams(best.params)}</div>
          </div>`;
        }).join("");
      }
      const c = $("#tuning-chart");
      if (c && typeof Chart !== "undefined" && (tuningData.FNN || []).length) {
        if (tuningChart) tuningChart.destroy();
        tuningChart = new Chart(c.getContext("2d"), {
          type: "line",
          data: {
            labels: [1,2,3,4,5,6,7,8,9,10].map((n) => "Trial " + n),
            datasets: [
              { label: "FNN", data: (tuningData.FNN || []).map((t) => t.val_pr_auc), borderColor: getChartPalette().fnn, backgroundColor: getChartPalette().fnn, tension: 0.2, borderWidth: 2, pointRadius: 4 },
              { label: "TabNet", data: (tuningData.TabNet || []).map((t) => t.val_pr_auc), borderColor: getChartPalette().tabnet, backgroundColor: getChartPalette().tabnet, tension: 0.2, borderWidth: 2, pointRadius: 4 },
              { label: "XGBoost", data: (tuningData.XGBoost || []).map((t) => t.val_pr_auc), borderColor: getChartPalette().xgb, backgroundColor: getChartPalette().xgb, tension: 0.2, borderWidth: 2, pointRadius: 4 },
            ],
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
              y: { min: 0.745, max: 0.805, grid: { color: getChartPalette().grid }, ticks: { color: getChartPalette().tick } },
              x: { grid: { display: false }, ticks: { color: getChartPalette().label, font: { weight: "600" } } },
            },
            plugins: { legend: { position: "top", align: "start", labels: { boxWidth: 12, boxHeight: 12 } } },
          },
        });
      }
      const active = tuneFilter === "ALL" ? models : [tuneFilter];
      const rows = [];
      active.forEach((m) => {
        const arr = tuningData[m] || [];
        const bestScore = Math.max(...arr.map((t) => t.val_pr_auc), -1);
        arr.forEach((t) => {
          const isBest = t.val_pr_auc === bestScore;
          rows.push(`<tr class="${isBest ? "best-cell" : ""}">
            <td><strong>${m}</strong></td>
            <td class="tabular">#${t.trial}</td>
            <td class="tabular"><strong>${t.val_pr_auc.toFixed(4).replace(".", ",")}</strong>${isBest ? '<span class="best-tag">Terbaik</span>' : ""}</td>
            <td class="tabular">${t.seconds.toFixed(1).replace(".", ",")} dtk</td>
            <td class="param-code">${fmtParams(t.params)}</td>
          </tr>`);
        });
      });
      if ($("#tuning-tbody")) $("#tuning-tbody").innerHTML = rows.join("");
    }

    const SB_TPL = {
      high: { lead_time: 165, hotel: "City Hotel", room: "A", meal: "BB", week: 4, weekend: 2, adults: 2, special: 0, segment: "Online TA", channel: "TA/TO", ctype: "Transient", repeat: "0", prevCancel: 2, prevOk: 0 },
      low: { lead_time: 4, hotel: "Resort Hotel", room: "D", meal: "BB", week: 1, weekend: 1, adults: 2, special: 2, segment: "Direct", channel: "Direct", ctype: "Contract", repeat: "1", prevCancel: 0, prevOk: 4 },
    };

    async function runSandbox() {
      const err = $("#sb-error");
      const grid = $("#sb-results-grid");
      const cons = $("#sb-consensus");
      const selected = Array.from(document.querySelectorAll(".sb-model-cb:checked")).map((cb) => cb.value);
      if (!selected.length) {
        err.textContent = "Pilih minimal 1 model.";
        grid.innerHTML = "";
        cons.classList.add("hidden");
        return;
      }
      err.textContent = "";
      const record = {
        arrival_date: $("#sb-arrival").value || new Date().toISOString().slice(0, 10),
        lead_time: parseInt($("#sb-lead-time").value, 10) || 0,
        hotel: $("#sb-hotel").value,
        reserved_room_type: $("#sb-room").value,
        meal: $("#sb-meal").value,
        stays_in_week_nights: parseInt($("#sb-week").value, 10) || 0,
        stays_in_weekend_nights: parseInt($("#sb-weekend").value, 10) || 0,
        adults: parseInt($("#sb-adults").value, 10) || 1,
        children: 0,
        babies: 0,
        total_of_special_requests: parseInt($("#sb-special").value, 10) || 0,
        market_segment: $("#sb-segment").value,
        distribution_channel: $("#sb-channel").value,
        customer_type: $("#sb-ctype").value,
        agent: "None",
        company: "None",
        is_repeated_guest: parseInt($("#sb-repeat").value, 10) || 0,
        previous_cancellations: parseInt($("#sb-prev-cancel").value, 10) || 0,
        previous_bookings_not_canceled: parseInt($("#sb-prev-ok").value, 10) || 0,
      };
      const btn = $("#btn-run-sandbox");
      btn.disabled = true;
      btn.textContent = "Menghitung...";
      try {
        const results = await Promise.all(selected.map(async (m) => {
          const pRes = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model: m, record }) });
          const pData = await pRes.json();
          if (!pRes.ok) throw new Error(pData.error || "Gagal prediksi " + m);
          const pct = pData.probability * 100;
          const th = m === settings.active_model ? settings.thresholds : (presets[m] || settings.thresholds);
          const lv = riskLevel(pct, th);
          let drivers = [];
          try {
            const eRes = await fetch("/api/explain", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model: m, record }) });
            if (eRes.ok) drivers = ((await eRes.json()).drivers || []).slice(0, 3);
          } catch (_) {}
          return { model: m, pct, th, lv, pred: pData.predicted_cancel, drivers };
        }));

        grid.innerHTML = results.map((r) => `<div class="compare-card">
          <div class="compare-card-head"><strong>${r.model.toUpperCase()}</strong><span class="badge ${r.lv.badge}">Risiko ${r.lv.label}</span></div>
          <div class="compare-card-body">
            <div><div class="meta-k">Probabilitas batal</div><div class="detail-pct tabular ${r.lv.cls}">${fmtPct(r.pct)}</div></div>
            <div class="threshold-bar"><div class="tb-seg-low" style="width:${r.th.med}%"></div><div class="tb-seg-med" style="width:${r.th.high - r.th.med}%"></div><div class="tb-seg-high" style="width:${100 - r.th.high}%"></div><div class="tb-marker" style="left:${clamp(r.pct,0,100)}%"></div></div>
            <div class="meta-k">Keputusan: <strong>${r.pred ? "Diprediksi batal" : "Diprediksi hadir"}</strong></div>
            <ul class="factor-list">${r.drivers.map((d) => `<li class="factor-item" style="font-size:13px;"><span class="factor-dot ${d.shap >= 0 ? "up" : "down"}"></span><span>${d.label} (${d.value})</span></li>`).join("")}</ul>
          </div>
        </div>`).join("");

        const levels = [...new Set(results.map((r) => r.lv.label))];
        const minS = Math.min(...results.map((r) => r.pct));
        const maxS = Math.max(...results.map((r) => r.pct));
        cons.classList.remove("hidden");
        cons.innerHTML = results.length === 1
          ? `<strong>Mode 1 model (${results[0].model.toUpperCase()}):</strong> ${fmtPct(results[0].pct)} (Risiko ${results[0].lv.label}).`
          : levels.length === 1
            ? `<strong>Kesepakatan model:</strong> Semua ${results.length} model sepakat <strong>Risiko ${levels[0]}</strong> (selisih ${fmtPct(maxS - minS)}).`
            : `<strong>Perbedaan model:</strong> ${results.map((r) => r.model.toUpperCase() + ": " + r.lv.label).join(" · ")} (selisih ${fmtPct(maxS - minS)}).`;
      } catch (e) {
        err.textContent = e.message;
      } finally {
        btn.disabled = false;
        btn.textContent = "Jalankan Uji Coba";
      }
    }

    const switchAnTab = (tab) => {
      ["models", "features", "tuning", "sandbox", "dataset", "shap", "guide", "settings"].forEach((t) => {
        if ($("#an-panel-" + t)) $("#an-panel-" + t).classList.toggle("hidden", t !== tab);
        if ($("#an-tab-" + t)) $("#an-tab-" + t).classList.toggle("active", t === tab);
      });
      if (tab === "models") renderModelCharts();
      if (tab === "features") renderConfigChart();
      if (tab === "tuning") renderTuning();
      if (tab === "dataset") renderDatasetChart();
      if (tab === "shap") renderShap();
    };
        window.__rerenderAnalystCharts = () => {
      try {
        if ($("#an-panel-models") && !$("#an-panel-models").classList.contains("hidden")) renderModelCharts();
        if ($("#an-panel-features") && !$("#an-panel-features").classList.contains("hidden")) renderConfigChart();
        if ($("#an-panel-tuning") && !$("#an-panel-tuning").classList.contains("hidden")) renderTuning();
        if ($("#an-panel-dataset") && !$("#an-panel-dataset").classList.contains("hidden")) renderDatasetChart();
        if ($("#an-panel-shap") && !$("#an-panel-shap").classList.contains("hidden")) renderShap();
      } catch (_) {}
    };
    window.__rerenderAnalystCharts();
    $("#an-tab-models").addEventListener("click", () => switchAnTab("models"));
    $("#an-tab-features").addEventListener("click", () => switchAnTab("features"));
    if ($("#an-tab-tuning")) $("#an-tab-tuning").addEventListener("click", () => switchAnTab("tuning"));
    if ($("#an-tab-sandbox")) $("#an-tab-sandbox").addEventListener("click", () => switchAnTab("sandbox"));
    if ($("#an-tab-dataset")) $("#an-tab-dataset").addEventListener("click", () => switchAnTab("dataset"));
    if ($("#an-tab-shap")) $("#an-tab-shap").addEventListener("click", () => switchAnTab("shap"));
    if ($("#an-tab-guide")) $("#an-tab-guide").addEventListener("click", () => switchAnTab("guide"));
    $("#an-tab-settings").addEventListener("click", () => switchAnTab("settings"));

    document.querySelectorAll("[data-tune-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        tuneFilter = btn.dataset.tuneFilter;
        document.querySelectorAll("[data-tune-filter]").forEach((b) => b.classList.toggle("active", b === btn));
        renderTuning();
      });
    });

    const applyTpl = (key) => {
      const t = SB_TPL[key];
      $("#sb-lead-time").value = t.lead_time; $("#sb-hotel").value = t.hotel; $("#sb-room").value = t.room;
      $("#sb-meal").value = t.meal; $("#sb-week").value = t.week; $("#sb-weekend").value = t.weekend;
      $("#sb-adults").value = t.adults; $("#sb-special").value = t.special; $("#sb-segment").value = t.segment;
      $("#sb-channel").value = t.channel; $("#sb-ctype").value = t.ctype; $("#sb-repeat").value = t.repeat;
      $("#sb-prev-cancel").value = t.prevCancel; $("#sb-prev-ok").value = t.prevOk;
      runSandbox();
    };
    if ($("#btn-tpl-high")) $("#btn-tpl-high").addEventListener("click", () => applyTpl("high"));
    if ($("#btn-tpl-low")) $("#btn-tpl-low").addEventListener("click", () => applyTpl("low"));
    if ($("#btn-run-sandbox")) $("#btn-run-sandbox").addEventListener("click", runSandbox);
    if ($("#sb-arrival")) { const d = new Date(); d.setDate(d.getDate() + 30); $("#sb-arrival").value = d.toISOString().slice(0, 10); }

    function renderModels() {
      const rows = metricsData.models[split] || [];
      if (!rows.length) {
        $("#model-comparison-tbody").innerHTML = '<tr><td colspan="7" class="empty-state">Belum ada data di reports/metrics.csv.</td></tr>';
        return;
      }
      const best = {
        pr_auc: Math.max(...rows.map((r) => r.pr_auc)),
        f1: Math.max(...rows.map((r) => r.f1)),
        recall: Math.max(...rows.map((r) => r.recall)),
        precision: Math.max(...rows.map((r) => r.precision)),
        accuracy: Math.max(...rows.map((r) => r.accuracy)),
        brier: Math.min(...rows.map((r) => r.brier)),
      };
      const td = (v, isBest) => `<td class="tabular ${isBest ? "best-cell" : ""}">${fmtDec(v)}${isBest ? '<span class="best-tag">Terbaik</span>' : ""}</td>`;
      $("#model-comparison-tbody").innerHTML = rows.map((r) => `<tr>
        <td><strong>${r.label}</strong></td>
        ${td(r.pr_auc, r.pr_auc === best.pr_auc)}
        ${td(r.f1, r.f1 === best.f1)}
        ${td(r.recall, r.recall === best.recall)}
        ${td(r.precision, r.precision === best.precision)}
        ${td(r.accuracy, r.accuracy === best.accuracy)}
        ${td(r.brier, r.brier === best.brier)}
      </tr>`).join("");
      renderModelCharts();
    }

    function renderModelCharts() {
      if (typeof Chart === "undefined") return;
      const rows = metricsData.models[split] || [];
      if (!rows.length) return;
      const splitLbl = split === "val" ? "Validation (val)" : "Test (test)";
      if ($("#chart-model-subtitle")) $("#chart-model-subtitle").textContent = `Split ${splitLbl} — makin tinggi makin baik.`;
      if ($("#chart-brier-subtitle")) $("#chart-brier-subtitle").textContent = `Split ${splitLbl} — makin rendah makin akurat.`;

      const c1 = $("#metrics-chart");
      if (c1) {
        if (metricsChart) metricsChart.destroy();
        metricsChart = new Chart(c1.getContext("2d"), {
          type: "bar",
          data: {
            labels: ["PR-AUC", "F1", "Recall", "Precision", "Accuracy"],
            datasets: rows.map((r) => ({
              label: r.label,
              data: [r.pr_auc, r.f1, r.recall, r.precision, r.accuracy],
              backgroundColor: getChartPalette()[r.id] || getChartPalette().xgb,
              borderRadius: 3,
            })),
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
              y: { min: 0.55, max: 0.85, grid: { color: getChartPalette().grid }, ticks: { color: getChartPalette().tick } },
              x: { grid: { display: false }, ticks: { color: getChartPalette().label, font: { weight: "600" } } },
            },
            plugins: { legend: { position: "top", align: "start", labels: { boxWidth: 12, boxHeight: 12 } } },
          },
        });
      }

      const c2 = $("#brier-chart");
      if (c2) {
        if (brierChart) brierChart.destroy();
        brierChart = new Chart(c2.getContext("2d"), {
          type: "bar",
          data: {
            labels: rows.map((r) => r.label),
            datasets: [{
              label: "Brier Score",
              data: rows.map((r) => r.brier),
              backgroundColor: rows.map((r) => getChartPalette()[r.id] || getChartPalette().xgb),
              borderRadius: 3,
              barThickness: 28,
            }],
          },
          options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            scales: {
              x: { min: 0.1, max: 0.22, grid: { color: getChartPalette().grid }, ticks: { color: getChartPalette().tick } },
              y: { grid: { display: false }, ticks: { color: getChartPalette().label, font: { weight: "600" } } },
            },
            plugins: { legend: { display: false } },
          },
        });
      }
    }

    function renderFeatures() {
      $("#feat-active-model").textContent = settings.active_model.toUpperCase();
      $("#feature-comparison-tbody").innerHTML = (metricsData.features || []).map((f) => {
        const m = (f.metrics || {})[settings.active_model] || {};
        return `<tr>
          <td><code><strong>${f.id}</strong></code></td>
          <td class="tabular">${f.count}</td>
          <td>${f.desc}</td>
          <td class="tabular">${m.pr_auc != null ? fmtDec(m.pr_auc) : "—"}</td>
          <td class="tabular">${m.f1 != null ? fmtDec(m.f1) : "—"}</td>
          <td class="tabular">${m.brier != null ? fmtDec(m.brier) : "—"}</td>
          <td>${f.note}</td>
        </tr>`;
      }).join("");
      renderConfigChart();
    }

    function renderConfigChart() {
      if (typeof Chart === "undefined") return;
      const canvas = $("#config-chart");
      const list = metricsData.features || [];
      if (!canvas || !list.length) return;
      if (configChart) configChart.destroy();

      const yRange = cfgMetric === "brier"
        ? { min: 0.12, max: 0.21 }
        : { min: 0.55, max: 0.85 };

      configChart = new Chart(canvas.getContext("2d"), {
        type: "bar",
        data: {
          labels: list.map((f) => f.id),
          datasets: [
            { label: "FNN", data: list.map((f) => f.metrics?.fnn?.[cfgMetric] ?? null), backgroundColor: getChartPalette().fnn, borderRadius: 3 },
            { label: "TabNet", data: list.map((f) => f.metrics?.tabnet?.[cfgMetric] ?? null), backgroundColor: getChartPalette().tabnet, borderRadius: 3 },
            { label: "XGBoost", data: list.map((f) => f.metrics?.xgb?.[cfgMetric] ?? null), backgroundColor: getChartPalette().xgb, borderRadius: 3 },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            y: { ...yRange, grid: { color: getChartPalette().grid }, ticks: { color: getChartPalette().tick } },
            x: { grid: { display: false }, ticks: { color: getChartPalette().label, font: { weight: "600" } } },
          },
          plugins: { legend: { position: "top", align: "start", labels: { boxWidth: 12, boxHeight: 12 } } },
        },
      });
    }

    document.querySelectorAll("[data-cfg-metric]").forEach((btn) => {
      btn.addEventListener("click", () => {
        cfgMetric = btn.dataset.cfgMetric;
        document.querySelectorAll("[data-cfg-metric]").forEach((b) => b.classList.toggle("active", b === btn));
        renderConfigChart();
      });
    });

    function renderSettings() {
      $("#model-selector-grid").innerHTML = modelsList.map((m) => `
        <div class="model-option ${m.id === draftModel ? "selected" : ""}" data-model="${m.id}">
          <div class="model-option-name">${m.label}</div>
          <div class="model-option-desc">${m.desc}</div>
        </div>`).join("");
      $("#model-selector-grid").querySelectorAll(".model-option").forEach((el) => {
        el.addEventListener("click", () => {
          draftModel = el.dataset.model;
          const p = presets[draftModel] || { med: 35.0, high: 60.0 };
          $("#input-th-med").value = p.med;
          $("#input-th-high").value = p.high;
          setBar("set", null, p);
          renderSettings();
        });
      });
    }

    $("#split-val-btn").addEventListener("click", () => {
      split = "val";
      $("#split-val-btn").classList.add("active");
      $("#split-test-btn").classList.remove("active");
      renderModels();
    });
    $("#split-test-btn").addEventListener("click", () => {
      split = "test";
      $("#split-test-btn").classList.add("active");
      $("#split-val-btn").classList.remove("active");
      renderModels();
    });

    const syncSetBar = () => {
      const med = parseFloat($("#input-th-med").value);
      const high = parseFloat($("#input-th-high").value);
      if (isNaN(med) || isNaN(high) || med <= 0 || high >= 100 || med >= high) {
        $("#settings-error").textContent = "Pastikan 0 < batas Sedang < batas Tinggi < 100.";
        $("#settings-error").classList.remove("hidden");
        return false;
      }
      $("#settings-error").classList.add("hidden");
      setBar("set", null, { med, high });
      return true;
    };
    $("#input-th-med").addEventListener("input", syncSetBar);
    $("#input-th-high").addEventListener("input", syncSetBar);

    $("#btn-reset-preset").addEventListener("click", () => {
      const p = presets[draftModel] || { med: 36.1, high: 60.0 };
      $("#input-th-med").value = p.med;
      $("#input-th-high").value = p.high;
      syncSetBar();
    });

    $("#btn-apply-settings").addEventListener("click", async () => {
      if (!syncSetBar()) return;
      const body = {
        active_model: draftModel,
        thresholds: { med: parseFloat($("#input-th-med").value), high: parseFloat($("#input-th-high").value) },
      };
      const res = await fetch("/api/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      if (res.ok) {
        const d = await res.json();
        settings = d.settings;
        updateHeader(settings);
        renderFeatures();
        $("#settings-status-text").textContent = `Tersimpan: ${settings.active_model.toUpperCase()} (${fmtPct(settings.thresholds.med)} / ${fmtPct(settings.thresholds.high)}).`;
        showToast("Pengaturan model diterapkan.");
      }
    });

    (async () => {
      const [mRes, sRes, tRes, shRes] = await Promise.all([fetch("/api/metrics"), fetch("/api/settings"), fetch("/api/tuning"), fetch("/api/shap")]);
      if (shRes.ok) shapData = (await shRes.json()).shap || shapData;
      if (tRes.ok) tuningData = (await tRes.json()).tuning || tuningData;
      if (mRes.ok) metricsData = await mRes.json();
      if (sRes.ok) {
        const sData = await sRes.json();
        settings = sData.settings;
        presets = sData.presets || {};
        modelsList = sData.models || [];
        draftModel = settings.active_model;
        $("#input-th-med").value = settings.thresholds.med;
        $("#input-th-high").value = settings.thresholds.high;
        setBar("set", null, settings.thresholds);
        updateHeader(settings);
        renderSettings();
      }
      renderModels();
      renderFeatures();
    })();
  }
})();
