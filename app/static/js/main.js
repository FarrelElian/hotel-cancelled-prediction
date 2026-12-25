const $ = (s) => document.querySelector(s);
const form = $("#form");
const SAMPLES = {
  early: { lead_time: 210, stays_in_week_nights: 5, stays_in_weekend_nights: 2, adults: 2, total_of_special_requests: 0 },
  late: { lead_time: 3, stays_in_week_nights: 1, stays_in_weekend_nights: 0, adults: 1, total_of_special_requests: 2 },
};

function showError(msg) {
  const box = $("#error");
  box.textContent = msg || "";
  box.hidden = !msg;
}

function fillSelect(name, values, preferred) {
  const sel = form.elements[name];
  sel.replaceChildren(...values.map((v) => new Option(v, v)));
  if (preferred && values.includes(preferred)) sel.value = preferred;
}

async function init() {
  const d = new Date();
  d.setDate(d.getDate() + 30);
  form.elements.arrival_date.value = d.toISOString().slice(0, 10);

  const res = await fetch("/api/options");
  const data = await res.json();
  if (!res.ok) { showError(data.error); $("#submit").disabled = true; return; }
  $("#model").replaceChildren(...data.models.map((m) => new Option(m.label, m.id)));
  const o = data.options;
  fillSelect("hotel", o.hotel);
  for (const k of ["meal", "market_segment", "distribution_channel", "customer_type", "reserved_room_type"]) fillSelect(k, o[k]);
  fillSelect("agent", o.agent, "None");
  fillSelect("company", o.company, "None");
}

function readRecord() {
  const rec = {};
  for (const el of form.elements) {
    if (!el.name) continue;
    rec[el.name] = el.type === "checkbox" ? (el.checked ? 1 : 0) : el.value;
  }
  return rec;
}

async function post(url, body) {
  const res = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Terjadi kesalahan di server.");
  return data;
}

function renderResult(r) {
  const pct = r.probability * 100;
  $("#empty").hidden = true;
  $("#output").hidden = false;
  $("#prob").textContent = pct.toFixed(1);
  $("#level").replaceChildren("Risiko pembatalan ", Object.assign(document.createElement("strong"), { textContent: r.risk_level }));
  $("#fill").style.width = Math.min(pct, 100) + "%";
  $("#tick").style.left = r.threshold * 100 + "%";
  $("#ruler-note").textContent = `Garis putus-putus: batas keputusan model (${(r.threshold * 100).toFixed(1)}%). ` +
    (r.predicted_cancel ? "Reservasi ini diprediksi batal." : "Reservasi ini diprediksi tidak batal.");
}

function renderDrivers(list) {
  const max = Math.max(...list.map((d) => Math.abs(d.shap)), 1e-9);
  const ul = $("#drivers");
  ul.replaceChildren();
  const legend = document.createElement("li");
  legend.innerHTML = '<div class="legend"><span>Menurunkan risiko</span><span>Menaikkan risiko</span></div>';
  ul.append(legend);
  for (const d of list) {
    const li = document.createElement("li");
    const name = document.createElement("div");
    name.className = "name";
    const a = document.createElement("span"); a.textContent = d.label;
    const b = document.createElement("span"); b.textContent = String(d.value);
    name.append(a, b);
    const axis = document.createElement("div");
    axis.className = "axis";
    const bar = document.createElement("div");
    bar.className = "bar " + (d.shap >= 0 ? "up" : "down");
    bar.style.width = (Math.abs(d.shap) / max) * 50 + "%";
    bar.title = (d.shap >= 0 ? "+" : "") + (d.shap * 100).toFixed(1) + " poin persentase";
    axis.append(bar);
    li.append(name, axis);
    ul.append(li);
  }
}

async function run() {
  showError("");
  if (!form.reportValidity()) return;
  const body = { model: $("#model").value, record: readRecord() };
  const btn = $("#submit");
  btn.disabled = true;
  btn.textContent = "Menghitung…";
  try {
    renderResult(await post("/api/predict", body));
    $("#drivers").replaceChildren();
    $("#drivers-status").hidden = false;
    $("#drivers-status").textContent = "Menghitung penjelasan…";
    try {
      renderDrivers((await post("/api/explain", body)).drivers);
      $("#drivers-status").hidden = true;
    } catch (e) {
      $("#drivers-status").textContent = "Penjelasan belum bisa ditampilkan: " + e.message;
    }
  } catch (e) {
    showError(e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Hitung risiko";
  }
}

form.addEventListener("submit", (e) => { e.preventDefault(); run(); });
$("#model").addEventListener("change", () => { if (!$("#output").hidden) run(); });
document.querySelectorAll("[data-sample]").forEach((b) => b.addEventListener("click", () => {
  for (const [k, v] of Object.entries(SAMPLES[b.dataset.sample])) form.elements[k].value = v;
}));
init();
