// Shared helpers: local profile storage, top bar, engine data loading, chart builders.
const $ = (id) => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
const cap = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : s);
const fmtDate = (s) => new Date(s).toLocaleDateString([], { month: "short", day: "numeric", year: "numeric" });
const fmtTime = (s) => new Date(s).toLocaleString([], { weekday: "short", hour: "2-digit", minute: "2-digit" });
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// Everything personal stays in this browser (localStorage). Wrapped so private mode never breaks the page.
const store = {
  get(k, dflt = null) { try { const v = JSON.parse(localStorage.getItem("gp_" + k)); return v ?? dflt; } catch { return dflt; } },
  set(k, v) { try { localStorage.setItem("gp_" + k, JSON.stringify(v)); } catch { /* storage unavailable */ } },
  clear() { try { Object.keys(localStorage).filter((k) => k.startsWith("gp_")).forEach((k) => localStorage.removeItem(k)); } catch { /* ignore */ } },
};
const profile = () => store.get("profile", null);
const assessment = () => {  // ignore results saved by older app versions (different format)
  const a = store.get("assessment", null);
  return a && Array.isArray(a.factors) && typeof a.probability === "number" ? a : null;
};
const LEVEL = {
  diabetes: { tone: "red", label: "Diabetes range" }, prediabetes: { tone: "amber", label: "Prediabetes" },
  high: { tone: "red", label: "High chance" }, moderate: { tone: "amber", label: "Medium chance" }, low: { tone: "green", label: "Low chance" },
};

const FOOD_EMOJI = {
  pepperoni_pizza: "🍕", cheeseburger: "🍔", hamburger: "🍔", burrito: "🌯", taco: "🌮", spaghetti: "🍝", mac_cheese: "🧀",
  fried_rice: "🍚", biryani: "🍛", sushi: "🍣", ramen: "🍜", chicken_breast: "🍗", fried_chicken: "🍗", salmon: "🐟",
  steak: "🥩", lentil_soup: "🥣", chickpea_curry: "🍛", caesar_salad: "🥗", turkey_sandwich: "🥪", white_rice: "🍚",
  brown_rice: "🍚", white_bread: "🍞", wholewheat_bread: "🍞", roti: "🫓", naan: "🫓", french_fries: "🍟",
  baked_potato: "🥔", green_salad: "🥗", oatmeal: "🥣", cornflakes: "🥣", egg: "🍳", pancake: "🥞", waffle: "🧇",
  bagel: "🥯", croissant: "🥐", idli: "🍘", dosa: "🫓", greek_yogurt: "🥛", apple: "🍎", banana: "🍌", orange: "🍊",
  grapes: "🍇", mango: "🥭", donut: "🍩", cookie: "🍪", chocolate_bar: "🍫", ice_cream: "🍨", granola_bar: "🍫",
  almonds: "🥜", chips: "🌽", cola: "🥤", diet_cola: "🥤", orange_juice: "🧃", milk: "🥛", latte: "☕", sweet_tea: "🧋",
  smoothie: "🥤", beer: "🍺", coffee_sugar: "☕", black_coffee: "☕",
};
const emojiFor = (foods) => FOOD_EMOJI[(foods || [])[0]] || "🍽️";

function el(tag, attrs = {}, parent) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
}

// ------------------------------------------------------------------ top bar
function greeting() {
  const h = new Date().getHours();
  return h < 12 ? "Good Morning" : h < 17 ? "Good Afternoon" : "Good Evening";
}

function initTopbar(extraAlerts = []) {
  const p = profile();
  const name = p?.name || "Guest";
  $("me-name").textContent = name;
  $("me-sub").textContent = p?.email || "Patient";
  $("avatar").textContent = name.split(" ").map((w) => w[0]).join("").slice(0, 2).toUpperCase();
  const a = assessment();
  const alerts = [];
  if (!a) alerts.push('<a href="/prediction">Start here: do your Risk Check so the app can make your plan</a>');
  else if (["diabetes", "high", "prediabetes"].includes(a.level)) alerts.push(`Your last result: <b>${esc(a.title)}</b>. Please book a check-up with your doctor.`);
  alerts.push(...extraAlerts);
  $("bell-count").textContent = alerts.length; $("bell-count").hidden = !alerts.length;
  $("alerts-pop").innerHTML = alerts.length ? alerts.map((x) => `<p>• ${x}</p>`).join("") : "<p>No notifications.</p>";
  $("bell").onclick = () => ($("alerts-pop").hidden = !$("alerts-pop").hidden);
}

// ------------------------------------------------------------------ engine data (sample CGM profile)
async function samplePid() {
  const ps = await (await fetch("/api/patients")).json();
  let pid = store.get("pid");
  if (!ps.some((p) => p.id === pid)) pid = (assessment()?.demo_patient?.id) || ps[0].id;
  return { pid, patients: ps };
}

async function engineData() {
  const { pid } = await samplePid();
  const r = await fetch(`/api/dashboard?pid=${encodeURIComponent(pid)}`);
  if (!r.ok) throw new Error(`engine error ${r.status}`);
  return r.json();
}

function showContent() { $("loading").hidden = true; $("content").hidden = false; }

// ------------------------------------------------------------------ charts
// Line chart of glucose with target band; optional forecast fan. opts: {values, start, stepMin, forecast, height, tickFmt, ticks}
function drawGlucose(svg, opts) {
  svg.innerHTML = "";
  const W = svg.clientWidth || 700, H = opts.height || 260, L = 38, R = 12, T = 12, B = 26;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const step = opts.stepMin * 60000, t0 = new Date(opts.start).getTime();
  const hist = opts.values, fc = opts.forecast;
  const n = hist.length + (fc ? fc.curve_q50.length : 0);
  const all = hist.filter((x) => x != null).concat(fc ? fc.curve_q90 : []);
  const ymax = Math.max(250, Math.ceil(Math.max(...all) / 50) * 50), ymin = 40;
  const X = (i) => L + (i / (n - 1)) * (W - L - R), Y = (v) => T + (1 - (v - ymin) / (ymax - ymin)) * (H - T - B);

  el("rect", { x: L, y: Y(180), width: W - L - R, height: Y(70) - Y(180), fill: "#E6F4EE", rx: 4 }, svg);
  for (let v = 50; v <= ymax; v += 50) {
    el("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: "#EDF2F4" }, svg);
    el("text", { x: L - 8, y: Y(v) + 4, "text-anchor": "end" }, svg).textContent = v;
  }
  const ticks = opts.ticks || 6;
  for (let k = 0; k <= ticks; k++) {
    const i = Math.round((k / ticks) * (n - 1)), when = new Date(t0 + i * step);
    el("text", { x: X(i), y: H - 7, "text-anchor": k === 0 ? "start" : k === ticks ? "end" : "middle" }, svg).textContent =
      (opts.tickFmt || ((d) => d.toLocaleDateString([], { month: "short", day: "numeric" })))(when);
  }
  // soft area under the line
  let d = "", pen = false;
  hist.forEach((v, i) => { if (v == null) { pen = false; return; } d += (pen ? "L" : "M") + X(i) + "," + Y(v); pen = true; });
  el("path", { d, fill: "none", stroke: "#1F8A8A", "stroke-width": hist.length > 300 ? 1.2 : 2.2, "stroke-linejoin": "round" }, svg);
  hist.forEach((v, i) => { if (v != null && (v < 70 || v > 250)) el("circle", { cx: X(i), cy: Y(v), r: 2.5, fill: v < 70 ? "#D9505B" : "#DE9530" }, svg); });

  if (fc) {
    const o = hist.length - 1, last = hist.filter((x) => x != null).slice(-1)[0];
    const up = [[X(o), Y(last)], ...fc.curve_q90.map((v, i) => [X(o + 1 + i), Y(v)])];
    const lo = fc.curve_q10.map((v, i) => [X(o + 1 + i), Y(v)]).reverse().concat([[X(o), Y(last)]]);
    el("rect", { x: X(o), y: T, width: X(n - 1) - X(o), height: H - T - B, fill: "rgba(119,102,240,.06)" }, svg);
    el("path", { d: "M" + up.concat(lo).map((p) => p.join(",")).join("L") + "Z", fill: "rgba(119,102,240,.18)" }, svg);
    el("path", { d: "M" + [[X(o), Y(last)], ...fc.curve_q50.map((v, i) => [X(o + 1 + i), Y(v)])].map((p) => p.join(",")).join("L"),
      fill: "none", stroke: "#7766F0", "stroke-width": 2.4, "stroke-dasharray": "5 4" }, svg);
    el("text", { x: X(o) + 6, y: T + 12 }, svg).textContent = "next 4 hours";
  }

  const tip = svg.parentElement.querySelector(".tip");
  if (!tip) return;
  svg.onmousemove = (ev) => {
    const r = svg.getBoundingClientRect(), x = ((ev.clientX - r.left) / r.width) * W;
    const i = Math.round(((x - L) / (W - L - R)) * (n - 1));
    if (i < 0 || i >= n) { tip.hidden = true; return; }
    let txt;
    if (i < hist.length) { if (hist[i] == null) { tip.hidden = true; return; } txt = `${Math.round(hist[i])} mg/dL`; }
    else { const k = i - hist.length; txt = `likely ${Math.round(fc.curve_q50[k])} mg/dL (between ${Math.round(fc.curve_q10[k])} and ${Math.round(fc.curve_q90[k])})`; }
    tip.hidden = false;
    tip.textContent = `${txt} · ${new Date(t0 + i * step).toLocaleString([], { weekday: "short", hour: "2-digit", minute: "2-digit" })}`;
    tip.style.left = `${(X(i) / W) * r.width}px`;
    tip.style.top = `${ev.clientY - r.top}px`;
  };
  svg.onmouseleave = () => (tip.hidden = true);
}

// Smooth line of daily averages (Home + History charts). points: [{label, value}]
function drawDaily(svg, points, { height = 220, band = [70, 180], unit = "mg/dL", color = "#2E9E6A", yMin, yMax } = {}) {
  svg.innerHTML = "";
  const W = svg.clientWidth || 600, H = height, L = 38, R = 16, T = 18, B = 26;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const vals = points.map((p) => p.value);
  const lo = yMin ?? Math.min(60, ...vals) - 10, hi = yMax ?? Math.max(200, ...vals) + 10;
  const X = (i) => L + (points.length === 1 ? 0.5 : i / (points.length - 1)) * (W - L - R), Y = (v) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
  if (band) el("rect", { x: L, y: Y(band[1]), width: W - L - R, height: Y(band[0]) - Y(band[1]), fill: "#E6F4EE", rx: 4 }, svg);
  const stepY = (hi - lo) > 60 ? 60 : 20;
  for (let v = Math.ceil(lo / stepY) * stepY; v <= hi; v += stepY) {
    el("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: "#EDF2F4" }, svg);
    el("text", { x: L - 8, y: Y(v) + 4, "text-anchor": "end" }, svg).textContent = v;
  }
  const pts = points.map((p, i) => [X(i), Y(p.value)]);
  const path = pts.map((p, i) => {
    if (!i) return `M${p[0]},${p[1]}`;
    const [x0, y0] = pts[i - 1], cx = (x0 + p[0]) / 2;
    return `C${cx},${y0} ${cx},${p[1]} ${p[0]},${p[1]}`;
  }).join("");
  const grad = `g${Math.random().toString(36).slice(2, 7)}`;
  const defs = el("defs", {}, svg), lg = el("linearGradient", { id: grad, x1: 0, x2: 0, y1: 0, y2: 1 }, defs);
  el("stop", { offset: "0%", "stop-color": color, "stop-opacity": 0.22 }, lg); el("stop", { offset: "100%", "stop-color": color, "stop-opacity": 0 }, lg);
  if (pts.length > 1) el("path", { d: path + `L${pts.at(-1)[0]},${H - B}L${pts[0][0]},${H - B}Z`, fill: `url(#${grad})` }, svg);
  el("path", { d: path, fill: "none", stroke: color, "stroke-width": 2.5 }, svg);
  points.forEach((p, i) => {
    el("circle", { cx: pts[i][0], cy: pts[i][1], r: 4, fill: "#fff", stroke: color, "stroke-width": 2 }, svg);
    el("text", { x: pts[i][0], y: H - 7, "text-anchor": points.length > 1 && i === 0 ? "start" : points.length > 1 && i === points.length - 1 ? "end" : "middle" }, svg).textContent = p.label;
    if (p.showValue) el("text", { x: pts[i][0], y: pts[i][1] - 10, "text-anchor": "middle", class: "val" }, svg).textContent = p.showValue;
  });
}

function sparkline(svg, values, color = "#2E9E6A") {
  svg.innerHTML = "";
  const v = values.map((x) => x ?? NaN), ok = v.filter((x) => !isNaN(x));
  if (!ok.length) return;
  const lo = Math.min(...ok) - 10, hi = Math.max(...ok) + 10;
  const pts = v.map((y, i) => (isNaN(y) ? null : `${(i / (v.length - 1)) * 130},${54 - ((y - lo) / (hi - lo)) * 50}`)).filter(Boolean);
  svg.setAttribute("viewBox", "0 0 130 56");
  el("path", { d: "M" + pts.join("L"), stroke: color, "stroke-width": 2.2, fill: "none" }, svg);
}

// Animate a number from 0 to `to` (ease-out); fmt formats each frame. Reduced-motion users get the final value.
function countUp(el, to, fmt = (v) => v, ms = 1000) {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) { el.textContent = fmt(to); return; }
  const t0 = performance.now();
  const tick = (t) => {
    const k = Math.min((t - t0) / ms, 1), e = 1 - (1 - k) ** 3;
    el.textContent = fmt(Math.round(to * e));
    if (k < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

function gauge(node, frac, color) {
  const c = 2 * Math.PI * 48;
  node.innerHTML = `<svg viewBox="0 0 116 116"><circle cx="58" cy="58" r="48" class="bg"/><circle cx="58" cy="58" r="48" class="fg" stroke="${color}"
    style="stroke-dasharray:${c};stroke-dashoffset:${c}"/></svg><b style="color:${color}">0%</b>`;
  requestAnimationFrame(() => requestAnimationFrame(() => (node.querySelector(".fg").style.strokeDashoffset = c * (1 - frac))));
  countUp(node.querySelector("b"), Math.round(frac * 100), (v) => `${v}%`, 1100);  // number rises with the ring
}

// Daily mean glucose for the last `days` days of a series
function dailyMeans(g, days) {
  const perDay = (24 * 60) / g.step_min, t0 = new Date(g.start).getTime(), out = [];
  const end = g.values.length;
  for (let d = days; d >= 1; d--) {
    const s = end - d * perDay, e = s + perDay;
    const vals = g.values.slice(Math.max(s, 0), e).filter((x) => x != null);
    if (vals.length) out.push({ date: new Date(t0 + (e - 1) * g.step_min * 60000), value: vals.reduce((a, b) => a + b, 0) / vals.length });
  }
  return out;
}

function rangeStats(values) {
  const v = values.filter((x) => x != null), f = (fn) => (v.filter(fn).length / Math.max(v.length, 1)) * 100;
  const mean = v.reduce((a, b) => a + b, 0) / Math.max(v.length, 1);
  const sd = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(v.length, 1));
  return { mean, cv: (sd / mean) * 100, tir: f((x) => x >= 70 && x <= 180), tbr: f((x) => x < 70), tar: f((x) => x > 180),
    vhigh: f((x) => x > 250), vlow: f((x) => x < 54), low: f((x) => x >= 54 && x < 70), high: f((x) => x > 180 && x <= 250) };
}

// ------------------------------------------------------------------ emergency screen (every page)
// Works without the server, the chat or a doctor: numbers and first-aid steps are all on the page.
function openEmergency(reason) {
  const box = $("sos");
  if (!box) return;
  const num = store.get("sos_number", "112"), p = profile() || {};
  $("sos-number").value = num;
  $("sos-num").textContent = num; $("sos-call").href = `tel:${num}`;
  const hasFamily = !!(p.emergency_phone || "").trim();
  $("sos-family").hidden = !hasFamily; $("sos-add").hidden = hasFamily;
  if (hasFamily) {
    $("sos-family-name").textContent = p.emergency_name ? `${p.emergency_name} (${p.emergency_phone})` : p.emergency_phone;
    $("sos-family").href = `tel:${p.emergency_phone.replace(/[^\d+]/g, "")}`;
  }
  $("sos-reason").hidden = !reason; $("sos-reason").textContent = reason || "";
  box.hidden = false;
  $("sos-close").focus();
}

function closeEmergency() { if ($("sos")) $("sos").hidden = true; }

if ($("sos")) {
  $("sos-btn").onclick = () => openEmergency();
  $("sos-close").onclick = closeEmergency;
  $("sos").onclick = (e) => { if (e.target === $("sos")) closeEmergency(); };
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeEmergency(); });
  $("sos-number").onchange = (e) => { store.set("sos_number", e.target.value); openEmergency($("sos-reason").textContent); };
}

// Danger signs in free text (chat). Errs on the side of caution: a false alarm only shows first-aid steps.
const DANGER_WORDS = ["faint", "fainted", "passed out", "pass out", "unconscious", "collapsed", "collapse", "seizure",
  "chest pain", "can't breathe", "cant breathe", "cannot breathe", "short of breath", "breathless", "very confused",
  "vomiting", "throwing up", "keep vomiting", "ketones", "fruity breath", "stroke", "can't wake", "cant wake", "emergency",
  "dying", "very dizzy", "shaking badly"];
function dangerCheck(text) {
  const t = ` ${text.toLowerCase()} `;
  const word = DANGER_WORDS.find((w) => t.includes(w));
  if (word) return `Your message mentions "${word.trim()}". That can be an emergency.`;
  // a blood sugar number that is dangerously low or high, e.g. "sugar is 45", "glucose 420", "reading 38 mg/dl"
  const m = t.match(/(sugar|glucose|reading|bs|level)[^0-9]{0,15}(\d{2,3})/) || t.match(/(\d{2,3})\s*mg/);
  if (m) {
    const v = +(m[2] || m[1]);
    if (v > 0 && v < 55) return `A blood sugar of ${v} mg/dL is dangerously low.`;
    if (v >= 400) return `A blood sugar of ${v} mg/dL is dangerously high.`;
  }
  return null;
}

if ($("sos") && location.hash === "#sos") openEmergency();  // deep link: /home#sos

// 24/7 doctor line: every "call a doctor" button dials it (default 104; a clinic can set its own number in /doctor)
if ($("doc-btn")) {
  fetch("/api/duty").then((r) => r.json()).then((d) => {
    const tel = `tel:${String(d.phone).replace(/[^0-9+]/g, "")}`;
    ["doc-btn", "sos-doctor", "duty-call"].forEach((id) => { if ($(id)) $(id).href = tel; });
    if ($("duty-call")) $("duty-call").textContent = `📞 Call a doctor now (${d.phone})`;
    if ($("sos-doctor")) $("sos-doctor").textContent = `👩‍⚕️ Talk to a doctor now (${d.phone})`;
  }).catch(() => {});  // keeps the default number if the server can't be reached
}

// phone menu: the sidebar slides in over the page
if ($("menu-btn")) {
  const setNav = (open) => document.body.classList.toggle("nav-open", open);
  $("menu-btn").onclick = () => setNav(!document.body.classList.contains("nav-open"));
  $("nav-scrim").onclick = () => setNav(false);
  document.querySelectorAll("#sidebar a").forEach((a) => a.addEventListener("click", () => setNav(false)));
}
