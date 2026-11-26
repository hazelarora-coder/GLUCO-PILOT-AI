// Page logic. Personal data (profile, results, diet log) lives in localStorage; blood sugar/activity
// come from the engine's example CGM person until a real sensor is connected.
// All wording here is written for patients: no model names, no unexplained abbreviations.
const PAGE = document.body.dataset.page;
if (!profile()) location.replace("/");

const TONE_COLOR = { red: "#D9505B", amber: "#DE9530", green: "#2E9E6A" };
const FACTOR_ICON = { Glucose: "i-drop", BMI: "i-scale", Age: "i-calendar", DiabetesPedigreeFunction: "i-users",
  BloodPressure: "i-heart", Insulin: "i-pill", Pregnancies: "i-user", SkinThickness: "i-ruler" };
const human = (k) => k.replace(/_/g, " ");
const fmtN = (n) => Math.round(n).toLocaleString();
const bmiOf = (p) => (p?.height && p?.weight ? p.weight / (p.height / 100) ** 2 : p?.bmi ? +p.bmi : null);
const bmiWord = (b) => (b < 18.5 ? "underweight" : b < 25 ? "healthy weight" : b < 30 ? "overweight" : "obesity");
const sliceStart = (g, n) => new Date(new Date(g.start).getTime() + (g.values.length - n) * g.step_min * 60000);

// Blood sugar impact (glycaemic load) in words
const impact = (gl) => (gl <= 10 ? ["Low", "green"] : gl <= 19 ? ["Medium", "amber"] : ["High", "red"]);
const impactPill = (gl) => { const [w, t] = impact(gl); return `<span class="pill ${t}">${w} impact</span>`; };
// One blood sugar reading in words
const sugarWord = (v) => (v < 70 ? ["Too low", "red"] : v <= 180 ? ["Healthy", "green"] : v <= 250 ? ["High", "amber"] : ["Very high", "red"]);

// Engine activity actions -> everyday language (2,500 steps ≈ 25 minutes of walking)
const ACTION_TEXT = {
  "No action needed right now": "Nothing extra needed right now. Keep your usual routine.",
  "Walk 1,000 steps within 30 minutes": "Take a 10-minute walk in the next 30 minutes",
  "Walk 2,500 steps within 90 minutes": "Take a 25-minute walk in the next hour and a half",
  "Walk 4,000 steps within 120 minutes": "Take a 40-minute walk in the next 2 hours",
  "Do a 15-minute bodyweight resistance session": "Do 15 minutes of simple exercises (squats, wall push-ups)",
  "Eat 15 g of fast-acting carbohydrate and re-check glucose in 15 minutes": "Your blood sugar is low: have half a glass of juice or 3 sweets now, then check again in 15 minutes",
};
const actionText = (a) => ACTION_TEXT[a] || a;
const SHIELD_TEXT = [
  [/below 70/, "Your blood sugar is low, so we suggest treating that first instead of exercising."],
  [/On insulin/, "Because you take insulin and your blood sugar may drop, eat a small snack before exercising."],
  [/ketones/, "Your blood sugar is very high. With type 1 diabetes, check for ketones before exercising."],
  [/cap reached/, "You've already been very active today. Rest is fine."],
  [/not indicated/, "Your blood sugar isn't low, so you don't need a sweet snack."],
];
const shieldText = (r) => (SHIELD_TEXT.find(([re]) => re.test(r)) || [null, r])[1];

function whatIf(w) {
  const base = `After your last meal ("${esc(w.meal)}"), your blood sugar is expected to reach about <b>${w.peak_no_walk} mg/dL</b>`;
  if (w.peak_no_walk <= 140) return `${base}, which is healthy.`;
  return w.reduction >= 5 ? `${base}. A 25-minute walk after eating could keep it to about <b>${w.peak_walk} mg/dL</b>.`
    : `${base}. A short walk after meals helps keep it lower.`;
}
const li = (ic, tone, t, s) => `<li><span class="ib ${tone}"><svg><use href="#${ic}"/></svg></span><div><b>${t}</b><p>${s}</p></div></li>`;

// ------------------------------------------------------------------ risk-check result helpers
// What each input is called, how the person's value reads, and when it is outside the healthy range.
function factorInfo(f, a) {
  const x = a.answers, fam = { none: "no", one: "one close relative", two: "two or more close relatives" }[x.family];
  return {
    Glucose: { name: "Blood sugar after eating", val: `${x.glucose} mg/dL (normal is below 140)`, high: +x.glucose >= 140 },
    BMI: { name: "Weight for your height (BMI)", val: `BMI ${a.bmi}: ${bmiWord(a.bmi)} (healthy is 18.5–24.9)`, high: a.bmi >= 25 },
    Age: { name: "Age", val: `${x.age} years. Risk goes up with age, especially after 45.`, high: +x.age >= 45 },
    DiabetesPedigreeFunction: { name: "Diabetes in your family", val: !x.family ? "Not asked in this check." : x.family === "none" ? "You said no close relatives have diabetes." : `You said ${fam} ${x.family === "one" ? "has" : "have"} diabetes.`, high: !!x.family && x.family !== "none" },
    BloodPressure: { name: "Blood pressure", val: `lower number ${x.bp} (normal is below 80)`, high: +x.bp >= 80 },
    Insulin: { name: "Insulin level", val: `${x.insulin} μU/mL (typical is 16–166)`, high: +x.insulin > 166 },
    Pregnancies: { name: "Number of pregnancies", val: `${x.pregnancies}`, high: false },
    SkinThickness: { name: "Skin-fold thickness", val: `${x.skin} mm`, high: +x.skin > 35 },
  }[f.feature] || { name: f.label, val: "", high: false };
}

// The few things that matter most for this result, in plain words (max 4).
function reasonsList(a) {
  const x = a.answers, out = [];
  const row = (ic, tone, name, val, tag) => ({ ic, tone, name, val, tag });
  a.lab.evidence.filter((e) => !e.includes("normal")).forEach((e) => {
    const [name, rest] = e.split(": ");
    out.push(row("i-drop", rest.startsWith("diabetes") ? "red" : "amber", name.replace(/ [\d.]+ (mg\/dL|%)$/, ""), name.match(/[\d.]+ (mg\/dL|%)$/)?.[0] + " · " + rest, "Test result"));
  });
  a.factors.forEach((f) => {
    const info = factorInfo(f, a), d = f.delta_pts;
    if (f.feature === "Glucose" && out.length) return;          // already shown as a test result
    if (d >= 0.5) out.push(row(FACTOR_ICON[f.feature] || "i-spark", d >= 10 ? "red" : "amber", info.name, info.val,
      d >= 10 ? "Raises risk a lot" : d >= 3 ? "Raises risk" : "Raises risk a little"));
    else if (info.high) out.push(row(FACTOR_ICON[f.feature] || "i-spark", "amber", info.name, info.val, "Worth improving"));
  });
  if (x.active === "") out.push(row("i-walk", "amber", "Not active most days", "30 minutes of activity on most days lowers risk.", "Worth improving"));
  if (x.htn) out.push(row("i-heart", "amber", "High blood pressure", "Often goes together with diabetes.", "Raises risk"));
  return out.slice(0, 4);
}

const NEXT_STEPS = {
  diabetes: [["See a doctor in the next 2 weeks", "A repeat HbA1c or fasting blood sugar test confirms it. Show your summary from <a href='/careteam'>Doctor Review</a>, or call the 24/7 doctor today if you feel unwell."],
    ["Don't panic: diabetes is very manageable", "Found early, most people keep it well controlled with food, activity and, if needed, simple medicine from their doctor."],
    ["Change what you eat, starting today", "Cut out sugary drinks, keep carbs to about 45 g per meal (about 1 cup of rice or 2 roti) and fill half your plate with vegetables. Ideas in <a href='/recommendations'>Lifestyle Plan</a>."],
    ["Walk 10–15 minutes after every meal", "It's the easiest way to bring blood sugar down after eating."],
    ["Get your full picture", "Take the <a href='/consult'>Health Consultation</a>: it lists the check-ups you need (eyes, feet, kidneys, cholesterol) and questions to ask your doctor."]],
  prediabetes: [["Start your plan this week", "Small changes to food and activity in <a href='/recommendations'>Lifestyle Plan</a> can bring your blood sugar back to normal."],
    ["Aim to lose a little weight", "Losing 5–7% of your weight (about 4–5 kg for most people) cuts the chance of diabetes by more than half."],
    ["Re-test in a year", "Tell your doctor about this result and repeat the HbA1c test every year."]],
  high: [["Ask your doctor for a blood test", "An HbA1c test tells you for sure. Take your summary from <a href='/careteam'>Doctor Review</a>."],
    ["Start your plan now", "The meal ideas and step goal in <a href='/recommendations'>Lifestyle Plan</a> lower your risk."],
    ["Check again in 3 months", "Come back and redo the risk check to see your progress."]],
  moderate: [["Start your plan", "The tips in <a href='/recommendations'>Lifestyle Plan</a> can lower your risk."],
    ["Get a blood sugar test at your next check-up", "It's a quick, simple blood test."],
    ["Check again in 6 months", "Or sooner if your weight or health changes."]],
  low: [["Keep up your healthy habits", "Eating well and staying active keeps your risk low. Ideas are in <a href='/recommendations'>Lifestyle Plan</a>."],
    ["Routine screening", "Adults 35 and over should have a blood sugar test at least every 3 years."],
    ["Check again if things change", "For example if you gain weight or a family member gets diabetes."]],
};

// ------------------------------------------------------------------ care-team chat
// Messages go to the clinic server; a clinician replies from /doctor. The app never answers as a doctor.
function startChat() {
  let cid = store.get("chat_id");
  if (!cid) { cid = "p-" + Math.random().toString(36).slice(2, 12) + Date.now().toString(36); store.set("chat_id", cid); }
  const log = $("chat-log"), when = (t) => new Date(t * 1000).toLocaleString([], { weekday: "short", hour: "2-digit", minute: "2-digit" });
  let shown = -1;
  const draw = (msgs) => {
    if (msgs.length === shown) return;
    shown = msgs.length;
    const intro = `<div class="bubble them"><b>GLUCO-PILOT care team</b>Hi ${esc(profile().name.split(" ")[0])} 👋 Ask a doctor anything about your results, food or medicines. Our AI helper answers general questions straight away, and a licensed doctor will reply here too. <strong>Need a doctor right now?</strong> Tap <strong>📞 Call a doctor now</strong> at the top: a doctor answers 24/7.<small>automatic welcome message</small></div>`;
    const body = msgs.map((m) => m.from === "patient"
      ? `<div class="bubble me${m.urgent ? " urgent" : ""}">${m.urgent ? "⚠️ " : ""}${esc(m.text)}<small>${when(m.ts)}${m.urgent ? " · marked URGENT" : ""}</small></div>`
      : m.from === "assistant"
      ? `<div class="bubble them ai"><b>🤖 ${esc(m.name)}</b>${esc(m.text)}<small>instant answer · ${when(m.ts)}</small></div>`
      : `<div class="bubble them"><b>${esc(m.name || "Doctor")}</b>${esc(m.text)}<small>${when(m.ts)}</small></div>`).join("");
    const last = msgs.filter((m) => m.from !== "assistant").at(-1);  // the AI helper's answer doesn't end the wait for a doctor
    const waiting = !last || last.from !== "patient" ? ""
      : last.urgent ? `<div class="sys urgent">⚠️ This looks like it could be an emergency. It was sent to the care team as URGENT,
          but <b>don't wait for a reply</b>: call your emergency number now if you feel unwell.<br><button type="button" id="chat-sos">🚨 Open emergency help</button></div>`
      : last.kind === "callback" ? `<div class="sys">📞 Call-back requested. A doctor will phone <b>${esc(last.phone)}</b>, usually within 1 hour.</div>`
      : `<div class="sys">✓ Also sent to your care team. You'll see the doctor's reply here, so you can close this page.</div>`;
    log.innerHTML = intro + body + waiting;
    if ($("chat-sos")) $("chat-sos").onclick = () => openEmergency();
    log.scrollTop = log.scrollHeight;
  };
  const load = () => fetch(`/api/chat/${cid}`).then((r) => r.json()).then((d) => draw(d.messages || [])).catch(() => {});
  const send = async (text) => {
    text = text.trim();
    if (!text) return;
    const a = assessment(), p = profile();
    const patient = { name: p.name, age: p.age || "", sex: p.sex || "", result: a ? `${a.title} (${Math.round(a.probability * 100)}%)` : "no risk check yet" };
    const danger = dangerCheck(text);
    if (danger) openEmergency(`${danger} Don't wait for the chat. Call for help now if you feel unwell.`);  // safety first, then send
    const r = await fetch(`/api/chat/${cid}`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, patient, level: a?.level || "", urgent: !!danger, brief: window.CLIN_BRIEF || "" }) });
    if (r.ok) { $("chat-text").value = ""; draw((await r.json()).messages); } else alert("Message not sent. Please try again.");
  };
  $("chat-form").onsubmit = (e) => { e.preventDefault(); send($("chat-text").value); };
  $("chat-text").onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send($("chat-text").value); } };
  $("quick").querySelectorAll("button").forEach((b) => (b.onclick = () => send(b.textContent)));
  load();
  setInterval(() => { if (!document.hidden) load(); }, 5000);
}

// Module E patient summary with everyday words (numbers are unchanged, they were verified by the engine)
function plainSummary(t) {
  return t.replace(/Today's action: (.+?)\.?$/, (_, x) => `Suggestion for today: ${actionText(x).replace(/\.$/, "")}.`)
    .replace(/the 70% time-in-range goal/g, "the goal of being in the healthy range 70% of the time")
    .replace(/in the 70-180 range/g, "in the healthy range (70–180 mg/dL)")
    .replace(/carbohydrate/g, "carbs").replace(/glucose/g, "blood sugar");
}

const PAGES = {
  // ================================================================= HOME
  async home() {
    const p = profile(), a = assessment();
    $("page-title").textContent = `${greeting()}, ${p.name.split(" ")[0]}!`;

    // the 3-step guide works without engine data, so draw it first
    const ateToday = store.get("foodlog", []).some((m) => new Date(m.ts).toDateString() === new Date().toDateString());
    const steps = [["/prediction", "Do your Prediction", a ? `Done: ${LEVEL[a.level].label}` : "2 minutes · start here", !!a],
      ["/recommendations", "Follow your Lifestyle Plan", "meals, steps and habits for you", !!store.get("seen_plan")],
      ["/foodlog", "Write down your meals", ateToday ? "done for today" : "see how food affects you", ateToday]];
    const nextIdx = steps.findIndex((s) => !s[3]);
    $("steps").innerHTML = steps.map(([href, t, s, done], i) =>
      `<a href="${href}" class="${done ? "done" : i === nextIdx ? "next" : ""}"><span class="n">${done ? "✓" : i + 1}</span><div><b>${t}</b><small>${s}</small></div></a>`).join("");

    const D = await engineData();
    initTopbar(D.alerts); showContent();

    const hc = $("health-card");
    if (!a) {
      hc.innerHTML = `<span class="ib teal"><svg><use href="#i-target"/></svg></span><div style="flex:1"><h3>Start with your Risk Check</h3>
        <p>Answer a few simple questions to find out your chance of diabetes. Then we'll make a plan just for you.</p></div><a class="btn primary" href="/prediction">Start</a>`;
    } else {
      const tone = LEVEL[a.level].tone, status = { green: "Looking good", amber: "Needs attention", red: "Please see a doctor" }[tone];
      hc.style.background = { green: "", amber: "linear-gradient(120deg,#FDF2E1,#FFF8EE)", red: "linear-gradient(120deg,#FCEBED,#FFF5F6)" }[tone];
      hc.style.borderColor = { green: "", amber: "#F6DDB3", red: "#F6CDD2" }[tone];
      hc.innerHTML = `<span class="ib ${tone}"><svg><use href="#i-leaf"/></svg></span><div style="flex:1"><h3>Your result <span class="pill ${tone}" style="margin-left:6px">${status}</span></h3>
        <p><b>${esc(a.title)}</b> (risk score ${Math.round(a.probability * 100)}%). ${tone === "green" ? "Keep up the good habits!" : "Your plan to lower it is ready in Lifestyle Plan."}</p></div>
        <a class="link" href="/prediction">Details <svg><use href="#i-arrow"/></svg></a>`;
    }
    const g = D.glucose, today = g.values.slice(-96).filter((x) => x != null);
    const avg = Math.round(today.reduce((s, x) => s + x, 0) / today.length), [w, t] = sugarWord(avg);
    $("today-avg").textContent = avg;
    $("today-pill").textContent = w; $("today-pill").className = "pill " + t;
    sparkline($("spark"), g.values.slice(-48));

    $("st-tir").textContent = `${Math.round(g.tir)}%`;
    const better = g.tir_delta >= 0;
    $("st-tir-d").innerHTML = `Goal: over 70% · <span class="${better ? "up" : "down"}">${better ? "↑" : "↓"} ${Math.abs(g.tir_delta)}% ${better ? "better" : "worse"} than last week</span>`;
    const hs = D.health_score, left = hs.goal - hs.steps_today;
    $("st-steps").textContent = fmtN(hs.steps_today);
    $("st-steps-d").textContent = left > 0 ? `Goal ${fmtN(hs.goal)} · ${fmtN(left)} to go` : `Goal ${fmtN(hs.goal)} · reached! 🎉`;
    const logs = store.get("foodlog", []).filter((m) => new Date(m.ts).toDateString() === new Date().toDateString());
    const kcal = logs.length ? logs.reduce((s, m) => s + m.kcal, 0) : hs.kcal_today;
    $("st-kcal").textContent = fmtN(kcal);
    $("st-kcal-d").textContent = logs.length ? "from your Diet Log · guide 2,000" : "example meals · guide 2,000";

    const days = dailyMeans(g, 7);
    drawDaily($("trend"), days.map((d) => ({ label: d.date.toLocaleDateString([], { weekday: "short", day: "numeric" }), value: d.value })));
    $("insight").querySelector("span").textContent = g.tir >= 70
      ? (g.tir_delta >= -2 ? "Your blood sugar has been in the healthy range most of the time. Keep following your plan!"
        : `Your blood sugar is still healthy most of the time, but a little less than last week. Check your recent meals in the Diet Log.`)
      : `Your blood sugar was in the healthy range ${Math.round(g.tir)}% of the time. The goal is more than 70%. The tip below can help.`;
    $("daily-summary").textContent = plainSummary(D.doctor.patient_summary);
    $("rec-action").textContent = actionText(D.recommendation.action);
    $("rec-why").innerHTML = whatIf(D.recommendation.whatif);
  },

  // ================================================================= RISK CHECK
  prediction() {
    initTopbar();
    const form = $("pred-form"), p = profile();
    const fill = (obj) => Object.entries(obj || {}).forEach(([k, v]) => { if (form[k] && v != null && typeof v !== "object") form[k].value = v; });
    const a0 = assessment();
    fill({ age: p.age, bmi: bmiOf(p) ? bmiOf(p).toFixed(1) : "" }); fill(a0?.answers); if (a0) form.bmi.value = a0.bmi;
    $("fill-example").onclick = () => fill({ pregnancies: 2, glucose: 150, bp: 80, insulin: 150, bmi: 29, age: 35 });

    form.onsubmit = async (e) => {
      e.preventDefault();
      const answers = Object.fromEntries(new FormData(form).entries());
      const btn = $("predict-btn"); btn.disabled = true; btn.innerHTML = `<span class="btn-spin"></span>Predicting…`;
      const r = await fetch("/api/assess", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(answers) });
      btn.disabled = false; btn.textContent = "Predict my risk →";
      const res = await r.json();
      if (!r.ok) { alert(res.error || "Something went wrong. Please try again."); return; }
      const rec = { ...res, answers, at: new Date().toISOString() };
      store.set("assessment", rec);
      store.set("history", [rec, ...store.get("history", [])].slice(0, 50));
      store.set("pid", res.demo_patient.id);
      store.set("profile", { ...profile(), age: answers.age, bmi: answers.bmi });
      initTopbar(); render(rec, true);
      $("result").scrollIntoView({ behavior: "smooth", block: "start" });
    };

    function render(a, fresh) {
      const sec = $("result");
      sec.hidden = false;
      if (fresh) { sec.classList.remove("replay"); void sec.offsetWidth; sec.classList.add("replay"); }  // re-run entrance animation
      const pct = Math.round(a.probability * 100), tone = LEVEL[a.level].tone;
      $("result-box").className = "result anim " + tone;
      gauge($("gauge"), a.probability, TONE_COLOR[tone]);
      $("r-title").textContent = a.title;
      $("r-msg").textContent = a.message;
      const fs = a.factors.filter((f) => Math.abs(f.delta_pts) >= 0.5).slice(0, 3);
      $("factors").innerHTML = fs.map((f, i) => { const up = f.delta_pts > 0;
        return `<div class="factor pop-in" style="animation-delay:${0.25 + i * 0.12}s"><span class="ib ${up ? "red" : "green"}"><svg><use href="#${FACTOR_ICON[f.feature] || "i-spark"}"/></svg></span>
          <div><small>${f.feature === "DiabetesPedigreeFunction" ? "Family history" : f.label}</small><b class="${up ? "pos" : "neg"}" data-count="${Math.abs(f.delta_pts).toFixed(0)}" data-sign="${up ? "+" : "−"}">${up ? "+" : "−"}0%</b></div></div>`; }).join("")
        || `<p class="muted" style="margin:0">Add your glucose value to see the key factors.</p>`;
      $("factors").querySelectorAll("[data-count]").forEach((b) => countUp(b, +b.dataset.count, (v) => `${b.dataset.sign}${v}%`, 900));
      $("next-steps").innerHTML = NEXT_STEPS[a.level].map(([t, s]) => `<li><div><b>${t}</b><p>${s}</p></div></li>`).join("");
      $("a-ml").textContent = `${pct}%`;
      $("a-ml-d").textContent = "Chance of diabetes estimated from your data (logistic regression, Pima dataset).";
      $("a-ada").innerHTML = `${a.ada_score.score} <small class="muted">/ 11</small>`;
      $("a-ada-d").textContent = (a.ada_score.high_risk ? "5 or more = high risk. " : "Below the high-risk cut-off of 5. ") +
        (a.ada_score.factors.length ? `Points from: ${a.ada_score.factors.join(", ")}.` : "");
      $("a-lab").textContent = a.lab.category ? { normal: "Normal", prediabetes: "Prediabetes range", diabetes: "Diabetes range" }[a.lab.category] : "Not entered";
      $("a-lab-d").innerHTML = a.lab.evidence.length ? a.lab.evidence.map(esc).join("<br>") : "Enter your glucose value for this check.";
    }
    if (a0) render(a0, false);
  },

  // ================================================================= MY PLAN
  async recommendations() {
    initTopbar();
    store.set("seen_plan", true);
    const a = assessment(), level = a?.level || "low", p = profile();
    $("no-pred").hidden = !!a;
    $("plan-for").hidden = !a;
    if (a) $("plan-for").querySelector("span").innerHTML = `This plan is made for your result: <b>${esc(a.title)}</b>. Start with one or two changes. Small steps add up.`;
    const [plan, D] = await Promise.all([fetch(`/api/meal_plan?level=${level}`).then((r) => r.json()), engineData()]);
    showContent();
    const bmi0 = bmiOf(p), kg = bmi0 >= 25 && +p.weight ? `${(p.weight * 0.05).toFixed(0)}–${(p.weight * 0.07).toFixed(0)} kg` : null;
    const PRIO = {
      diabetes: [["See a doctor within 2 weeks", "Get a repeat test to confirm, and a care plan. Bring your summary from Doctor Review."],
        ["Keep carbs to about 45 g per meal", "That's roughly 1 cup of rice or 2 roti. Fill the rest of the plate with vegetables and protein."],
        ["Walk 10–15 minutes after every meal", "The easiest way to bring blood sugar down after eating."]],
      prediabetes: [[kg ? `Lose ${kg}` : "Stay at a healthy weight", kg ? "5–7% of your weight. This alone can cut your chance of diabetes by more than half." : "Your weight is healthy. Keep it there."],
        ["Move 150 minutes a week", "For example a brisk 30-minute walk on 5 days."],
        ["Swap white for brown", "Brown rice, whole-wheat bread and oats instead of white rice, white bread and sugary cereal."]],
      high: [["Get an HbA1c blood test", "Ask your doctor at your next visit. It tells you for sure."],
        [kg ? `Lose ${kg}` : "Move 150 minutes a week", kg ? "5–7% of your weight lowers your risk a lot." : "For example a brisk 30-minute walk on 5 days."],
        ["Cut out sugary drinks", "Soda, sweet tea and juice raise blood sugar fast. Choose water instead."]],
      moderate: [["Move a little more", "Aim for 30 minutes of walking on most days."],
        ["Cut out sugary drinks", "Choose water, or tea and coffee without sugar."],
        ["Get tested every 1–3 years", "A simple blood sugar test at your check-up."]],
      low: [["Keep active", "30 minutes of activity on most days keeps your risk low."],
        ["Eat plenty of vegetables", "Half your plate at lunch and dinner."],
        ["Check again every 3 years", "Or sooner if your weight or health changes."]],
    }[level];
    $("prio").innerHTML = PRIO.map(([t, s], i) => `<div><span class="n">Priority ${i + 1}</span><b>${t}</b><p>${s}</p></div>`).join("");
    document.querySelectorAll("#tabs button").forEach((b) => (b.onclick = () => {
      document.querySelectorAll("#tabs button").forEach((x) => x.classList.toggle("on", x === b));
      document.querySelectorAll("[data-panel]").forEach((s) => (s.hidden = s.dataset.panel !== b.dataset.tab));
    }));

    // food
    $("portion-note").textContent = plan.portion_note ? "Smaller rice, bread and potato portions because of your result" : "";
    const doy = Math.floor((Date.now() - new Date(new Date().getFullYear(), 0, 0)) / 864e5);
    const carbGoal = ["diabetes", "prediabetes", "high"].includes(level) ? { breakfast: 45, lunch: 45, dinner: 45, snack: 15 } : null;
    const idx = {}, SLOT = { breakfast: "Breakfast", lunch: "Lunch", dinner: "Dinner", snack: "Snack" };
    const mealRow = (slot) => {
      const opts = plan[slot], m = opts[idx[slot] % opts.length];
      return `<div class="meal-row"><div class="meal-img">${emojiFor(m.foods)}</div><div><span class="slot">${SLOT[slot]}</span><b>${esc(m.name)}</b>
        <span class="macros">${m.carbs} g carbs · ${m.fiber} g fibre · ${m.protein} g protein · ${m.kcal} calories</span> ${impactPill(m.gl)}
        ${carbGoal ? (m.carbs <= carbGoal[slot] ? `<span class="carb-ok">✓ fits your carb goal</span>` : `<span class="carb-over">a little above your ${carbGoal[slot]} g goal, so take a smaller portion</span>`) : ""}</div>
        <button data-slot="${slot}" title="Show another idea"><svg><use href="#i-chevron"/></svg></button></div>`;
    };
    const drawMeals = () => {
      $("meals").innerHTML = Object.keys(SLOT).map(mealRow).join("");
      $("meals").querySelectorAll("button").forEach((b) => (b.onclick = () => { idx[b.dataset.slot]++; drawMeals(); }));
    };
    Object.keys(SLOT).forEach((s) => (idx[s] = doy));
    drawMeals();
    const SWAP = { cola: "try water or sparkling water", white_bread: "try whole-wheat bread", french_fries: "try a baked potato or salad",
      donut: "try fruit or yogurt", cornflakes: "try oats", sweet_tea: "try tea without sugar" };
    $("avoid").innerHTML = plan.avoid.map((f) => `<div><span class="e">${FOOD_EMOJI[f.food] || "🚫"}</span><b style="display:block">${f.label}</b><small style="color:var(--green)">${SWAP[f.food] || ""}</small></div>`).join("");

    // activity
    const active = !!p.active;
    $("step-goal").textContent = active ? "8,000–10,000 steps a day" : "Start with 5,000 steps a day";
    $("step-goal-d").textContent = active ? "You're already active, well done! Also try 2–3 short strength sessions a week (see below)."
      : "That's about 50 minutes of walking spread over the day. Add 1,000 more steps each week until you reach 7,500. Short walks after meals count!";
    $("act-now").textContent = actionText(D.recommendation.action);
    $("act-why").innerHTML = whatIf(D.recommendation.whatif);
    $("act-shield").hidden = !D.recommendation.shield_reason;
    $("act-shield").textContent = `Safety note: ${shieldText(D.recommendation.shield_reason || "")}`;
    $("act-plan").innerHTML = [
      li("i-walk", "teal", "Walk briskly 30 minutes, 5 days a week", "Fast enough that you can talk but not sing. You can split it into 3 walks of 10 minutes."),
      li("i-activity", "violet", "Strength exercises 2–3 times a week", "Squats, wall push-ups or lifting water bottles. No gym needed."),
      li("i-food", "green", "Walk 10–15 minutes after your biggest meal", "This helps your body use the sugar from the meal."),
      li("i-clock", "amber", "Don't sit for too long", "Stand up and move for a few minutes every 30 minutes."),
      li("i-heart", "pink", "Stretching or yoga", "10–20 minutes, 2–3 times a week, for flexibility and balance."),
    ].join("");

    // daily habits
    const bmi = bmiOf(p), w = +p.weight;
    $("life-plan").innerHTML = [
      bmi && bmi >= 25
        ? li("i-scale", "violet", w ? `Aim to lose ${(w * 0.05).toFixed(1)}–${(w * 0.07).toFixed(1)} kg` : "Aim to lose 5–7% of your weight", `That's 5–7% of your weight (your BMI is ${bmi.toFixed(1)}, ${bmiWord(bmi)}). In a large study, losing this much weight cut the chance of getting diabetes by more than half. Aim for about 0.5 kg a week.`)
        : li("i-scale", "green", "Keep a healthy weight", bmi ? `Your BMI is ${bmi.toFixed(1)}, a healthy weight. Well done!` : "Add your height and weight in My Profile."),
      li("i-moon", "blue", "Sleep 7–9 hours a night", "Poor sleep makes blood sugar harder to control and makes you hungrier."),
      li("i-sun", "amber", "Look after stress", "Stress raises blood sugar. Try 10 minutes of slow breathing, a walk outside or a hobby you enjoy."),
      li("i-glass", "teal", "Drink water, limit alcohol", "No more than 1 drink a day for women or 2 for men, and never on an empty stomach."),
      li("i-alert", "red", "Don't smoke", "Smoking makes diabetes more likely and more harmful. Your doctor can help you quit."),
    ].join("");

    // check-ups
    const sched = {
      diabetes: [["i-doctor", "red", "See a doctor soon", "A repeat blood test (HbA1c or fasting blood sugar) will confirm the result, and your doctor will make a care plan with you."],
        ["i-drop", "violet", "Check your blood sugar regularly", "A finger-prick meter or a sensor shows how food and activity affect you."],
        ["i-calendar", "teal", "HbA1c test every 3 months", "until it's on target, then every 6 months."]],
      prediabetes: [["i-calendar", "amber", "HbA1c or fasting blood sugar test every year", "so any change is caught early."],
        ["i-doctor", "teal", "Ask about a prevention programme", "Group programmes on food and activity work very well at this stage."]],
      high: [["i-doctor", "red", "Get a blood test", "Ask for an HbA1c or fasting blood sugar test at your next visit."],
        ["i-calendar", "amber", "Test again every year", "while your risk stays high."]],
      moderate: [["i-calendar", "amber", "Get tested every 1–3 years", "or sooner if your weight or family history changes."]],
      low: [["i-calendar", "green", "Routine check-ups", "Adults 35 and over should have a blood sugar test at least every 3 years."]],
    }[level];
    $("mon-plan").innerHTML = sched.map((s) => li(...s)).join("") + li("i-target", "blue", "Redo your Risk Check", "whenever your weight, activity or test results change.");
    const tg = level === "diabetes"
      ? [["HbA1c (3-month average)", "below 7%"], ["Blood sugar before breakfast", "80–130 mg/dL"], ["Blood sugar 1–2 hours after meals", "below 180 mg/dL"],
        ["Time in healthy range (with a sensor)", "more than 70%"], ["Blood pressure", "below 130/80"]]
      : [["HbA1c (3-month average)", "below 5.7%"], ["Blood sugar before breakfast", "below 100 mg/dL"], ["Blood sugar 2 hours after meals", "below 140 mg/dL"],
        ["Blood pressure", "below 130/80"], ["Waist size", p.sex === "M" ? "below 102 cm (40 in)" : "below 88 cm (35 in)"]];
    $("targets").innerHTML = tg.map(([k, v]) => `<li><span>${k}</span><b>${v}</b></li>`).join("");
  },

  // ================================================================= BLOOD SUGAR
  async glucose() {
    const D = await engineData();
    initTopbar(D.alerts); showContent();
    const g = D.glucose, per = (24 * 60) / g.step_min;
    const setWord = (id, v) => { const [w, t] = sugarWord(v); $(id).textContent = w; $(id).style.color = TONE_COLOR[t]; };
    $("now").textContent = Math.round(g.now); setWord("now-word", g.now);

    // manual meter readings (kept in this browser)
    const judge = (v, when) => {
      if (v < 70) return ["Too low", "red"];
      const [ok, high] = { fasting: [99, 125], after: [140, 199], before: [130, 180], bedtime: [130, 180] }[when];
      return v <= ok ? ["Healthy", "green"] : v <= high ? ["A bit high", "amber"] : ["High", "red"];
    };
    const WHEN = { before: "before a meal", after: "after a meal", fasting: "fasting", bedtime: "bedtime" };
    const drawReadings = () => {
      const rs = store.get("readings", []);
      $("my-readings").innerHTML = rs.length ? `<ul class="kv">${rs.slice(0, 5).map((r, i) => { const [w, t] = judge(r.value, r.when);
        return `<li><span>${fmtTime(r.ts)} · ${WHEN[r.when]}</span><b>${r.value} mg/dL <span class="pill ${t}">${w}</span> <button class="link" data-i="${i}" title="Delete">×</button></b></li>`; }).join("")}</ul>`
        : `<p class="muted small" style="margin:6px 0 0">No readings yet. Type the number from your meter and press Save.</p>`;
      $("my-readings").querySelectorAll("button").forEach((b) => (b.onclick = () => { const l = store.get("readings", []); l.splice(+b.dataset.i, 1); store.set("readings", l); drawReadings(); }));
    };
    $("read-form").onsubmit = (e) => {
      e.preventDefault();
      const f = e.target;
      store.set("readings", [{ value: +f.value.value, when: f.when.value, ts: new Date().toISOString() }, ...store.get("readings", [])].slice(0, 200));
      f.value.value = ""; drawReadings();
    };
    drawReadings();

    // long-term prediction: HbA1c trajectory (Model A2) and complication risk (Model C)
    const a1 = D.risk.a1c, d = a1["+90d"] - a1.baseline;
    $("a1c-now").textContent = `${a1.baseline.toFixed(1)}%`; $("a1c-90").textContent = `${a1["+90d"].toFixed(1)}%`;
    const tr = d < -0.2 ? ["Going down", "green"] : d > 0.2 ? ["Going up", "red"] : ["Steady", "blue"];
    $("a1c-pill").textContent = tr[0]; $("a1c-pill").className = "pill " + tr[1];
    const cat = D.risk.category;
    $("comp-pill").textContent = cap(cat); $("comp-pill").className = "pill " + { low: "green", moderate: "amber", high: "red" }[cat];
    let days = 7;
    const draw = () => {
      const n = Math.min(days * per, g.values.length), vals = g.values.slice(-n);
      drawGlucose($("gchart"), { values: vals, start: sliceStart(g, n), stepMin: g.step_min, height: 320, ticks: Math.min(days, 7) });
      const s = rangeStats(vals), prev = g.values.length >= 2 * n ? rangeStats(g.values.slice(-2 * n, -n)) : null;
      $("avg").textContent = Math.round(s.mean); setWord("avg-word", s.mean);
      $("tir").textContent = `${Math.round(s.tir)}%`;
      const diff = prev ? Math.round(s.tir - prev.tir) : null;
      $("tir-d").innerHTML = (s.tir >= 70 ? `<span style="color:${TONE_COLOR.green}">Goal reached (over 70%)</span>` : `<span style="color:${TONE_COLOR.amber}">Goal: over 70%</span>`) +
        (diff != null ? ` <span class="muted" style="font-weight:500">· ${diff >= 0 ? "↑" : "↓"} ${Math.abs(diff)}% vs the ${days} days before</span>` : "");
      const bands = [["Very high (above 250)", s.vhigh, "#B45309"], ["High (181–250)", s.high, "#DE9530"], ["Healthy (70–180)", s.tir, "#2E9E6A"],
        ["Low (54–69)", s.low, "#D9505B"], ["Very low (below 54)", s.vlow, "#8F1D2B"]];
      $("stack").innerHTML = bands.map(([, v, c]) => `<div style="flex:${Math.max(v, 0.001)};background:${c}"></div>`).join("");
      const hrs = (v) => { const m = Math.round((v / 100) * 24 * 60); return m >= 60 ? `≈ ${Math.round(m / 60)} h a day` : m > 0 ? `≈ ${m} min a day` : "none"; };
      $("ranges").innerHTML = bands.map(([l, v, c]) => `<li><span class="sw" style="background:${c}"></span>${l}<small class="muted" style="margin-left:6px">${hrs(v)}</small><b>${Math.round(v)}%</b></li>`).join("");
      $("swing").textContent = s.cv <= 36
        ? "Your blood sugar is fairly steady, without big ups and downs. That's good."
        : "Your blood sugar goes up and down a lot. Regular meals, fewer sugary foods and walks after eating can make it steadier.";
    };
    document.querySelectorAll("#range-tabs button").forEach((b) => (b.onclick = () => {
      document.querySelectorAll("#range-tabs button").forEach((x) => x.classList.toggle("on", x === b));
      days = +b.dataset.days; draw();
    }));
    draw();
    const fcDraw = () => drawGlucose($("fchart"), { values: g.values.slice(-48), start: sliceStart(g, 48), stepMin: g.step_min, forecast: D.forecast, height: 240, ticks: 4,
      tickFmt: (d) => d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }) });
    fcDraw();
    window.onresize = () => { draw(); fcDraw(); };
    const q = D.forecast.curve_q50, lo = D.forecast.curve_q10;
    $("fc-boxes").innerHTML = [1, 2, 3, 4].map((h) => { const v = Math.round(q[4 * h - 1]), [w, t] = sugarWord(v);
      return `<div><small>in ${h} hour${h > 1 ? "s" : ""}</small><b>${v}</b><small style="color:${TONE_COLOR[t]};font-weight:600">${w}</small></div>`; }).join("");
    const peak = Math.max(...q), minLo = Math.min(...lo);
    $("fc-insight").querySelector("span").textContent = D.forecast.hypo_risk_1h || minLo < 70
      ? `Your blood sugar could drop to about ${Math.round(minLo)} in the next few hours. Keep a sweet snack or juice nearby and check again.`
      : peak - g.now > 30 ? `Your blood sugar will probably rise to about ${Math.round(peak)}. A short walk can help keep it lower.`
      : `Your blood sugar should stay around ${Math.round(q[15])} for the next 4 hours. Nothing to do.`;
  },

  // ================================================================= FOOD DIARY
  foodlog() {
    initTopbar();
    let sample = [];
    const logs = () => store.get("foodlog", []);
    $("today-date").textContent = new Date().toLocaleDateString([], { weekday: "long", month: "short", day: "numeric" });
    const renderToday = () => {
      const t = logs().filter((m) => new Date(m.ts).toDateString() === new Date().toDateString());
      const sum = (k) => t.reduce((s, m) => s + (m[k] || 0), 0);
      $("today").innerHTML = [["Meals", t.length], ["Carbs", `${sum("carbs")} g`], ["Calories", fmtN(sum("kcal"))],
        ["Highest impact", t.length ? impactPill(Math.max(...t.map((m) => m.gl))) : "–"]]
        .map(([k, v]) => `<div><small>${k}</small><b>${v}</b></div>`).join("");
    };
    const item = (m, mine, i) => `<div class="log-item" data-s="${esc((m.text + " " + m.foods.join(" ")).toLowerCase())}"><div class="meal-img">${emojiFor(m.foods)}</div>
        <div><b>${esc(m.text)}</b><small>${m.carbs} g carbs · ${m.kcal} calories · ${impactPill(m.gl)}</small>
        <small style="display:block">${fmtTime(m.ts)}${mine ? "" : " · example meal"}${m.unresolved?.length ? ` · couldn't find: ${esc(m.unresolved.join(", "))}` : ""}</small></div>
        ${mine ? `<button class="x" data-i="${i}" title="Delete">×</button>` : ""}</div>`;
    const renderLogs = () => {
      const mine = logs();
      $("logs").innerHTML = (mine.map((m, i) => item(m, true, i)).join("") +
        (sample.length ? `<p class="muted small" style="margin:14px 0 0">Example meals (from the example person):</p>` + sample.map((m) => item(m, false)).join("") : ""))
        || `<div class="empty">Nothing yet. Type your first meal above.</div>`;
      $("logs").querySelectorAll(".x").forEach((b) => (b.onclick = () => { const l = logs(); l.splice(+b.dataset.i, 1); store.set("foodlog", l); renderLogs(); renderToday(); }));
    };
    $("search").oninput = (e) => {
      const q = e.target.value.toLowerCase().trim();
      document.querySelectorAll(".log-item").forEach((x) => (x.hidden = q && !x.dataset.s.includes(q)));
    };
    $("examples").querySelectorAll("button").forEach((b) => (b.onclick = () => { $("meal-text").value = b.textContent; $("analyze-form").requestSubmit(); }));
    $("analyze-form").onsubmit = async (e) => {
      e.preventDefault();
      const text = $("meal-text").value.trim();
      if (!text) { $("meal-text").focus(); return; }
      const btn = e.target.querySelector("button[type=submit]"); btn.disabled = true;
      const r = await fetch("/api/parse_meal", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) });
      btn.disabled = false;
      const m = await r.json();
      if (!r.ok) return;
      $("analysis").hidden = false;
      if (!m.foods.length) {
        $("analysis").innerHTML = `<div class="notice warn"><svg><use href="#i-alert"/></svg><span>Sorry, we couldn't recognise any food in "${esc(text)}". Try simple words, like "rice", "2 eggs" or "an apple".</span></div>`;
        return;
      }
      store.set("foodlog", [{ ...m, ts: new Date().toISOString() }, ...logs()].slice(0, 200));
      const [w, tone] = impact(m.gl);
      const advice = { Low: "Great choice! This meal won't raise your blood sugar much.",
        Medium: "OK. To keep your blood sugar steadier, add vegetables or take a short walk after eating.",
        High: "This meal will raise your blood sugar a lot. A 10–15 minute walk afterwards helps. Next time, try a smaller portion or swap to brown/whole-grain options." }[w];
      $("analysis").innerHTML = `<div style="display:flex;align-items:center;gap:12px;margin-bottom:12px"><div class="meal-img">${emojiFor(m.foods)}</div>
        <div><b>Saved to your diary ✓</b><div class="muted small">We found: ${(m.found || m.foods.map(human)).map(esc).join(", ")}${m.unresolved.length ? ` · couldn't find: ${esc(m.unresolved.join(", "))}` : ""}</div></div></div>
        <div class="macro-grid"><div><small>Blood sugar impact</small><b style="color:${TONE_COLOR[tone]}">${w}</b></div><div><small>Carbs</small><b>${m.carbs} g</b></div>
        <div><small>Fibre</small><b>${m.fiber} g</b></div><div><small>Calories</small><b>${m.kcal}</b></div></div>
        ${brandCards(m.brands)}
        <div class="notice ${w === "High" ? "warn" : ""}" style="margin-top:12px"><svg><use href="#i-${w === "High" ? "walk" : "leaf"}"/></svg><span>${advice}</span></div>`;
      $("meal-text").value = "";
      skipped.clear(); renderPicker();
      renderLogs(); renderToday();
    };
    // ---------- brand answer: one line per brand, its impact and why ----------
    function brandCards(brands) {
      if (!brands?.length) return "";
      return brands.map((b) => {
        const [bw] = impact(b.gl);
        const why = b.carbs === 0 ? "no sugar, so it hardly raises blood sugar."
          : b.sugar >= 15 ? (bw === "Low" ? `a lot of sugar (${b.sugar} g). Have it only sometimes.` : `high sugar (${b.sugar} g), so it raises blood sugar quickly.`)
          : b.sugar >= 5 ? `some sugar (${b.sugar} g). OK sometimes.`
          : bw !== "Low" ? `low sugar, but this amount has a lot of carbs (${b.carbs} g).` : "low sugar. A good choice.";
        return `<div class="notice ${bw === "High" ? "warn" : ""}" style="margin-top:10px;display:block"><b>${esc(b.name)}</b> ${impactPill(b.gl)}
          <div class="small" style="margin-top:4px">${bw} impact: ${why}${b.swap && bw !== "Low" ? ` Better choice: ${esc(b.swap)}.` : ""}</div></div>`;
      }).join("");
    }

    // ---------- one-tap brand picker: type "oats" -> tap Quaker / Saffola / Kellogg's ----------
    let menu = [];
    const skipped = new Set();                                  // groups the user answered "Not sure" for
    const wordRe = (w) => new RegExp(`(^|[^a-z0-9])(${w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")})(?![a-z0-9])`, "i");
    const norm = (t) => t.toLowerCase().replace(/['’]/g, "").replace(/-/g, " ");
    const FOLLOW = ["biscuit", "biscuits", "cookie", "cookies", "chocolate", "chocolates", "chips", "noodles", "oats", "bread", "juice", "flakes", "cereal",
      "rice", "roti", "rotis", "chapati", "chapatis", "milk", "curd", "dahi", "yogurt", "namkeen", "ice cream"];
    const renderPicker = () => {
      const box = $("brand-pick");
      // longest phrases first, without overlaps: "dairy milk" is a brand (not milk), "peanut butter" is not "butter"
      const phrases = menu.flatMap((g) => [...g.brand_words.map((w) => [w, g, true]), ...g.words.map((w) => [w, g, false])])
        .sort((a, b) => b[0].length - a[0].length);
      let text = " " + norm($("meal-text").value) + " ";
      const asked = new Map();                                    // group -> the word the user typed
      for (const [w, g, isBrand] of phrases) {
        if (!wordRe(w).test(text)) continue;
        text = text.replace(new RegExp(wordRe(w).source, "gi"), (m, pre) => pre + " # ");   // used up
        if (!isBrand && !skipped.has(g.label) && !asked.has(g)) asked.set(g, w);
        if (isBrand) asked.set(g, null);                          // brand already chosen for this food
      }
      const typed = norm($("meal-text").value), at = (w) => typed.search(wordRe(w));
      const open = [...asked].filter(([, w]) => w).sort((x, y) => at(x[1]) - at(y[1])).slice(0, 2);   // sentence order, at most 2 at a time
      box.hidden = !open.length;
      box.innerHTML = open.map(([g, word]) => {
        return `<div style="margin:2px 0 8px"><small class="muted">Which brand of <b>${esc(word)}</b>?</small>
          <div class="chip-row" style="margin-top:6px">${g.options.map((o) =>
            `<button type="button" data-w="${esc(word)}" data-pick="${esc(o.pick)}">${esc(o.name)}</button>`).join("")}<button type="button" data-skip="${esc(g.label)}">Not sure</button></div></div>`;
      }).join("");
      box.querySelectorAll("button[data-pick]").forEach((b) => (b.onclick = () => {
        const { w, pick } = b.dataset;
        const phrase = pick.includes(w) || !FOLLOW.includes(w) ? pick : `${pick} ${w}`;
        $("meal-text").value = $("meal-text").value.replace(wordRe(w), (m, pre) => pre + phrase);
        renderPicker(); $("meal-text").focus();
      }));
      box.querySelectorAll("button[data-skip]").forEach((b) => (b.onclick = () => { skipped.add(b.dataset.skip); renderPicker(); }));
    };
    let pickTimer;
    $("meal-text").addEventListener("input", () => { clearTimeout(pickTimer); pickTimer = setTimeout(renderPicker, 250); });
    fetch("/api/brands").then((r) => r.json()).then((m) => { menu = m; renderPicker(); }).catch(() => {});
    renderToday(); renderLogs();
    engineData().then((D) => { sample = D.meals_week.slice(0, 5); renderLogs(); initTopbar(D.alerts); }).catch(() => {});
  },

  // ================================================================= PROFILE
  profile() {
    initTopbar();
    const form = $("profile-form");
    const render = () => {
      const p = profile(), a = assessment(), bmi = bmiOf(p);
      $("p-avatar").textContent = p.name.split(" ").map((w) => w[0]).join("").slice(0, 2).toUpperCase();
      $("p-name").textContent = p.name; $("p-email").textContent = p.email || "no email added";
      const row = (ic, k, v) => `<li><span><svg><use href="#${ic}"/></svg>${k}</span><b>${esc(v ?? "–") || "–"}</b></li>`;
      $("personal").innerHTML = [row("i-calendar", "Age", p.age ? `${p.age} years` : null), row("i-user", "Sex", { F: "Female", M: "Male" }[p.sex]),
        row("i-ruler", "Height", p.height ? `${p.height} cm` : null), row("i-scale", "Weight", p.weight ? `${p.weight} kg` : null),
        row("i-target", "BMI", bmi ? `${bmi.toFixed(1)} (${bmiWord(bmi)})` : null), row("i-walk", "Active most days", p.active === undefined ? null : p.active ? "Yes" : "No")].join("");
      $("medical").innerHTML = [row("i-users", "Diabetes in family", { none: "No", one: "Yes (one relative)", two: "Yes (two or more)" }[p.family]),
        row("i-heart", "High blood pressure", p.htn === undefined ? null : p.htn ? "Yes" : "No"), row("i-leaf", "Other conditions", p.conditions || "None"),
        row("i-pill", "Medicines", p.meds || "None"), row("i-alert", "Allergies", p.allergies || "None"),
        row("i-users", "Emergency contact", p.emergency_phone ? `${p.emergency_name || "Contact"} · ${p.emergency_phone}` : "Not added")].join("");
      $("p-pred").innerHTML = a
        ? `<div style="display:flex;align-items:center;gap:14px"><div class="gauge" id="mini-gauge" style="width:80px;height:80px"></div>
           <div><b>${esc(a.title)}</b><div class="muted small">${fmtDate(a.at)}</div><span class="pill ${LEVEL[a.level].tone}">${LEVEL[a.level].label}</span></div></div>`
        : `<p class="muted">You haven't done a risk check yet.</p><a class="btn primary" href="/prediction">Do my risk check</a>`;
      if (a) { const n = $("mini-gauge"); gauge(n, a.probability, TONE_COLOR[LEVEL[a.level].tone]); n.querySelector("svg").style.cssText = "width:80px;height:80px"; n.querySelector("b").style.fontSize = "18px"; }
    };
    const toggle = (edit) => {
      $("view").hidden = edit; $("edit").hidden = !edit;
      if (edit) Object.entries(profile()).forEach(([k, v]) => { if (form[k] && typeof v !== "object") form[k].value = v ?? ""; });
    };
    $("edit-btn").onclick = () => toggle(true);
    if (location.hash === "#emergency") { toggle(true); setTimeout(() => $("profile-form").emergency_name.focus(), 50); }
    $("cancel").onclick = () => toggle(false);
    form.onsubmit = (e) => {
      e.preventDefault();
      store.set("profile", { ...profile(), ...Object.fromEntries(new FormData(form).entries()) });
      toggle(false); render(); initTopbar();
    };
    render();
  },

  // ================================================================= HISTORY
  history() {
    initTopbar();
    const hist = store.get("history", []);
    const renderPreds = () => {
      const h = store.get("history", []);
      $("pred-table").innerHTML = h.length
        ? `<tr><th>Date</th><th>Result</th><th>Risk score</th><th>BMI</th><th>Blood sugar after eating</th></tr>` + h.map((a) => `<tr>
            <td>${fmtDate(a.at)}</td><td><span class="pill ${LEVEL[a.level].tone}">${LEVEL[a.level].label}</span></td><td><b>${Math.round(a.probability * 100)}%</b></td>
            <td>${a.bmi}</td><td>${a.answers.glucose ? `${a.answers.glucose} mg/dL` : "–"}</td></tr>`).join("")
        : `<tr><td class="empty">No risk checks yet.</td></tr>`;
    };
    const pts = [...hist].reverse();
    $("risk-empty").hidden = !!pts.length; $("risk-chart").hidden = !pts.length;
    if (pts.length) drawDaily($("risk-chart"), pts.map((a) => ({ label: new Date(a.at).toLocaleDateString([], { month: "short", day: "numeric" }),
      value: a.probability * 100, showValue: `${Math.round(a.probability * 100)}%` })), { band: null, yMin: 0, yMax: 100, color: "#7766F0", height: 200 });
    $("clear-preds").onclick = () => { if (confirm("Delete all your saved risk checks? This can't be undone.")) { store.set("history", []); store.set("assessment", null); location.reload(); } };
    renderPreds();
    const byDay = {};
    store.get("foodlog", []).forEach((m) => { const k = new Date(m.ts).toDateString(); (byDay[k] = byDay[k] || []).push(m); });
    const days = Object.keys(byDay).sort((a, b) => new Date(b) - new Date(a));
    $("food-table").innerHTML = days.length
      ? `<tr><th>Day</th><th>Meals</th><th>Carbs</th><th>Calories</th><th>Average blood sugar impact</th></tr>` + days.map((d) => {
          const m = byDay[d], s = (k) => m.reduce((t, x) => t + (x[k] || 0), 0);
          return `<tr><td>${fmtDate(d)}</td><td>${m.length}</td><td>${s("carbs")} g</td><td>${fmtN(s("kcal"))}</td><td>${impactPill(s("gl") / m.length)}</td></tr>`;
        }).join("")
      : `<tr><td class="empty">No meals written down yet. <a href="/foodlog">Open the Diet Log</a>.</td></tr>`;
  },

  // ================================================================= MY DOCTOR
  async careteam() {
    initTopbar();
    startChat();
    const D = await engineData();
    initTopbar(D.alerts); showContent();
    const doc = D.doctor, a = assessment(), p = profile();
    window.CLIN_BRIEF = (a ? `Risk check: ${a.title} (${Math.round(a.probability * 100)}%). ${a.lab.evidence.join("; ")}\n\n` : "") + doc.clinician_brief;
    const riskCase = a && ["diabetes", "high", "prediabetes"].includes(a.level);
    $("case").className = "case " + (doc.tier || (riskCase ? (a.level === "prediabetes" ? "routine" : "urgent") : "none"));
    $("case").innerHTML = riskCase && !doc.tier
      ? `<b>${a.level === "prediabetes" ? "Yes, at your next check-up" : "Yes, please see a doctor within 2 weeks"}</b>
         <p>Your risk check says: ${esc(a.title.toLowerCase())}. ${a.level === "prediabetes" ? "A yearly blood test is recommended." : "A doctor should confirm it with a repeat blood test."} Call the 24/7 doctor above, or send a message.</p>
         <span class="pill ${a.level === "prediabetes" ? "amber" : "red"}">Based on your risk check</span>`
      : doc.tier
      ? `<b>Yes, your readings were sent to a doctor</b><p>Because ${doc.reasons.join(", and ")}.</p>
         <span class="pill ${doc.tier === "urgent" ? "red" : "blue"}">${doc.tier === "urgent" ? "Urgent: call the 24/7 doctor now" : "A doctor will review your readings"}</span>`
      : `<b>No, everything looks OK right now</b><p>Nothing in your recent readings needs a doctor. You can still ask a question in the chat.</p><span class="pill green">All clear</span>`;
    $("patient-summary").textContent = plainSummary(doc.patient_summary);
    $("brief").innerHTML = doc.clinician_brief.split("\n").map((line) => {
      const h = esc(line).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/^_(.+)_$/, "<i>$1</i>").replace(/\[(F\d+(?:,\s*F\d+)*)\]/g, '<span class="cite">$1</span>');
      return h.startsWith("### ") ? `<h4>${h.slice(4)}</h4>` : h.startsWith("- ") ? `<p class="li">${h.slice(2)}</p>` : h ? `<p>${h}</p>` : "";
    }).join("");
    const g = D.glucose;
    $("share-body").innerHTML = `<ul class="kv">
      <li><span>Name</span><b>${esc(p.name)}${p.age ? `, ${p.age} y` : ""}</b></li>
      <li><span>Risk check</span><b>${a ? `${LEVEL[a.level].label} · ${Math.round(a.probability * 100)}% · ${fmtDate(a.at)}` : "not done yet"}</b></li>
      ${a && a.lab.evidence.length ? `<li><span>Test numbers</span><b>${a.lab.evidence.map((e) => esc(e.split(":")[0])).join("<br>")}</b></li>` : ""}
      ${a ? `<li><span>Main reasons</span><b>${reasonsList(a).map((r) => esc(r.name)).join(", ") || "–"}</b></li>` : ""}
      <li><span>Blood sugar (7 days, example)</span><b>avg ${g.avg} mg/dL · ${Math.round(g.tir)}% healthy</b></li></ul>
      <p class="muted small" style="margin:8px 0 0">Screening summary from GLUCO-PILOT AI. Not a diagnosis.</p>`;
    $("print").onclick = () => window.print();
  },

  // ================================================================= SETTINGS
  async settings() {
    initTopbar();
    const { pid, patients } = await samplePid();
    const sel = $("pid-select");
    sel.innerHTML = patients.map((x) => `<option value="${x.id}" ${x.id === pid ? "selected" : ""}>${x.type}, age ${x.age}${x.on_insulin ? ", uses insulin" : ""}</option>`).join("");
    sel.onchange = () => store.set("pid", sel.value);
    $("reset").onclick = () => { if (confirm("Delete your profile, results and diet log from this browser? This can't be undone.")) { store.clear(); location.href = "/"; } };
  },

  // ================================================================= DEEP HEALTH CONSULTATION
  // Longer questionnaire -> one personal report. Risk comes from /api/assess; everything else is deterministic,
  // guideline-based rules (ADA Standards of Care). No medicine is ever suggested, only questions for the doctor.
  consult() {
    initTopbar();
    const form = $("consult-form"), p = profile(), a0 = assessment();
    let step = 1;
    const go = (n) => {
      step = n;
      form.querySelectorAll(".wiz-step").forEach((s) => (s.hidden = +s.dataset.step !== n));
      $("c-fill").style.width = `${(n / 4) * 100}%`; $("c-count").textContent = `Part ${n} of 4`;
      $("c-back").style.visibility = n > 1 ? "visible" : "hidden";
      $("c-next").hidden = n === 4; $("c-submit").hidden = n !== 4;
      window.scrollTo({ top: 0, behavior: "smooth" });
    };
    const valid = () => [...form.querySelectorAll(`[data-step="${step}"] input`)].every((i) => i.reportValidity());
    $("c-next").onclick = () => { if (valid()) go(step + 1); };
    $("c-back").onclick = () => go(step - 1);
    // "None" is exclusive in the symptom / medicine lists
    ["symptoms", "meds"].forEach((name) => form.querySelectorAll(`input[name=${name}]`).forEach((cb) => (cb.onchange = () => {
      if (!cb.checked) return;
      form.querySelectorAll(`input[name=${name}]`).forEach((o) => { if ((cb.value === "none") !== (o.value === "none")) o.checked = false; });
    })));
    // prefill from profile and last prediction
    const set = (k, v) => { if (form[k] && v != null && v !== "") form[k].value = v; };
    set("age", p.age); set("height", p.height); set("weight", p.weight); set("sex", p.sex); set("family", p.family);
    set("hba1c", a0?.answers?.hba1c); set("fpg", a0?.answers?.fpg);
    if (p.htn) form.querySelector("input[name=conditions][value=bp]").checked = true;

    form.onsubmit = async (e) => {
      e.preventDefault();
      if (!valid()) return;
      const fd = new FormData(form), x = Object.fromEntries(fd.entries());
      x.symptoms = fd.getAll("symptoms").filter((s) => s !== "none");
      x.conditions = fd.getAll("conditions"); x.meds = fd.getAll("meds").filter((m) => m !== "none");
      x.bmi = +(x.weight / (x.height / 100) ** 2).toFixed(1);
      const btn = $("c-submit"); btn.disabled = true; btn.innerHTML = `<span class="btn-spin"></span>Creating your report…`;
      const r = await fetch("/api/assess", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({
        age: x.age, sex: x.sex, bmi: x.bmi, hba1c: x.hba1c, fpg: x.fpg, family: x.family, pregnancies: 0,
        htn: x.conditions.includes("bp") ? "1" : "", active: +x.activity >= 150 ? "1" : "", gdm: x.conditions.includes("gdm") ? "1" : "" }) });
      btn.disabled = false; btn.textContent = "Create my report ✨";
      if (!r.ok) { alert("Something went wrong. Please try again."); return; }
      const rep = { x, risk: await r.json(), at: new Date().toISOString() };
      store.set("consult", rep);
      store.set("profile", { ...profile(), age: x.age, sex: x.sex, height: x.height, weight: x.weight, family: x.family });
      render(rep);
    };
    $("r-redo").onclick = () => { location.href = "/prediction"; };   // the report is built from the Prediction
    $("r-print").onclick = () => window.print();

    // ---------- stage: where the patient is on the path from normal to diabetes ----------
    // normal -> atrisk -> prediabetes -> dm_ok (HbA1c < 7) -> dm_above (7-8.9) -> dm_high (>= 9 or danger signs)
    function stageOf(x, risk, S) {
      const a1c = +x.hba1c || null, fpg = +x.fpg || null;
      const labDm = (a1c && a1c >= 6.5) || (fpg && fpg >= 126) || risk.level === "diabetes";
      const known = ["T1", "T2"].includes(x.status);
      const highSymptoms = S.has("weightloss") && (S.has("thirst") || S.has("urine"));
      if (known || labDm) {
        if ((a1c && a1c >= 9) || highSymptoms) return "dm_high";
        if (a1c && a1c < 7) return "dm_ok";
        return "dm_above";                                   // above target, or HbA1c not known yet
      }
      if (x.status === "prediabetes" || risk.level === "prediabetes") return "prediabetes";
      if (["high", "moderate"].includes(risk.level) || (x.status === "unsure" && !assessment())) return "atrisk";
      return "normal";
    }

    // What each stage means, the goal numbers, and what to expect. (ADA Standards of Care; DPP, UKPDS, DiRECT studies)
    const STAGES = {
      normal: { step: 0, name: "Normal", tone: "green",
        means: "Your blood sugar and your risk look normal. Your body is handling sugar well.",
        outlook: "Staying active and at a healthy weight keeps it this way. Type 2 diabetes is largely preventable.",
        goals: [["HbA1c", "below 5.7%"], ["Fasting blood sugar", "below 100 mg/dL"], ["Blood pressure", "below 130/80"], ["Activity", "150+ min a week"]] },
      atrisk: { step: 1, name: "At risk", tone: "amber",
        means: "Your blood sugar may still be normal, but several things in your life or family raise your chance of getting diabetes.",
        outlook: "This is the easiest stage to act on. Losing a little weight and moving more can keep diabetes away for good.",
        goals: [["HbA1c", "below 5.7%"], ["Weight", "lose 5–7% if overweight"], ["Activity", "150+ min a week"], ["Blood pressure", "below 130/80"]] },
      prediabetes: { step: 2, name: "Prediabetes", tone: "amber",
        means: "Your blood sugar is higher than normal (HbA1c 5.7–6.4% or fasting 100–125 mg/dL) but not yet diabetes.",
        outlook: "It can usually be reversed. In the large Diabetes Prevention Program study, losing 5–7% of body weight and walking 150 minutes a week cut the chance of getting diabetes by 58%.",
        goals: [["HbA1c", "back below 5.7%"], ["Fasting blood sugar", "below 100 mg/dL"], ["Weight", "lose 5–7%"], ["Activity", "150+ min a week"]] },
      dm_ok: { step: 3, name: "Diabetes · on target", tone: "green",
        means: "You have diabetes, but your blood sugar is well controlled. Well done!",
        outlook: "Keeping HbA1c under 7% greatly lowers the risk of eye, kidney, nerve and heart problems. Keep your habits and your check-ups going.",
        goals: [["HbA1c", "below 7%"], ["Before meals", "80–130 mg/dL"], ["1–2 h after meals", "below 180 mg/dL"], ["Blood pressure", "below 130/80"]] },
      dm_above: { step: 4, name: "Diabetes · above target", tone: "red",
        means: "You have diabetes and your blood sugar is higher than the target. Over the years, high sugar can damage the eyes, kidneys, nerves and heart.",
        outlook: "Bringing it down helps a lot: in the UKPDS study, every 1% drop in HbA1c lowered the risk of eye, kidney and nerve damage by about a third. Some people with type 2 diabetes even reach 'remission' after large weight loss, with their doctor's help.",
        goals: [["HbA1c", "below 7%"], ["Before meals", "80–130 mg/dL"], ["1–2 h after meals", "below 180 mg/dL"], ["Blood pressure", "below 130/80"]] },
      dm_high: { step: 5, name: "Diabetes · needs urgent care", tone: "red",
        means: "Your blood sugar is very high, or you have signs that it is very high. This needs a doctor soon.",
        outlook: "Very high sugar is treatable, and most people feel much better within weeks once treatment is adjusted. Please see a doctor within the next few days, or call the 24/7 doctor now if you feel unwell.",
        goals: [["First", "see a doctor this week"], ["HbA1c", "bring it steadily toward 7%"], ["Before meals", "80–130 mg/dL"], ["Blood pressure", "below 130/80"]] },
    };

    function render(rep) {
      const { x } = rep, S = new Set(x.symptoms), C = new Set(x.conditions), M = new Set(x.meds);
      // Follow the Prediction page: same %, same result, same stage. Only new test numbers (HbA1c / fasting sugar)
      // or a diagnosis entered here in the consultation can change it.
      const pred = assessment();
      const highLabs = (+x.hba1c && +x.hba1c >= 5.7) || (+x.fpg && +x.fpg >= 100);   // normal test numbers don't override the Prediction
      const risk = pred && !highLabs && !["T1", "T2", "prediabetes"].includes(x.status) ? pred : rep.risk;
      const stage = stageOf(x, risk, S), st = STAGES[stage];
      const dm = stage.startsWith("dm"), pre = stage === "prediabetes", t1 = x.status === "T1";
      const onLowRiskMeds = M.has("insulin") || M.has("sulfonylurea") || t1;
      const waistHigh = x.waist && +x.waist >= (x.sex === "M" ? 102 : 88);
      form.hidden = true; $("report").hidden = false;

      // ---------- headline ----------
      const known = ["T1", "T2"].includes(x.status);
      const gCap = $("r-gauge").nextElementSibling;
      if (known) {
        $("r-gauge").className = "";
        $("r-gauge").innerHTML = `<div class="status-badge"><b>${t1 ? "Type 1" : "Type 2"}</b><small>diabetes</small>${x.hba1c ? `<span>HbA1c ${x.hba1c}%</span>` : ""}</div>`;
        gCap.textContent = "your status";
      } else { $("r-gauge").className = "gauge"; gauge($("r-gauge"), risk.probability, TONE_COLOR[st.tone]); gCap.textContent = "risk score"; }
      $("r-date").textContent = `Personal health report · ${fmtDate(rep.at)}`;
      $("r-title").textContent = known ? `Living with ${t1 ? "type 1" : "type 2"} diabetes: your personal plan` : risk.title;
      $("r-summary").textContent = `Your stage: ${st.name}. ${st.means}`;

      // ---------- urgent warning signs ----------
      const alerts = [];
      if (S.has("weightloss") && (S.has("thirst") || S.has("urine")))
        alerts.push(["red", "See a doctor within 1–2 days", "Weight loss together with thirst or passing urine often can mean blood sugar is very high. Call the 24/7 doctor if you also feel sick, are vomiting or very drowsy."]);
      else if (!dm && [...S].some((s) => ["thirst", "urine", "vision", "tired", "infections", "wounds"].includes(s)))
        alerts.push(["amber", "Get a blood sugar test this week", "Some of what you feel (like thirst, tiredness or blurred vision) can be signs of high blood sugar. A simple HbA1c or fasting test will tell you."]);
      if (S.has("hypo") && onLowRiskMeds)
        alerts.push(["red", "Your shaky or dizzy spells may be low blood sugar", "Insulin and gliclazide/glimepiride can cause lows. Talk to your doctor soon, and don't change your dose yourself. Keep juice or sweets with you."]);
      if (S.has("feet") || S.has("wounds"))
        alerts.push(["amber", "Have your feet checked", "Numb feet or slow-healing cuts need a doctor's foot check. Look at your feet every day and never walk barefoot."]);
      $("r-alert").innerHTML = alerts.map(([t, h, s]) => `<div class="notice ${t === "red" ? "red" : "warn"}" style="margin-bottom:12px">
        <svg><use href="#i-alert"/></svg><span><b>${h}.</b> ${s}</span></div>`).join("");

      // ---------- stage bar ----------
      const bar = ["Normal", "At risk", "Prediabetes", "Diabetes<br>on target", "Diabetes<br>above target", "Needs<br>urgent care"];
      $("r-stage").innerHTML = `<div class="card-head"><h3>📍 Your stage: <span class="pill ${st.tone}">${st.name}</span></h3></div>
        <div class="stage-track">${bar.map((b, i) => `<div class="seg s${i} ${i === st.step ? "on" : ""}"><i></i><small>${b}</small></div>`).join("")}</div>
        <div class="grid g2" style="margin:14px 0 0">
          <div><h4 class="mini-h">What this means</h4><p class="lead">${st.means}</p><h4 class="mini-h">What to expect</h4><p class="lead">${st.outlook}</p></div>
          <div><h4 class="mini-h">🎯 Your goal numbers</h4><ul class="kv">${st.goals.map(([k, v]) => `<li><span>${k}</span><b>${v}</b></li>`).join("")}</ul></div>
        </div>`;

      // ---------- shared building blocks ----------
      const list = (items) => `<ul class="rep-list">${items.map((t) => `<li>${t}</li>`).join("")}</ul>`;
      const card = (title, body, cls = "") => `<div class="card rep-card ${cls}"><div class="card-head"><h3>${title}</h3></div>${body}</div>`;

      // ---------- OVERVIEW tab ----------
      const bad = [], good = [];
      (x.bmi >= 25 ? bad : good).push(x.bmi >= 25 ? `BMI ${x.bmi} (${bmiWord(x.bmi)}): losing 5–7% ${x.weight ? `(${(x.weight * 0.05).toFixed(0)}–${(x.weight * 0.07).toFixed(0)} kg) ` : "of your weight "}helps a lot` : `Healthy weight (BMI ${x.bmi})`);
      if (waistHigh) bad.push(`Waist ${x.waist} cm: belly fat raises risk (aim below ${x.sex === "M" ? 102 : 88} cm)`);
      const has = (k) => x[k] !== undefined && x[k] !== "";   // the Prediction doesn't ask about lifestyle
      if (has("activity")) (+x.activity < 150 ? bad : good).push(+x.activity < 150 ? "Less than 150 minutes of activity a week" : "Active 150+ minutes a week");
      if (has("sugary")) (+x.sugary > 0 ? bad : good).push(+x.sugary > 0 ? "Sugary drinks every day" : "No sugary drinks");
      if (has("veg")) (+x.veg < 3 ? bad : good).push(+x.veg < 3 ? "Few vegetables and fruit" : "Good amount of vegetables and fruit");
      if (has("sleep")) { if (+x.sleep < 6) bad.push("Sleeping less than 6 hours"); else if (+x.sleep <= 8) good.push("Enough sleep"); }
      if (x.stress === "high") bad.push("High stress");
      if (x.smoke === "yes") bad.push("Smoking"); else if (x.smoke === "no") good.push("Not smoking");
      if (x.alcohol === "lots") bad.push("More than 7 alcoholic drinks a week");
      if (x.family && x.family !== "none") bad.push("Diabetes in your close family");
      if (+x.age >= 45) bad.push(`Age ${x.age} (risk rises after 45)`);
      if (C.has("bp")) bad.push("High blood pressure"); if (C.has("chol")) bad.push("High cholesterol");
      if (C.has("pcos")) bad.push("PCOS"); if (C.has("gdm")) bad.push("Diabetes during a past pregnancy");
      if (x.missdose && x.missdose !== "no") bad.push(`Missing medicine doses ${x.missdose}`);

      const tests = [];
      if (!x.hba1c || dm || pre) tests.push(["HbA1c", dm ? "every 3 months until on target, then every 6 months" : pre ? "every year" : "to confirm your level"]);
      if (!x.fpg && !dm) tests.push(["Fasting blood sugar", "a morning test before breakfast"]);
      tests.push(["Cholesterol (lipid profile)", dm || C.has("chol") ? "every year" : "every 5 years"]);
      if (dm || C.has("bp") || C.has("kidney")) tests.push(["Kidney tests (urine albumin + eGFR)", "every year"]);
      if (dm) tests.push(["Eye exam (retina)", t1 ? "every year, starting 5 years after diagnosis" : "every year"]);
      if (dm || S.has("feet")) tests.push(["Foot exam", S.has("feet") ? "soon, then at every visit" : "every year"]);
      tests.push(["Blood pressure", "at every visit (aim below 130/80)"]);
      if (C.has("thyroid") || S.has("tired") || t1) tests.push(["Thyroid test (TSH)", t1 ? "every 1–2 years (common with type 1)" : "tiredness can also come from the thyroid"]);

      const qs = [];
      if (dm) qs.push("Is my current treatment right for my HbA1c?");
      if (stage === "dm_high") qs.push("How quickly should my treatment change, and when should I come back?");
      if (onLowRiskMeds) qs.push("Can my medicine cause low blood sugar, and what should I do if it happens?");
      if (x.missdose && x.missdose !== "no") qs.push("What should I do if I miss a dose? Is there a simpler plan for me?");
      if (dm && +x.age >= 40) qs.push("Should I have a cholesterol medicine to protect my heart?");
      if (C.has("bp") || C.has("kidney")) qs.push("Is my blood pressure treatment also protecting my kidneys?");
      if (pre) qs.push("Should I join a diabetes prevention programme?");
      if (dm) qs.push("Can you give me a sick-day plan (what to do with my medicines when I'm ill)?");
      if (!qs.length) qs.push("Based on my results, when should I be tested again?");

      const week = [];
      if (alerts.length) week.push(alerts[0][1]);
      week.push(`Book a check-up and ask for: ${tests.slice(0, 3).map((t) => t[0]).join(", ")}`);
      if (+x.sugary > 0) week.push("Replace every sugary drink with water");
      week.push(!has("activity") || +x.activity < 150 ? "Walk 10 minutes after lunch and dinner every day" : "Keep your usual activity, and add 2 strength sessions");
      week.push(dm ? "Check your blood sugar as in the Monitoring tab and write it down" : "Try the sample menu in the Food tab for 3 days");
      week.push("Log your meals in the Diet Log to see what raises your blood sugar");

      const overview = `<div class="grid g2">
        ${card("🗓️ Your next 7 days", `<ol class="next-steps">${week.map((w) => `<li><div><b>${w}</b></div></li>`).join("")}</ol>`, "wide")}
        ${card("🔍 What's raising your risk", bad.length ? list(bad) : "<p>Nothing major. Well done!</p>", "bad")}
        ${card("✅ What's already good", good.length ? list(good) : "<p class='muted'>Small steps will add up.</p>", "good")}
        ${card("🧪 Tests to ask your doctor for", `<ul class="kv">${tests.map(([t, w]) => `<li><span>${t}</span><b>${w}</b></li>`).join("")}</ul>`)}
        ${card("💊 Questions for your doctor", list(qs) + `<p class="muted small" style="margin:8px 0 0">We never suggest medicines. Only your doctor can.</p>`)}
      </div>`;

      // ---------- FOOD tab ----------
      const carbLine = dm ? "About 45 g of carbs per meal (30–60 g), e.g. 1 cup of cooked rice <b>or</b> 2 small roti, never both"
        : pre ? "A quarter of the plate for rice / roti / potato: about 1 cup of rice or 2 roti per meal"
        : "A quarter of the plate for grains; choose whole grains most of the time";
      const menu = [
        ["Breakfast", "Vegetable oats or poha with peanuts, or 2 besan chilla / 2 eggs with whole-wheat toast", "Plain unsweetened tea or coffee"],
        ["Mid-morning", "1 fruit (apple, guava, orange or pear) + a small handful of nuts", ""],
        ["Lunch", dm ? "1 cup brown rice or 2 whole-wheat roti + dal + a big bowl of sabzi / salad + curd" : "2 roti or 1 cup rice + dal or chicken/fish + sabzi + salad + curd", "Fill half the plate with vegetables first"],
        ["Evening", "Roasted chana, sprouts chaat or a small bowl of curd", "Unsweetened tea"],
        ["Dinner", dm ? "2 small roti or a millet (ragi / jowar) + paneer, fish, chicken or dal + vegetables" : "2 roti or millet + protein + vegetables", "Eat 2–3 hours before bed; keep it lighter than lunch"],
      ];
      if (onLowRiskMeds) menu.push(["Bedtime (if advised)", "A small snack if your doctor says so, to prevent night-time lows", ""]);
      const more = ["Vegetables: spinach, methi, cabbage, beans, cauliflower, cucumber", "Protein: dal, chana, rajma, eggs, paneer, fish, chicken", "Whole grains & millets: brown rice, oats, ragi, jowar, bajra", "Whole fruit (not juice), nuts and seeds", "Water, buttermilk, unsweetened tea"];
      const less = ["Sugary drinks, packaged juice, sweet tea / coffee", "Sweets and desserts (jaggery and honey count as sugar too)", "White bread, maida, sugary cereals", "Fried snacks: samosa, pakora, chips", "Big portions of white rice or potato", dm ? "Fruit juice and dried fruit in large amounts" : "Processed and packaged snacks"];
      const food = `<div class="grid g2">
        ${card("🍽️ The plate method", `<div class="plate"><div class="p-veg">½ vegetables</div><div class="p-pro">¼ protein</div><div class="p-carb">¼ grains</div></div>
          ${list([carbLine, "Eat at regular times; don't skip breakfast", "Eat vegetables and protein first, carbs last: it lowers the sugar spike", +x.sugary > 0 ? "Your biggest easy win: swap sugary drinks for water" : "Keep avoiding sugary drinks"])}`)}
        ${card("📋 A sample day for you", `<table class="tbl menu-tbl">${menu.map(([m, f, n]) => `<tr><td><b>${m}</b></td><td>${f}${n ? `<br><small class="muted">${n}</small>` : ""}</td></tr>`).join("")}</table>`)}
        ${card("👍 Eat more of", list(more), "good")}
        ${card("👎 Eat less of", list(less), "bad")}
      </div>`;

      // ---------- EXERCISE tab ----------
      const act = has("activity") ? +x.activity : 100, low = act < 60, feetIssue = S.has("feet") || S.has("wounds");
      const walk = feetIssue ? "Cycling, swimming or chair exercises (easier on the feet)" : "Brisk walk";
      const mins = low ? 15 : act < 150 ? 25 : 35;
      const plan = stage === "dm_high"
        ? [["Every day", "Gentle 10-minute walk after meals; no hard exercise until your doctor says your sugar is under control"]]
        : [["Monday", `${walk} ${mins} min`], ["Tuesday", "Strength: 10 squats, 10 wall push-ups, 10 chair stands × 2 rounds"], ["Wednesday", `${walk} ${mins} min`],
           ["Thursday", "Yoga or stretching 20 min"], ["Friday", `${walk} ${mins} min + strength (as Tuesday)`], ["Saturday", `Something fun: dance, sport, cycling, ${mins + 10} min`], ["Sunday", "Rest, or a relaxed walk with family"]];
      const safety = ["Walk 10–15 minutes after your biggest meal every day: it lowers the after-meal sugar", "Stand up and move for a few minutes every 30 minutes of sitting"];
      if (onLowRiskMeds) safety.push("Check your sugar before exercise; if it is below 100 mg/dL, eat a small snack first. Always carry something sweet");
      if (t1) safety.push("If your sugar is above 250 mg/dL, check ketones and don't exercise if they are present");
      if (feetIssue) safety.push("Wear good shoes and socks, and check your feet after exercise");
      if (C.has("heart") || stage === "dm_high") safety.push("Ask your doctor before starting harder exercise");
      const exercise = `<div class="grid g2">
        ${card(`🗓️ Your week${low ? " (starting gently)" : ""}`, `<table class="tbl menu-tbl">${plan.map(([d, a]) => `<tr><td><b>${d}</b></td><td>${a}</td></tr>`).join("")}</table>
          <p class="muted small" style="margin:10px 0 0">${low && stage !== "dm_high" ? "Add 5 minutes each week until you reach 30 minutes a day." : "Goal: 150 minutes a week of moderate activity + 2 strength days."}</p>`)}
        ${card("🛡️ Stay safe while exercising", list(safety))}
      </div>`;

      // ---------- MONITORING tab ----------
      const checks = t1 || M.has("insulin") ? ["Check before each meal and at bedtime (4 or more times a day), or use a CGM sensor if your doctor agrees", "Also check before driving and before/after exercise"]
        : M.has("sulfonylurea") ? ["Check a few times a week, and whenever you feel shaky or dizzy", "Try fasting and 2 hours after different meals to learn your patterns"]
        : dm ? ["Check a few times a week: fasting, and 2 hours after different meals, to learn what raises your sugar", "Write the numbers in the Glucose Forecast page ('Add my own reading')"]
        : pre ? ["A home meter is usually not needed", "HbA1c or fasting test every year"]
        : ["No home checks needed", stage === "atrisk" ? "HbA1c test every 1–3 years" : "HbA1c test every 3 years from age 35"];
      const cal = dm ? [["Every 3–6 months", "HbA1c, weight, blood pressure, medicine review"], ["Every year", "Eye exam, foot exam, kidney tests, cholesterol"], ["Every 6 months", "Dentist"], ["Every year", "Flu vaccine"]]
        : pre ? [["Every year", "HbA1c or fasting blood sugar, weight, blood pressure"], ["Every 5 years", "Cholesterol"]]
        : [["Every 1–3 years", "HbA1c or fasting blood sugar"], ["Every year", "Weight and blood pressure"], ["Every 5 years", "Cholesterol"]];
      const monitoring = `<div class="grid g2">
        ${card("🩸 Checking your blood sugar", list(checks))}
        ${card("🎯 Your target numbers", `<ul class="kv">${st.goals.map(([k, v]) => `<li><span>${k}</span><b>${v}</b></li>`).join("")}</ul>`)}
        ${card("📅 Your check-up calendar", `<ul class="kv">${cal.map(([w, t]) => `<li><span>${w}</span><b>${t}</b></li>`).join("")}</ul>`, "wide")}
      </div>`;

      // ---------- STAY SAFE tab ----------
      const lowCard = card("⬇️ Low blood sugar (below 70)", `<p class="small muted" style="margin:0 0 8px">${onLowRiskMeds ? "Your medicine can cause this, so learn these steps." : "Rare unless you take insulin or some tablets."}</p>`
        + list(["Signs: shaky, sweaty, fast heartbeat, hungry, confused, dizzy", "<b>15-15 rule:</b> eat 15 g of fast sugar (half a glass of juice or 1 tbsp sugar), wait 15 minutes, check again, repeat if still low",
          "Then eat a small snack or your next meal", "Can't swallow or passed out? Don't give food. <b>Call 112 / 108 now</b>"]));
      const highCard = card("⬆️ High blood sugar", list(["Signs: very thirsty, passing urine often, tired, blurred vision, headache",
        "Drink water, don't skip medicines, check again in a few hours", t1 ? "Above 250 mg/dL: check ketones" : "Above 300 mg/dL twice in a row: call your doctor",
        "Vomiting, deep fast breathing, fruity breath or very drowsy: <b>emergency, call now</b>"]));
      const sick = card("🤒 When you're ill (sick days)", list(["Keep drinking water or sugar-free fluids every hour", "Keep eating small amounts; soups and khichdi are good",
        t1 || M.has("insulin") ? "Never stop insulin, even if you can't eat; ask your doctor how to adjust it" : "Some diabetes medicines need to be paused when you're ill: ask your doctor for your own sick-day plan",
        "Check your sugar more often (every 3–4 hours)", "Call a doctor if you can't keep fluids down, or sugar stays above 300"]));
      const feet = card("🦶 Daily foot care", list(["Look at your feet every day (use a mirror) for cuts, blisters or redness", "Wash and dry well, especially between the toes",
        "Never walk barefoot; wear comfortable shoes", "Cut nails straight across", "Any wound that doesn't heal in a few days: see a doctor"]));
      const signs = card("⚠️ Signs to get tested", list(["Very thirsty or passing urine often", "Tired all the time", "Blurred vision", "Cuts that heal slowly or frequent infections", "Losing weight without trying"])
        + `<p class="small muted" style="margin:8px 0 0">If you notice these, get an HbA1c or fasting test soon.</p>`);
      const when = card("📞 When to call a doctor", list(["<b>Right now (📞 Doctor 24/7 or 🚨 Emergency):</b> fainting, confusion, chest pain, trouble breathing, vomiting with high sugar",
        "<b>Within 1–2 days:</b> sugar above 300 twice, lows more than twice a week, a foot wound that isn't healing",
        "<b>At your next visit:</b> questions about food, weight or tests"]), "wide");
      const safe = `<div class="grid g2">${dm ? lowCard + highCard + sick + feet : signs + (onLowRiskMeds ? lowCard : highCard)}${when}</div>`;

      // ---------- QUESTIONS tab (what people usually search online) ----------
      const FAQ = [
        ["Can I eat rice and roti?", "Yes. Watch the amount (about 1 cup of rice or 2 roti per meal), pair it with dal, vegetables and protein, and choose brown rice, whole wheat or millets when you can.", "all"],
        ["Can I eat fruit?", "Yes, 1–2 servings of whole fruit a day. Guava, apple, orange, pear and berries are great. Have mango, banana and grapes in smaller portions. Avoid fruit juice.", "all"],
        ["Are jaggery, honey or brown sugar better than sugar?", "No. They raise blood sugar almost the same as white sugar. Treat them as sugar.", "all"],
        ["Does eating sugar cause diabetes?", "Not directly, but sugary drinks and sweets add weight, and extra weight is the biggest cause of type 2 diabetes.", "nodm"],
        ["How can I prevent diabetes?", "Stay at a healthy weight, move 150 minutes a week, eat more vegetables and whole grains, cut sugary drinks, sleep 7–8 hours and don't smoke.", "nodm"],
        ["Can prediabetes be reversed?", "Yes, very often. Losing 5–7% of your weight and walking 150 minutes a week cut the risk of diabetes by 58% in the Diabetes Prevention Program.", "pre"],
        ["Will I need medicine?", pre ? "Usually lifestyle change comes first. Your doctor may consider medicine for some people with prediabetes." : t1 ? "Yes. With type 1, insulin is always needed because the body makes little or none. Never stop it." : "Many people with type 2 need tablets, and some need insulin over time. Needing insulin is not a failure. Your doctor decides what's right for you.", "prediabetes_dm"],
        ["Can diabetes be cured?", t1 ? "Type 1 can't be cured yet, but with insulin and good control people live full, healthy lives." : "Type 2 can sometimes go into 'remission' (normal sugar without medicine), mostly after large weight loss, as in the DiRECT study. It should be done with your doctor.", "dm"],
        ["Can I eat sweets?", "Occasionally, in a small portion, right after a meal (not on an empty stomach), and count it as part of your carbs. Sugar-free sweets are okay in moderation.", "dm"],
        ["Can I fast (for religious reasons)?", onLowRiskMeds ? "Talk to your doctor first: your medicine can cause dangerous lows while fasting. Your doses may need changing." : "Usually yes, but check with your doctor, check your sugar more often, and break the fast if you feel unwell.", "dm"],
        ["Can I drink alcohol?", "If you do, keep it to 1 drink a day or less, never on an empty stomach." + (onLowRiskMeds ? " With your medicine, alcohol can cause lows hours later." : ""), "all"],
        ["Do home remedies work (karela, methi, cinnamon)?", "Some may lower sugar a little, but none replace treatment. Never stop your medicines for them, and tell your doctor what you take.", "all"],
        ["Does stress or poor sleep affect my sugar?", "Yes. Both raise blood sugar and hunger. 7–8 hours of sleep and 10 minutes of relaxing a day help.", "all"],
        ["Is diabetes passed to children?", "The risk is higher if parents have it, but healthy family habits (food, activity) lower it a lot.", "all"],
      ];
      const show = (w) => w === "all" || (w === "nodm" && !dm) || (w === "pre" && pre) || (w === "dm" && dm) || (w === "prediabetes_dm" && (pre || dm));
      // ---------- stage-specific advice at the top of every tab (ADA Standards of Care; DPP) ----------
      const FOCUS = {
        normal: {
          food: ["Keep eating the healthy way", ["Your eating can stay flexible: no strict carb counting needed", "Keep sugary drinks and sweets as occasional treats",
            "Fill half your plate with vegetables most days", "Choose whole grains (brown rice, whole wheat, millets) most of the time"]],
          exercise: ["Stay active to stay healthy", ["Keep 150 minutes a week of activity you enjoy (walking, sport, dance, yoga)",
            "Add 2 days of strength exercise to keep muscles strong", "No special precautions needed"]],
          monitor: ["Simple routine checks", ["No home sugar checks needed", "HbA1c or fasting sugar every 3 years from age 35 (sooner if you gain weight)", "Weight and blood pressure once a year"]],
          safe: ["Keep it this way", ["Watch for slow weight gain, especially around the belly", "Get tested if you notice thirst, passing urine often or tiredness",
            "Sleep 7–8 hours and manage stress: both protect your blood sugar"]],
          faq: [["Can I still get diabetes later?", "Yes, risk rises with age and weight gain. Staying active and at a healthy weight keeps your risk low."],
                ["Do I need to avoid sugar completely?", "No. Small amounts as an occasional treat are fine for you. Sugary drinks are the main thing to keep low."]],
        },
        atrisk: {
          food: ["Small food changes to lower your risk", ["Cut sugary drinks first: the single easiest change", "Smaller portions of rice, bread and potato",
            "Add a vegetable or salad to every meal", "Swap white rice / maida for brown rice, whole wheat or millets"]],
          exercise: ["Build up to 150 minutes a week", ["Start with a 10-minute walk after lunch and dinner", "Add 5 minutes each week until you reach 30 minutes a day",
            "Strength exercises 2 days a week help your body use sugar better"]],
          monitor: ["Get tested to know where you stand", ["Get an HbA1c or fasting sugar test now, then every 1–3 years", "Check your weight once a week", "Blood pressure once a year"]],
          safe: ["Know the early signs", ["Get tested soon if you notice thirst, passing urine often, blurred vision or slow-healing cuts",
            "If you are overweight, losing 5–7% of your weight lowers your risk a lot", "Tell your doctor about diabetes in your family"]],
          faq: [["What does 'at risk' mean?", "Your blood sugar is probably normal now, but things like weight, age, family or inactivity raise your chance of getting diabetes. It is the easiest stage to act on."],
                ["How do I lower my risk quickly?", "Cut sugary drinks, walk after meals and lose a little weight if overweight. These work within weeks."]],
        },
        prediabetes: {
          food: ["Eat to bring your sugar back to normal", ["Keep rice / roti to about 1 cup or 2 roti per meal", "Choose low-GI foods: dal, chana, oats, millets, vegetables",
            "No sugary drinks or fruit juice; whole fruit only", "Eat vegetables and protein first, carbs last"]],
          exercise: ["150 minutes a week + walks after meals", ["Brisk walking 30 minutes, 5 days a week (this cut diabetes by 58% in the DPP study)",
            "10–15 minute walk after every main meal", "Strength exercises 2–3 days a week"]],
          monitor: ["Track your progress", ["HbA1c or fasting sugar every year", "Weigh yourself weekly: aim to lose 5–7% of your weight", "Ask your doctor if a home meter would help you"]],
          safe: ["Stop it from becoming diabetes", ["Prediabetes can usually be reversed: act now", "Watch for thirst, passing urine often or blurred vision: these mean get tested soon",
            "Ask your doctor about a diabetes prevention programme"]],
          faq: [["Is prediabetes serious?", "It is a warning sign, not diabetes yet. Without changes many people develop type 2 diabetes in a few years, but most can bring their sugar back to normal."],
                ["How long does it take to reverse?", "Many people see their HbA1c improve within 3–6 months of eating better, walking and losing a little weight."]],
        },
        dm_ok: {
          food: ["Keep your sugar on target", ["Keep carbs steady: about 45 g per meal", "Eat at regular times, don't skip meals", "Keep sugary drinks and sweets out of your routine"]],
          exercise: ["Keep moving, safely", ["150 minutes a week + 2 strength days", "Walk after meals to keep after-meal sugar low", "Carry a sweet snack if your medicine can cause lows"]],
          monitor: ["Stay on target", ["HbA1c every 6 months while on target", "Yearly eye, foot and kidney checks", "Check your sugar as your doctor advised"]],
          safe: ["Protect your body long term", ["Look at your feet every day", "Know the signs of low and high sugar (below)", "Keep blood pressure below 130/80"]],
          faq: [["My sugar is on target. Can I stop my medicine?", "Never stop it yourself. Good numbers often mean the treatment is working. Talk to your doctor before any change."]],
        },
        dm_above: {
          food: ["Bring your sugar down with food", ["Count carbs: about 45 g per meal (1 cup rice OR 2 roti, never both)", "No sugary drinks, sweets or fruit juice",
            "Half the plate vegetables, a quarter protein", "Eat at the same times every day"]],
          exercise: ["Move after every meal", ["10–15 minute walk after each meal lowers your sugar directly", "Build to 150 minutes a week + 2 strength days",
            "Check your sugar before exercise if you take insulin or gliclazide"]],
          monitor: ["Check more often until on target", ["Check your sugar regularly and write it down", "HbA1c every 3 months until below 7%", "Yearly eye, foot, kidney and cholesterol checks"]],
          safe: ["Lower your risk of complications", ["See your doctor about your treatment: your HbA1c is above target", "Check your feet daily", "Know the signs of low and high sugar (below)"]],
          faq: [["Why is my sugar high even with medicine?", "Food, activity, missed doses, stress or illness can all raise it, or your treatment may need adjusting. Ask your doctor to review it."]],
        },
        dm_high: {
          food: ["Get your sugar under control", ["Avoid all sugary drinks, sweets and juice now", "Small regular meals; keep carbs low until your doctor reviews your treatment",
            "Drink plenty of water"]],
          exercise: ["Gentle only, for now", ["Light 10-minute walks after meals", "No hard exercise until your doctor says your sugar is under control"]],
          monitor: ["Check closely", ["Check your sugar daily and write it down to show your doctor", "See your doctor this week", "HbA1c again in 3 months"]],
          safe: ["Act now", ["See a doctor within the next few days", "Call the 24/7 doctor if you feel sick, very thirsty or drowsy", "Vomiting or confusion: call 112 / 108"]],
          faq: [["Is very high sugar dangerous?", "Yes, if it stays very high it can make you seriously ill. Most people feel much better within weeks once treatment is adjusted, so see a doctor soon."]],
        },
      }[stage];
      const focusCard = (k) => FOCUS[k] ? `<div class="card focus-card ${st.tone}"><div class="card-head"><h3>🎯 ${FOCUS[k][0]}</h3>
        <span class="pill ${st.tone}">For your stage: ${st.name}</span></div>${list(FOCUS[k][1])}</div>` : "";
      const stageFaq = FOCUS.faq.map(([q, a]) => `<details class="faq" open><summary>${q}</summary><p>${a}</p></details>`).join("");

      const faq = `<div class="card">${stageFaq}${FAQ.filter((f) => show(f[2])).map(([q, a]) => `<details class="faq"><summary>${q}</summary><p>${a}</p></details>`).join("")}</div>`;

      // ---------- tabs ----------
      const TABS = [["overview", "📋 Overview", overview], ["food", "🥗 Food", focusCard("food") + food], ["exercise", "🚶 Exercise", focusCard("exercise") + exercise],
        ["monitor", "🩸 Monitoring", focusCard("monitor") + monitoring], ["safe", "🛡️ Stay safe", focusCard("safe") + safe], ["faq", "❓ Questions", faq]];
      $("r-tabs").innerHTML = TABS.map(([k, t], i) => `<button data-tab="${k}" class="${i ? "" : "on"}">${t}</button>`).join("");
      $("r-panels").innerHTML = TABS.map(([k, , html], i) => `<section class="r-panel" data-panel="${k}" ${i ? "hidden" : ""}><h2 class="print-only">${TABS[i][1]}</h2>${html}</section>`).join("");
      $("r-tabs").querySelectorAll("button").forEach((b) => (b.onclick = () => {
        $("r-tabs").querySelectorAll("button").forEach((o) => o.classList.toggle("on", o === b));
        document.querySelectorAll(".r-panel").forEach((p) => (p.hidden = p.dataset.panel !== b.dataset.tab));
      }));

      // ---------- send the report to the care team chat ----------
      $("r-send").onclick = async () => {
        let cid = store.get("chat_id");
        if (!cid) { cid = "p-" + Math.random().toString(36).slice(2, 12) + Date.now().toString(36); store.set("chat_id", cid); }
        const pr = profile();
        const brief = [`HEALTH CONSULTATION REPORT (${fmtDate(rep.at)})`, `Stage: ${st.name}. Status: ${x.status}; ${risk.title} (${Math.round(risk.probability * 100)}%)`,
          `Age ${x.age}, ${x.sex}, BMI ${x.bmi}${x.waist ? `, waist ${x.waist} cm` : ""}${x.hba1c ? `, HbA1c ${x.hba1c}%` : ""}${x.fpg ? `, FPG ${x.fpg}` : ""}`,
          `Symptoms: ${x.symptoms.join(", ") || "none"}`, `Conditions: ${x.conditions.join(", ") || "none"}`,
          `Medicines: ${x.meds.join(", ") || "none"} (missed doses: ${x.missdose})`,
          has("activity") ? `Lifestyle: activity ${x.activity} min/wk, sugary drinks ${x.sugary}/day, veg ${x.veg}/day, sleep ${x.sleep} h, stress ${x.stress}, smoking ${x.smoke}, alcohol ${x.alcohol}` : "Report built from the Prediction (lifestyle not asked)",
          `Warning signs: ${alerts.map((a) => a[1]).join("; ") || "none"}`, `Patient questions: ${qs.join(" | ")}`].join("\n");
        const r = await fetch(`/api/chat/${cid}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({
          text: `📋 I completed a health consultation (stage: ${st.name}). My full report is attached for you.`, urgent: stage === "dm_high" || alerts.some((a) => a[0] === "red"),
          patient: { name: pr.name, age: x.age, sex: x.sex, result: `${st.name} · ${risk.title}` }, brief }) });
        $("r-sent").hidden = false;
        $("r-sent").textContent = r.ok ? "✓ Sent. Your doctor can see the full report. Their reply will appear in Doctor Review." : "Didn't send. Please try again.";
      };
      window.scrollTo({ top: 0, behavior: "smooth" });
    }

    // No form: the report is built straight from the Prediction (normal -> Normal report, risk -> At-risk report, ...)
    form.hidden = true;
    if (!a0) { $("no-pred").hidden = false; return; }
    const pa = a0.answers || {};
    const x = { age: pa.age || p.age, sex: p.sex || "F", bmi: +a0.bmi, weight: p.weight,
      hba1c: pa.hba1c || "", fpg: pa.fpg || "", status: "none", family: p.family,
      symptoms: [], conditions: p.htn ? ["bp"] : [], meds: [], missdose: "" };
    render({ x, risk: a0, at: a0.at });
  },

  // ================================================================= HELP
  help() { initTopbar(); },
};

Promise.resolve().then(() => PAGES[PAGE]?.()).catch((e) => {
  const l = $("loading");
  if (l) l.innerHTML = `<div><p>Sorry, something went wrong while loading (${esc(e.message)}).<br>Please refresh the page. If it keeps happening, restart the app.</p></div>`;
});
