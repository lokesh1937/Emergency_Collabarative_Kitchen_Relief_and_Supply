/**
 * Main Controller for the Emergency Relief Mission Control Dashboard.
 * Interacts with Starlette REST endpoints (<2ms response) and updates Relief Kitchen Canvas.
 * Module 5: Groq XAI Incident Commander integration.
 */

let renderer = null;
let currentMode = "search_astar"; // 'search_astar' or 'marl'
let activeFrames = [];
let lastMarlContext = null; // Store last MARL sim context for XAI brief

document.addEventListener("DOMContentLoaded", async () => {
  renderer = new ReliefKitchenCanvasRenderer("kitchenCanvas");

  // 1. Fetch initial state
  const res = await fetch("/api/state");
  const data = await res.json();
  renderer.init(data);

  // 2. Setup event listeners
  setupControls();

  // 3. Initial load of Time-Space A* search trajectories
  await loadSearchPlan();

  // 4. Initial CSP solve
  await updateCSPSchedule();

  // 5. Initial Risk calculation
  await updateRiskAndRouting();
});

function setupControls() {
  const btnPlay = document.getElementById("btnPlay");
  const btnPause = document.getElementById("btnPause");
  const btnReset = document.getElementById("btnReset");
  const selectMode = document.getElementById("selectMode");
  const chkFlood = document.getElementById("chkFlood");
  const chkThermal = document.getElementById("chkThermal");

  btnPlay.addEventListener("click", () => {
    renderer.play();
    btnPlay.classList.add("primary");
    btnPause.classList.remove("primary");
  });

  btnPause.addEventListener("click", () => {
    renderer.pause();
    btnPause.classList.add("primary");
    btnPlay.classList.remove("primary");
  });

  btnReset.addEventListener("click", () => {
    renderer.reset();
    btnPlay.classList.remove("primary");
  });

  document.querySelectorAll(".speed-btn").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      document.querySelectorAll(".speed-btn").forEach((b) => b.classList.remove("primary"));
      e.target.classList.add("primary");
      renderer.setSpeed(parseFloat(e.target.dataset.speed));
    });
  });

  selectMode.addEventListener("change", async (e) => {
    currentMode = e.target.value;
    if (currentMode === "search_astar") {
      await loadSearchPlan();
    } else {
      await loadMARLSimulation();
    }
  });

  chkFlood.addEventListener("change", updateRiskAndRouting);
  chkThermal.addEventListener("change", updateRiskAndRouting);

  document.querySelectorAll(".facility-chk").forEach((chk) => {
    chk.addEventListener("change", updateCSPSchedule);
  });

  // Module 5 — XAI Brief button
  const btnXaiBrief = document.getElementById("btnXaiBrief");
  if (btnXaiBrief) {
    btnXaiBrief.addEventListener("click", generateXaiBrief);
  }
}

async function loadSearchPlan() {
  document.getElementById("statusLabel").innerText = "Computing Time-Space A* (0 Collisions)...";
  const res = await fetch("/api/search_plan", { method: "POST" });
  const data = await res.json();

  if (data.success) {
    activeFrames = data.frames;
    renderer.setFrames(activeFrames);
    document.getElementById("statusLabel").innerText = `Time-Space A* Path Ready (${data.total_steps} steps)`;
    document.getElementById("stepCounter").innerText = `Total Steps: ${data.total_steps}`;
  }
}

async function loadMARLSimulation() {
  document.getElementById("statusLabel").innerText = "Simulating Cooperative MARL (VDN Policy)...";
  const res = await fetch("/api/marl_sim", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ policy: "marl" })
  });
  const data = await res.json();

  activeFrames = data.frames;
  renderer.setFrames(activeFrames);
  document.getElementById("statusLabel").innerText = `Cooperative MARL Active (${data.total_frames} frames)`;
  document.getElementById("stepCounter").innerText = `Total Steps: ${data.total_frames}`;

  // Store context for XAI brief
  const lastFrame = data.frames[data.frames.length - 1] || {};
  lastMarlContext = {
    meals_delivered: lastFrame.meals_delivered || 0,
    target_meals: 2,
    total_collisions: lastFrame.total_collisions || 0,
    policy_type: "marl",
  };
}

async function updateCSPSchedule() {
  const selectedDests = [];
  document.querySelectorAll(".facility-chk:checked").forEach((chk) => {
    selectedDests.push(chk.value);
  });

  if (selectedDests.length === 0) selectedDests.push("HOSPITAL_DISTRICT");

  const res = await fetch("/api/solve_csp", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ destinations: selectedDests, deadline_min: 60.0 })
  });
  const data = await res.json();

  const tbody = document.getElementById("cspTableBody");
  tbody.innerHTML = "";

  data.tasks.slice(0, 8).forEach((t) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${t.order_id}</strong></td>
      <td>${t.name}</td>
      <td><span style="color: var(--accent-amber)">${t.workstation}</span></td>
      <td>${t.agent}</td>
      <td>${t.start_min}m - ${t.end_min}m</td>
      <td><span class="badge ${t.urgency}">${t.urgency.toUpperCase()}</span></td>
    `;
    tbody.appendChild(tr);
  });

  const auditBox = document.getElementById("auditBox");
  if (!data.is_feasible) {
    auditBox.style.display = "block";
    auditBox.innerText = `Infeasibility Detected: ${JSON.stringify(data.root_causes)}`;
  } else {
    auditBox.style.display = "none";
  }
}

async function updateRiskAndRouting() {
  const floodBridge = document.getElementById("chkFlood").checked;
  const thermalAlert = document.getElementById("chkThermal").checked;

  const res = await fetch("/api/route_risk", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      destination: "HOSPITAL_DISTRICT",
      flood_e1: floodBridge,
      thermal_warning: thermalAlert
    })
  });
  const data = await res.json();

  // Update Belief Metrics
  const pStove = document.getElementById("metricStove");
  pStove.innerText = `${(data.stove_healthy_prob * 100).toFixed(1)}%`;
  pStove.className = data.stove_healthy_prob < 0.6 ? "metric-val warn" : "metric-val";

  const pJoint = document.getElementById("metricJoint");
  pJoint.innerText = `${(data.joint_success_prob * 100).toFixed(1)}%`;
  pJoint.className = data.joint_success_prob < 0.65 ? "metric-val danger" : "metric-val";

  // Update Route Detour Info
  const routeBox = document.getElementById("routeInfoBox");
  if (data.route.path) {
    routeBox.innerHTML = `
      <strong>Optimal Route:</strong> ${data.route.path.join(" ➔ ")}<br>
      <strong>Est. Transit Time:</strong> ${data.route.estimated_transit_time_min} mins
      ${floodBridge ? ' <span style="color: var(--accent-amber); font-weight:bold;">[DETOUR VIA BYPASS]</span>' : ''}
    `;
  }

  // Update Contingency Warning
  const alertContingency = document.getElementById("alertContingency");
  if (data.contingency) {
    alertContingency.style.display = "block";
    alertContingency.innerText = `⚠️ CONTINGENCY: ${data.contingency}`;
  } else {
    alertContingency.style.display = "none";
  }
}


// ─── Module 5: Groq XAI Incident Commander ───────────────────────────────────

async function generateXaiBrief() {
  const loader = document.getElementById("xaiLoader");
  const briefBox = document.getElementById("xaiBriefBox");
  const placeholder = document.getElementById("xaiPlaceholder");
  const modelLabel = document.getElementById("xaiModel");
  const btn = document.getElementById("btnXaiBrief");

  loader.style.display = "block";
  briefBox.style.display = "none";
  placeholder.style.display = "none";
  btn.disabled = true;
  btn.innerText = "⏳ Generating...";

  // Build context from current page state
  const floodActive = document.getElementById("chkFlood").checked;
  const thermalAlert = document.getElementById("chkThermal").checked;
  const ctx = lastMarlContext || { meals_delivered: 0, target_meals: 2, total_collisions: 0, policy_type: "marl" };

  const payload = {
    ...ctx,
    flood_active: floodActive,
    thermal_alert: thermalAlert,
    destination: "HOSPITAL_DISTRICT",
  };

  try {
    const res = await fetch("/api/xai_brief", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    loader.style.display = "none";
    btn.disabled = false;
    btn.innerText = "⚡ GENERATE BRIEF";

    // Update model label
    const sourceTag = data.source === "groq_llm"
      ? `<span style="color: #a78bfa;">Groq · ${data.model}</span>`
      : `<span style="color: #94a3b8;">Deterministic Fallback (set GROQ_API_KEY in .env)</span>`;
    modelLabel.innerHTML = `Powered by ${sourceTag} · ${data.tokens_used ? data.tokens_used + " tokens" : ""}`;

    // Status badge
    const colorMap = { green: "#10b981", amber: "#f59e0b", red: "#ef4444" };
    const badgeColor = colorMap[data.ops_color] || "#6b7280";
    let html = `
      <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 14px; padding: 8px 12px; background: ${badgeColor}22; border-left: 3px solid ${badgeColor}; border-radius: 4px;">
        <span style="color: ${badgeColor}; font-weight: 800; font-size: 13px;">● ${data.ops_status}</span>
        <span style="color: var(--text-muted); font-size: 11px;">
          ${data.meals_delivered}/${data.target_meals} meals · P(Success) = ${(data.joint_success_prob * 100).toFixed(1)}%
        </span>
      </div>
    `;

    // Sections
    (data.sections || []).forEach((sec) => {
      html += `
        <div style="margin-bottom: 14px; padding: 10px; background: #0d1527; border-radius: 6px; border: 1px solid #1e3a5f;">
          <div style="font-weight: 700; color: #93c5fd; margin-bottom: 6px; font-size: 12px;">${sec.heading}</div>
          <div style="color: #cbd5e1; line-height: 1.6;">${sec.text.replace(/\n/g, "<br>")}</div>
        </div>
      `;
    });

    // Groq error note if fallback
    if (data.groq_error) {
      html += `<div style="font-size: 11px; color: #f87171; margin-top: 6px;">⚠️ Groq API error: ${data.groq_error}</div>`;
    }

    briefBox.innerHTML = html;
    briefBox.style.display = "block";

  } catch (err) {
    loader.style.display = "none";
    btn.disabled = false;
    btn.innerText = "⚡ GENERATE BRIEF";
    placeholder.style.display = "block";
    placeholder.style.color = "#f87171";
    placeholder.innerHTML = `❌ Request failed: ${err.message}`;
  }
}
