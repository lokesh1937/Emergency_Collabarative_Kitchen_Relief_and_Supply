/**
 * Emergency Relief Kitchen & Logistics UI Controller
 * Coordinates sprite canvas playback, CSP schedule updates, Bayesian risk routing,
 * and Module 5 Groq GenAI operational inferences.
 */

let renderer = null;
let currentMode = "search_astar";
let activeFrames = [];
let lastSimContext = {
  meals_delivered: 0,
  target_meals: 2,
  total_collisions: 0,
  policy_type: "search_astar",
};

document.addEventListener("DOMContentLoaded", async () => {
  renderer = new ReliefKitchenCanvasRenderer("kitchenCanvas");

  // Preload sprites & grid geometry before initial draw
  const res = await fetch("/api/state");
  const data = await res.json();
  await renderer.init(data);

  setupControls();
  await loadTrajectoryForMode("search_astar");
  await updateCSPSchedule();
  await updateRiskAndRouting();
});

function setupControls() {
  const btnPlay = document.getElementById("btnPlay");
  const btnPause = document.getElementById("btnPause");
  const btnReset = document.getElementById("btnReset");
  const selectMode = document.getElementById("selectMode");
  const chkFlood = document.getElementById("chkFlood");
  const chkThermal = document.getElementById("chkThermal");
  const btnXaiBrief = document.getElementById("btnXaiBrief");

  window.onFrameChanged = (frame, idx, total) => {
    const maxStep = Math.max(total - 1, 0);
    document.getElementById("stepCounter").innerText = `Step ${idx} / ${maxStep}`;
    document.getElementById("headerStepSummary").innerText = `Step ${idx} / ${maxStep}`;
    document.getElementById("mealCounter").innerText = `Meals: ${frame.meals_delivered || 0} / ${frame.target_meals || 2}`;
    document.getElementById("collisionCounter").innerText = `Collisions: ${frame.total_collisions || 0}`;

    const ag = frame.agents || {};
    if (ag.chef_agent_1) {
      document.getElementById("c1Held").innerText = ag.chef_agent_1.held || "empty";
      document.getElementById("c1Detail").innerText = `[${ag.chef_agent_1.pos.join(",")}] · ${ag.chef_agent_1.action || "Active"}`;
    }
    if (ag.chef_agent_2) {
      document.getElementById("c2Held").innerText = ag.chef_agent_2.held || "empty";
      document.getElementById("c2Detail").innerText = `[${ag.chef_agent_2.pos.join(",")}] · ${ag.chef_agent_2.action || "Active"}`;
    }
    if (ag.logistics_agent_1) {
      document.getElementById("r1Held").innerText = ag.logistics_agent_1.held || "empty";
      document.getElementById("r1Detail").innerText = `[${ag.logistics_agent_1.pos.join(",")}] · ${ag.logistics_agent_1.action || "Active"}`;
    }
  };

  window.onPlaybackFinished = () => {
    btnPlay.classList.remove("primary");
    document.getElementById("statusLabel").innerText = "Episode complete";
  };

  btnPlay.addEventListener("click", () => {
    renderer.play();
    btnPlay.classList.add("primary");
    btnPause.classList.remove("primary");
    document.getElementById("statusLabel").innerText = "Running simulation...";
  });

  btnPause.addEventListener("click", () => {
    renderer.pause();
    btnPause.classList.add("primary");
    btnPlay.classList.remove("primary");
    document.getElementById("statusLabel").innerText = "Paused";
  });

  btnReset.addEventListener("click", () => {
    renderer.reset();
    btnPlay.classList.remove("primary");
    btnPause.classList.remove("primary");
    document.getElementById("statusLabel").innerText = "Reset to t=0";
  });

  document.querySelectorAll(".speed-btn").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      document.querySelectorAll(".speed-btn").forEach((b) => b.classList.remove("active"));
      e.target.classList.add("active");
      renderer.setSpeed(parseFloat(e.target.dataset.speed));
    });
  });

  selectMode.addEventListener("change", async (e) => {
    currentMode = e.target.value;
    await loadTrajectoryForMode(currentMode);
  });

  chkFlood.addEventListener("change", updateRiskAndRouting);
  chkThermal.addEventListener("change", updateRiskAndRouting);

  document.querySelectorAll(".facility-chk").forEach((chk) => {
    chk.addEventListener("change", updateCSPSchedule);
  });

  if (btnXaiBrief) {
    btnXaiBrief.addEventListener("click", generateXaiBrief);
  }
}

async function loadTrajectoryForMode(mode) {
  const statusEl = document.getElementById("statusLabel");
  if (mode === "search_astar") {
    statusEl.innerText = "Planning Time-Space A* paths...";
    const res = await fetch("/api/search_plan", { method: "POST" });
    const data = await res.json();
    if (data.success && data.frames) {
      activeFrames = data.frames;
      renderer.setFrames(activeFrames);
      const lastF = activeFrames[activeFrames.length - 1] || {};
      lastSimContext = {
        meals_delivered: lastF.meals_delivered || 0,
        target_meals: lastF.target_meals || 2,
        total_collisions: lastF.total_collisions || 0,
        policy_type: "marl",
      };
      statusEl.innerText = `Ready · ${data.total_steps} steps (${data.meals_delivered} meals)`;
    }
  } else {
    statusEl.innerText = `Simulating ${mode} policy...`;
    const res = await fetch("/api/marl_sim", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ policy: mode }),
    });
    const data = await res.json();
    activeFrames = data.frames || [];
    renderer.setFrames(activeFrames);
    const lastF = activeFrames[activeFrames.length - 1] || {};
    lastSimContext = {
      meals_delivered: lastF.meals_delivered || 0,
      target_meals: lastF.target_meals || 2,
      total_collisions: lastF.total_collisions || 0,
      policy_type: mode,
    };
    statusEl.innerText = `Ready · ${data.total_frames} steps (${lastF.meals_delivered || 0} meals)`;
  }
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
    body: JSON.stringify({ destinations: selectedDests, deadline_min: 60.0 }),
  });
  const data = await res.json();

  const tbody = document.getElementById("cspTableBody");
  tbody.innerHTML = "";

  data.tasks.slice(0, 10).forEach((t) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${t.order_id}</strong></td>
      <td>${t.name}</td>
      <td><code>${t.workstation}</code></td>
      <td>${t.agent}</td>
      <td><code>${t.start_min}m–${t.end_min}m</code></td>
      <td><span class="tag ${t.urgency}">${t.urgency}</span></td>
    `;
    tbody.appendChild(tr);
  });

  const auditBox = document.getElementById("auditBox");
  if (!data.is_feasible) {
    auditBox.style.display = "block";
    auditBox.innerText = `Schedule Infeasible: ${JSON.stringify(data.root_causes)}`;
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
      thermal_warning: thermalAlert,
    }),
  });
  const data = await res.json();

  const pStove = document.getElementById("metricStove");
  pStove.innerText = `${(data.stove_healthy_prob * 100).toFixed(1)}%`;
  pStove.className = data.stove_healthy_prob < 0.6 ? "metric-inline-val warn" : "metric-inline-val";

  const pJoint = document.getElementById("metricJoint");
  pJoint.innerText = `${(data.joint_success_prob * 100).toFixed(1)}%`;
  pJoint.className = data.joint_success_prob < 0.65 ? "metric-inline-val danger" : "metric-inline-val";

  const routeBox = document.getElementById("routeInfoBox");
  if (data.route && data.route.path) {
    routeBox.innerHTML = `
      <strong>Route:</strong> ${data.route.path.join(" -> ")}
      (${data.route.estimated_transit_time_min}m)
      ${floodBridge ? '<span style="color: var(--amber); font-weight: 600;"> [DETOUR]</span>' : ''}
    `;
  }

  const alertContingency = document.getElementById("alertContingency");
  if (data.contingency) {
    alertContingency.style.display = "block";
    alertContingency.innerText = `Contingency: ${data.contingency}`;
  } else {
    alertContingency.style.display = "none";
  }
}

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
  btn.innerText = "Generating...";

  const floodActive = document.getElementById("chkFlood").checked;
  const thermalAlert = document.getElementById("chkThermal").checked;

  const payload = {
    ...lastSimContext,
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
    if (!res.ok) {
      const errText = await res.text();
      throw new Error(`HTTP ${res.status}: ${errText.slice(0, 140)}`);
    }
    const data = await res.json();

    loader.style.display = "none";
    btn.disabled = false;
    btn.innerText = "Generate Inference";

    modelLabel.innerText = data.source === "groq_llm"
      ? `Groq · ${data.model}${data.tokens_used ? ` · ${data.tokens_used} tokens` : ""}`
      : "Grounded Template Mode (set GROQ_API_KEY in .env for live Groq LLM)";

    const statusColors = { green: "#3fb950", amber: "#d29922", red: "#f85149" };
    const accent = statusColors[data.ops_color] || "#8b949e";

    let html = `
      <div class="xai-status-strip" style="border-left-color: ${accent};">
        <span style="font-weight: 600; color: ${accent};">${data.ops_status}</span>
        <span style="color: var(--text-secondary); font-family: var(--font-mono); font-size: 11px;">
          Delivered: ${data.meals_delivered}/${data.target_meals} · P(Success) = ${(data.joint_success_prob * 100).toFixed(1)}%
        </span>
      </div>
      <div class="xai-grid">
    `;

    (data.sections || []).forEach((sec) => {
      const cleanHeading = sec.heading.replace(/^[^\w]+/, "").trim();
      html += `
        <div class="xai-item">
          <div class="xai-item-title">${cleanHeading}</div>
          <div class="xai-item-body">${sec.text.replace(/\n/g, "<br>")}</div>
        </div>
      `;
    });

    html += `</div>`;

    if (data.groq_error) {
      html += `<div style="margin-top: 8px; font-size: 11px; color: var(--red);">Fallback active (${data.groq_error})</div>`;
    }

    briefBox.innerHTML = html;
    briefBox.style.display = "block";
  } catch (err) {
    loader.style.display = "none";
    btn.disabled = false;
    btn.innerText = "Generate Inference";
    placeholder.style.display = "block";
    placeholder.style.color = "#f85149";
    placeholder.innerText = `Request error: ${err.message}`;
  }
}
