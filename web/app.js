const state = { laws: [], contract: null, report: null, activeTab: "legal", started: 0, timer: null };

const $ = (selector) => document.querySelector(selector);
const form = $("#audit-form");
const lawInput = $("#law-files");
const contractInput = $("#contract-file");
const errorBox = $("#form-error");

function formatBytes(bytes) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} Ko`;
  return `${(bytes / 1024 / 1024).toFixed(1)} Mo`;
}

function escapeText(value) {
  const span = document.createElement("span");
  span.textContent = value || "";
  return span.innerHTML;
}

function fileRow(file, kind, index) {
  const suffix = (file.name.split(".").pop() || "FILE").toUpperCase();
  return `<li class="file-row">
    <span class="file-type">${escapeText(suffix)}</span>
    <div class="file-meta"><strong title="${escapeText(file.name)}">${escapeText(file.name)}</strong><span>${formatBytes(file.size)}</span></div>
    <button class="remove-file" type="button" data-kind="${kind}" data-index="${index}" aria-label="Retirer ${escapeText(file.name)}">
      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="m7 7 10 10M17 7 7 17"/></svg>
    </button>
  </li>`;
}

function renderFiles() {
  $("#law-list").innerHTML = state.laws.map((file, index) => fileRow(file, "law", index)).join("");
  $("#contract-list").innerHTML = state.contract ? fileRow(state.contract, "contract", 0) : "";
  $("#law-count").textContent = `${state.laws.length} fichier${state.laws.length === 1 ? "" : "s"}`;
  $("#contract-count").textContent = state.contract ? "1 fichier" : "0 fichier";
}

function validFiles(files) {
  const allowed = [".pdf", ".docx", ".txt", ".md"];
  return [...files].filter((file) => allowed.some((ext) => file.name.toLowerCase().endsWith(ext)));
}

lawInput.addEventListener("change", () => { state.laws = validFiles(lawInput.files); renderFiles(); clearError(); });
contractInput.addEventListener("change", () => { state.contract = validFiles(contractInput.files)[0] || null; renderFiles(); clearError(); });

document.addEventListener("click", (event) => {
  const button = event.target.closest(".remove-file");
  if (!button) return;
  if (button.dataset.kind === "law") state.laws.splice(Number(button.dataset.index), 1);
  else state.contract = null;
  renderFiles();
});

function attachDropzone(zoneSelector, onFiles) {
  const zone = $(zoneSelector);
  ["dragenter", "dragover"].forEach((type) => zone.addEventListener(type, (event) => { event.preventDefault(); zone.classList.add("dragging"); }));
  ["dragleave", "drop"].forEach((type) => zone.addEventListener(type, (event) => { event.preventDefault(); zone.classList.remove("dragging"); }));
  zone.addEventListener("drop", (event) => onFiles(validFiles(event.dataTransfer.files)));
}
attachDropzone("#law-zone", (files) => { state.laws = files; renderFiles(); clearError(); });
attachDropzone("#contract-zone", (files) => { state.contract = files[0] || null; renderFiles(); clearError(); });

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
  errorBox.focus();
}
function clearError() { errorBox.hidden = true; errorBox.textContent = ""; }

const loadingMessages = [
  ["Lecture du contrat…", "Découpage du document en clauses vérifiables."],
  ["Repérage des règles…", "Recherche des articles de loi les plus proches de chaque clause."],
  ["Comparaison en cours…", "Le modèle local vérifie les conflits un par un."],
  ["Préparation de la réponse…", "Les résultats sont dédupliqués et reliés à leurs sources."]
];

function setLoading(on) {
  $("#analyze-button").disabled = on;
  $("#demo-button").disabled = on;
  if (!on) {
    $("#loading-state").hidden = true;
    clearInterval(state.timer);
    return;
  }
  $("#empty-state").hidden = true;
  $("#result-state").hidden = true;
  $("#loading-state").hidden = false;
  state.started = Date.now();
  let phase = 0;
  const tick = () => {
    const seconds = Math.floor((Date.now() - state.started) / 1000);
    const minutes = String(Math.floor(seconds / 60)).padStart(2, "0");
    $("#elapsed").textContent = `${minutes}:${String(seconds % 60).padStart(2, "0")}`;
    phase = Math.min(loadingMessages.length - 1, Math.floor(seconds / 18));
    $("#loading-title").textContent = loadingMessages[phase][0];
    $("#loading-detail").textContent = loadingMessages[phase][1];
  };
  tick();
  state.timer = setInterval(tick, 1000);
}

async function analyze({ demo = false } = {}) {
  clearError();
  if (!demo && !state.laws.length) return showError("Ajoutez au moins un texte de loi dans le dossier A.");
  if (!demo && !state.contract) return showError("Ajoutez le contrat à contrôler dans le dossier B.");
  const data = new FormData();
  if (demo) data.append("demo", "1");
  else {
    state.laws.forEach((file) => data.append("laws", file, file.name));
    data.append("contract", state.contract, state.contract.name);
  }
  setLoading(true);
  try {
    const response = await fetch("/api/analyze", { method: "POST", body: data });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "L’analyse n’a pas abouti.");
    state.report = payload;
    state.activeTab = "legal";
    renderResult();
  } catch (error) {
    $("#loading-state").hidden = true;
    $("#empty-state").hidden = false;
    showError(`${error.message} Vérifiez que le modèle local est démarré, puis réessayez.`);
  } finally {
    setLoading(false);
  }
}

form.addEventListener("submit", (event) => { event.preventDefault(); analyze(); });
$("#demo-button").addEventListener("click", () => analyze({ demo: true }));

function findingCard(item, index) {
  const bases = (item.legal_basis || []).map((basis) => `<div class="basis">
    <b>Base légale</b>
    <cite>${escapeText(basis.article)} · ${escapeText(basis.source)} · page ${escapeText(String(basis.page || "—"))}</cite><br>
    ${escapeText(basis.rule_summary || basis.quote || "")}
  </div>`).join("");
  return `<details class="finding ${item.status === "review" ? "review" : ""}" ${index === 0 ? "open" : ""}>
    <summary>
      <span class="finding-index">${String(index + 1).padStart(2, "0")}</span>
      <span class="finding-copy"><strong>${escapeText(item.title)}</strong><span>${escapeText(item.contract_reference)} · ${item.status === "review" ? "à vérifier" : "défaut détecté"}</span></span>
      <svg class="chevron" viewBox="0 0 24 24" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>
    </summary>
    <div class="finding-body">
      <p>${escapeText(item.explanation)}</p>
      <div class="quote"><b>Dans le contrat</b>« ${escapeText(item.contract_quote)} »</div>
      ${bases}
    </div>
  </details>`;
}

function renderTab() {
  const report = state.report;
  const container = $("#findings");
  document.querySelectorAll("[role=tab]").forEach((tab) => tab.setAttribute("aria-selected", String(tab.dataset.tab === state.activeTab)));
  if (state.activeTab === "legal") {
    container.innerHTML = report.legal_findings.length
      ? report.legal_findings.map(findingCard).join("")
      : `<div class="clean-result"><strong>Aucun défaut juridique détecté</strong><span>dans la limite des textes fournis et des règles analysées.</span></div>`;
  } else if (state.activeTab === "drafting") {
    container.innerHTML = report.drafting_findings.length
      ? report.drafting_findings.map(findingCard).join("")
      : `<div class="clean-result"><strong>Aucun défaut de rédaction détecté</strong><span>Le contrôle automatique n’a rien relevé dans cette catégorie.</span></div>`;
  } else {
    container.innerHTML = report.not_assessed.length
      ? report.not_assessed.map((message) => `<div class="clean-result"><strong>Hors des textes fournis</strong><span>${escapeText(message)}</span></div>`).join("")
      : `<div class="clean-result"><strong>Aucun point laissé de côté</strong><span>Le système n’a pas identifié de thème explicitement hors corpus.</span></div>`;
  }
}

function renderResult() {
  const report = state.report;
  const total = report.legal_findings.length;
  $("#loading-state").hidden = true;
  $("#empty-state").hidden = true;
  $("#result-state").hidden = false;
  $("#download-button").hidden = false;
  $("#legal-badge").textContent = total;
  $("#drafting-badge").textContent = report.drafting_findings.length;
  $("#limits-badge").textContent = report.not_assessed.length;
  $("#result-summary").innerHTML = `<strong>${total}</strong><div><b>défaut${total === 1 ? "" : "s"} juridique${total === 1 ? "" : "s"}</b>${report.contract} · ${report.seconds.toFixed(1)} s · ${report.metrics.clauses} clauses</div>`;
  renderTab();
  $("#answer-title").focus?.();
}

document.querySelectorAll("[role=tab]").forEach((tab) => tab.addEventListener("click", () => { state.activeTab = tab.dataset.tab; renderTab(); }));
$("#download-button").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(state.report, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url; link.download = "audit-contrat.json"; link.click();
  URL.revokeObjectURL(url);
});

fetch("/api/health").then((response) => response.json()).then((health) => {
  const mark = $(".privacy-mark");
  if (health.status === "ready") { mark.classList.add("ready"); $("#model-status").textContent = "Modèle local prêt"; }
  else { mark.classList.add("offline"); $("#model-status").textContent = "Modèle local arrêté"; }
}).catch(() => { $(".privacy-mark").classList.add("offline"); $("#model-status").textContent = "Interface hors ligne"; });

renderFiles();
