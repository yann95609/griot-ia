(() => {
  const PROVIDER_URLS = {
    openai: "https://api.openai.com/v1",
    anthropic: "https://api.anthropic.com/v1",
    gemini: "https://generativelanguage.googleapis.com",
    mistral: "https://api.mistral.ai/v1",
    custom: "",
  };

  const state = {
    duration: "Essai rapide (15 min)",
    files: [],
    qaItems: [],
    qaFilter: "all",
    projectDir: "",
    kernelRef: "",
    chatMode: "training",
    pendingCorrection: null,
    appSettings: null,
    themeEpoch: 0,
    densityEpoch: 0,
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function esc(text) {
    const d = document.createElement("div");
    d.textContent = text ?? "";
    return d.innerHTML;
  }

  function toast(msg) {
    const el = document.createElement("div");
    el.className = "toast";
    el.textContent = msg;
    $("#toast-container").appendChild(el);
    setTimeout(() => el.remove(), 3200);
  }

  function showNotice(el, msg, tone = "ok") {
    el.hidden = !msg;
    el.className = `notice ${tone}`;
    el.textContent = msg || "";
  }

  function formatDurationSeconds(sec) {
    const s = Math.max(0, Number(sec) || 0);
    if (s < 60) return `${s} s`;
    const mins = Math.floor(s / 60);
    const rem = s % 60;
    return rem ? `${mins} min ${rem} s` : `${mins} min`;
  }

  // Thème Kora & Densité (permanents via localStorage + data/settings.json)
  function resolveEffectiveTheme(choice) {
    if (choice === "system") {
      return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
    }
    return choice === "dark" ? "dark" : "light";
  }

  async function persistSettingPatch(patch) {
    try {
      const res = await fetch("/api/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
      if (res.ok) {
        const data = await res.json();
        if (data.settings) state.appSettings = data.settings;
      }
    } catch (_) {
      // Conservation locale dans localStorage même si le réseau local est momentanément indisponible
    }
  }

  function applyTheme(choice, persist = false) {
    const normalized = choice === "dark" || choice === "system" ? choice : "light";
    const effective = resolveEffectiveTheme(normalized);
    document.documentElement.setAttribute("data-theme", effective);
    document.documentElement.style.colorScheme = effective;
    localStorage.setItem("griot_theme", normalized);
    const isDark = effective === "dark";
    $("#icon-moon").hidden = isDark;
    $("#icon-sun").hidden = !isDark;
    if ($("#set-theme")) $("#set-theme").value = normalized;
    if (state.appSettings) state.appSettings.theme = normalized;
    if (persist) {
      state.themeEpoch += 1;
      persistSettingPatch({ theme: normalized });
    }
  }

  function applyDensity(density, persist = false) {
    const normalized = density === "compact" ? "compact" : "comfortable";
    document.body.classList.toggle("compact", normalized === "compact");
    localStorage.setItem("griot_density", normalized);
    if ($("#set-density")) $("#set-density").value = normalized;
    if (state.appSettings) state.appSettings.density = normalized;
    if (persist) {
      state.densityEpoch += 1;
      persistSettingPatch({ density: normalized });
    }
  }

  applyTheme(localStorage.getItem("griot_theme") || "light", false);
  applyDensity(localStorage.getItem("griot_density") || "comfortable", false);

  if (window.matchMedia) {
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
      if ((localStorage.getItem("griot_theme") || "light") === "system") {
        applyTheme("system", false);
      }
    });
  }

  $("#btn-theme-toggle").addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "light";
    applyTheme(cur === "light" ? "dark" : "light", true);
  });

  // Navigation entre étapes & Paramètres (desktop + barre basse mobile)
  function goToStep(step) {
    $$(".step-pill").forEach((b) => b.classList.toggle("active", b.dataset.step === step));
    $$(".m-tab").forEach((b) => b.classList.toggle("active", b.dataset.step === step));
    $("#btn-open-settings").classList.toggle("active", step === "settings");
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === `step-${step}`));
    $("#main-container").classList.toggle("wide", step === "settings");
    if (step === "settings") {
      loadFullSettings();
    }
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  $$(".step-pill").forEach((b) => b.addEventListener("click", () => goToStep(b.dataset.step)));
  $$(".m-tab").forEach((b) => b.addEventListener("click", () => goToStep(b.dataset.step)));
  $("#btn-open-settings").addEventListener("click", () => goToStep("settings"));
  $$("[data-go]").forEach((b) => b.addEventListener("click", () => goToStep(b.dataset.go)));
  $("#brand-home").addEventListener("click", (e) => {
    e.preventDefault();
    goToStep("conn");
  });

  // Sous-navigation des Paramètres
  $$(".settings-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      $$(".settings-tab").forEach((t) => t.classList.remove("active"));
      $$(".settings-pane").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      $(`#spane-${tab.dataset.stab}`).classList.add("active");
    });
  });

  // Boutons Voir/Masquer
  $$(".peek-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const input = document.getElementById(btn.dataset.peek);
      const isPwd = input.type === "password";
      input.type = isPwd ? "text" : "password";
      btn.textContent = isPwd ? "Masquer" : "Voir";
    });
  });

  // Connexions (vue rapide + paramètres)
  function renderConnections(data) {
    const kBadge = $("#pill-kaggle");
    kBadge.textContent = data.kaggle_ready ? "Prêt" : "À configurer";
    kBadge.className = `badge ${data.kaggle_ready ? "badge-ok" : ""}`;
    $("#lbl-kaggle-user").textContent = data.kaggle_username || "Non configuré";

    const hBadge = $("#pill-hf");
    hBadge.textContent = data.hf_ready ? "Connecté" : "Optionnel";
    hBadge.className = `badge ${data.hf_ready ? "badge-ok" : "badge-muted"}`;
    $("#lbl-hf-repo").textContent = data.hf_repo || "Non configuré";

    const chip = $("#nav-kaggle-chip");
    chip.innerHTML = data.kaggle_ready
      ? `<span class="dot dot-ok"></span><span>${esc(data.kaggle_username)}</span>`
      : `<span class="dot dot-warn"></span><span>Kaggle</span>`;

    // Synchro avec la section Paramètres -> Compte
    if ($("#set-lbl-kaggle")) {
      $("#set-lbl-kaggle").textContent = data.kaggle_username || "Non configuré";
      const sbk = $("#set-badge-kaggle");
      sbk.textContent = data.kaggle_ready ? "Prêt" : "À configurer";
      sbk.className = `badge ${data.kaggle_ready ? "badge-ok" : ""}`;

      $("#set-lbl-hf").textContent = data.hf_repo || "Non configuré";
      const sbh = $("#set-badge-hf");
      sbh.textContent = data.hf_ready ? "Connecté" : "Optionnel";
      sbh.className = `badge ${data.hf_ready ? "badge-ok" : "badge-muted"}`;

      if (data.kaggle_username && !$("#set-kaggle-user").value) {
        $("#set-kaggle-user").value = data.kaggle_username;
      }
      if (data.hf_repo && !$("#set-hf-repo").value) {
        $("#set-hf-repo").value = data.hf_repo;
      }
    }
  }

  async function loadConnections() {
    const res = await fetch("/api/connections");
    renderConnections(await res.json());
  }

  async function saveCredentials(payload, noticeEl) {
    const res = await fetch("/api/connections", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    renderConnections(data);
    showNotice(noticeEl, data.message, "ok");
    toast("Identifiants enregistrés (.env)");
  }

  async function testEndpoint(url, btn, noticeEl) {
    btn.disabled = true;
    try {
      const res = await fetch(url, { method: "POST" });
      const data = await res.json();
      showNotice(noticeEl, data.message, data.ok ? "ok" : "err");
    } finally {
      btn.disabled = false;
    }
  }

  $("#btn-save-conn").addEventListener("click", () => {
    saveCredentials(
      {
        kaggle_username: $("#in-kaggle-user").value,
        kaggle_api_token: $("#in-kaggle-token").value,
        hf_token: $("#in-hf-token").value,
        hf_repo: $("#in-hf-repo").value,
      },
      $("#conn-feedback")
    );
  });

  $("#btn-test-conn").addEventListener("click", () =>
    testEndpoint("/api/connections/test-kaggle", $("#btn-test-conn"), $("#conn-feedback"))
  );
  $("#btn-test-hf").addEventListener("click", () =>
    testEndpoint("/api/connections/test-hf", $("#btn-test-hf"), $("#conn-feedback"))
  );

  // Paramètres complets : chargement, application, sauvegarde, reset
  function populateSettingsUI(data, loadedThemeEpoch, loadedDensityEpoch) {
    const s = data.settings;
    state.appSettings = s;

    renderConnections(data.connections);
    if (loadedThemeEpoch === state.themeEpoch) {
      applyTheme(s.theme, false);
    }
    if (loadedDensityEpoch === state.densityEpoch) {
      applyDensity(s.density, false);
    }

    // Onglet Kaggle & Reprise
    $("#set-kaggle-slug").value = s.kaggle_kernel_slug;
    $("#set-poll-sec").value = s.poll_interval_seconds;
    $("#set-max-retries").value = s.max_network_retries;
    $("#set-time-margin").value = s.time_margin_pct;
    $("#set-kaggle-private").checked = s.kaggle_private_notebook;
    $("#set-kaggle-gpu").checked = s.kaggle_enable_gpu;
    $("#set-kaggle-internet").checked = s.kaggle_enable_internet;
    $("#set-auto-resume").checked = s.auto_resume_from_checkpoint;
    $("#set-clean-stop").checked = s.clean_stop_on_limit;

    // Onglet Modèle, LoRA & Données
    const td = s.training_defaults;
    $("#set-def-model").value = td.model_name;
    $("#set-def-duration").value = s.default_duration_preset;
    $("#set-def-seed").value = s.default_seed;
    $("#set-def-seq").value = String(td.max_seq_length);
    $("#set-def-lora-r").value = td.lora_r;
    $("#set-def-lora-alpha").value = td.lora_alpha;
    $("#set-def-lr").value = String(td.learning_rate);
    $("#set-def-batch").value = td.batch_size;
    $("#set-def-grad-acc").value = td.gradient_accumulation_steps;
    $("#set-def-ckpt").value = td.checkpoint_every_steps;
    $("#set-def-chunk").value = td.max_chunk_chars;
    $("#set-def-overlap").value = td.overlap_lines;
    $("#set-def-test-pct").value = s.default_test_percent;
    $("#set-eval-thresh").value = s.eval_pass_threshold_pct;
    $("#set-eval-gain").value = s.eval_min_gain_pct;
    $("#set-def-sys-prompt").value = td.system_prompt;
    $("#set-dev-mode").checked = s.developer_mode_enabled;
    $("#set-def-custom-script").value = td.custom_script_path || "";

    // Onglet Mode Mémoire & API fermée
    $("#set-closed-provider").value = s.closed_provider;
    $("#set-closed-model").value = s.closed_model_name;
    $("#set-closed-url").value = s.closed_base_url;
    $("#set-mem-topk").value = s.memory_top_k;
    $("#set-mem-max").value = s.memory_max_entries;
    $("#set-mem-keep").value = s.memory_keep_recent;
    $("#set-mem-auto").checked = s.memory_auto_summarize;

    // Onglet Confidentialité
    $("#set-reject-pii").checked = s.reject_sensitive_by_default;
    $("#set-req-consent").checked = s.require_cloud_consent;
    $("#set-private-data").checked = s.keep_datasets_private;

    // Onglet Apparence & Système
    $("#set-theme").value = s.theme;
    $("#set-density").value = s.density;
    $("#set-lang").value = s.language;
    $("#set-hints").checked = s.show_technical_hints;

    const vers = data.system?.versions || {};
    const paths = data.system?.paths || {};
    const verCards = Object.entries(vers).map(
      ([k, v]) => `<div class="system-item"><span>${esc(k)}</span><strong>${esc(v)}</strong></div>`
    ).join("");
    $("#set-system-info").innerHTML = `
      <strong>Diagnostic &amp; Reproductibilité</strong> (${data.system?.projects_count || 0} projet(s) local/locaux)
      <div class="system-grid">${verCards}</div>
      <div class="muted" style="margin-top:10px;font-size:12px;">
        Mémoire : <code>${esc(paths.memory_file)}</code> • Projets : <code>${esc(paths.projects_dir)}</code>
      </div>
    `;

    // Propagation vers les écrans du workflow
    $("#in-model-name").value = td.model_name;
    $("#in-seed").value = s.default_seed;
    $("#in-max-seq").value = String(td.max_seq_length);
    $("#in-lora-r").value = String(td.lora_r);
    $("#in-lora-alpha").value = td.lora_alpha;
    $("#in-lr").value = String(td.learning_rate);
    $("#in-batch-size").value = String(td.batch_size);
    $("#in-ckpt-every").value = td.checkpoint_every_steps;
    $("#in-chunk-chars").value = td.max_chunk_chars;
    $("#in-overlap").value = td.overlap_lines;
    $("#in-sys-prompt").value = td.system_prompt;
    $("#in-custom-script").value = td.custom_script_path || "";
    $("#in-test-pct").value = s.default_test_percent;
    updateSplitVisual(s.default_test_percent);
  }

  async function loadFullSettings() {
    const tEpoch = state.themeEpoch;
    const dEpoch = state.densityEpoch;
    const res = await fetch("/api/settings");
    const data = await res.json();
    populateSettingsUI(data, tEpoch, dEpoch);
  }

  function collectSettingsPayload() {
    return {
      theme: $("#set-theme").value,
      density: $("#set-density").value,
      language: $("#set-lang").value,
      show_technical_hints: $("#set-hints").checked,
      kaggle_kernel_slug: $("#set-kaggle-slug").value.trim(),
      poll_interval_seconds: Number($("#set-poll-sec").value || 20),
      max_network_retries: Number($("#set-max-retries").value || 10),
      time_margin_pct: Number($("#set-time-margin").value || 10),
      kaggle_private_notebook: $("#set-kaggle-private").checked,
      kaggle_enable_gpu: $("#set-kaggle-gpu").checked,
      kaggle_enable_internet: $("#set-kaggle-internet").checked,
      auto_resume_from_checkpoint: $("#set-auto-resume").checked,
      clean_stop_on_limit: $("#set-clean-stop").checked,
      closed_provider: $("#set-closed-provider").value,
      closed_model_name: $("#set-closed-model").value.trim(),
      closed_base_url: $("#set-closed-url").value.trim(),
      memory_top_k: Number($("#set-mem-topk").value || 3),
      memory_max_entries: Number($("#set-mem-max").value || 12),
      memory_keep_recent: Number($("#set-mem-keep").value || 6),
      memory_auto_summarize: $("#set-mem-auto").checked,
      reject_sensitive_by_default: $("#set-reject-pii").checked,
      require_cloud_consent: $("#set-req-consent").checked,
      keep_datasets_private: $("#set-private-data").checked,
      default_test_percent: Number($("#set-def-test-pct").value || 15),
      eval_pass_threshold_pct: Number($("#set-eval-thresh").value || 40),
      eval_min_gain_pct: Number($("#set-eval-gain").value || 1.0),
      developer_mode_enabled: $("#set-dev-mode").checked,
      default_duration_preset: $("#set-def-duration").value,
      default_seed: Number($("#set-def-seed").value || 42),
      training_defaults: {
        model_name: $("#set-def-model").value,
        max_seq_length: Number($("#set-def-seq").value || 1024),
        lora_r: Number($("#set-def-lora-r").value || 16),
        lora_alpha: Number($("#set-def-lora-alpha").value || 16),
        learning_rate: Number($("#set-def-lr").value || 0.0002),
        batch_size: Number($("#set-def-batch").value || 2),
        gradient_accumulation_steps: Number($("#set-def-grad-acc").value || 2),
        checkpoint_every_steps: Number($("#set-def-ckpt").value || 10),
        max_chunk_chars: Number($("#set-def-chunk").value || 700),
        overlap_lines: Number($("#set-def-overlap").value || 1),
        system_prompt: $("#set-def-sys-prompt").value,
        custom_script_path: $("#set-def-custom-script").value.trim(),
      },
    };
  }

  $("#set-closed-provider").addEventListener("change", (e) => {
    const baseUrl = PROVIDER_URLS[e.target.value];
    if (baseUrl !== undefined && baseUrl !== "") {
      $("#set-closed-url").value = baseUrl;
    }
  });

  $("#set-theme").addEventListener("change", (e) => applyTheme(e.target.value, true));
  $("#set-density").addEventListener("change", (e) => applyDensity(e.target.value, true));

  $("#btn-set-save-creds").addEventListener("click", () => {
    saveCredentials(
      {
        kaggle_username: $("#set-kaggle-user").value,
        kaggle_api_token: $("#set-kaggle-token").value,
        kaggle_key: $("#set-kaggle-key").value,
        hf_token: $("#set-hf-token").value,
        hf_repo: $("#set-hf-repo").value,
        closed_api_key: $("#set-closed-key").value,
      },
      $("#set-creds-feedback")
    );
  });

  $("#btn-set-test-kaggle").addEventListener("click", () =>
    testEndpoint("/api/connections/test-kaggle", $("#btn-set-test-kaggle"), $("#set-creds-feedback"))
  );
  $("#btn-set-test-hf").addEventListener("click", () =>
    testEndpoint("/api/connections/test-hf", $("#btn-set-test-hf"), $("#set-creds-feedback"))
  );

  $("#btn-save-all-settings").addEventListener("click", async () => {
    const btn = $("#btn-save-all-settings");
    btn.disabled = true;
    try {
      const res = await fetch("/api/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(collectSettingsPayload()),
      });
      const data = await res.json();
      if (!data.ok) {
        showNotice($("#settings-feedback"), data.message, "err");
        return;
      }
      showNotice($("#settings-feedback"), data.message, "ok");
      await loadFullSettings();
      await loadDemoEvaluation();
      toast("Paramètres enregistrés");
    } finally {
      btn.disabled = false;
    }
  });

  $("#btn-set-reset").addEventListener("click", async () => {
    const res = await fetch("/api/settings/reset", { method: "POST" });
    const data = await res.json();
    showNotice($("#settings-feedback"), data.message, "ok");
    await loadFullSettings();
    toast("Paramètres réinitialisés");
  });

  // Durées & fichiers
  $$(".segment").forEach((seg) => {
    seg.addEventListener("click", () => {
      $$(".segment").forEach((s) => s.classList.remove("active"));
      seg.classList.add("active");
      state.duration = seg.dataset.duration;
      const mins = seg.dataset.mins;
      if (mins) {
        $("#in-custom-mins").value = mins;
        $("#in-est-mins").value = mins;
      }
      recalculateEstimate();
    });
  });

  $("#in-custom-mins").addEventListener("input", () => {
    $("#in-est-mins").value = $("#in-custom-mins").value;
    recalculateEstimate();
  });

  function renderFileChips() {
    const list = $("#file-list");
    list.innerHTML = "";
    state.files.forEach((f, idx) => {
      const li = document.createElement("li");
      li.className = "file-chip";
      const kb = Math.max(1, Math.round(f.size / 1024));
      li.innerHTML = `
        <span>${esc(f.name)} (${kb} Ko)</span>
        <button type="button" class="file-remove" aria-label="Retirer">✕</button>
      `;
      li.querySelector(".file-remove").addEventListener("click", () => {
        state.files.splice(idx, 1);
        renderFileChips();
      });
      list.appendChild(li);
    });
  }

  const dropzone = $("#dropzone");
  const fileInput = $("#in-files");
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    state.files.push(...Array.from(e.dataTransfer.files));
    renderFileChips();
  });
  fileInput.addEventListener("change", () => {
    state.files.push(...Array.from(fileInput.files));
    fileInput.value = "";
    renderFileChips();
  });

  async function submitPrepare(useDemo) {
    const form = new FormData();
    form.append("project_name", $("#in-proj-name").value);
    form.append("domain", $("#in-proj-domain").value);
    form.append("duration_preset", state.duration);
    form.append("duration_minutes", $("#in-custom-mins").value || "15");
    form.append("seed", $("#in-seed").value || "42");
    form.append("model_name", $("#in-model-name").value);
    form.append("max_seq_length", $("#in-max-seq").value);
    form.append("lora_r", $("#in-lora-r").value);
    form.append("lora_alpha", $("#in-lora-alpha").value || "16");
    form.append("learning_rate", $("#in-lr").value || "0.0002");
    form.append("batch_size", $("#in-batch-size").value);
    form.append("checkpoint_every_steps", $("#in-ckpt-every").value || "10");
    form.append("max_chunk_chars", $("#in-chunk-chars").value || "700");
    form.append("overlap_lines", $("#in-overlap").value || "1");
    form.append("system_prompt", $("#in-sys-prompt").value);
    form.append("custom_script_path", $("#in-custom-script").value);
    form.append("accepted_privacy", String(useDemo ? true : $("#chk-privacy").checked));
    form.append("allow_sensitive", String($("#chk-allow-sensitive").checked));
    form.append("use_demo", String(useDemo));
    if (useDemo) {
      $("#chk-privacy").checked = true;
    } else {
      state.files.forEach((f) => form.append("files", f));
    }

    const btn = useDemo ? $("#btn-demo-prepare") : $("#btn-prepare-project");
    btn.disabled = true;
    try {
      const res = await fetch("/api/projects/prepare", { method: "POST", body: form });
      const data = await res.json();
      if (!data.ok) {
        showNotice($("#docs-feedback"), data.message, "err");
        $("#docs-kpis").hidden = true;
        $("#docs-next").hidden = true;
        return;
      }

      state.qaItems = data.items;
      state.projectDir = data.project_dir;
      if (data.estimate) {
        $("#m-step").textContent = `0 / ~${data.estimate.estimated_steps}`;
        $("#m-remaining").textContent = `~${data.estimate.training_budget_minutes} min`;
      }
      showNotice(
        $("#docs-feedback"),
        `Projet « ${data.project.name} » prêt (${data.project.settings.model_name}, graine ${data.project.seed}).`,
        "ok"
      );
      $("#docs-kpis").hidden = false;
      $("#docs-kpis").innerHTML = `
        <div class="metric-box"><div class="metric-k">Documents</div><div class="metric-v">${data.stats.documents_count}</div></div>
        <div class="metric-box"><div class="metric-k">Lignes vides</div><div class="metric-v">-${data.stats.removed_empty_lines}</div></div>
        <div class="metric-box"><div class="metric-k">Doublons</div><div class="metric-v">-${data.stats.removed_duplicate_lines}</div></div>
        <div class="metric-box"><div class="metric-k">Questions</div><div class="metric-v">${data.stats.proposed_count}</div></div>
      `;
      $("#docs-next").hidden = false;
      renderQAList();
      toast(`${data.stats.proposed_count} questions proposées`);
    } finally {
      btn.disabled = false;
    }
  }

  $("#btn-prepare-project").addEventListener("click", () => submitPrepare(false));
  $("#btn-demo-prepare").addEventListener("click", () => submitPrepare(true));

  // Validation Q/R
  function updateQACounts() {
    const total = state.qaItems.length;
    const pending = state.qaItems.filter((i) => i.status === "pending").length;
    const approved = state.qaItems.filter((i) => i.status === "approved").length;
    const rejected = state.qaItems.filter((i) => i.status === "rejected").length;
    $("#cnt-all").textContent = total;
    $("#cnt-pending").textContent = pending;
    $("#cnt-approved").textContent = approved;
    $("#cnt-rejected").textContent = rejected;

    const navCount = $("#nav-qa-count");
    navCount.hidden = total === 0;
    navCount.textContent = total;
    const mobCount = $("#mob-qa-count");
    if (mobCount) {
      mobCount.hidden = total === 0;
      mobCount.textContent = total;
    }
  }

  function renderQAList() {
    updateQACounts();
    const container = $("#qa-list");
    const filtered = state.qaItems.filter((it) => state.qaFilter === "all" || it.status === state.qaFilter);
    if (!filtered.length) {
      container.innerHTML = `<div class="empty-card">Aucune question dans cette vue.</div>`;
      return;
    }

    container.innerHTML = "";
    filtered.forEach((item) => {
      const card = document.createElement("div");
      card.className = `qa-item is-${item.status}`;
      const badgeClass = item.status === "approved" ? "badge-ok" : (item.status === "rejected" ? "badge-err" : "");
      const badgeText = item.status === "approved" ? "Approuvée" : (item.status === "rejected" ? "Écartée" : "À relire");

      card.innerHTML = `
        <div class="qa-item-head">
          <div class="qa-item-meta">
            <strong>${esc(item.id)}</strong>
            <span>${esc(item.source || "document")}</span>
            <span class="badge ${badgeClass}">${badgeText}</span>
          </div>
          <div class="btn-bar btn-bar-inline" style="margin-top:0;">
            <button type="button" class="btn btn-outline btn-sm btn-approve">Approuver</button>
            <button type="button" class="btn btn-outline btn-sm btn-reject">Écarter</button>
          </div>
        </div>
        <input type="text" class="qa-q" value="${esc(item.question)}" />
        <textarea rows="2" class="qa-a">${esc(item.answer)}</textarea>
      `;
      card.querySelector(".qa-q").addEventListener("input", (e) => { item.question = e.target.value; });
      card.querySelector(".qa-a").addEventListener("input", (e) => { item.answer = e.target.value; });
      card.querySelector(".btn-approve").addEventListener("click", () => {
        item.status = "approved";
        renderQAList();
      });
      card.querySelector(".btn-reject").addEventListener("click", () => {
        item.status = "rejected";
        renderQAList();
      });
      container.appendChild(card);
    });
  }

  $$("#qa-filters .filter-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$("#qa-filters .filter-tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.qaFilter = btn.dataset.filter;
      renderQAList();
    });
  });

  $("#btn-approve-all").addEventListener("click", () => {
    state.qaItems.forEach((it) => { it.status = "approved"; });
    renderQAList();
    toast("Toutes les questions approuvées");
  });

  $("#btn-toggle-add").addEventListener("click", () => {
    $("#add-qa-box").hidden = !$("#add-qa-box").hidden;
  });

  $("#btn-add-qa").addEventListener("click", () => {
    const q = $("#in-manual-q").value.trim();
    const a = $("#in-manual-a").value.trim();
    const s = $("#in-manual-src").value.trim() || "ajout_manuel";
    if (!q || !a) {
      toast("Renseignez la question et la réponse");
      return;
    }
    state.qaItems.unshift({
      id: `qa-${String(state.qaItems.length + 1).padStart(4, "0")}`,
      question: q,
      answer: a,
      source: s,
      status: "approved",
    });
    $("#in-manual-q").value = "";
    $("#in-manual-a").value = "";
    $("#add-qa-box").hidden = true;
    renderQAList();
    toast("Question ajoutée");
  });

  function updateSplitVisual(testPct) {
    const t = Number(testPct);
    const trainPct = 100 - t;
    $("#bar-train").style.width = `${trainPct}%`;
    $("#bar-test").style.width = `${t}%`;
    $("#lbl-train-pct").textContent = `${trainPct} % Apprentissage`;
    $("#lbl-test-pct").textContent = `${t} % Test réservé`;
  }

  $("#in-test-pct").addEventListener("input", (e) => updateSplitVisual(e.target.value));

  $("#btn-build-split").addEventListener("click", async () => {
    const res = await fetch("/api/qa/split", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        items: state.qaItems,
        test_percent: Number($("#in-test-pct").value),
        seed: Number($("#in-seed").value || 42),
        project_dir: state.projectDir,
        system_prompt: $("#in-sys-prompt").value,
      }),
    });
    const data = await res.json();
    if (!data.ok) {
      showNotice($("#split-feedback"), data.message, "err");
      return;
    }
    const extra = data.meets_recette_50
      ? "Critère recette ≥ 50 questions atteint."
      : `Visez ≥ 50 questions relues pour la recette finale (${data.test_count} actuellement).`;
    showNotice(
      $("#split-feedback"),
      `Prêt (graine ${data.seed}) : ${data.train_count} pour l’entraînement (${data.train_file}), ${data.test_count} pour le test (${data.test_file}). ${extra}`,
      "ok"
    );
  });

  // Estimation durée / étapes (F5)
  async function recalculateEstimate() {
    const mins = Number($("#in-est-mins").value || 15);
    const sps = Number($("#in-est-sps").value || 4.5);
    const res = await fetch("/api/training/estimate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ duration_minutes: mins, seconds_per_step: sps }),
    });
    const data = await res.json();
    if (data.ok) {
      const est = data.estimate;
      $("#m-step").textContent = `0 / ~${est.estimated_steps}`;
      $("#m-remaining").textContent = `~${est.training_budget_minutes} min`;
      $("#in-ckpt-every").value = est.recommended_checkpoint_every;
    }
  }

  $("#btn-recalc-est").addEventListener("click", async () => {
    await recalculateEstimate();
    toast("Estimation mise à jour");
  });

  // Kaggle & Suivi Hugging Face
  $("#btn-kaggle-launch").addEventListener("click", async () => {
    const btn = $("#btn-kaggle-launch");
    btn.disabled = true;
    try {
      const res = await fetch("/api/kaggle/launch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ project_dir: state.projectDir || "" }),
      });
      const data = await res.json();
      if (data.kernel_ref) state.kernelRef = data.kernel_ref;
      showNotice($("#kaggle-feedback"), data.message, data.ok ? "ok" : "warn");
    } finally {
      btn.disabled = false;
    }
  });

  $("#btn-kaggle-status").addEventListener("click", async () => {
    const res = await fetch(`/api/kaggle/status?kernel_ref=${encodeURIComponent(state.kernelRef)}`);
    const data = await res.json();
    showNotice($("#kaggle-feedback"), data.ok ? `Statut (${data.kernel_ref}) : ${data.status}` : data.message, data.ok ? "ok" : "err");
  });

  $("#btn-hf-sync").addEventListener("click", async () => {
    const res = await fetch("/api/hf/progress");
    const data = await res.json();
    if (!data.ok) {
      showNotice($("#kaggle-feedback"), data.message, "warn");
      return;
    }
    if (data.progress) {
      const p = data.progress;
      $("#m-step").textContent = `${p.step} / ${p.estimated_total_steps}`;
      $("#m-loss").textContent = p.loss != null ? String(p.loss) : "—";
      $("#m-elapsed").textContent = formatDurationSeconds(p.elapsed_seconds);
      $("#m-remaining").textContent = formatDurationSeconds(p.remaining_seconds);
      const pct = p.estimated_total_steps > 0
        ? Math.min(100, Math.round((p.step / p.estimated_total_steps) * 100))
        : 0;
      $("#train-progress-pct").textContent = `${pct} %`;
      $("#train-progress-bar").style.width = `${pct}%`;
    }
    const ckpts = data.checkpoints?.length ? `Points de contrôle : ${data.checkpoints.join(", ")}` : "Aucun point de contrôle distant pour l'instant.";
    showNotice($("#kaggle-feedback"), ckpts, "ok");
  });

  $("#btn-kaggle-download").addEventListener("click", async () => {
    const res = await fetch("/api/kaggle/download", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kernel_ref: state.kernelRef }),
    });
    const data = await res.json();
    showNotice($("#kaggle-feedback"), data.message, data.ok ? "ok" : "err");
    if (data.ok) {
      await loadDemoEvaluation();
    }
  });

  // Évaluation avant/après (F10)
  async function loadDemoEvaluation() {
    const thresholdPct = state.appSettings?.eval_pass_threshold_pct ?? 40;
    const minGain = state.appSettings?.eval_min_gain_pct ?? 1.0;
    const res = await fetch(`/api/evaluation/demo?pass_threshold=${thresholdPct / 100.0}&min_gain_pct=${minGain}`);
    const r = await res.json();
    const tone = r.verdict === "amelioration" ? "ok" : (r.verdict === "degradation" ? "err" : "warn");
    const cards = r.examples.map((ex) => `
      <div class="eval-card">
        <div class="qa-item-head" style="margin-bottom:0;">
          <strong>${esc(ex.question)}</strong>
          <span class="badge ${ex.delta > 0 ? "badge-ok" : "badge-err"}">${ex.before_score} % → ${ex.after_score} % (${ex.delta >= 0 ? "+" : ""}${ex.delta} pts)</span>
        </div>
        <div class="eval-cols">
          <div class="eval-col">
            <div class="eval-col-tag">Avant</div>
            <div>${esc(ex.before_answer)}</div>
          </div>
          <div class="eval-col after">
            <div class="eval-col-tag">Après</div>
            <div>${esc(ex.after_answer)}</div>
          </div>
        </div>
      </div>
    `).join("");

    $("#eval-container").innerHTML = `
      <div class="notice ${tone}" style="margin-top:0;">${esc(r.headline)}</div>
      <div class="metrics-row">
        <div class="metric-box"><div class="metric-k">Score avant</div><div class="metric-v">${r.before_score_pct} %</div></div>
        <div class="metric-box"><div class="metric-k">Score après</div><div class="metric-v">${r.after_score_pct} %</div></div>
        <div class="metric-box"><div class="metric-k">Écart</div><div class="metric-v">${r.delta_pct >= 0 ? "+" : ""}${r.delta_pct} pts</div></div>
        <div class="metric-box"><div class="metric-k">Réussite</div><div class="metric-v">${r.after_pass_rate_pct} %</div></div>
      </div>
      <div class="eval-list">${cards}</div>
    `;
  }

  $("#btn-load-eval").addEventListener("click", loadDemoEvaluation);

  // Mode Mémoire (memory.md) & Assistant (F12, F13, F15)
  async function loadMemory() {
    const res = await fetch("/api/memory");
    const data = await res.json();
    $("#lbl-mem-count").textContent = `${data.validated_count}/${data.total}`;

    const summaryBox = $("#memory-summary-box");
    if (data.summary) {
      summaryBox.hidden = false;
      summaryBox.textContent = `Résumé consolidé : ${data.summary}`;
    } else {
      summaryBox.hidden = true;
    }

    const list = $("#memory-list");
    if (!data.entries.length) {
      list.innerHTML = `<div class="empty-card">Aucune entrée dans memory.md pour l'instant. Utilisez « Corriger dans memory.md » dans le chat.</div>`;
      return;
    }

    list.innerHTML = "";
    data.entries.slice().reverse().forEach((entry) => {
      const card = document.createElement("div");
      const cls = entry.status === "validée" ? "is-approved" : (entry.status === "rejetée" ? "is-rejected" : "is-pending");
      const badgeCls = entry.status === "validée" ? "badge-ok" : (entry.status === "rejetée" ? "badge-err" : "");
      card.className = `qa-item ${cls}`;
      card.innerHTML = `
        <div class="qa-item-head">
          <div class="qa-item-meta">
            <strong>${esc(entry.entry_id)}</strong>
            <span>${esc(entry.date)} • ${esc(entry.source)}</span>
            <span class="badge ${badgeCls}">${esc(entry.status)}</span>
          </div>
          <div class="btn-bar btn-bar-inline" style="margin-top:0;">
            <button type="button" class="btn btn-outline btn-sm btn-mem-ok">Valider</button>
            <button type="button" class="btn btn-outline btn-sm btn-mem-no">Rejeter</button>
          </div>
        </div>
        <div class="muted" style="margin-bottom:4px;"><strong>Question :</strong> ${esc(entry.question)}</div>
        <div><strong>Correction :</strong> ${esc(entry.correction)}</div>
      `;
      card.querySelector(".btn-mem-ok").addEventListener("click", async () => {
        await fetch(`/api/memory/${entry.entry_id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ status: "validée" }),
        });
        loadMemory();
        toast("Entrée validée dans memory.md");
      });
      card.querySelector(".btn-mem-no").addEventListener("click", async () => {
        await fetch(`/api/memory/${entry.entry_id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ status: "rejetée" }),
        });
        loadMemory();
      });
      list.appendChild(card);
    });
  }

  $("#btn-toggle-memory").addEventListener("click", () => {
    const panel = $("#memory-panel");
    panel.hidden = !panel.hidden;
    if (!panel.hidden) loadMemory();
  });

  $("#btn-summarize-memory").addEventListener("click", async () => {
    const res = await fetch("/api/memory/summarize", { method: "POST" });
    const data = await res.json();
    loadMemory();
    toast(data.compacted ? `Mémoire résumée (${data.archived_count} entrées archivées)` : "Fichier encore court, aucun résumé nécessaire");
  });

  $$("#chat-mode-tabs .filter-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$("#chat-mode-tabs .filter-tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.chatMode = btn.dataset.mode;
      toast(state.chatMode === "memory" ? "Mode Mémoire activé" : "Mode Entraînement activé");
    });
  });

  async function sendChat(text) {
    const msg = text.trim();
    if (!msg) return;
    const empty = $("#chat-empty");
    if (empty) empty.hidden = true;

    const box = $("#chat-messages");
    const uEl = document.createElement("div");
    uEl.className = "bubble bubble-user";
    uEl.textContent = msg;
    box.appendChild(uEl);
    $("#in-chat").value = "";

    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: msg, mode: state.chatMode, items: state.qaItems }),
    });
    const data = await res.json();

    const bEl = document.createElement("div");
    bEl.className = "bubble bubble-bot";
    bEl.innerHTML = `
      <div>${esc(data.reply)}</div>
      <div class="bubble-src">
        <span>${data.source ? `Source : ${esc(data.source)}` : "Réponse locale"}</span>
        <button type="button" class="correct-link">Corriger dans memory.md</button>
      </div>
    `;
    bEl.querySelector(".correct-link").addEventListener("click", () => {
      state.pendingCorrection = { question: msg, wrongAnswer: data.reply };
      $("#in-corr-text").value = "";
      $("#correction-drawer").hidden = false;
      $("#in-corr-text").focus();
    });
    box.appendChild(bEl);
    box.scrollTop = box.scrollHeight;
  }

  $("#btn-save-corr").addEventListener("click", async () => {
    if (!state.pendingCorrection) return;
    const correction = $("#in-corr-text").value.trim();
    if (!correction) {
      toast("Écrivez la correction avant d'enregistrer");
      return;
    }
    await fetch("/api/memory", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: state.pendingCorrection.question,
        wrong_answer: state.pendingCorrection.wrongAnswer,
        correction,
        source: $("#in-corr-src").value.trim() || "correction_utilisateur",
        auto_validate: true,
      }),
    });
    $("#correction-drawer").hidden = true;
    state.pendingCorrection = null;
    loadMemory();
    toast("Correction validée dans memory.md — rejouez la question pour vérifier");
  });

  $("#btn-cancel-corr").addEventListener("click", () => {
    $("#correction-drawer").hidden = true;
    state.pendingCorrection = null;
  });

  $("#chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    sendChat($("#in-chat").value);
  });

  $$(".prompt-card").forEach((card) => {
    card.addEventListener("click", () => sendChat(card.dataset.prompt));
  });

  loadFullSettings();
  loadDemoEvaluation();
  loadMemory();
  recalculateEstimate();

  fetch("/api/auth/status")
    .then((r) => r.json())
    .then((auth) => {
      const btnLogout = $("#btn-logout");
      if (btnLogout && auth.enabled) {
        btnLogout.hidden = false;
        btnLogout.addEventListener("click", async () => {
          await fetch("/api/auth/logout", { method: "POST" });
          window.location.reload();
        });
      }
    })
    .catch(() => {});
})();
