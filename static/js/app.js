(() => {
  const $ = (id) => document.getElementById(id);

  const messageEl = $("message");
  const charCount = $("charCount");
  const wordCount = $("wordCount");
  const btnPredict = $("btnPredict");
  const btnClear = $("btnClear");
  const emptyState = $("emptyState");
  const resultBody = $("resultBody");
  const errorBox = $("errorBox");
  const verdict = $("verdict");
  const verdictBadge = $("verdictBadge");
  const verdictLabel = $("verdictLabel");
  const verdictSub = $("verdictSub");
  const spamPct = $("spamPct");
  const hamPct = $("hamPct");
  const spamBar = $("spamBar");
  const hamBar = $("hamBar");
  const cleanedText = $("cleanedText");
  const btnLabel = btnPredict.querySelector(".btn-label");
  const btnSpinner = btnPredict.querySelector(".btn-spinner");

  function updateCounts() {
    const text = messageEl.value;
    charCount.textContent = String(text.length);
    wordCount.textContent = String(text.trim() ? text.trim().split(/\s+/).length : 0);
  }

  function setLoading(on) {
    btnPredict.disabled = on;
    btnLabel.hidden = on;
    btnSpinner.hidden = !on;
  }

  function showError(msg) {
    errorBox.hidden = false;
    errorBox.textContent = msg;
    emptyState.hidden = true;
    resultBody.hidden = true;
  }

  function clearError() {
    errorBox.hidden = true;
    errorBox.textContent = "";
  }

  function renderResult(data) {
    clearError();
    emptyState.hidden = true;
    resultBody.hidden = false;

    const isSpam = data.is_spam;
    verdict.classList.toggle("is-spam", isSpam);
    verdict.classList.toggle("is-ham", !isSpam);
    verdictBadge.textContent = isSpam ? "SPAM" : "HAM";
    verdictLabel.textContent = isSpam ? "Looks like spam" : "Looks legitimate";
    verdictSub.textContent = `Model confidence ${data.confidence_pct.toFixed(1)}% · threshold 0.5`;

    const s = Math.round(data.probability_spam * 1000) / 10;
    const h = Math.round(data.probability_ham * 1000) / 10;
    spamPct.textContent = `${s}%`;
    hamPct.textContent = `${h}%`;
    spamBar.style.width = `${Math.min(100, Math.max(0, s))}%`;
    hamBar.style.width = `${Math.min(100, Math.max(0, h))}%`;

    $("statConf").textContent = `${data.confidence_pct.toFixed(1)}%`;
    $("statModel").textContent = data.model_name;
    $("statChars").textContent = String(data.char_count);
    $("statWords").textContent = String(data.word_count);
    cleanedText.textContent = data.cleaned_message || "(empty after cleaning)";
  }

  async function classify() {
    const message = messageEl.value.trim();
    if (!message) {
      showError("Please enter a message to classify.");
      return;
    }
    clearError();
    setLoading(true);
    try {
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || `Request failed (${res.status})`);
      }
      renderResult(data);
    } catch (err) {
      showError(err.message || "Something went wrong.");
    } finally {
      setLoading(false);
    }
  }

  async function loadExamples() {
    try {
      const res = await fetch("/examples");
      if (!res.ok) return;
      const data = await res.json();
      fillExamples("spamExamples", data.spam || []);
      fillExamples("hamExamples", data.ham || []);
    } catch {
      /* optional */
    }
  }

  function fillExamples(containerId, items) {
    const root = $(containerId);
    root.innerHTML = "";
    items.forEach((text) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "example-btn";
      btn.textContent = text.length > 90 ? `${text.slice(0, 87)}…` : text;
      btn.title = text;
      btn.addEventListener("click", () => {
        messageEl.value = text;
        updateCounts();
        messageEl.focus();
        classify();
      });
      root.appendChild(btn);
    });
  }

  messageEl.addEventListener("input", updateCounts);
  btnPredict.addEventListener("click", classify);
  btnClear.addEventListener("click", () => {
    messageEl.value = "";
    updateCounts();
    clearError();
    resultBody.hidden = true;
    emptyState.hidden = false;
    messageEl.focus();
  });
  messageEl.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      classify();
    }
  });

  updateCounts();
  loadExamples();
})();
