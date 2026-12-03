const $ = (id) => document.getElementById(id);
let latestSQL = "";
let schemaRequest = 0;
let queryRunning = false;
let databaseReady = false;
let lastDatabase = null;

function resetResults(sqlMessage, resultMessage) {
  latestSQL = "";
  $("sql-output").textContent = sqlMessage;
  $("sql-output").classList.add("placeholder");
  $("copy-btn").disabled = true;
  $("copy-btn").textContent = "Copy SQL";
  $("result-table").replaceChildren();
  $("table-wrap").classList.add("hidden");
  $("empty-state").classList.remove("hidden");
  $("empty-message").textContent = resultMessage;
  $("runtime").textContent = "";
  $("row-count").textContent = "";
  $("query-context").textContent = "";
  $("truncated-note").textContent = "";
}

function displaySQL(text) {
  latestSQL = text;
  $("sql-output").textContent = text;
  $("sql-output").classList.remove("placeholder");
  $("copy-btn").disabled = !text;
}

async function loadSchema() {
  const requestNumber = ++schemaRequest;
  databaseReady = false;
  $("run-btn").disabled = true;
  $("schema-toggle").disabled = true;
  $("backend-status").textContent = "Connecting…";
  $("mode-notice").textContent = "Loading database information…";
  $("mode-notice").classList.remove("mock-notice");
  $("error-panel").classList.add("hidden");
  $("suggestions").replaceChildren();
  $("query-status").textContent = "";
  resetResults("Your generated SQL will appear here.", "Run a question to view matching rows.");
  const selected = $("database").value;
  const suffix = selected ? `?database=${encodeURIComponent(selected)}` : "";
  try {
    const response = await fetch(`/api/schema${suffix}`);
    const data = await response.json();
    if (requestNumber !== schemaRequest) return;
    if (!response.ok) throw new Error(data.error || "Could not load schema");
    $("database").replaceChildren();
    data.databases.forEach(name => {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name === "default" ? data.database : name;
      $("database").appendChild(option);
    });
    $("database").value = data.database_id;
    if (lastDatabase !== null && lastDatabase !== data.database_id) $("question").value = "";
    lastDatabase = data.database_id;
    $("db-name").textContent = `${data.database} · ${data.tables.length} tables`;
    $("schema-text").textContent = data.schema;
    $("backend-status").textContent = "Database connected";
    $("mode-notice").textContent = data.mode === "mock"
      ? "Mock mode: interface and database test only. No model prediction."
      : "The first query may take longer while the model loads.";
    $("mode-notice").classList.toggle("mock-notice", data.mode === "mock");
    const label = document.createElement("span");
    label.textContent = "Examples";
    $("suggestions").appendChild(label);
    data.examples.forEach(example => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = example;
      button.addEventListener("click", () => useExample(example));
      $("suggestions").appendChild(button);
    });
    databaseReady = true;
  } catch (error) {
    if (requestNumber !== schemaRequest) return;
    $("db-name").textContent = "Database unavailable";
    $("backend-status").textContent = "Connection unavailable";
    $("schema-text").textContent = error.message;
    $("mode-notice").textContent = error.message;
  } finally {
    if (requestNumber === schemaRequest) {
      $("database").disabled = queryRunning;
      $("run-btn").disabled = !databaseReady || queryRunning;
      $("schema-toggle").disabled = !databaseReady;
    }
  }
}

function toggleSchema() {
  const hidden = $("schema-panel").classList.toggle("hidden");
  $("schema-toggle").setAttribute("aria-expanded", String(!hidden));
  $("schema-toggle").textContent = hidden ? "View schema" : "Hide schema";
}

function useExample(text) {
  if (queryRunning) return;
  $("question").value = text;
  $("question").focus();
}

async function runQuery() {
  if (queryRunning || !databaseReady) return;
  const question = $("question").value.trim();
  if (!question) {
    showError("Please enter a question first.");
    $("question").focus();
    return;
  }
  queryRunning = true;
  const button = $("run-btn");
  button.disabled = true;
  $("database").disabled = true;
  $("model").disabled = true;
  $("schema-mode").disabled = true;
  $("question").readOnly = true;
  $("suggestions").querySelectorAll("button").forEach(item => { item.disabled = true; });
  button.querySelector("span").textContent = "Running…";
  $("error-panel").classList.add("hidden");
  $("results").setAttribute("aria-busy", "true");
  $("query-status").textContent = "Generating SQL and running the query…";
  resetResults("Generating SQL…", "Waiting for query results…");
  try {
    const response = await fetch("/api/query", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        question,
        database: $("database").value,
        model: $("model").value,
        schema_mode: $("schema-mode").value
      })
    });
    const data = await response.json();
    if (!response.ok) {
      const generated = data.sql || data.generated_text;
      if (generated) displaySQL(generated);
      throw new Error(data.error || "Query failed.");
    }
    displaySQL(data.sql);
    $("runtime").textContent = `${data.elapsed_seconds}s${data.mode === "mock" ? " · Mock mode" : ""}`;
    const modelName = data.mode === "mock" ? "Mock demo (no model inference)"
      : data.model === "lora" ? "Qwen 3B + LoRA" : "Original Qwen 3B";
    const schemaName = data.schema_mode === "full" ? "Full schema" : "BM25 schema";
    const fallback = data.fallback_full_schema ? " · No BM25 matches; full schema used" : "";
    $("query-context").textContent = `${modelName} · ${schemaName} · Tables supplied: ${data.selected_tables.join(", ")}${fallback}`;
    $("row-count").textContent = `${data.row_count} ${data.row_count === 1 ? "row" : "rows"} displayed`;
    renderTable(data.columns, data.rows);
    $("empty-state").classList.add("hidden");
    $("table-wrap").classList.remove("hidden");
    const notes = [];
    if (data.truncated) notes.push(`Showing the first ${data.max_rows} rows; the result was truncated.`);
    if (data.hit_output_limit) notes.push("The model reached its output limit; the SQL may be incomplete.");
    $("truncated-note").textContent = notes.join(" ");
    $("query-status").textContent = "Query completed.";
  } catch (error) {
    if (!latestSQL) resetResults("No SQL was returned.", "The query could not be completed.");
    $("empty-message").textContent = "The query could not be completed. See the error above.";
    $("query-status").textContent = "Query failed.";
    showError(error.message);
  } finally {
    queryRunning = false;
    $("results").setAttribute("aria-busy", "false");
    button.disabled = !databaseReady;
    $("database").disabled = false;
    $("model").disabled = false;
    $("schema-mode").disabled = false;
    $("question").readOnly = false;
    $("suggestions").querySelectorAll("button").forEach(item => { item.disabled = false; });
    button.querySelector("span").textContent = "Run query";
  }
}

function renderTable(columns, rows) {
  const table = $("result-table");
  table.replaceChildren();
  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  columns.forEach(column => {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = column;
    headRow.appendChild(th);
  });
  thead.appendChild(headRow);
  table.appendChild(thead);
  const tbody = document.createElement("tbody");
  rows.forEach(row => {
    const tr = document.createElement("tr");
    row.forEach(value => {
      const td = document.createElement("td");
      td.textContent = value === null ? "NULL" : String(value);
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  if (!rows.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = Math.max(columns.length, 1);
    td.textContent = "Query executed. No rows returned.";
    tr.appendChild(td);
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
}

function showError(message, heading = "Query could not be completed") {
  const panel = $("error-panel");
  panel.replaceChildren();
  const strong = document.createElement("strong");
  strong.textContent = heading;
  const detail = document.createElement("div");
  detail.textContent = message;
  panel.append(strong, detail);
  panel.classList.remove("hidden");
}

async function copySQL() {
  if (!latestSQL) return;
  const copiedSQL = latestSQL;
  try {
    await navigator.clipboard.writeText(copiedSQL);
    if (latestSQL !== copiedSQL) return;
    $("copy-btn").textContent = "Copied";
    setTimeout(() => { $("copy-btn").textContent = "Copy SQL"; }, 1500);
  } catch {
    showError("Clipboard access was blocked by your browser. Select the SQL text to copy it.", "Could not copy SQL");
  }
}

$("question").addEventListener("keydown", event => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    runQuery();
  }
});
loadSchema();
