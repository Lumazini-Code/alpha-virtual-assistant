// Alpha AI (AVA) — Code Mode worker (Node)
// Copyright (C) 2026  Felipe lumazini
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Protocolo (linhas JSON):
//   stdin  (1ª linha): {code, catalog, limits}
//   stdout: {type:"tool_call", id, name, input}
//   stdin : {type:"tool_result", id, result|error}
//   stdout: {type:"final", output, toolCalls, logs} | {type:"error", error}
//
// O worker NÃO expõe require/process/fs/network ao código do modelo. O `vm`
// é isolamento de contexto (o container é a fronteira de segurança real).

"use strict";

const vm = require("vm");
const readline = require("readline");

let catalog = [];
let maxCalls = Infinity;
let timeoutMs = 30_000;
let callSeq = 0;
let callCount = 0;
const pending = new Map();
const callMeta = new Map();
const callLog = [];
const logs = [];
let running = false;

function send(message) {
  process.stdout.write(JSON.stringify(message) + "\n");
}

function format(value) {
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value);
  } catch (_error) {
    return String(value);
  }
}

function makeTools(path) {
  const target = function () {};
  return new Proxy(target, {
    get(_target, property) {
      if (typeof property !== "string") return undefined;
      return makeTools(path ? `${path}.${property}` : property);
    },
    apply(_target, _thisArg, args) {
      const input = args.length > 0 && args[0] !== undefined ? args[0] : {};
      return callTool(path, input);
    },
  });
}

function callTool(name, input) {
  if (!name) return Promise.reject(new Error("tool path is empty"));
  if (callCount >= maxCalls) {
    return Promise.reject(new Error(`tool call limit exceeded (${maxCalls})`));
  }
  callCount += 1;
  const id = ++callSeq;
  const entry = { id, name, input, status: "running" };
  callLog.push(entry);
  callMeta.set(id, entry);
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    send({ type: "tool_call", id, name, input });
  });
}

function resolveToolResult(message) {
  const waiter = pending.get(message.id);
  const meta = callMeta.get(message.id);
  if (!waiter) return;
  pending.delete(message.id);
  if (meta) {
    meta.status = message.error ? "error" : "completed";
    if (message.error) meta.error = String(message.error);
    else meta.result = message.result;
  }
  if (message.error) waiter.reject(new Error(String(message.error)));
  else waiter.resolve(message.result);
}

function searchTerms(query) {
  return String(query || "")
    .toLowerCase()
    .split(/[^a-z0-9_]+/)
    .filter((term) => term.length > 1);
}

// IDF sobre o catálogo da rodada: um termo que aparece em 60 de 80 entradas
// ("dataset", "get", "list") não pode valer o mesmo que um que aparece em 3
// ("kaggle", "screenshot"). Sem isso o desempate caía na ordem alfabética e
// search("baixar um dataset do kaggle") não achava kaggle__download_dataset.
function searchIdf(terms) {
  const idf = new Map();
  for (const term of terms) {
    let df = 0;
    for (const entry of catalog) {
      const haystack = `${entry.name} ${entry.display} ${entry.description}`.toLowerCase();
      if (haystack.includes(term)) df += 1;
    }
    idf.set(term, Math.log((catalog.length + 1) / (df + 1)) + 1);
  }
  return idf;
}

function search(query) {
  const terms = searchTerms(query);
  if (terms.length === 0) return [];
  const idf = searchIdf(terms);
  const scored = catalog
    .map((entry) => {
      const name = `${entry.name} ${entry.display}`.toLowerCase();
      const description = String(entry.description || "").toLowerCase();
      let score = 0;
      for (const term of terms) {
        const weight = idf.get(term) || 1;
        // Nome/display valem mais que a descrição: a tool se chama
        // download_dataset, não "baixa um dataset".
        if (name.includes(term)) score += weight * 2;
        else if (description.includes(term)) score += weight;
      }
      return { entry, score };
    })
    .filter((item) => item.score > 0)
    .sort((left, right) => right.score - left.score || left.entry.name.localeCompare(right.entry.name))
    .slice(0, 12)
    .map((item) => ({
      path: item.entry.display,
      name: item.entry.name,
      signature: item.entry.signature,
      description: item.entry.description,
    }));
  return scored;
}

function makeConsole() {
  const record = (level) => (...args) => {
    logs.push(`${level}: ${args.map(format).join(" ")}`);
  };
  return { log: record("log"), info: record("info"), warn: record("warn"), error: record("error") };
}

async function run(message) {
  if (running) {
    send({ type: "error", error: "worker is already running a script" });
    return;
  }
  running = true;
  catalog = Array.isArray(message.catalog) ? message.catalog : [];
  const configuredCalls = Number(message.limits && message.limits.maxToolCalls);
  // 0/ausente = sem limite; valor positivo mantém o teto opcional.
  maxCalls = Number.isFinite(configuredCalls) && configuredCalls > 0 ? configuredCalls : Infinity;
  timeoutMs = Number(message.limits && message.limits.timeoutMs) || 30_000;
  // Estado zerado a cada execução: o processo é reutilizado entre chamadas de
  // `execute`, então nada do script anterior pode vazar para o próximo.
  callSeq = 0;
  callCount = 0;
  pending.clear();
  callMeta.clear();
  callLog.length = 0;
  logs.length = 0;

  const context = vm.createContext({
    tools: makeTools(""),
    search,
    console: makeConsole(),
    fetch: () => Promise.reject(new Error("network is disabled in Code Mode")),
    setTimeout: undefined,
    setInterval: undefined,
    clearTimeout: undefined,
    clearInterval: undefined,
  });

  const source = `(async () => {\n${String(message.code || "")}\n})()`;
  try {
    const script = new vm.Script(source, { filename: "codemode.js" });
    const value = await script.runInContext(context, { timeout: timeoutMs });
    const output = await value;
    send({
      type: "final",
      output: output === undefined ? "undefined" : format(output),
      toolCalls: callLog,
      logs,
    });
  } catch (error) {
    send({
      type: "error",
      error: String(error && error.stack ? error.stack : error),
      toolCalls: callLog,
      logs,
    });
  }
  running = false;
  // O processo NÃO morre aqui: o runtime o reutiliza na próxima chamada de
  // `execute` (economiza o spawn do Node, ~100 ms por chamada). O runtime
  // encerra o processo quando o pool é descartado ou no shutdown.
}

const reader = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
reader.on("line", (line) => {
  let message;
  try {
    message = JSON.parse(line);
  } catch (error) {
    send({ type: "error", error: `invalid protocol message: ${error}` });
    process.exit(1);
    return;
  }
  if (message.type === "tool_result") {
    resolveToolResult(message);
    return;
  }
  // Qualquer outra mensagem é um pedido de execução (o runtime reutiliza o
  // processo: a 1ª linha e as seguintes têm o mesmo formato {code, catalog,
  // limits}). `running` impede duas execuções concorrentes no mesmo worker.
  run(message);
});

process.on("uncaughtException", (error) => {
  send({ type: "error", error: String(error && error.stack ? error.stack : error) });
  process.exit(1);
});
process.on("unhandledRejection", (error) => {
  send({ type: "error", error: String(error && error.stack ? error.stack : error) });
  process.exit(1);
});
