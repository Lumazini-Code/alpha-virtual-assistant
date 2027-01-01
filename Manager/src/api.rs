// Alpha AI (AVA) — Servidor REST exposto em localhost:9001
// Copyright (C) 2026  Felipe lumazini
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU Affero General Public License as
// published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.
//! Servidor REST exposto em localhost:9001.
//!
//! Endpoints:
//!   GET  /status          -> status atual do docker
//!   GET  /providers       -> catálogo models.dev (OpenAI-compatible, sem Zen)
//!   GET/PUT /providers/config -> provedor ativo em Modules/.env (loopback)
//!   POST /docker/start    -> inicia o ambiente docker
//!   POST /docker/stop     -> encerra o ambiente docker
//!   POST /browser/start   -> abre o Chrome NORMAL do usuário (perfil
//!                            padrão, SEM modo depuração) apenas se ele
//!                            não estiver aberto — o @playwright/mcp
//!                            conecta via extensão. Processo do host,
//!                            detached: sobrevive ao tray; só
//!                            /browser/stop encerra a instância do tray.
//!   POST /browser/stop    -> encerra o Chrome aberto pelo tray (controle
//!                            manual; o Chrome do usuário não é tocado)
//!   GET  /browser/status  -> Chrome aberto no host? + pid rastreado
//!   POST /transcript/start -> inicia o transcript de voz no host (mic +
//!                            ASR + ingest no orchestrator). Também é
//!                            AUTO-iniciado quando o container carrega.
//!   POST /transcript/stop  -> encerra o transcript de voz
//!   GET  /transcript/status -> estado do transcript + liveness por pid
//!
//! ── MCP manager EMBUTIDO ──────────────────────────────────────────────────
//! O mcp_manager (antigo binário standalone :4008) é agora um serviço interno
//! (crate::mcp_server): suas rotas (/health, /servers, /skills, /tools, ...)
//! são MERGED no MESMO listener :9001 abaixo. O auth middleware do mcp fica
//! no router dele (as rotas próprias do tray continuam sem auth). Consumidores:
//!   - orchestrator.py (MCP_MANAGER_URL → http://127.9.12.22:9001)
//!   - install.sh (registro de servers MCP via :9001)
//!   - GET /mcp/status (tray): reporta "embutido" — o /mcp/start do
//!     install.sh vira no-op idempotente.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use crate::process_manager;
use crate::state::SharedState;
use crate::transcript;
use axum::{
    body::{to_bytes, Body},
    extract::{ConnectInfo, Query, Request, State},
    http::{
        header,
        header::{CACHE_CONTROL, CONTENT_TYPE},
        HeaderName, HeaderValue, StatusCode, Uri,
    },
    response::{IntoResponse, Json, Response},
    routing::{any, delete, get, post, put},
    Router,
};
use serde::{Deserialize, Serialize};

const API_PORT: u16 = 9001;

/// Host de bind da API/WebUI. Mesma resolução usada pelo serve(): env
/// (carregada de Modules/.env) → default 127.9.12.22 (loopback dedicado).
pub fn bind_host() -> String {
    std::env::var("AVA_BIND_HOST")
        .ok()
        .map(|h| h.trim().to_string())
        .filter(|h| !h.is_empty())
        .unwrap_or_else(|| "127.9.12.22".to_string())
}

/// URL que a janela nativa (`ava-web`) deve carregar. 0.0.0.0/:: não são
/// endereços de destino válidos para o WebView: normaliza para loopback.
pub fn base_url() -> String {
    let host = bind_host();
    let host = match host.as_str() {
        "0.0.0.0" | "::" | "[::]" => "127.0.0.1".to_string(),
        other => other.to_string(),
    };
    format!("http://{host}:{API_PORT}")
}

/// URL da API de memória (:3000) — planos, pessoas/vozes.
pub fn memory_url() -> String {
    std::env::var("AVA_MEMORY_URL")
        .ok()
        .map(|url| url.trim().trim_end_matches('/').to_string())
        .filter(|url| !url.is_empty())
        .unwrap_or_else(|| format!("http://{}:3000", bind_host()))
}

pub async fn serve(
    state: SharedState,
    ui_tx: tokio::sync::mpsc::UnboundedSender<crate::UiCommand>,
) -> anyhow::Result<()> {
    // ── Env: Modules/.env → processo ─────────────────────────────────────
    // Antes, o supervisor injetava env no binário mcp_manager filho; agora
    // o MCP é embutido — então o PRÓPRIO processo carrega o Modules/.env
    // no ambiente (uma vez, no boot, BEFORE o init do mcp_server). Isso
    // alimenta: auth middleware (AVA_INTERNAL_TOKEN), MEMORY_API_URL do
    // Config e o env herdado pelos servidores MCP stdio spawnados
    // (PLAYWRIGHT_MCP_EXTENSION_TOKEN etc.). Vars já presentes no processo
    // têm prioridade (o shell do usuário pode sobrescrever).
    load_env_file(&state.project_root.join("Modules").join(".env"));

    // ── MCP manager EMBUTIDO ────────────────────────────────────────────────
    // Boot do serviço interno (abre o registry SQLite, watchdog da memory).
    // Falha de init (banco corrompido, etc.) NÃO derruba a API do tray: as
    // rotas MCP ficam fora e o log registra — o tray continua gerenciando
    // docker/transcript. (Antes: o binário standalone morria e o tray
    // re-espawnava em 30s; o equivalente aqui é o restart do tray inteiro.)
    let mcp_state: Option<Arc<crate::mcp_server::AppState>> =
        match crate::mcp_server::init(&state.project_root).await {
            Ok(st) => {
                let mut mcp = state.mcp.lock().await;
                mcp.status = crate::state::McpStatus::Running;
                Some(st)
            }
            Err(e) => {
                tracing::error!(
                    "MCP manager embutido NÃO subiu (rotas MCP fora do ar): {e:#}"
                );
                let mut mcp = state.mcp.lock().await;
                mcp.status = crate::state::McpStatus::Crashed;
                None
            }
        };
    // Guarda o handle da runtime no estado: /mcp/stop e o stop do container
    // precisam dele para derrubar as sessões MCP (shutdown_all).
    if let Some(ref st) = mcp_state {
        let _ = state.mcp_server.set(st.clone());
    }
    let mcp_router = match mcp_state {
        Some(st) => crate::mcp_server::app(st),
        None => axum::Router::new(),
    };

    // Estado do preview de HTML (registro por sessão; arquivos lidos do disco).
    let preview_state = crate::preview::new_state();

    let app = Router::new()
        // ── WebUI local (janela ava-web) ───────────────────────────────────
        // Servida pela MESMA origem da API: sem CORS para /status,
        // /docker/*, etc. O front ainda fala com o orchestrator via
        // /orch/* (proxy abaixo), que injeta o token interno no servidor.
        .route("/", get(get_webui))
        .route("/index.html", get(get_webui))
        .route("/favicon.ico", get(get_favicon))
        .route("/assets/alpha-icon.svg", get(get_alpha_icon))
        // PWA: manifest, service worker e ícones instaláveis.
        .route("/manifest.webmanifest", get(get_manifest))
        .route("/sw.js", get(get_service_worker))
        .route("/assets/icon-192.png", get(get_icon_192))
        .route("/assets/icon-512.png", get(get_icon_512))
        .route("/stats", get(get_stats))
        .route("/graph/status", get(get_graph_status))
        .route("/graph/snapshot", get(get_graph_snapshot))
        .route("/graph/events", get(get_graph_events))
        .route("/graph/replay", get(get_graph_replay))
        .route("/assets/vis-network.min.js", get(get_vis_network))
        // Visualizador 3D do Preview de artefatos (vendorizado, sem CDN).
        .route("/assets/three.min.js", get(get_three))
        .route("/assets/three-OrbitControls.js", get(get_three))
        .route("/assets/three-GLTFLoader.js", get(get_three))
        .route("/assets/three-STLLoader.js", get(get_three))
        .route("/assets/three-OBJLoader.js", get(get_three))
        .route("/docker/logs", get(get_docker_logs))
        // Ferramentas de host p/ o alpha-mcp (leitura, busca e shell).
        // Rodam no processo do tray (host), exigem Bearer interno e são
        // chamadas via proxy /host/* do orchestrator.
        .route("/host/read", post(crate::host_tools::read_file))
        .route("/host/read_image", post(crate::host_tools::read_image))
        .route("/host/list", post(crate::host_tools::list_dir))
        .route("/host/glob", post(crate::host_tools::glob_files))
        .route("/host/grep", post(crate::host_tools::grep_files))
        .route("/host/write", post(crate::host_tools::write_file))
        .route("/host/edit", post(crate::host_tools::edit_file))
        .route("/host/shell", post(crate::host_tools::shell))
        .route("/host/shell/background", post(crate::host_tools::shell_background))
        .route("/host/shell/status", post(crate::host_tools::shell_status))
        .route("/host/shell/kill", post(crate::host_tools::shell_kill))
        .route("/host/shell/jobs", get(crate::host_tools::shell_jobs))
        // Preview de HTML gerado pelo modelo. O Manager lê o arquivo do host
        // (mesma validação de cwd dos MCPs) e serve HTML + assets irmãos.
        .route("/preview/register", post(crate::preview::register))
        .route(
            "/preview/{session}",
            get(crate::preview::list).delete(crate::preview::clear_session),
        )
        .route("/preview/{session}/{id}", get(crate::preview::get_document))
        .route("/preview/{session}/{id}/", get(crate::preview::get_document))
        .route(
            "/preview-stat/{session}/{id}",
            get(crate::preview::get_stat),
        )
        .route(
            "/preview/{session}/{id}/{*asset}",
            get(crate::preview::get_asset),
        )
        .route("/orch", any(proxy_orchestrator))
        .route("/orch/{*path}", any(proxy_orchestrator))
        .route("/memory", any(proxy_memory))
        .route("/memory/{*path}", any(proxy_memory))
        .route("/mcpapi", any(proxy_mcp))
        .route("/mcpapi/{*path}", any(proxy_mcp))
        .route("/status", get(get_status))
        .route("/providers", get(get_providers))
        .route(
            "/providers/config",
            get(get_providers_config).put(put_providers_config),
        )
        .route(
            "/providers/profiles",
            get(get_providers_profiles).delete(delete_providers_profiles),
        )
        .route(
            "/settings/system",
            get(get_system_settings).put(put_system_settings),
        )
        // ── Dispositivos móveis (loopback-only) ────────────────────────────
        .route("/devices", get(get_devices))
        .route("/devices/pair-code", post(post_pair_code))
        .route("/devices/shell-password", put(put_shell_password))
        .route("/devices/audit", get(get_devices_audit))
        .route("/devices/{id}", delete(delete_device))
        .route("/docker/start", post(post_docker_start))
        .route("/docker/stop", post(post_docker_stop))
        .route("/browser/start", post(post_browser_start))
        .route("/browser/stop", post(post_browser_stop))
        .route("/browser/status", get(get_browser_status))
        .route("/mcp/start", post(post_mcp_start))
        .route("/mcp/stop", post(post_mcp_stop))
        .route("/mcp/status", get(get_mcp_status))
        .route("/transcript/start", post(post_transcript_start))
        .route("/transcript/stop", post(post_transcript_stop))
        .route("/transcript/status", get(get_transcript_status))
        // CWD escolhido na WebUI, persistido POR PROJETO (slug). Loopback-only:
        // expõe caminhos do host, então não pode ficar aberto na LAN.
        .route(
            "/fs/cwd",
            get(get_fs_cwd).put(put_fs_cwd).delete(delete_fs_cwd),
        )
        // Chamado pelo transcribe (C++) na deteção da wake word: abre a
        // janela do tray direto na tela de chat. Fire-and-forget.
        .route("/ui/chat-open", post(post_ui_chat_open))
        .with_state(state)
        .merge(mcp_router)
        // Sender da UI para o /ui/chat-open (não vai no AppState — o canal
        // nasce no main e é clonado aqui; Extension evita mudar o AppState).
        .layer(axum::Extension(ui_tx))
        .layer(axum::Extension(preview_state));

    let addr = format!("{}:{API_PORT}", bind_host());
    tracing::info!("API REST escutando em http://{addr}");

    let listener = tokio::net::TcpListener::bind(&addr).await?;
    // ConnectInfo é necessário para o guard loopback do /fs/cwd.
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .await?;
    Ok(())
}

/// Carrega `KEY=VALUE` do Modules/.env no processo (sem sobrescrever vars
/// já setadas). Parser minimalista: ignora linhas vazias/comentário,
/// reconhece `export KEY=...` e remove aspas duplas/simples.
///
/// Fonte única: install.sh grava os tokens aqui (chmod 600) — o tray
/// pre-standalone lidos no boot. Erros de leitura não derrubam a API
/// (o fail-open do auth middleware cobre: sem token, aceita a menos que
/// AVA_REQUIRE_AUTH=1).
fn load_env_file(path: &std::path::Path) {
    let Ok(content) = std::fs::read_to_string(path) else {
        return;
    };
    let mut loaded = 0usize;
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("export ").map(str::trim).unwrap_or(line);
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        if key.is_empty() || !key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            continue;
        }
        let mut value = value.trim().to_string();
        if (value.starts_with('"') && value.ends_with('"') && value.len() >= 2)
            || (value.starts_with('\'') && value.ends_with('\'') && value.len() >= 2)
        {
            value = value[1..value.len() - 1].to_string();
        }
        // Vars process env têm prioridade (sobrescrita manual deliberada).
        if std::env::var_os(key).is_none() {
            unsafe { std::env::set_var(key, &value) };
            loaded += 1;
        }
    }
    tracing::info!("Modules/.env: {loaded} variável(eis) carregada(s) no ambiente.");
}

// ════════════════════════════════════════════════════════════════════════
// DTOs
// ════════════════════════════════════════════════════════════════════════

#[derive(Serialize)]
struct StatusResponse {
    docker: DockerStatusDto,
}

#[derive(Serialize)]
struct DockerStatusDto {
    status: String,
    pid: Option<u32>,
    idle_seconds: Option<u64>,
}

#[derive(Serialize)]
struct SimpleResponse {
    ok: bool,
    message: String,
}

#[derive(Serialize)]
struct BrowserStartResponse {
    ok: bool,
    message: String,
    pid: Option<u32>,
}

#[derive(Serialize)]
struct BrowserStatusResponse {
    /// Chrome aberto no host (QUALQUER instância, a do usuário incluída)?
    running: bool,
    /// PID rastreado — Some só se o Chrome foi aberto pelo próprio tray.
    pid: Option<u32>,
}

#[derive(Serialize)]
struct FsCwdResponse {
    project: String,
    /// Caminho persistido para o projeto; None = usa o default (home).
    cwd: Option<String>,
    /// Pasta base do usuário no host.
    default: String,
}

#[derive(Deserialize)]
struct FsCwdQuery {
    #[serde(default)]
    project: Option<String>,
}

#[derive(Deserialize)]
struct FsCwdUpdate {
    #[serde(default)]
    project: Option<String>,
    #[serde(default)]
    cwd: Option<String>,
}

/// Guard das rotas que expõem caminhos do host. Só aceita loopback.
pub(crate) fn require_loopback(addr: SocketAddr) -> Result<(), Response> {
    if addr.ip().is_loopback() {
        return Ok(());
    }
    Err((
        StatusCode::FORBIDDEN,
        Json(serde_json::json!({
            "error": "rota disponível apenas para conexões loopback"
        })),
    )
        .into_response())
}

fn normalize_project(_raw: Option<&str>) -> Result<String, Response> {
    // Fase 1 da remoção de projetos: cwd é único (chave "general"); o
    // parâmetro legado é aceito e ignorado para compatibilidade.
    Ok("general".to_string())
}

/// Cwd efetivo do store legado (mapa por projeto): vence "general";
/// sem ele, o primeiro slug em ordem alfabética (migração determinística).
fn effective_cwd(store: &HashMap<String, String>) -> Option<String> {
    if let Some(raw) = store.get("general") {
        if let Ok(path) = validate_host_cwd(raw) {
            return Some(path);
        }
    }
    let mut keys: Vec<&String> = store.keys().collect();
    keys.sort();
    for key in keys {
        if let Ok(path) = validate_host_cwd(&store[key]) {
            return Some(path);
        }
    }
    None
}

pub(crate) fn host_home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
        .and_then(|p| std::fs::canonicalize(&p).ok().or(Some(p)))
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
}

fn cwd_store_path(state: &SharedState) -> PathBuf {
    state.project_root.join("cache").join("webui_cwd.json")
}

fn read_cwd_store(state: &SharedState) -> HashMap<String, String> {
    let path = cwd_store_path(state);
    std::fs::read_to_string(&path)
        .ok()
        .and_then(|text| serde_json::from_str::<HashMap<String, String>>(&text).ok())
        .unwrap_or_default()
}

fn write_cwd_store(state: &SharedState, store: &HashMap<String, String>) -> Result<(), String> {
    let path = cwd_store_path(state);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("criar {}: {e}", parent.display()))?;
    }
    let text = serde_json::to_string_pretty(store).map_err(|e| format!("serializar: {e}"))?;
    std::fs::write(&path, text).map_err(|e| format!("gravar {}: {e}", path.display()))
}

fn validate_host_cwd(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("cwd vazio".into());
    }
    let path = PathBuf::from(trimmed);
    if !path.is_absolute() {
        return Err("cwd deve ser um caminho absoluto".into());
    }
    let canonical = std::fs::canonicalize(&path)
        .map_err(|e| format!("cwd não existe ou não é acessível: {e}"))?;
    if !canonical.is_dir() {
        return Err("cwd não é um diretório".into());
    }
    Ok(canonical.to_string_lossy().into_owned())
}

// ════════════════════════════════════════════════════════════════════════
// Handlers
// ════════════════════════════════════════════════════════════════════════

/// Catálogo estático (models.dev → providers.json). A WebUI usa na primeira
/// execução e em Configurações para listar/cadastrar provedores.
pub(crate) async fn get_providers() -> Response {
    let mut response = Response::new(Body::from(crate::providers::CATALOG));
    response.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static("application/json; charset=utf-8"),
    );
    response
        .headers_mut()
        .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

/// Configuração ativa, lida de `Modules/.env` a cada request (o arquivo é a
/// fonte de verdade — o processo do tray pode ter env antigo no boot).
pub(crate) async fn get_providers_config(
    State(state): State<SharedState>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
) -> Response {
    if let Err(resp) = require_loopback(addr) {
        return resp;
    }
    Json(crate::providers::read_config(&state)).into_response()
}

async fn put_providers_config(
    State(state): State<SharedState>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    Json(input): Json<crate::providers::ConfigInput>,
) -> Response {
    if let Err(resp) = require_loopback(addr) {
        return resp;
    }
    match crate::providers::write_config(&state, input) {
        Ok(mut config) => {
            // Aplica na hora no servico LLM (sem reiniciar a stack); se o
            // reload falhar, a config fica gravada e a UI pede o restart.
            config.llm_reloaded = reload_llm(&state, &config).await;
            Json(config).into_response()
        }
        Err(message) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": message })),
        )
            .into_response(),
    }
}

/// Recarrega provider/base/key/model no servico LLM (:4003) sem restart.
async fn reload_llm(state: &SharedState, config: &crate::providers::Config) -> bool {
    let token = crate::providers::internal_token_at(&state.project_root);
    let key = crate::providers::current_api_key_at(&state.project_root);
    let url = format!("http://{}:4003/llm/config/reload", bind_host());
    let payload = serde_json::json!({
        "base_url": config.base_url,
        "api_key": key,
        "model": config.model,
        "local": config.local,
        "provider_id": config.provider_id,
    });
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!("[providers] reload: client falhou: {e}");
            return false;
        }
    };
    let mut request = client.post(&url).json(&payload);
    if !token.is_empty() {
        request = request.bearer_auth(&token);
    }
    match request.send().await {
        Ok(resp) if resp.status().is_success() => true,
        Ok(resp) => {
            tracing::warn!("[providers] reload recusado: HTTP {}", resp.status());
            false
        }
        Err(e) => {
            tracing::warn!("[providers] reload nao alcancou o LLM: {e}");
            false
        }
    }
}

async fn get_system_settings(
    State(state): State<SharedState>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
) -> Response {
    if let Err(resp) = require_loopback(addr) {
        return resp;
    }
    Json(crate::providers::read_system_flags(&state)).into_response()
}

#[derive(Deserialize)]
struct SystemFlagsUpdate {
    tts_enabled: Option<bool>,
    voice_enabled: Option<bool>,
}

async fn docker_exec_detached(script: &str) -> bool {
    tokio::process::Command::new("docker")
        .args(["exec", "-d", "ava", "bash", "-c", script])
        .status()
        .await
        .map(|s| s.success())
        .unwrap_or(false)
}

async fn docker_exec(script: &str) -> bool {
    tokio::process::Command::new("docker")
        .args(["exec", "ava", "bash", "-c", script])
        .status()
        .await
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Liga/desliga o TTS (zonos3-server + TTS.py) dentro do container `ava`,
/// espelhando os comandos do start.sh. Best-effort: a flag persiste no
/// .env de qualquer forma (o boot aplica se o exec falhar).
async fn tts_set_enabled(enabled: bool) -> bool {
    if !enabled {
        // Ignora o bash deste script (o cmdline dele contem os padroes).
        // cmdline separa argv com NUL: o padrao usa '.' no lugar do espaco.
        let stop = "self=$$; for p in /proc/[0-9]*; do pid=${p#/proc/}; \
            [ \"$pid\" = \"$self\" ] && continue; \
            if grep -qa zonos3-server $p/cmdline 2>/dev/null || grep -qa 'python3.TTS.py' $p/cmdline 2>/dev/null; \
            then kill $pid 2>/dev/null; fi; done; true";
        return docker_exec(stop).await;
    }
    let start_zonos = "cd /app/Modules/TTS/bin && \
        LD_LIBRARY_PATH=/app/Modules/TTS/bin ./zonos3-server \
        /app/Modules/Models/zonos3/backbone-ptq.gguf \
        --tts-default-voices-dir /app/Modules/Models/zonos3/voices \
        --spk-encoder /app/Modules/Models/zonos3/spk-encoder.gguf \
        --host 127.9.12.22 --port 1919 --gpu > /app/logs/zonos3.log 2>&1";
    if !docker_exec_detached(start_zonos).await {
        return false;
    }
    let health_url = format!("http://{}:1919/v2/health", bind_host());
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(3))
        .build()
        .ok();
    if let Some(client) = client {
        for _ in 0..30 {
            if let Ok(resp) = client.get(&health_url).send().await {
                if resp.status().is_success() {
                    break;
                }
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    }
    docker_exec_detached(
        "cd /app/Modules/TTS && AVA_TTS_ENGINE=zonos3 \
         AVA_ZONOS3_URL=http://127.9.12.22:1919 python3 TTS.py > /app/logs/tts.log 2>&1",
    )
    .await
}

async fn put_system_settings(
    State(state): State<SharedState>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    Json(input): Json<SystemFlagsUpdate>,
) -> Response {
    if let Err(resp) = require_loopback(addr) {
        return resp;
    }
    let flags = match crate::providers::write_system_flags(
        &state,
        input.tts_enabled,
        input.voice_enabled,
    ) {
        Ok(f) => f,
        Err(message) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": message })),
            )
                .into_response()
        }
    };
    let mut voice_applied = true;
    if let Some(want) = input.voice_enabled {
        voice_applied = if want {
            crate::transcript::start(&state).await.is_ok()
        } else {
            crate::transcript::stop(&state).await.is_ok()
        };
    }
    let mut tts_applied = true;
    if let Some(want) = input.tts_enabled {
        tts_applied = tts_set_enabled(want).await;
    }
    Json(serde_json::json!({
        "tts_enabled": flags.tts_enabled,
        "voice_enabled": flags.voice_enabled,
        "tts_applied": tts_applied,
        "voice_applied": voice_applied,
    }))
    .into_response()
}

pub(crate) async fn get_providers_profiles(
    State(state): State<SharedState>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
) -> Response {
    if let Err(resp) = require_loopback(addr) {
        return resp;
    }
    Json(serde_json::json!({
        "profiles": crate::providers::list_profiles(&state),
    }))
    .into_response()
}

#[derive(Deserialize)]
struct DeleteProfileQuery {
    provider_id: Option<String>,
    base_url: String,
}

async fn delete_providers_profiles(
    State(state): State<SharedState>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    Query(query): Query<DeleteProfileQuery>,
) -> Response {
    if let Err(resp) = require_loopback(addr) {
        return resp;
    }
    let deleted = crate::providers::delete_profile(
        &state,
        query.provider_id,
        &query.base_url,
    );
    Json(serde_json::json!({ "deleted": deleted })).into_response()
}

pub(crate) async fn get_status(State(state): State<SharedState>) -> impl IntoResponse {
    // try_lock: o /status é polado pela TUI e pelo health check — se o
    // Mutex do docker estiver retido (start/stop demorando, ou qualquer
    // bug que retenha o lock), responde "Ocupado" na hora em vez de
    // enfileirar. Um lock preso nunca mais pode congelar o painel de
    // status (e, com ele, o fluxo inteiro da TUI).
    let docker_dto = match state.docker.try_lock() {
        Ok(docker) => DockerStatusDto {
            status: docker.status.label().to_string(),
            pid: docker.pid,
            idle_seconds: docker.last_activity.map(|t| t.elapsed().as_secs()),
        },
        Err(_busy) => DockerStatusDto {
            status: "Ocupado".to_string(),
            pid: None,
            idle_seconds: None,
        },
    };

    let resp = StatusResponse { docker: docker_dto };

    Json(resp)
}

async fn post_docker_start(State(state): State<SharedState>) -> impl IntoResponse {
    match process_manager::start_docker(&state).await {
        Ok(()) => Json(SimpleResponse {
            ok: true,
            message: "Docker iniciado.".into(),
        }),
        Err(e) => Json(SimpleResponse {
            ok: false,
            message: e.to_string(),
        }),
    }
}

async fn post_docker_stop(State(state): State<SharedState>) -> impl IntoResponse {
    match process_manager::stop_docker(&state).await {
        Ok(()) => Json(SimpleResponse {
            ok: true,
            message: "Docker encerrado.".into(),
        }),
        Err(e) => Json(SimpleResponse {
            ok: false,
            message: e.to_string(),
        }),
    }
}

async fn post_browser_start(State(state): State<SharedState>) -> impl IntoResponse {
    match process_manager::start_browser(&state).await {
        Ok(info) => Json(BrowserStartResponse {
            ok: true,
            message: if info.already_running {
                "Chrome já estava aberto — reaproveitado.".into()
            } else {
                "Chrome aberto (modo normal — o Playwright MCP conecta via extensão).".into()
            },
            pid: info.pid,
        }),
        Err(e) => Json(BrowserStartResponse {
            ok: false,
            message: e.to_string(),
            pid: None,
        }),
    }
}

async fn post_browser_stop(State(state): State<SharedState>) -> impl IntoResponse {
    match process_manager::stop_browser(&state).await {
        Ok(killed) => Json(SimpleResponse {
            ok: true,
            message: if killed {
                "Chrome aberto pelo tray encerrado.".into()
            } else {
                "Nada a encerrar — o tray não abriu nenhum Chrome.".into()
            },
        }),
        Err(e) => Json(SimpleResponse {
            ok: false,
            message: e.to_string(),
        }),
    }
}

async fn get_browser_status(State(state): State<SharedState>) -> impl IntoResponse {
    let (running, pid) = process_manager::browser_status(&state).await;

    Json(BrowserStatusResponse { running, pid })
}

// ── CWD da WebUI, persistido por projeto ────────────────────────────────────

async fn get_fs_cwd(
    State(state): State<SharedState>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    Query(query): Query<FsCwdQuery>,
) -> Response {
    if let Err(resp) = require_loopback(addr) {
        return resp;
    }
    let project = match normalize_project(query.project.as_deref()) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let store = read_cwd_store(&state);
    let cwd = effective_cwd(&store);
    Json(FsCwdResponse {
        project,
        cwd,
        default: host_home_dir().to_string_lossy().into_owned(),
    })
    .into_response()
}

async fn put_fs_cwd(
    State(state): State<SharedState>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    Json(body): Json<FsCwdUpdate>,
) -> Response {
    if let Err(resp) = require_loopback(addr) {
        return resp;
    }
    let project = match normalize_project(body.project.as_deref()) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    // Store de chave única: gravar colapsa qualquer mapa legado por projeto.
    let mut store: HashMap<String, String> = HashMap::new();
    let cwd = match body.cwd.as_deref().map(str::trim).filter(|c| !c.is_empty()) {
        Some(raw) => match validate_host_cwd(raw) {
            Ok(path) => {
                store.insert(project.clone(), path.clone());
                Some(path)
            }
            Err(err) => {
                return (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    Json(serde_json::json!({ "error": err })),
                )
                    .into_response();
            }
        },
        None => None,
    };
    if let Err(err) = write_cwd_store(&state, &store) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err })),
        )
            .into_response();
    }
    Json(FsCwdResponse {
        project,
        cwd,
        default: host_home_dir().to_string_lossy().into_owned(),
    })
    .into_response()
}

async fn delete_fs_cwd(
    State(state): State<SharedState>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    Query(query): Query<FsCwdQuery>,
) -> Response {
    if let Err(resp) = require_loopback(addr) {
        return resp;
    }
    let project = match normalize_project(query.project.as_deref()) {
        Ok(p) => p,
        Err(resp) => return resp,
    };
    let store: HashMap<String, String> = HashMap::new();
    if let Err(err) = write_cwd_store(&state, &store) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err })),
        )
            .into_response();
    }
    Json(FsCwdResponse {
        project,
        cwd: None,
        default: host_home_dir().to_string_lossy().into_owned(),
    })
    .into_response()
}

// ════════════════════════════════════════════════════════════════════════
// MCP manager — agora EMBUTIDO no tray (sem binário standalone)
// ════════════════════════════════════════════════════════════════════════
// O antigo supervisor (Manager/src/mcp_manager.rs) foi removido: o serviço
// roda dentro do processo do tray (mcp_server.rs). Os endpoints /mcp/* do
// tray existem por compatibilidade — install.sh chama /mcp/start no boot e a
// UI do tray mostra o estado. Start é no-op idempotente; stop derruba as
// sessões MCP vivas (keepers + subprocessos stdio) e o watchdog da memory.

#[derive(Serialize)]
struct McpStatusResponse {
    /// "não instalado" | "Inativo" | "Iniciando..." | "Ativo" | "Encerrando..."
    /// | "Crash — reiniciando..."
    status: String,
    pid: Option<u32>,
    /// O mcp_manager é embutido: sempre "instalado".
    installed: bool,
    /// Enquanto ESTE handler responde, o processo (que serve o /health do
    /// MCP no mesmo listener) está vivo — liveness auto-evidente.
    healthy: bool,
    binary: String,
}

async fn post_mcp_start(State(state): State<SharedState>) -> impl IntoResponse {
    let was_crashed = {
        let mcp = state.mcp.lock().await;
        mcp.status == crate::state::McpStatus::Crashed
    };
    // No-op idempotente: o serviço é o próprio processo. Se um init anterior
    // falhou (Crashed), a "re-ativação" real é o restart do tray inteiro.
    if was_crashed {
        Json(SimpleResponse {
            ok: false,
            message: "MCP manager embutido não subiu no boot — reinicie o tray para \
                      tentar de novo (restart do processo inteiro)."
                .into(),
        })
    } else {
        tracing::info!("POST /mcp/start — no-op (MCP manager embutido, sempre ativo)");
        Json(SimpleResponse {
            ok: true,
            message: "MCP manager embutido no tray — sempre ativo (nada a iniciar).".into(),
        })
    }
}

async fn post_mcp_stop(State(state): State<SharedState>) -> impl IntoResponse {
    // Encerra as sessões MCP vivas (sessões stdio + keeper tasks) e o
    // watchdog da memory — o equivalente graceful do SIGTERM que o tray
    // mandava ao binário standalone. O serviço em si permanece ativo (é o
    // próprio processo): /health e rotas continuam respondendo.
    let mcp_state = state.mcp_server.get().cloned();
    let mut mcp = state.mcp.lock().await;
    let Some(mcp_state) = mcp_state else {
        return Json(SimpleResponse {
            ok: true,
            message: "MCP manager não subiu no boot — nada a encerrar.".into(),
        });
    };
    crate::mcp_server::shutdown_all(&mcp_state).await;
    mcp.status = crate::state::McpStatus::Stopped;
    Json(SimpleResponse {
        ok: true,
        message: "Sessões MCP encerradas (serviço embutido permanece ativo).".into(),
    })
}

async fn get_mcp_status(State(state): State<SharedState>) -> impl IntoResponse {
    let mcp = state.mcp.lock().await;
    Json(McpStatusResponse {
        status: mcp.status.label().to_string(),
        pid: None,
        installed: true,
        healthy: true,
        binary: "embutido no tray (mcp_server.rs)".into(),
    })
}

// ════════════════════════════════════════════════════════════════════════
// Transcript (HOST) — pipeline de voz supervisionado pelo tray
// ════════════════════════════════════════════════════════════════════════

#[derive(Serialize)]
struct TranscriptStatusResponse {
    /// "não instalado" | "Inativo" | "Iniciando..." | "Ativo" |
    /// "Encerrando..." | "Crash — reiniciando..."
    status: String,
    pid: Option<u32>,
    /// Binário existe (build CMake do módulo de transcrição)?
    installed: bool,
    /// Processo vivo agora (liveness por pid)?
    alive: bool,
    binary: String,
}

async fn post_transcript_start(State(state): State<SharedState>) -> impl IntoResponse {
    match transcript::start(&state).await {
        Ok(()) => Json(SimpleResponse {
            ok: true,
            message: "Transcript iniciado.".into(),
        }),
        Err(e) => Json(SimpleResponse {
            ok: false,
            message: e.to_string(),
        }),
    }
}

async fn post_transcript_stop(State(state): State<SharedState>) -> impl IntoResponse {
    match transcript::stop(&state).await {
        Ok(()) => Json(SimpleResponse {
            ok: true,
            message: "Transcript encerrado.".into(),
        }),
        Err(e) => Json(SimpleResponse {
            ok: false,
            message: e.to_string(),
        }),
    }
}

async fn get_transcript_status(State(state): State<SharedState>) -> impl IntoResponse {
    let (status, pid, installed, alive) = transcript::transcript_snapshot(&state).await;
    let binary = { state.transcript.lock().await.binary.display().to_string() };

    Json(TranscriptStatusResponse {
        status: status.label().to_string(),
        pid,
        installed,
        alive,
        binary,
    })
}

// ════════════════════════════════════════════════════════════════════════
// UI — abertura automática da tela de chat na wake word
// ════════════════════════════════════════════════════════════════════════

/// Chamado pelo transcribe (C++) assim que a wake word é detectada — antes
/// mesmo da transcrição terminar. Envia `UiCommand::ShowChat` para a thread
/// da UI (eframe): abre/restore a janela já na tela de chat.
///
/// Fire-and-forget: o transcribe NÃO deve esperar por repaint de UI. Se a
/// mpsc falhar (UI morta), só logamos — o turno de voz continua normal.
async fn post_ui_chat_open(
    axum::Extension(ui_tx): axum::Extension<
        tokio::sync::mpsc::UnboundedSender<crate::UiCommand>,
    >,
) -> impl IntoResponse {
    // Mostra a janela por API nativa antes de enfileirar o comando: se ela
    // estiver escondida, o eframe pode não rodar `update` e o ShowChat ficaria
    // parado na fila (mesmo caminho do clique no tray em main.rs).
    crate::show_status_window();
    if let Err(e) = ui_tx.send(crate::UiCommand::ShowChat) {
        tracing::warn!("ui/chat-open: falha ao enviar ShowChat (UI fechada?): {e}");
    } else {
        tracing::info!("ui/chat-open: wake word detectada — abrindo tela de chat");
    }
    Json(SimpleResponse {
        ok: true,
        message: "chat-open enviado".into(),
    })
}

// ════════════════════════════════════════════════════════════════════════
// WebUI local — página + proxy do orchestrator
// ════════════════════════════════════════════════════════════════════════

/// Serve o `Manager/index.html`. Lê do disco a cada request (editar o HTML
/// e recarregar a janela já mostra a mudança, sem recompilar); se o
/// arquivo não existir no layout de instalação, usa a cópia embutida no
/// binário.
async fn get_webui(State(state): State<SharedState>) -> Response {
    let path = state.project_root.join("Manager").join("index.html");
    let html = match tokio::fs::read_to_string(&path).await {
        Ok(html) => html,
        Err(e) => {
            tracing::debug!(
                "webui: {} indisponível ({e}) — usando index.html embutido",
                path.display()
            );
            include_str!("../index.html").to_string()
        }
    };

    let mut response = html.into_response();
    response.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static("text/html; charset=utf-8"),
    );
    // Dev local: sem cache, o reload da WebView sempre pega o arquivo atual.
    response
        .headers_mut()
        .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

/// Favicon: usa o PNG (mesmo desenho do alpha.ico, mas com o canal alfa
/// preservado pelo encoder — o .ico tem a variante 32bpp transparente e
/// navegadores escolhem justamente ela).
async fn get_favicon() -> Response {
    const ICON: &[u8] = include_bytes!("../assets/icon.png");
    let mut response = Response::new(Body::from(ICON));
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static("image/png"));
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("public, max-age=86400"),
    );
    response
}

/// Versão branca do `resource/Alpha Icon.svg`. O CSS do WebUI inverte para
/// preto no tema claro (`--icf`), então o mesmo asset serve nos dois temas.
/// Manifest do PWA (instalável no celular).
pub(crate) async fn get_manifest() -> Response {
    const MANIFEST: &[u8] = include_bytes!("../manifest.webmanifest");
    let mut response = Response::new(Body::from(MANIFEST));
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/manifest+json; charset=utf-8"),
    );
    response
        .headers_mut()
        .insert(CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    response
}

/// Service worker do shell PWA. Lê do disco (como o index.html) para que
/// editar o sw.js e recarregar já valha, sem recompilar o tray; cai na cópia
/// embutida se o arquivo não existir. Precisa de escopo raiz e no-cache para
/// que uma atualização do HTML chegue sem ficar presa no cache antigo.
pub(crate) async fn get_service_worker(State(state): State<SharedState>) -> Response {
    let path = state.project_root.join("Manager").join("sw.js");
    let sw = match tokio::fs::read(&path).await {
        Ok(bytes) => bytes,
        Err(_) => include_bytes!("../sw.js").to_vec(),
    };
    let mut response = Response::new(Body::from(sw));
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/javascript; charset=utf-8"),
    );
    response
        .headers_mut()
        .insert(CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    response.headers_mut().insert(
        HeaderName::from_static("service-worker-allowed"),
        HeaderValue::from_static("/"),
    );
    response
}

pub(crate) async fn get_icon_192() -> Response {
    const ICON: &[u8] = include_bytes!("../assets/icon-192.png");
    let mut response = Response::new(Body::from(ICON));
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static("image/png"));
    response.headers_mut().insert(
        CACHE_CONTROL,
        HeaderValue::from_static("public, max-age=86400"),
    );
    response
}

pub(crate) async fn get_icon_512() -> Response {
    const ICON: &[u8] = include_bytes!("../assets/icon-512.png");
    let mut response = Response::new(Body::from(ICON));
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static("image/png"));
    response.headers_mut().insert(
        CACHE_CONTROL,
        HeaderValue::from_static("public, max-age=86400"),
    );
    response
}

async fn get_alpha_icon() -> Response {
    const ICON: &[u8] = include_bytes!("../assets/alpha-icon-white.svg");
    let mut response = Response::new(Body::from(ICON));
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("image/svg+xml; charset=utf-8"),
    );
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("public, max-age=86400"),
    );
    response
}

/// CPU/RAM/GPU do host para o painel de status do WebUI.
pub(crate) async fn get_stats() -> Response {
    match tokio::task::spawn_blocking(crate::stats::collect).await {
        Ok(stats) => Json(stats).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": format!("falha ao coletar stats: {e}") })),
        )
            .into_response(),
    }
}

/// Estado do worker do grafo (não sobe o worker).
pub(crate) async fn get_graph_status(State(state): State<SharedState>) -> Response {
    Json(state.graph.status().await).into_response()
}

/// Snapshot completo do grafo. Sobe o worker via docker exec se preciso.
pub(crate) async fn get_graph_snapshot(State(state): State<SharedState>) -> Response {
    match state.graph.snapshot().await {
        Ok(snapshot) => Json(snapshot).into_response(),
        Err(error) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({ "error": error })),
        )
            .into_response(),
    }
}

/// SSE do grafo embutido. O primeiro frame é o snapshot (mesmo em
/// reconexões); depois vêm graph_delta/activation/scope_switch.
pub(crate) async fn get_graph_events(State(state): State<SharedState>) -> Response {
    // Assina antes de esperar o snapshot para não perder deltas do boot.
    let mut receiver = state.graph.subscribe();
    let snapshot = match state.graph.snapshot().await {
        Ok(snapshot) => snapshot,
        Err(error) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({ "error": error })),
            )
                .into_response()
        }
    };
    let initial = format!(
        "data: {}\n\n",
        serde_json::to_string(&snapshot).unwrap_or_else(|_| "{}".into())
    );

    let stream = async_stream::stream! {
        yield Ok::<String, std::io::Error>(initial);
        loop {
            tokio::select! {
                event = receiver.recv() => match event {
                    Ok(line) => {
                        let down = line.contains("\"worker_down\"");
                        yield Ok(format!("data: {line}\n\n"));
                        if down {
                            break;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(skipped)) => {
                        tracing::warn!("graph SSE: cliente atrasado ({skipped} eventos) — reconectar");
                        break;
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                },
                _ = tokio::time::sleep(Duration::from_secs(15)) => {
                    yield Ok(": keepalive\n\n".to_string());
                }
            }
        }
    };

    let mut response = Response::new(Body::from_stream(stream));
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    response
        .headers_mut()
        .insert(CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    response
}

#[derive(Debug, Deserialize)]
pub(crate) struct ReplayQuery {
    n: Option<usize>,
}

/// Replay dos activation_log.jsonl (root + projetos), direto do bind mount.
pub(crate) async fn get_graph_replay(
    State(state): State<SharedState>,
    Query(query): Query<ReplayQuery>,
) -> Response {
    let n = query.n.unwrap_or(50);
    let root = state.project_root.clone();
    match tokio::task::spawn_blocking(move || crate::graph::replay(&root, n)).await {
        Ok(payload) => Json(payload).into_response(),
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": format!("falha no replay: {error}") })),
        )
            .into_response(),
    }
}

/// Biblioteca vis-network vendorizada — o grafo é renderizado no próprio
/// documento, sem CDN e sem página externa.
async fn get_vis_network() -> Response {
    const JS: &[u8] = include_bytes!("../assets/vis-network.min.js");
    let mut response = Response::new(Body::from(JS));
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/javascript; charset=utf-8"),
    );
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("public, max-age=86400"),
    );
    response
}

/// Arquivos three.js vendorizados — o visualizador 3D roda na própria WebUI,
/// sem CDN e sem página externa. O nome vem do path para um handler servir
/// todos os arquivos sem expandir a tabela de rotas.
async fn get_three(uri: Uri) -> Response {
    let name = uri.path().rsplit('/').next().unwrap_or("");
    let js: &[u8] = match name {
        "three.min.js" => include_bytes!("../assets/three.min.js"),
        "three-OrbitControls.js" => include_bytes!("../assets/three-OrbitControls.js"),
        "three-GLTFLoader.js" => include_bytes!("../assets/three-GLTFLoader.js"),
        "three-STLLoader.js" => include_bytes!("../assets/three-STLLoader.js"),
        "three-OBJLoader.js" => include_bytes!("../assets/three-OBJLoader.js"),
        _ => return StatusCode::NOT_FOUND.into_response(),
    };
    let mut response = Response::new(Body::from(js));
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/javascript; charset=utf-8"),
    );
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("public, max-age=86400"),
    );
    response
}

#[derive(Debug, Deserialize)]
pub(crate) struct LogsQuery {
    pub(crate) tail: Option<usize>,
}

/// Snapshot das últimas linhas do container (painel Ctrl+D do WebUI).
pub(crate) async fn get_docker_logs(Query(query): Query<LogsQuery>) -> Response {
    let logs = crate::docker_logs::tail(query.tail.unwrap_or(200)).await;
    Json(logs).into_response()
}

/// Proxy same-origin do front (`/orch/*`) para o orchestrator.
///
/// Evita CORS e mantém o AVA_INTERNAL_TOKEN fora do JavaScript: o
/// navegador fala só com :9001, e este handler injeta o Bearer no
/// servidor. Suporta streaming (SSE do /conversation/stream) — o corpo
/// do upstream é repassado como stream, sem buffer.
async fn proxy_orchestrator(State(state): State<SharedState>, req: Request) -> Response {
    let base = crate::chat::orchestrator_url(&state).await;
    proxy_upstream(state, req, "/orch", base).await
}

/// Proxy same-origin da API de memória (:3000): planos, pessoas/vozes.
async fn proxy_memory(State(state): State<SharedState>, req: Request) -> Response {
    proxy_upstream(state, req, "/memory", memory_url()).await
}

/// Proxy same-origin das rotas do MCP manager EMBUTIDO. O front chama
/// `/mcpapi/servers`; este handler reescreve para `/servers` no MESMO
/// listener :9001 e injeta o Bearer — as rotas MCP continuam protegidas.
async fn proxy_mcp(State(state): State<SharedState>, req: Request) -> Response {
    proxy_upstream(state, req, "/mcpapi", base_url()).await
}

pub(crate) async fn proxy_upstream(state: SharedState, req: Request, prefix: &str, base: String) -> Response {
    let uri = req.uri().clone();
    let suffix = uri.path().strip_prefix(prefix).unwrap_or(uri.path());
    let suffix = if suffix.is_empty() { "/" } else { suffix };
    let upstream = match uri.query() {
        Some(query) => format!("{base}{suffix}?{query}"),
        None => format!("{base}{suffix}"),
    };

    let (parts, body) = req.into_parts();
    let body = match to_bytes(body, 64 * 1024 * 1024).await {
        Ok(body) => body,
        Err(e) => return proxy_error(StatusCode::BAD_REQUEST, format!("corpo inválido: {e}")),
    };

    let method = reqwest::Method::from_bytes(parts.method.as_str().as_bytes())
        .unwrap_or(reqwest::Method::GET);
    let mut headers = reqwest::header::HeaderMap::new();
    for (name, value) in parts.headers.iter() {
        if is_hop_by_hop(name.as_str()) || name == axum::http::header::CONTENT_LENGTH {
            continue;
        }
        let (Ok(name), Ok(value)) = (
            reqwest::header::HeaderName::from_bytes(name.as_str().as_bytes()),
            reqwest::header::HeaderValue::from_bytes(value.as_bytes()),
        ) else {
            continue;
        };
        headers.append(name, value);
    }

    // O front não recebe o token interno; quem fala com o orchestrator é o
    // Manager. Se o cliente já mandou um Authorization (settings do app),
    // respeita — útil para apontar para outro orchestrator.
    if !headers.contains_key(reqwest::header::AUTHORIZATION) {
        if let Ok(token) = crate::chat::auth_header(&state).await {
            if let Ok(value) = reqwest::header::HeaderValue::from_str(&token) {
                headers.insert(reqwest::header::AUTHORIZATION, value);
            }
        }
    }

    let upstream_response = match proxy_client()
        .request(method, &upstream)
        .headers(headers)
        .body(reqwest::Body::from(body))
        .send()
        .await
    {
        Ok(response) => response,
        Err(e) => {
            tracing::warn!("proxy /orch: falha ao conectar em {upstream}: {e}");
            return proxy_error(
                StatusCode::BAD_GATEWAY,
                format!("orchestrator indisponível: {e}"),
            );
        }
    };

    let status = StatusCode::from_u16(upstream_response.status().as_u16())
        .unwrap_or(StatusCode::BAD_GATEWAY);
    let upstream_headers = upstream_response.headers().clone();
    let mut response = Response::new(Body::from_stream(upstream_response.bytes_stream()));
    *response.status_mut() = status;

    let out_headers = response.headers_mut();
    for (name, value) in upstream_headers.iter() {
        if is_hop_by_hop(name.as_str()) || name == axum::http::header::CONTENT_LENGTH {
            continue;
        }
        let (Ok(name), Ok(value)) = (
            HeaderName::from_bytes(name.as_str().as_bytes()),
            HeaderValue::from_bytes(value.as_bytes()),
        ) else {
            continue;
        };
        out_headers.append(name, value);
    }

    response
}

/// Client do proxy: connect timeout curto (orchestrator é local), sem
/// timeout total — o SSE fica aberto enquanto a janela existir.
pub(crate) fn proxy_client() -> &'static reqwest::Client {
    static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new())
    })
}

fn proxy_error(status: StatusCode, message: impl Into<String>) -> Response {
    (status, Json(serde_json::json!({ "error": message.into() }))).into_response()
}

pub(crate) fn is_hop_by_hop(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "transfer-encoding"
            | "upgrade"
            | "host"
    )
}

// ════════════════════════════════════════════════════════════════════════
// Dispositivos móveis (rotas do desktop, loopback-only)
// ════════════════════════════════════════════════════════════════════════

async fn get_devices(
    State(state): State<SharedState>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
) -> Response {
    if let Err(resp) = require_loopback(addr) {
        return resp;
    }
    Json(state.device_auth.list_devices()).into_response()
}

async fn post_pair_code(
    State(state): State<SharedState>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
) -> Response {
    if let Err(resp) = require_loopback(addr) {
        return resp;
    }
    match state.device_auth.create_pair_code() {
        Ok(code) => Json(serde_json::json!({ "code": code, "expires_in": 120 })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct ShellPasswordRequest {
    password: String,
}

async fn put_shell_password(
    State(state): State<SharedState>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    Json(req): Json<ShellPasswordRequest>,
) -> Response {
    if let Err(resp) = require_loopback(addr) {
        return resp;
    }
    match state.device_auth.set_shell_password(&req.password) {
        Ok(()) => Json(serde_json::json!({ "ok": true })).into_response(),
        Err(message) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(serde_json::json!({ "error": message })),
        )
            .into_response(),
    }
}

async fn get_devices_audit(
    State(state): State<SharedState>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
) -> Response {
    if let Err(resp) = require_loopback(addr) {
        return resp;
    }
    let rows = state.device_auth.recent_audit(100);
    let items: Vec<serde_json::Value> = rows
        .into_iter()
        .map(|(device_id, kind, detail, created_at)| {
            serde_json::json!({
                "device_id": device_id,
                "kind": kind,
                "detail": detail,
                "created_at": created_at,
            })
        })
        .collect();
    Json(serde_json::json!({ "items": items })).into_response()
}

async fn delete_device(
    State(state): State<SharedState>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    axum::extract::Path(device_id): axum::extract::Path<String>,
) -> Response {
    if let Err(resp) = require_loopback(addr) {
        return resp;
    }
    if state.device_auth.revoke(&device_id) {
        Json(serde_json::json!({ "ok": true })).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": "dispositivo não encontrado" })),
        )
            .into_response()
    }
}

