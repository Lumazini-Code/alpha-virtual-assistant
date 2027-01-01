// Alpha AI (AVA) — Listener móvel (:9011)
// Copyright (C) 2026  Felipe lumazini
// SPDX-License-Identifier: AGPL-3.0-or-later
//! Servidor HTTP do celular. Escuta só em loopback (o Tailscale Serve é a
//! única entrada) e exige token de dispositivo em todas as rotas de API.
//!
//! O subconjunto de rotas é deliberadamente menor que o do :9001: não existe
//! /host/*, /providers/config, /fs/cwd, /settings/system nem /docker/*. O
//! celular não precisa delas e são as mais perigosas.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::{
    body::Body,
    extract::{ConnectInfo, Path, Request, State},
    http::{header, HeaderValue, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Json, Response},
    routing::{any, delete, get, post, put},
    Router,
};
use serde::{Deserialize, Serialize};

use crate::device_auth::Device;
use crate::state::SharedState;

const MOBILE_PORT: u16 = 9011;
const COOKIE_NAME: &str = "ava_device";

fn now_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn mobile_bind_host() -> String {
    std::env::var("AVA_MOBILE_BIND")
        .ok()
        .map(|h| h.trim().to_string())
        .filter(|h| !h.is_empty())
        .unwrap_or_else(|| "127.0.0.1".to_string())
}

fn mobile_port() -> u16 {
    std::env::var("AVA_MOBILE_PORT")
        .ok()
        .and_then(|p| p.trim().parse::<u16>().ok())
        .unwrap_or(MOBILE_PORT)
}

// ── rate limit do /pair (5 tentativas/min por IP) ───────────────────────────

#[derive(Default)]
pub struct PairLimiter {
    hits: Mutex<HashMap<String, Vec<Instant>>>,
}

impl PairLimiter {
    pub fn allow(&self, ip: &str) -> bool {
        let mut map = self.hits.lock().unwrap_or_else(|p| p.into_inner());
        let now = Instant::now();
        let entry = map.entry(ip.to_string()).or_default();
        entry.retain(|t| now.duration_since(*t).as_secs() < 60);
        if entry.len() >= 5 {
            return false;
        }
        entry.push(now);
        true
    }
}

// ── middleware de autenticação ──────────────────────────────────────────────

/// Extrai o token do header Authorization ou, só em rotas SSE, do cookie.
fn extract_token(req: &Request, allow_cookie: bool) -> Option<String> {
    if let Some(auth) = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    {
        if let Some(tok) = auth.strip_prefix("Bearer ") {
            let tok = tok.trim();
            if !tok.is_empty() {
                return Some(tok.to_string());
            }
        }
    }
    if allow_cookie {
        if let Some(cookie) = req.headers().get(header::COOKIE).and_then(|v| v.to_str().ok()) {
            for part in cookie.split(';') {
                let part = part.trim();
                if let Some(v) = part.strip_prefix(&format!("{COOKIE_NAME}=")) {
                    if !v.is_empty() {
                        return Some(v.to_string());
                    }
                }
            }
        }
    }
    None
}

fn is_sse_path(path: &str) -> bool {
    path == "/graph/events" || path.starts_with("/orch/device/stream")
}

async fn auth_middleware(
    State(state): State<SharedState>,
    req: Request,
    next: Next,
) -> Response {
    let path = req.uri().path().to_string();
    let allow_cookie = is_sse_path(&path);
    let Some(token) = extract_token(&req, allow_cookie) else {
        return unauthorized("token de dispositivo ausente");
    };
    let Some(device) = state.device_auth.authenticate(&token) else {
        return unauthorized("token de dispositivo inválido ou revogado");
    };
    // O dispositivo autenticado viaja no request para os handlers.
    let mut req = req;
    req.extensions_mut().insert(device);
    next.run(req).await
}

fn unauthorized(message: &str) -> Response {
    (
        StatusCode::UNAUTHORIZED,
        Json(serde_json::json!({ "error": message })),
    )
        .into_response()
}

// ── rotas públicas ──────────────────────────────────────────────────────────

async fn get_webui(State(state): State<SharedState>) -> Response {
    let path = state.project_root.join("Manager").join("index.html");
    let html = match tokio::fs::read_to_string(&path).await {
        Ok(html) => html,
        Err(_) => include_str!("../index.html").to_string(),
    };
    let mut response = html.into_response();
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/html; charset=utf-8"),
    );
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

async fn get_favicon() -> Response {
    const ICON: &[u8] = include_bytes!("../assets/icon.png");
    let mut response = Response::new(Body::from(ICON));
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static("image/png"));
    response
}

async fn get_alpha_icon() -> Response {
    const ICON: &[u8] = include_bytes!("../assets/alpha-icon-white.svg");
    let mut response = Response::new(Body::from(ICON));
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("image/svg+xml; charset=utf-8"),
    );
    response
}

async fn get_vis_network() -> Response {
    const JS: &[u8] = include_bytes!("../assets/vis-network.min.js");
    let mut response = Response::new(Body::from(JS));
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/javascript; charset=utf-8"),
    );
    response
}

async fn get_three(uri: axum::http::Uri) -> Response {
    let name = uri.path().rsplit('/').next().unwrap_or("");
    let js: &[u8] = match name {
        "three.min.js" => include_bytes!("../assets/three.min.js"),
        "three-OrbitControls.js" => include_bytes!("../assets/three-OrbitControls.js"),
        "three-GLTFLoader.js" => include_bytes!("../assets/three-GLTFLoader.js"),
        "three-STLLoader.js" => include_bytes!("../assets/three-STLLoader.js"),
        "three-OBJLoader.js" => include_bytes!("../assets/three-OBJLoader.js"),
        _ => return (StatusCode::NOT_FOUND, "asset desconhecido").into_response(),
    };
    let mut response = Response::new(Body::from(js));
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/javascript; charset=utf-8"),
    );
    response
}

// ── pareamento ──────────────────────────────────────────────────────────────

#[derive(Deserialize)]
struct PairRequest {
    code: String,
    #[serde(default)]
    device_name: String,
    #[serde(default)]
    pubkey: Option<String>,
}

#[derive(Serialize)]
struct PairResponse {
    device_id: String,
    token: String,
}

async fn post_pair(
    State(state): State<SharedState>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    Json(req): Json<PairRequest>,
) -> Response {
    let ip = addr.ip().to_string();
    let limiter = state.mobile_pair_limiter.clone();
    if !limiter.allow(&ip) {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(serde_json::json!({ "error": "muitas tentativas — aguarde 1 minuto" })),
        )
            .into_response();
    }
    match state
        .device_auth
        .pair(&req.code, &req.device_name, req.pubkey.as_deref())
    {
        Ok((device_id, token)) => {
            let mut response = Json(PairResponse {
                device_id,
                token: token.clone(),
            })
            .into_response();
            // Cookie HttpOnly para o EventSource (SSE) — só aceito em rotas SSE.
            let cookie = format!(
                "{COOKIE_NAME}={token}; HttpOnly; Secure; SameSite=Strict; Path=/"
            );
            if let Ok(value) = HeaderValue::from_str(&cookie) {
                response.headers_mut().insert(header::SET_COOKIE, value);
            }
            response
        }
        Err(message) => (
            StatusCode::UNAUTHORIZED,
            Json(serde_json::json!({ "error": message })),
        )
            .into_response(),
    }
}

// ── dispositivos ────────────────────────────────────────────────────────────

async fn get_devices(State(state): State<SharedState>) -> Response {
    Json(state.device_auth.list_devices()).into_response()
}

async fn delete_device(
    State(state): State<SharedState>,
    Path(device_id): Path<String>,
) -> Response {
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

async fn get_audit(State(state): State<SharedState>) -> Response {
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

/// POST /device/pubkey — o app registra a pubkey biométrica do Keystore.
/// Necessário quando o pareamento aconteceu antes de a chave existir.
#[derive(Deserialize)]
struct PubkeyRequest {
    pubkey: String,
}

async fn post_pubkey(
    State(state): State<SharedState>,
    axum::Extension(device): axum::Extension<Device>,
    Json(req): Json<PubkeyRequest>,
) -> Response {
    if state.device_auth.set_pubkey(&device.id, &req.pubkey) {
        Json(serde_json::json!({ "ok": true })).into_response()
    } else {
        (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "pubkey inválida" })),
        )
            .into_response()
    }
}

/// POST /device/audit — o app registra cada chamada do bridge nativo.
#[derive(Deserialize)]
struct AuditRequest {
    kind: String,
    #[serde(default)]
    detail: String,
}

async fn post_audit(
    State(state): State<SharedState>,
    axum::Extension(device): axum::Extension<Device>,
    Json(req): Json<AuditRequest>,
) -> Response {
    let kind: String = req.kind.trim().chars().take(64).collect();
    if kind.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "kind vazio" })),
        )
            .into_response();
    }
    let detail: String = req.detail.trim().chars().take(256).collect();
    state.device_auth.audit(Some(&device.id), &kind, &detail);
    Json(serde_json::json!({ "ok": true })).into_response()
}

// ── pasta do host (cwd) pelo celular ────────────────────────────────────────
//
// O celular escolhe a pasta de trabalho NO COMPUTADOR (não no aparelho).
// Ler o filesystem do host e gravar o cwd são operações sensíveis: exigem um
// grant de cwd (mesma prova do shell — biometria ou senha do host), emitido
// por POST /device/cwd-grant. Sem grant → 403.

#[derive(Deserialize)]
struct CwdGrantRequest {
    #[serde(default)]
    password: Option<String>,
    #[serde(default)]
    signature: Option<String>,
    #[serde(default)]
    challenge_id: String,
    #[serde(default)]
    session_id: String,
}

async fn post_cwd_grant(
    State(state): State<SharedState>,
    axum::Extension(device): axum::Extension<Device>,
    Json(req): Json<CwdGrantRequest>,
) -> Response {
    let proved = if let Some(password) = req.password.as_deref() {
        match state.device_auth.verify_shell_password(password) {
            Ok(v) => v,
            Err(message) => {
                return (
                    StatusCode::FORBIDDEN,
                    Json(serde_json::json!({ "error": message })),
                )
                    .into_response();
            }
        }
    } else if let Some(signature) = req.signature.as_deref() {
        match device.pubkey.as_deref() {
            Some(pubkey) => verify_biometric_signature(
                pubkey,
                signature,
                &req.challenge_id,
                &req.session_id,
            ),
            None => false,
        }
    } else {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "informe password ou signature" })),
        )
            .into_response();
    };
    if !proved {
        state
            .device_auth
            .audit(Some(&device.id), "cwd_grant_denied", "");
        return (
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({ "error": "prova inválida" })),
        )
            .into_response();
    }
    match state.device_auth.issue_cwd_grant(&device.id) {
        Ok(grant) => {
            state.device_auth.audit(Some(&device.id), "cwd_grant", "");
            Json(serde_json::json!({ "grant": grant })).into_response()
        }
        Err(message) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": message })),
        )
            .into_response(),
    }
}

/// Confere o grant de cwd no header X-Ava-Cwd-Grant.
fn require_cwd_grant(state: &SharedState, headers: &axum::http::HeaderMap) -> Result<(), Response> {
    let token = headers
        .get("x-ava-cwd-grant")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if state.device_auth.verify_cwd_grant(token).is_none() {
        return Err((
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({
                "error": "grant de pasta ausente ou expirado — desbloqueie para escolher a pasta"
            })),
        )
            .into_response());
    }
    Ok(())
}

#[derive(Deserialize)]
struct HostDirQuery {
    #[serde(default)]
    path: Option<String>,
}

/// GET /host/dirs?path= — lista subpastas do host (só diretórios).
async fn get_host_dirs(
    State(state): State<SharedState>,
    axum::extract::Query(q): axum::extract::Query<HostDirQuery>,
    headers: axum::http::HeaderMap,
) -> Response {
    if let Err(resp) = require_cwd_grant(&state, &headers) {
        return resp;
    }
    let home = crate::api::host_home_dir();
    let raw = q.path.as_deref().unwrap_or("").trim();
    let target = if raw.is_empty() {
        home.clone()
    } else {
        let p = std::path::PathBuf::from(raw);
        if p.is_absolute() {
            p
        } else {
            home.join(p)
        }
    };
    let canonical = match std::fs::canonicalize(&target) {
        Ok(p) => p,
        Err(e) => {
            return (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({ "error": format!("pasta não encontrada: {e}") })),
            )
                .into_response();
        }
    };
    if !canonical.is_dir() {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(serde_json::json!({ "error": "não é um diretório" })),
        )
            .into_response();
    }
    let mut dirs: Vec<serde_json::Value> = Vec::new();
    if let Ok(mut rd) = tokio::fs::read_dir(&canonical).await {
        while let Ok(Some(entry)) = rd.next_entry().await {
            let is_dir = entry
                .metadata()
                .await
                .map(|m| m.is_dir())
                .unwrap_or(false);
            if !is_dir {
                continue;
            }
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with('.') {
                continue;
            }
            dirs.push(serde_json::json!({
                "name": name,
                "path": entry.path().to_string_lossy(),
            }));
        }
    }
    dirs.sort_by(|a, b| {
        a["name"]
            .as_str()
            .unwrap_or("")
            .to_lowercase()
            .cmp(&b["name"].as_str().unwrap_or("").to_lowercase())
    });
    let parent = canonical.parent().map(|p| p.to_string_lossy().to_string());
    Json(serde_json::json!({
        "path": canonical.to_string_lossy(),
        "parent": parent,
        "home": home.to_string_lossy(),
        "dirs": dirs,
    }))
    .into_response()
}

#[derive(Deserialize)]
struct HostCwdUpdate {
    cwd: String,
}

/// PUT /host/cwd — grava a pasta de trabalho (mesmo store do desktop).
async fn put_host_cwd(
    State(state): State<SharedState>,
    headers: axum::http::HeaderMap,
    Json(body): Json<HostCwdUpdate>,
) -> Response {
    if let Err(resp) = require_cwd_grant(&state, &headers) {
        return resp;
    }
    let raw = body.cwd.trim();
    if raw.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "cwd vazio" })),
        )
            .into_response();
    }
    let path = std::path::PathBuf::from(raw);
    if !path.is_absolute() {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(serde_json::json!({ "error": "cwd deve ser um caminho absoluto" })),
        )
            .into_response();
    }
    let canonical = match std::fs::canonicalize(&path) {
        Ok(p) => p,
        Err(e) => {
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(serde_json::json!({ "error": format!("cwd não existe: {e}") })),
            )
                .into_response();
        }
    };
    if !canonical.is_dir() {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(serde_json::json!({ "error": "cwd não é um diretório" })),
        )
            .into_response();
    }
    let value = canonical.to_string_lossy().to_string();
    let mut store = std::collections::HashMap::new();
    store.insert("general".to_string(), value.clone());
    let path_store = state.project_root.join("cache").join("webui_cwd.json");
    if let Some(parent) = path_store.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let text = serde_json::to_string_pretty(&store).unwrap_or_else(|_| "{}".into());
    if let Err(e) = std::fs::write(&path_store, text) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": format!("gravar cwd: {e}") })),
        )
            .into_response();
    }
    state.device_auth.audit(Some("cwd"), "cwd_set", &value);
    Json(serde_json::json!({ "cwd": value })).into_response()
}

// ── grant de shell ──────────────────────────────────────────────────────────

#[derive(Deserialize)]
struct ShellGrantRequest {
    challenge_id: String,
    session_id: String,
    app_instance_id: String,
    #[serde(default)]
    password: Option<String>,
    #[serde(default)]
    signature: Option<String>,
}

async fn post_shell_grant(
    State(state): State<SharedState>,
    axum::Extension(device): axum::Extension<Device>,
    Json(req): Json<ShellGrantRequest>,
) -> Response {
    if req.challenge_id.trim().is_empty()
        || req.session_id.trim().is_empty()
        || req.app_instance_id.trim().is_empty()
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "challenge_id, session_id e app_instance_id são obrigatórios" })),
        )
            .into_response();
    }
    let proved = if let Some(password) = req.password.as_deref() {
        match state.device_auth.verify_shell_password(password) {
            Ok(true) => true,
            Ok(false) => false,
            Err(message) => {
                return (
                    StatusCode::FORBIDDEN,
                    Json(serde_json::json!({ "error": message })),
                )
                    .into_response();
            }
        }
    } else if let Some(signature) = req.signature.as_deref() {
        match device.pubkey.as_deref() {
            Some(pubkey) => verify_biometric_signature(
                pubkey,
                signature,
                &req.challenge_id,
                &req.session_id,
            ),
            None => false,
        }
    } else {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "informe password ou signature" })),
        )
            .into_response();
    };

    if !proved {
        state.device_auth.audit(
            Some(&device.id),
            "shell_grant_denied",
            &req.session_id,
        );
        return (
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({ "error": "prova inválida" })),
        )
            .into_response();
    }

    // Anti-replay: cada challenge só pode ser usado uma vez. Consumido só
    // depois da prova válida — uma senha errada não queima o challenge.
    if !state.device_auth.consume_challenge(req.challenge_id.trim()) {
        return (
            StatusCode::CONFLICT,
            Json(serde_json::json!({ "error": "challenge já utilizado" })),
        )
            .into_response();
    }

    match state.device_auth.issue_grant(
        &device.id,
        req.session_id.trim(),
        req.app_instance_id.trim(),
    ) {
        Ok(grant) => {
            // Acorda o tool call suspenso no orchestrator com o grant.
            let base = crate::chat::orchestrator_url(&state).await;
            let url = format!("{base}/device/shell-grant");
            let mut headers = reqwest::header::HeaderMap::new();
            headers.insert(
                reqwest::header::CONTENT_TYPE,
                reqwest::header::HeaderValue::from_static("application/json"),
            );
            if let Ok(auth) = crate::chat::auth_header(&state).await {
                if let Ok(value) = reqwest::header::HeaderValue::from_str(&auth) {
                    headers.insert(reqwest::header::AUTHORIZATION, value);
                }
            }
            let body = serde_json::json!({
                "challenge_id": req.challenge_id.trim(),
                "grant": grant,
            });
            match crate::api::proxy_client()
                .post(&url)
                .headers(headers)
                .json(&body)
                .send()
                .await
            {
                Ok(resp) if resp.status().is_success() => {}
                Ok(resp) => {
                    tracing::warn!(
                        "shell-grant: orchestrator respondeu {}",
                        resp.status()
                    );
                }
                Err(e) => {
                    tracing::warn!("shell-grant: falha ao avisar orchestrator: {e}");
                }
            }
            Json(serde_json::json!({ "grant": grant })).into_response()
        }
        Err(message) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": message })),
        )
            .into_response(),
    }
}

/// Verifica a assinatura ECDSA P-256 (DER ou raw) sobre
/// "challenge_id:session_id" com a pubkey registrada no pareamento.
fn verify_biometric_signature(
    pubkey_b64: &str,
    signature_b64: &str,
    challenge_id: &str,
    session_id: &str,
) -> bool {
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;
    use base64::Engine;
    use p256::ecdsa::{Signature, VerifyingKey};
    use p256::ecdsa::signature::Verifier;

    let Ok(pubkey_bytes) = URL_SAFE_NO_PAD.decode(pubkey_b64.trim()) else {
        return false;
    };
    let Ok(sig_bytes) = URL_SAFE_NO_PAD.decode(signature_b64.trim()) else {
        return false;
    };
    let Ok(verifying_key) = VerifyingKey::from_sec1_bytes(&pubkey_bytes) else {
        return false;
    };
    // O Android assina em DER (SEQUENCE { r, s }); o p256 espera raw r||s.
    // Aceita os dois: DER quando o primeiro byte é 0x30, senão raw.
    let signature = if sig_bytes.first() == Some(&0x30) {
        match Signature::from_der(&sig_bytes) {
            Ok(s) => s,
            Err(_) => return false,
        }
    } else {
        match Signature::from_slice(&sig_bytes) {
            Ok(s) => s,
            Err(_) => return false,
        }
    };
    let message = format!("{challenge_id}:{session_id}");
    verifying_key.verify(message.as_bytes(), &signature).is_ok()
}

// ── proxies autenticados ────────────────────────────────────────────────────

/// Proxy /orch do celular.
///
/// O cliente manda o token de DISPOSITIVO (que o middleware já validou); o
/// orchestrator espera o token INTERNO. Se o header Authorization seguisse
/// adiante, o orchestrator responderia 401 ("Internal service requires
/// AVA_INTERNAL_TOKEN") — era o que quebrava /orch/sessions (chats do
/// computador não apareciam) e todo o resto do proxy. Aqui o header é
/// descartado e o proxy_upstream injeta o token interno.
async fn proxy_orch(State(state): State<SharedState>, req: Request) -> Response {
    let base = crate::chat::orchestrator_url(&state).await;
    let req = strip_device_auth(req);
    crate::api::proxy_upstream(state, req, "/orch", base).await
}

/// Remove o Authorization do request (o token de dispositivo não vai adiante).
fn strip_device_auth(mut req: Request) -> Request {
    req.headers_mut().remove(header::AUTHORIZATION);
    req
}

/// Proxy da telemetria: injeta o device_id AUTENTICADO no corpo JSON.
/// O app manda {kind, data}; o orchestrator precisa do device_id para
/// guardar no store por aparelho — e o cliente não escolhe o próprio id.
async fn proxy_orch_telemetry(
    State(state): State<SharedState>,
    axum::Extension(device): axum::Extension<Device>,
    req: Request,
) -> Response {
    let base = crate::chat::orchestrator_url(&state).await;
    let url = format!("{base}/device/telemetry");
    let (parts, body) = req.into_parts();
    let body = match axum::body::to_bytes(body, 1024 * 1024).await {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": format!("corpo inválido: {e}") })),
            )
                .into_response();
        }
    };
    let mut payload: serde_json::Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": format!("JSON inválido: {e}") })),
            )
                .into_response();
        }
    };
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("device_id".into(), serde_json::Value::String(device.id.clone()));
    }
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::CONTENT_TYPE,
        reqwest::header::HeaderValue::from_static("application/json"),
    );
    if let Ok(auth) = crate::chat::auth_header(&state).await {
        if let Ok(value) = reqwest::header::HeaderValue::from_str(&auth) {
            headers.insert(reqwest::header::AUTHORIZATION, value);
        }
    }
    let _ = parts;
    match crate::api::proxy_client()
        .post(&url)
        .headers(headers)
        .body(reqwest::Body::from(payload.to_string()))
        .send()
        .await
    {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16())
                .unwrap_or(StatusCode::BAD_GATEWAY);
            (status, Json(serde_json::json!({ "ok": resp.status().is_success() }))).into_response()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(serde_json::json!({ "error": format!("orchestrator indisponível: {e}") })),
        )
            .into_response(),
    }
}

/// Proxy do SSE do aparelho: injeta o device_id AUTENTICADO na query.
///
/// O app abre /orch/device/stream; o Manager reescreve para
/// /device/stream?device_id=<id autenticado> no orchestrator. O cliente não
/// escolhe o próprio id (senão poderia ouvir o stream de outro aparelho).
async fn proxy_orch_device_stream(
    State(state): State<SharedState>,
    axum::Extension(device): axum::Extension<Device>,
) -> Response {
    let base = crate::chat::orchestrator_url(&state).await;
    let url = format!("{base}/device/stream?device_id={}", device.id);
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::ACCEPT,
        reqwest::header::HeaderValue::from_static("text/event-stream"),
    );
    if let Ok(auth) = crate::chat::auth_header(&state).await {
        if let Ok(value) = reqwest::header::HeaderValue::from_str(&auth) {
            headers.insert(reqwest::header::AUTHORIZATION, value);
        }
    }
    let upstream = match crate::api::proxy_client().get(&url).headers(headers).send().await {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(serde_json::json!({ "error": format!("orchestrator indisponível: {e}") })),
            )
                .into_response();
        }
    };
    let status = StatusCode::from_u16(upstream.status().as_u16())
        .unwrap_or(StatusCode::BAD_GATEWAY);
    let mut response = Response::new(Body::from_stream(upstream.bytes_stream()));
    *response.status_mut() = status;
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    response
}

/// Proxy do /execute: injeta o device_id AUTENTICADO no corpo JSON.
///
/// O cliente não pode forjar nem omitir a origem móvel — sem isso o gate de
/// grant de shell seria contornável mandando device_id vazio. O
/// app_instance_id vem do cliente (é o id do processo do app, não é segredo;
/// serve só para invalidar o grant quando o app reinicia).
async fn proxy_orch_execute(
    State(state): State<SharedState>,
    axum::Extension(device): axum::Extension<Device>,
    req: Request,
) -> Response {
    let base = crate::chat::orchestrator_url(&state).await;
    let url = format!("{base}/execute");

    let (parts, body) = req.into_parts();
    let body = match axum::body::to_bytes(body, 64 * 1024 * 1024).await {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": format!("corpo inválido: {e}") })),
            )
                .into_response();
        }
    };
    let mut payload: serde_json::Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": format!("JSON inválido: {e}") })),
            )
                .into_response();
        }
    };
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("device_id".into(), serde_json::Value::String(device.id.clone()));
        // app_instance_id: aceita o que o app mandou; se ausente, usa um
        // marcador estável por dispositivo (o grant continua válido até expirar).
        let instance = obj
            .get("app_instance_id")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("{}:default", device.id));
        obj.insert("app_instance_id".into(), serde_json::Value::String(instance));
    }

    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::CONTENT_TYPE,
        reqwest::header::HeaderValue::from_static("application/json"),
    );
    if let Ok(auth) = crate::chat::auth_header(&state).await {
        if let Ok(value) = reqwest::header::HeaderValue::from_str(&auth) {
            headers.insert(reqwest::header::AUTHORIZATION, value);
        }
    }
    // Repassa Accept para o SSE.
    if let Some(accept) = parts.headers.get(header::ACCEPT) {
        if let Ok(value) = reqwest::header::HeaderValue::from_bytes(accept.as_bytes()) {
            headers.insert(reqwest::header::ACCEPT, value);
        }
    }

    let upstream = match crate::api::proxy_client()
        .post(&url)
        .headers(headers)
        .body(reqwest::Body::from(payload.to_string()))
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(serde_json::json!({ "error": format!("orchestrator indisponível: {e}") })),
            )
                .into_response();
        }
    };

    let status = StatusCode::from_u16(upstream.status().as_u16())
        .unwrap_or(StatusCode::BAD_GATEWAY);
    let upstream_headers = upstream.headers().clone();
    let mut response = Response::new(Body::from_stream(upstream.bytes_stream()));
    *response.status_mut() = status;
    for (name, value) in upstream_headers.iter() {
        if crate::api::is_hop_by_hop(name.as_str())
            || name == header::CONTENT_LENGTH
        {
            continue;
        }
        if let (Ok(n), Ok(v)) = (
            axum::http::HeaderName::from_bytes(name.as_str().as_bytes()),
            HeaderValue::from_bytes(value.as_bytes()),
        ) {
            response.headers_mut().append(n, v);
        }
    }
    response
}

/// Proxy da fala do celular: POST /orch/voice/utterance.
///
/// O corpo é o PCM s16le mono 16 kHz da frase já ativada pela wake word. O
/// Manager injeta o device_id AUTENTICADO (o cliente não escolhe a origem
/// móvel) e repassa o SSE do orchestrator sem buffer — o mesmo cuidado do
/// proxy_orch_execute, mas com corpo binário em vez de JSON.
async fn proxy_orch_voice_utterance(
    State(state): State<SharedState>,
    axum::Extension(device): axum::Extension<Device>,
    req: Request,
) -> Response {
    let base = crate::chat::orchestrator_url(&state).await;
    let url = format!("{base}/voice/utterance");

    // Teto do orchestrator: 60 s de PCM s16le mono 16 kHz = 1.920.000 bytes.
    const MAX_BODY: usize = 2 * 1024 * 1024;
    let (parts, body) = req.into_parts();
    let body = match axum::body::to_bytes(body, MAX_BODY).await {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": format!("corpo inválido: {e}") })),
            )
                .into_response();
        }
    };

    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::CONTENT_TYPE,
        reqwest::header::HeaderValue::from_static("application/octet-stream"),
    );
    // Só os headers do contrato atravessam; o resto (inclusive Authorization
    // do dispositivo) é descartado.
    for name in ["x-sample-rate", "x-wake-word", "x-session-id"] {
        if let Some(v) = parts.headers.get(name) {
            if let (Ok(n), Ok(val)) = (
                reqwest::header::HeaderName::from_bytes(name.as_bytes()),
                reqwest::header::HeaderValue::from_bytes(v.as_bytes()),
            ) {
                headers.insert(n, val);
            }
        }
    }
    let instance = parts
        .headers
        .get("x-app-instance-id")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("{}:default", device.id));
    headers.insert(
        reqwest::header::HeaderName::from_static("x-device-id"),
        reqwest::header::HeaderValue::from_str(&device.id)
            .unwrap_or_else(|_| reqwest::header::HeaderValue::from_static("unknown")),
    );
    if let Ok(v) = reqwest::header::HeaderValue::from_str(&instance) {
        headers.insert(
            reqwest::header::HeaderName::from_static("x-app-instance-id"),
            v,
        );
    }
    if let Ok(auth) = crate::chat::auth_header(&state).await {
        if let Ok(value) = reqwest::header::HeaderValue::from_str(&auth) {
            headers.insert(reqwest::header::AUTHORIZATION, value);
        }
    }
    headers.insert(
        reqwest::header::ACCEPT,
        reqwest::header::HeaderValue::from_static("text/event-stream"),
    );

    let upstream = match crate::api::proxy_client()
        .post(&url)
        .headers(headers)
        .body(reqwest::Body::from(body))
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(serde_json::json!({ "error": format!("orchestrator indisponível: {e}") })),
            )
                .into_response();
        }
    };

    let status = StatusCode::from_u16(upstream.status().as_u16())
        .unwrap_or(StatusCode::BAD_GATEWAY);
    let upstream_headers = upstream.headers().clone();
    let mut response = Response::new(Body::from_stream(upstream.bytes_stream()));
    *response.status_mut() = status;
    for (name, value) in upstream_headers.iter() {
        if crate::api::is_hop_by_hop(name.as_str()) || name == header::CONTENT_LENGTH {
            continue;
        }
        if let (Ok(n), Ok(v)) = (
            axum::http::HeaderName::from_bytes(name.as_str().as_bytes()),
            HeaderValue::from_bytes(value.as_bytes()),
        ) {
            response.headers_mut().append(n, v);
        }
    }
    response
}

/// Proxy do streaming de fala: POST /orch/voice/utterance/stream.
///
/// Mesmo contrato do proxy_orch_voice_utterance, mas um pedaço por chamada:
/// repassa X-Stream-Id / X-Final / X-Sample-Rate e injeta o device_id
/// autenticado. A resposta é JSON (texto parcial ou final).
async fn proxy_orch_voice_utterance_stream(
    State(state): State<SharedState>,
    axum::Extension(device): axum::Extension<Device>,
    req: Request,
) -> Response {
    let base = crate::chat::orchestrator_url(&state).await;
    let url = format!("{base}/voice/utterance/stream");

    const MAX_BODY: usize = 2 * 1024 * 1024;
    let (parts, body) = req.into_parts();
    let body = match axum::body::to_bytes(body, MAX_BODY).await {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": format!("corpo inválido: {e}") })),
            )
                .into_response();
        }
    };

    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::CONTENT_TYPE,
        reqwest::header::HeaderValue::from_static("application/octet-stream"),
    );
    for name in [
        "x-sample-rate",
        "x-stream-id",
        "x-final",
        "x-wake-word",
        "x-session-id",
    ] {
        if let Some(v) = parts.headers.get(name) {
            if let (Ok(n), Ok(val)) = (
                reqwest::header::HeaderName::from_bytes(name.as_bytes()),
                reqwest::header::HeaderValue::from_bytes(v.as_bytes()),
            ) {
                headers.insert(n, val);
            }
        }
    }
    let instance = parts
        .headers
        .get("x-app-instance-id")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("{}:default", device.id));
    headers.insert(
        reqwest::header::HeaderName::from_static("x-device-id"),
        reqwest::header::HeaderValue::from_str(&device.id)
            .unwrap_or_else(|_| reqwest::header::HeaderValue::from_static("unknown")),
    );
    if let Ok(v) = reqwest::header::HeaderValue::from_str(&instance) {
        headers.insert(
            reqwest::header::HeaderName::from_static("x-app-instance-id"),
            v,
        );
    }
    if let Ok(auth) = crate::chat::auth_header(&state).await {
        if let Ok(value) = reqwest::header::HeaderValue::from_str(&auth) {
            headers.insert(reqwest::header::AUTHORIZATION, value);
        }
    }

    let upstream = match crate::api::proxy_client()
        .post(&url)
        .headers(headers)
        .body(reqwest::Body::from(body))
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(serde_json::json!({ "error": format!("orchestrator indisponível: {e}") })),
            )
                .into_response();
        }
    };

    let status = StatusCode::from_u16(upstream.status().as_u16())
        .unwrap_or(StatusCode::BAD_GATEWAY);
    let upstream_headers = upstream.headers().clone();
    let mut response = Response::new(Body::from_stream(upstream.bytes_stream()));
    *response.status_mut() = status;
    for (name, value) in upstream_headers.iter() {
        if crate::api::is_hop_by_hop(name.as_str()) || name == header::CONTENT_LENGTH {
            continue;
        }
        if let (Ok(n), Ok(v)) = (
            axum::http::HeaderName::from_bytes(name.as_str().as_bytes()),
            HeaderValue::from_bytes(value.as_bytes()),
        ) {
            response.headers_mut().append(n, v);
        }
    }
    response
}

/// CRC32 (IEEE) para o ZIP "stored" do modelo KWS — sem dependência nova.
fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Monta um ZIP sem compressão (método 0) com os arquivos dados.
fn build_stored_zip(files: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    let mut central: Vec<u8> = Vec::new();
    for (name, data) in files {
        let name_bytes = name.as_bytes();
        let crc = crc32(data);
        let size = data.len() as u32;
        let offset = out.len() as u32;
        // Local file header.
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // method: stored
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0u16.to_le_bytes()); // mod date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);
        // Central directory entry.
        central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes()); // version made by
        central.extend_from_slice(&20u16.to_le_bytes()); // version needed
        central.extend_from_slice(&0u16.to_le_bytes()); // flags
        central.extend_from_slice(&0u16.to_le_bytes()); // method
        central.extend_from_slice(&0u16.to_le_bytes()); // mod time
        central.extend_from_slice(&0u16.to_le_bytes()); // mod date
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes()); // extra len
        central.extend_from_slice(&0u16.to_le_bytes()); // comment len
        central.extend_from_slice(&0u16.to_le_bytes()); // disk number
        central.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        central.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name_bytes);
    }
    let central_offset = out.len() as u32;
    let central_size = central.len() as u32;
    out.extend_from_slice(&central);
    // End of central directory.
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // disk number
    out.extend_from_slice(&0u16.to_le_bytes()); // central dir disk
    out.extend_from_slice(&(files.len() as u16).to_le_bytes());
    out.extend_from_slice(&(files.len() as u16).to_le_bytes());
    out.extend_from_slice(&central_size.to_le_bytes());
    out.extend_from_slice(&central_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len
    out
}

/// GET /orch/voice/kws-model — ZIP com o modelo KWS (sherpa-onnx) e o
/// keywords.txt. O APK embute o modelo; a rota serve para inspecionar ou
/// atualizar sem rebuild.
async fn get_voice_kws_model(State(state): State<SharedState>) -> Response {
    let dir = state
        .project_root
        .join("Modules")
        .join("Models")
        .join("sherpa-onnx");
    let names = [
        "encoder-epoch-13-avg-2-chunk-8-left-64.onnx",
        "decoder-epoch-13-avg-2-chunk-8-left-64.onnx",
        "joiner-epoch-13-avg-2-chunk-8-left-64.onnx",
        "tokens.txt",
        "keywords.txt",
    ];
    let mut files: Vec<(&str, Vec<u8>)> = Vec::new();
    for name in names {
        match tokio::fs::read(dir.join(name)).await {
            Ok(data) => files.push((name, data)),
            Err(e) => {
                return (
                    StatusCode::NOT_FOUND,
                    Json(serde_json::json!({
                        "error": format!("modelo KWS ausente: {name} ({e})"),
                        "dir": dir.display().to_string(),
                    })),
                )
                    .into_response();
            }
        }
    }
    let zip = build_stored_zip(&files);
    let mut response = Response::new(Body::from(zip));
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/zip"),
    );
    response.headers_mut().insert(
        header::CONTENT_DISPOSITION,
        HeaderValue::from_static("attachment; filename=\"alpha-kws-model.zip\""),
    );
    response
}

async fn proxy_mem(State(state): State<SharedState>, req: Request) -> Response {
    let base = crate::api::memory_url();
    let req = strip_device_auth(req);
    crate::api::proxy_upstream(state, req, "/memory", base).await
}

async fn proxy_mcp(State(state): State<SharedState>, req: Request) -> Response {
    let base = crate::api::base_url();
    let req = strip_device_auth(req);
    crate::api::proxy_upstream(state, req, "/mcpapi", base).await
}

// ── montagem ────────────────────────────────────────────────────────────────

pub async fn serve(state: SharedState) -> anyhow::Result<()> {
    let public = Router::new()
        .route("/", get(get_webui))
        .route("/index.html", get(get_webui))
        .route("/favicon.ico", get(get_favicon))
        .route("/assets/alpha-icon.svg", get(get_alpha_icon))
        .route("/manifest.webmanifest", get(crate::api::get_manifest))
        .route("/sw.js", get(crate::api::get_service_worker))
        .route("/assets/icon-192.png", get(crate::api::get_icon_192))
        .route("/assets/icon-512.png", get(crate::api::get_icon_512))
        .route("/assets/vis-network.min.js", get(get_vis_network))
        .route("/assets/three.min.js", get(get_three))
        .route("/assets/three-OrbitControls.js", get(get_three))
        .route("/assets/three-GLTFLoader.js", get(get_three))
        .route("/assets/three-STLLoader.js", get(get_three))
        .route("/assets/three-OBJLoader.js", get(get_three))
        .route("/pair", post(post_pair))
        .with_state(state.clone());

    let protected = Router::new()
        .route("/devices", get(get_devices))
        .route("/devices/{id}", delete(delete_device))
        .route("/device/audit", get(get_audit).post(post_audit))
        .route("/device/shell-grant", post(post_shell_grant))
        .route("/device/pubkey", post(post_pubkey))
        // Pasta do host pelo celular (exige grant de cwd).
        .route("/device/cwd-grant", post(post_cwd_grant))
        .route("/host/dirs", get(get_host_dirs))
        .route("/host/cwd", put(put_host_cwd))
        // Catálogo e configuração de provedor (LEITURA): o seletor de modelo
        // do celular precisa deles. Só devolvem key_hint mascarado — a chave
        // nunca sai do host. O PUT /providers/config continua só no desktop.
        .route("/providers", get(crate::api::get_providers))
        .route("/providers/config", get(crate::api::get_providers_config))
        .route("/providers/profiles", get(crate::api::get_providers_profiles))
        // Logs do container (leitura): a aba "Logs do ambiente" do celular.
        .route("/docker/logs", get(crate::api::get_docker_logs))
        .route("/status", get(crate::api::get_status))
        .route("/stats", get(crate::api::get_stats))
        .route("/graph/status", get(crate::api::get_graph_status))
        .route("/graph/snapshot", get(crate::api::get_graph_snapshot))
        .route("/graph/events", get(crate::api::get_graph_events))
        .route("/graph/replay", get(crate::api::get_graph_replay))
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
        .route("/orch/device/stream", get(proxy_orch_device_stream))
        .route("/orch/device/telemetry", post(proxy_orch_telemetry))
        .route("/orch/execute", post(proxy_orch_execute))
        .route("/orch/voice/utterance", post(proxy_orch_voice_utterance))
        .route("/orch/voice/utterance/stream", post(proxy_orch_voice_utterance_stream))
        .route("/orch/voice/kws-model", get(get_voice_kws_model))
        .route("/orch", any(proxy_orch))
        .route("/orch/{*path}", any(proxy_orch))
        .route("/memory", any(proxy_mem))
        .route("/memory/{*path}", any(proxy_mem))
        .route("/mcpapi", any(proxy_mcp))
        .route("/mcpapi/{*path}", any(proxy_mcp))
        .with_state(state.clone())
        .layer(middleware::from_fn_with_state(state.clone(), auth_middleware));

    let app = public.merge(protected);
    let addr = format!("{}:{}", mobile_bind_host(), mobile_port());
    tracing::info!("listener móvel escutando em http://{addr}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use axum::body::Body;
    use axum::http::Request as HttpRequest;
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    fn test_state() -> SharedState {
        let dir = std::env::temp_dir().join(format!("ava_mobiletest_{}", now_ts()));
        std::fs::create_dir_all(&dir).unwrap();
        Arc::new(crate::state::AppState {
            docker: Arc::new(tokio::sync::Mutex::new(Default::default())),
            browser: Arc::new(tokio::sync::Mutex::new(Default::default())),
            mcp: Arc::new(tokio::sync::Mutex::new(crate::state::McpManagerState {
                status: crate::state::McpStatus::Stopped,
            })),
            mcp_server: std::sync::OnceLock::new(),
            transcript: Arc::new(tokio::sync::Mutex::new(crate::state::TranscriptState {
                status: crate::state::TranscriptStatus::Stopped,
                pid: None,
                binary: dir.join("t"),
            })),
            docker_start_script: dir.join("s"),
            project_root: dir.clone(),
            graph: Arc::new(crate::graph::GraphService::new(dir.clone())),
            device_auth: Arc::new(crate::device_auth::DeviceAuth::new(&dir).unwrap()),
            mobile_pair_limiter: Arc::new(PairLimiter::default()),
        })
    }

    fn app(state: SharedState) -> Router {
        Router::new()
            .route("/devices", get(get_devices))
            .with_state(state.clone())
            .layer(middleware::from_fn_with_state(state, auth_middleware))
    }

    #[tokio::test]
    async fn serves_pwa_assets_without_token() {
        let state = test_state();
        let app = Router::new()
            .route("/manifest.webmanifest", get(crate::api::get_manifest))
            .route("/sw.js", get(crate::api::get_service_worker))
            .route("/assets/icon-192.png", get(crate::api::get_icon_192))
            .route("/assets/icon-512.png", get(crate::api::get_icon_512))
            .with_state(state);
        for (path, ctype) in [
            ("/manifest.webmanifest", "application/manifest+json"),
            ("/sw.js", "application/javascript"),
            ("/assets/icon-192.png", "image/png"),
            ("/assets/icon-512.png", "image/png"),
        ] {
            let resp = app
                .clone()
                .oneshot(HttpRequest::builder().uri(path).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "rota {path}");
            let ct = resp
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            assert!(ct.starts_with(ctype), "{path}: content-type {ct}");
        }
    }

    #[test]
    fn verifies_der_and_raw_ecdsa_signatures() {
        use base64::engine::general_purpose::URL_SAFE_NO_PAD;
        use base64::Engine;
        use p256::ecdsa::{signature::Signer, Signature, SigningKey};
        use p256::elliptic_curve::sec1::ToEncodedPoint;

        let signing = SigningKey::from_slice(&[7u8; 32]).unwrap();
        let pubkey = signing.verifying_key().to_encoded_point(false);
        let pubkey_b64 = URL_SAFE_NO_PAD.encode(pubkey.as_bytes());
        let message = "chal-1:sess-1";
        let sig: Signature = signing.sign(message.as_bytes());
        let der = URL_SAFE_NO_PAD.encode(sig.to_der().as_bytes());
        let raw = URL_SAFE_NO_PAD.encode(sig.to_bytes());
        assert!(verify_biometric_signature(&pubkey_b64, &der, "chal-1", "sess-1"));
        assert!(verify_biometric_signature(&pubkey_b64, &raw, "chal-1", "sess-1"));
        // mensagem errada falha
        assert!(!verify_biometric_signature(&pubkey_b64, &der, "chal-2", "sess-1"));
        // assinatura adulterada falha
        assert!(!verify_biometric_signature(&pubkey_b64, "AAAA", "chal-1", "sess-1"));
    }

    #[tokio::test]
    async fn post_audit_records_bridge_call() {
        let state = test_state();
        let code = state.device_auth.create_pair_code().unwrap();
        let (_id, token) = state.device_auth.pair(&code, "cel", None).unwrap();
        let app = Router::new()
            .route("/device/audit", get(get_audit).post(post_audit))
            .with_state(state.clone())
            .layer(middleware::from_fn_with_state(state.clone(), auth_middleware));
        let resp = app
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/device/audit")
                    .header("authorization", format!("Bearer {token}"))
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"kind":"bridge:battery","detail":"ok"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let rows = state.device_auth.recent_audit(10);
        assert!(rows.iter().any(|(_, kind, detail, _)| kind == "bridge:battery" && detail == "ok"));
    }

    #[tokio::test]
    async fn rejects_missing_token() {
        let state = test_state();
        let resp = app(state)
            .oneshot(HttpRequest::builder().uri("/devices").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn rejects_bad_token() {
        let state = test_state();
        let resp = app(state)
            .oneshot(
                HttpRequest::builder()
                    .uri("/devices")
                    .header("authorization", "Bearer nope")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn rejects_revoked_token() {
        let state = test_state();
        let code = state.device_auth.create_pair_code().unwrap();
        let (device_id, token) = state.device_auth.pair(&code, "cel", None).unwrap();
        assert!(state.device_auth.revoke(&device_id));
        let resp = app(state)
            .oneshot(
                HttpRequest::builder()
                    .uri("/devices")
                    .header("authorization", format!("Bearer {token}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn cookie_is_accepted_only_on_sse_paths() {
        let state = test_state();
        let code = state.device_auth.create_pair_code().unwrap();
        let (_id, token) = state.device_auth.pair(&code, "cel", None).unwrap();
        let cookie = format!("{COOKIE_NAME}={token}");

        // Rota normal: cookie NÃO autentica (só Bearer).
        let resp = app(state.clone())
            .oneshot(
                HttpRequest::builder()
                    .uri("/devices")
                    .header("cookie", &cookie)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // Rota SSE: cookie autentica.
        let sse = Router::new()
            .route("/graph/events", get(|| async { "ok" }))
            .with_state(state.clone())
            .layer(middleware::from_fn_with_state(state.clone(), auth_middleware));
        let resp = sse
            .oneshot(
                HttpRequest::builder()
                    .uri("/graph/events")
                    .header("cookie", &cookie)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn sse_without_token_or_cookie_is_401() {
        let state = test_state();
        let sse = Router::new()
            .route("/graph/events", get(|| async { "ok" }))
            .with_state(state.clone())
            .layer(middleware::from_fn_with_state(state.clone(), auth_middleware));
        let resp = sse
            .oneshot(
                HttpRequest::builder()
                    .uri("/graph/events")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn accepts_valid_token() {
        let state = test_state();
        let code = state.device_auth.create_pair_code().unwrap();
        let (_id, token) = state.device_auth.pair(&code, "cel", None).unwrap();
        let resp = app(state)
            .oneshot(
                HttpRequest::builder()
                    .uri("/devices")
                    .header("authorization", format!("Bearer {token}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        assert!(String::from_utf8_lossy(&body).contains("cel"));
    }

    // ── voz do celular (Etapa 3) ────────────────────────────────────────────

    #[test]
    fn crc32_known_vector() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn stored_zip_has_local_and_central_headers() {
        let zip = build_stored_zip(&[("a.txt", b"hello".to_vec())]);
        assert_eq!(&zip[0..4], &[0x50, 0x4b, 0x03, 0x04]);
        // EOCD no fim.
        let eocd = zip.len() - 22;
        assert_eq!(&zip[eocd..eocd + 4], &[0x50, 0x4b, 0x05, 0x06]);
        assert!(zip.windows(5).any(|w| w == b"a.txt"));
    }

    #[tokio::test]
    async fn voice_utterance_requires_token() {
        let state = test_state();
        let resp = Router::new()
            .route("/orch/voice/utterance", post(proxy_orch_voice_utterance))
            .with_state(state.clone())
            .layer(middleware::from_fn_with_state(state, auth_middleware))
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/orch/voice/utterance")
                    .body(Body::from(vec![0u8; 64]))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn voice_utterance_injects_device_id_and_streams_sse() {
        use std::sync::Arc as StdArc;
        // Upstream falso: guarda os headers recebidos e devolve um SSE.
        let seen: StdArc<Mutex<Option<(String, String, String)>>> =
            StdArc::new(Mutex::new(None));
        let seen2 = seen.clone();
        let upstream = Router::new().route(
            "/voice/utterance",
            post(move |headers: axum::http::HeaderMap, body: axum::body::Bytes| {
                let seen = seen2.clone();
                async move {
                    let dev = headers
                        .get("x-device-id")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_string();
                    let inst = headers
                        .get("x-app-instance-id")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_string();
                    let wake = headers
                        .get("x-wake-word")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_string();
                    *seen.lock().unwrap() = Some((dev, inst, wake));
                    let _ = body;
                    (
                        StatusCode::OK,
                        [(header::CONTENT_TYPE, "text/event-stream")],
                        "event: transcript\ndata: {\"text\":\"oi\"}\n\n",
                    )
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, upstream).await.unwrap();
        });
        std::env::set_var("AVA_ORCHESTRATOR_URL", format!("http://{addr}"));

        let state = test_state();
        let code = state.device_auth.create_pair_code().unwrap();
        let (device_id, token) = state.device_auth.pair(&code, "cel", None).unwrap();
        let resp = Router::new()
            .route("/orch/voice/utterance", post(proxy_orch_voice_utterance))
            .with_state(state.clone())
            .layer(middleware::from_fn_with_state(state, auth_middleware))
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/orch/voice/utterance")
                    .header("authorization", format!("Bearer {token}"))
                    .header("x-sample-rate", "16000")
                    .header("x-wake-word", "alpha")
                    .body(Body::from(vec![0u8; 64]))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        assert!(String::from_utf8_lossy(&body).contains("event: transcript"));
        let (dev, inst, wake) = seen.lock().unwrap().clone().unwrap();
        assert_eq!(dev, device_id);
        assert_eq!(inst, format!("{device_id}:default"));
        assert_eq!(wake, "alpha");
        std::env::remove_var("AVA_ORCHESTRATOR_URL");
    }

    #[tokio::test]
    async fn kws_model_zip_contains_all_files() {
        let state = test_state();
        let dir = state
            .project_root
            .join("Modules")
            .join("Models")
            .join("sherpa-onnx");
        std::fs::create_dir_all(&dir).unwrap();
        for name in [
            "encoder-epoch-13-avg-2-chunk-8-left-64.onnx",
            "decoder-epoch-13-avg-2-chunk-8-left-64.onnx",
            "joiner-epoch-13-avg-2-chunk-8-left-64.onnx",
            "tokens.txt",
            "keywords.txt",
        ] {
            // Conteúdo maior que 1 byte: exercita offsets/CRC com dados reais.
            let payload: Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8).collect();
            std::fs::write(dir.join(name), payload).unwrap();
        }
        let resp = Router::new()
            .route("/orch/voice/kws-model", get(get_voice_kws_model))
            .with_state(state)
            .oneshot(
                HttpRequest::builder()
                    .uri("/orch/voice/kws-model")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(&body[0..4], &[0x50, 0x4b, 0x03, 0x04]);
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("keywords.txt"));
        assert!(text.contains("tokens.txt"));
        if let Ok(p) = std::env::var("AVA_KWS_ZIP_DUMP") {
            std::fs::write(p, &body).unwrap();
        }
    }

    #[tokio::test]
    async fn kws_model_404_when_missing() {
        let state = test_state();
        let resp = Router::new()
            .route("/orch/voice/kws-model", get(get_voice_kws_model))
            .with_state(state)
            .oneshot(
                HttpRequest::builder()
                    .uri("/orch/voice/kws-model")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }
}
