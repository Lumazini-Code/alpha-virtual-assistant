// Alpha AI (AVA) — Ferramentas de host expostas pelo Manager
// Copyright (C) 2026  Felipe lumazini
// This program is free software: you can redistribute it and/or modify it
// under the terms of the GNU Affero General Public License as published by
// the Free Software Foundation, either version 3 of the License, or (at your
// option) any later version. See <https://www.gnu.org/licenses/>.
//! Leitura, busca e shell NO HOST para as tools do `alpha-mcp`.
//!
//! O `alpha-mcp` roda em container e não vê o filesystem do usuário. Estas
//! rotas rodam no processo do tray (host), com o mesmo usuário do desktop,
//! e são chamadas via orchestrator (`/host/*` → `PROCESS_MANAGER_URL`).
//!
//! Segurança: TODAS as rotas exigem `Authorization: Bearer <AVA_INTERNAL_TOKEN>`
//! e falham fechadas se o token não estiver configurado. O shell é intencional
//! (o usuário pediu acesso ao host sem isolamento), mas só o token interno
//! consegue chamá-lo; a porta :9001 continua restrita ao loopback.

use axum::{
    extract::Query,
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    process::Stdio,
    sync::{
        atomic::{AtomicU64, Ordering},
        LazyLock, Mutex,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokio::{io::AsyncReadExt, process::Command};
#[cfg(unix)]
use std::os::unix::process::CommandExt;

const MAX_READ_BYTES: u64 = 8 * 1024 * 1024;
// Base64 expande ~33%; 7 MiB de imagem viram ~9,3 M caracteres, dentro do
// limite de 10 M do campo `images[].data` no orchestrator.
const MAX_IMAGE_BYTES: u64 = 7 * 1024 * 1024;
const MAX_OUTPUT_CHARS: usize = 200_000;

// ════════════════════════════════════════════════════════════════════════
// Auth / paths
// ════════════════════════════════════════════════════════════════════════

fn require_token(headers: &HeaderMap) -> Result<(), Response> {
    let expected = std::env::var("AVA_INTERNAL_TOKEN")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty());
    let Some(expected) = expected else {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "AVA_INTERNAL_TOKEN não configurado no Manager" })),
        )
            .into_response());
    };
    let supplied = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .unwrap_or("")
        .trim();
    if constant_time_eq(supplied, &expected) {
        Ok(())
    } else {
        Err((
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "token interno inválido" })),
        )
            .into_response())
    }
}

fn constant_time_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut diff = (a.len() ^ b.len()) as u8;
    let n = a.len().max(b.len());
    for i in 0..n {
        diff |= a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0);
    }
    diff == 0
}

fn expand_path(base: &Path, raw: &str) -> PathBuf {
    let raw = raw.trim();
    if raw.is_empty() {
        return base.to_path_buf();
    }
    if raw == "~" {
        return base.to_path_buf();
    }
    if let Some(rest) = raw.strip_prefix("~/").or_else(|| raw.strip_prefix("~\\")) {
        return base.join(rest);
    }
    let path = PathBuf::from(raw);
    if path.is_absolute() {
        path
    } else {
        base.join(path)
    }
}

fn resolve_cwd(raw: Option<&str>) -> Result<PathBuf, Response> {
    let base = crate::api::host_home_dir();
    let candidate = expand_path(&base, raw.unwrap_or("."));
    let canonical = std::fs::canonicalize(&candidate).map_err(|e| {
        (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "error": format!("cwd inválido '{}': {e}", candidate.display()) })),
        )
            .into_response()
    })?;
    if !canonical.is_dir() {
        return Err((
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "error": format!("cwd '{}' não é um diretório", canonical.display()) })),
        )
            .into_response());
    }
    Ok(canonical)
}

fn resolve_path(cwd: &Path, raw: &str) -> PathBuf {
    expand_path(cwd, raw)
}

fn truncate_chars(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        return text.to_string();
    }
    let mut out: String = text.chars().take(limit).collect();
    out.push_str("\n[…saída truncada…]");
    out
}

/// Codificação base64 padrão (RFC 4648), sem depender de um crate extra.
fn base64_encode(data: &[u8]) -> String {
    const ALPHABET: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(((data.len() + 2) / 3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[((n >> 18) & 63) as usize] as char);
        out.push(ALPHABET[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// MIME pela assinatura binária — o mesmo conjunto que o orchestrator usa
/// para os anexos enviados pela WebUI.
fn detect_image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        Some("image/jpeg")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else if bytes.starts_with(b"BM") {
        Some("image/bmp")
    } else {
        None
    }
}

// ════════════════════════════════════════════════════════════════════════
// DTOs
// ════════════════════════════════════════════════════════════════════════

#[derive(Deserialize)]
pub struct ReadFileRequest {
    pub path: String,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub offset: Option<usize>,
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Deserialize)]
pub struct ReadImageRequest {
    pub path: String,
    #[serde(default)]
    pub cwd: Option<String>,
}

#[derive(Deserialize)]
pub struct ListDirRequest {
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub cwd: Option<String>,
}

#[derive(Deserialize)]
pub struct GlobRequest {
    pub pattern: String,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub max_results: Option<usize>,
}

#[derive(Deserialize)]
pub struct GrepRequest {
    pub pattern: String,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub max_results: Option<usize>,
    #[serde(default)]
    pub fixed_strings: bool,
}

#[derive(Deserialize)]
pub struct ShellRequest {
    pub command: String,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub timeout_s: Option<u64>,
    /// Chat dono da chamada (preenchido pelo orchestrator; usado para
    /// cancelamento por turno e metadados dos jobs em background).
    #[serde(default)]
    pub chat_id: Option<String>,
}

#[derive(Deserialize)]
pub struct ShellJobRequest {
    pub job_id: String,
    #[serde(default)]
    pub tail_chars: Option<usize>,
}

#[derive(Deserialize, Default)]
pub struct ShellJobsQuery {
    #[serde(default)]
    pub active: bool,
}

#[derive(Deserialize)]
pub struct WriteFileRequest {
    pub path: String,
    pub content: String,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub create_dirs: Option<bool>,
}

#[derive(Deserialize)]
pub struct EditFileRequest {
    pub path: String,
    pub old_string: String,
    pub new_string: String,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub replace_all: bool,
}

// ════════════════════════════════════════════════════════════════════════
// Handlers
// ════════════════════════════════════════════════════════════════════════

pub async fn read_file(
    headers: HeaderMap,
    Json(req): Json<ReadFileRequest>,
) -> Response {
    if let Err(resp) = require_token(&headers) {
        return resp;
    }
    let cwd = match resolve_cwd(req.cwd.as_deref()) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let path = resolve_path(&cwd, &req.path);
    let meta = match tokio::fs::metadata(&path).await {
        Ok(m) => m,
        Err(e) => return err(StatusCode::NOT_FOUND, format!("arquivo não encontrado: {e}")),
    };
    if !meta.is_file() {
        return err(StatusCode::UNPROCESSABLE_ENTITY, "path não é um arquivo");
    }
    if meta.len() > MAX_READ_BYTES {
        return err(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("arquivo grande demais ({} bytes; teto {MAX_READ_BYTES})", meta.len()),
        );
    }
    let bytes = match tokio::fs::read(&path).await {
        Ok(v) => v,
        Err(e) => return err(StatusCode::NOT_FOUND, format!("falha ao ler arquivo: {e}")),
    };
    if bytes.contains(&0) {
        return err(StatusCode::UNPROCESSABLE_ENTITY, "arquivo binário (contém NUL)");
    }
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    let offset = req.offset.unwrap_or(1).max(1);
    let limit = req.limit.unwrap_or(2000).clamp(1, 10_000);
    let start = (offset - 1).min(total);
    let end = (start + limit).min(total);
    let content = lines[start..end].join("\n");
    Json(json!({
        "path": path.to_string_lossy(),
        "offset": offset,
        "limit": limit,
        "total_lines": total,
        "truncated": end < total,
        "content": content,
    }))
    .into_response()
}

/// Lê uma imagem do host e devolve base64 puro para o orchestrator embutir
/// como bloco `image_url` na mensagem da tool `view_image`.
pub async fn read_image(
    headers: HeaderMap,
    Json(req): Json<ReadImageRequest>,
) -> Response {
    if let Err(resp) = require_token(&headers) {
        return resp;
    }
    let cwd = match resolve_cwd(req.cwd.as_deref()) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let path = resolve_path(&cwd, &req.path);
    let meta = match tokio::fs::metadata(&path).await {
        Ok(m) => m,
        Err(e) => return err(StatusCode::NOT_FOUND, format!("imagem não encontrada: {e}")),
    };
    if !meta.is_file() {
        return err(StatusCode::UNPROCESSABLE_ENTITY, "path não é um arquivo");
    }
    if meta.len() > MAX_IMAGE_BYTES {
        return err(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("imagem grande demais ({} bytes; teto {MAX_IMAGE_BYTES})", meta.len()),
        );
    }
    let bytes = match tokio::fs::read(&path).await {
        Ok(v) => v,
        Err(e) => return err(StatusCode::NOT_FOUND, format!("falha ao ler imagem: {e}")),
    };
    let mime = match detect_image_mime(&bytes) {
        Some(m) => m,
        None => return err(
            StatusCode::UNPROCESSABLE_ENTITY,
            "formato de imagem não suportado (use PNG, JPEG, GIF, WEBP ou BMP)",
        ),
    };
    Json(json!({
        "path": path.to_string_lossy(),
        "mime": mime,
        "size": bytes.len(),
        "base64": base64_encode(&bytes),
    }))
    .into_response()
}

pub async fn list_dir(
    headers: HeaderMap,
    Json(req): Json<ListDirRequest>,
) -> Response {
    if let Err(resp) = require_token(&headers) {
        return resp;
    }
    let cwd = match resolve_cwd(req.cwd.as_deref()) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let path = resolve_path(&cwd, req.path.as_deref().unwrap_or("."));
    let mut rd = match tokio::fs::read_dir(&path).await {
        Ok(v) => v,
        Err(e) => return err(StatusCode::NOT_FOUND, format!("diretório não encontrado: {e}")),
    };
    let mut entries = Vec::new();
    while let Ok(Some(entry)) = rd.next_entry().await {
        if entries.len() >= 2000 {
            break;
        }
        let meta = entry.metadata().await.ok();
        entries.push(json!({
            "name": entry.file_name().to_string_lossy(),
            "path": entry.path().to_string_lossy(),
            "is_dir": meta.as_ref().map(|m| m.is_dir()).unwrap_or(false),
            "size": meta.map(|m| m.len()).unwrap_or(0),
        }));
    }
    entries.sort_by(|a, b| {
        a["name"].as_str().unwrap_or("").cmp(b["name"].as_str().unwrap_or(""))
    });
    Json(json!({
        "path": path.to_string_lossy(),
        "count": entries.len(),
        "entries": entries,
    }))
    .into_response()
}

pub async fn glob_files(
    headers: HeaderMap,
    Json(req): Json<GlobRequest>,
) -> Response {
    if let Err(resp) = require_token(&headers) {
        return resp;
    }
    let cwd = match resolve_cwd(req.cwd.as_deref()) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let pattern = if Path::new(&req.pattern).is_absolute() {
        req.pattern.clone()
    } else {
        cwd.join(&req.pattern).to_string_lossy().into_owned()
    };
    let max = req.max_results.unwrap_or(500).clamp(1, 5000);
    let paths = match glob::glob(&pattern) {
        Ok(v) => v,
        Err(e) => return err(StatusCode::BAD_REQUEST, format!("pattern inválido: {e}")),
    };
    let mut out = Vec::new();
    for entry in paths.flatten() {
        let meta = std::fs::metadata(&entry).ok();
        out.push(json!({
            "path": entry.to_string_lossy(),
            "is_dir": meta.as_ref().map(|m| m.is_dir()).unwrap_or(false),
            "size": meta.map(|m| m.len()).unwrap_or(0),
        }));
        if out.len() >= max {
            break;
        }
    }
    Json(json!({ "pattern": pattern, "count": out.len(), "matches": out })).into_response()
}

pub async fn grep_files(
    headers: HeaderMap,
    Json(req): Json<GrepRequest>,
) -> Response {
    if let Err(resp) = require_token(&headers) {
        return resp;
    }
    let cwd = match resolve_cwd(req.cwd.as_deref()) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let target = resolve_path(&cwd, req.path.as_deref().unwrap_or("."));
    let max = req.max_results.unwrap_or(200).clamp(1, 2000);
    let fixed = req.fixed_strings;

    let rg = run_search("rg", &cwd, &target, &req.pattern, fixed, max).await;
    let (stdout, stderr, code) = match rg {
        Ok(v) => v,
        Err(_) => match run_search("grep", &cwd, &target, &req.pattern, fixed, max).await {
            Ok(v) => v,
            Err(e) => return err(StatusCode::BAD_GATEWAY, format!("busca indisponível: {e}")),
        },
    };
    if code > 1 {
        return err(
            StatusCode::BAD_GATEWAY,
            format!("busca falhou (código {code}): {}", truncate_chars(&stderr, 2000)),
        );
    }
    let mut matches: Vec<String> = stdout.lines().take(max).map(str::to_string).collect();
    let truncated = stdout.lines().count() > matches.len();
    matches.shrink_to_fit();
    Json(json!({
        "path": target.to_string_lossy(),
        "pattern": req.pattern,
        "count": matches.len(),
        "truncated": truncated,
        "matches": matches,
    }))
    .into_response()
}

pub async fn write_file(
    headers: HeaderMap,
    Json(req): Json<WriteFileRequest>,
) -> Response {
    if let Err(resp) = require_token(&headers) {
        return resp;
    }
    let cwd = match resolve_cwd(req.cwd.as_deref()) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let path = resolve_path(&cwd, &req.path);
    let existed = tokio::fs::metadata(&path).await.is_ok();
    let bytes = req.content.into_bytes();
    if bytes.len() as u64 > MAX_READ_BYTES {
        return err(StatusCode::PAYLOAD_TOO_LARGE, "conteúdo grande demais");
    }
    if req.create_dirs.unwrap_or(true) {
        if let Some(parent) = path.parent() {
            if let Err(e) = tokio::fs::create_dir_all(parent).await {
                return err(StatusCode::UNPROCESSABLE_ENTITY, format!("falha ao criar diretório: {e}"));
            }
        }
    }
    match tokio::fs::write(&path, &bytes).await {
        Ok(()) => Json(json!({
            "ok": true,
            "path": path.to_string_lossy(),
            "bytes": bytes.len(),
            "created": !existed,
        }))
        .into_response(),
        Err(e) => err(StatusCode::UNPROCESSABLE_ENTITY, format!("falha ao gravar arquivo: {e}")),
    }
}

pub async fn edit_file(
    headers: HeaderMap,
    Json(req): Json<EditFileRequest>,
) -> Response {
    if let Err(resp) = require_token(&headers) {
        return resp;
    }
    if req.old_string.is_empty() {
        return err(StatusCode::BAD_REQUEST, "old_string vazio");
    }
    let cwd = match resolve_cwd(req.cwd.as_deref()) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let path = resolve_path(&cwd, &req.path);
    let bytes = match tokio::fs::read(&path).await {
        Ok(v) => v,
        Err(e) => return err(StatusCode::NOT_FOUND, format!("arquivo não encontrado: {e}")),
    };
    if bytes.contains(&0) {
        return err(StatusCode::UNPROCESSABLE_ENTITY, "arquivo binário (contém NUL)");
    }
    let text = String::from_utf8_lossy(&bytes).into_owned();
    let count = text.matches(&req.old_string).count();
    if count == 0 {
        return err(StatusCode::UNPROCESSABLE_ENTITY, "old_string não encontrado no arquivo");
    }
    if count > 1 && !req.replace_all {
        return err(
            StatusCode::CONFLICT,
            format!("old_string aparece {count} vezes; use replace_all=true ou um trecho mais específico"),
        );
    }
    let replaced = if req.replace_all { count } else { 1 };
    let updated = if req.replace_all {
        text.replace(&req.old_string, &req.new_string)
    } else {
        text.replacen(&req.old_string, &req.new_string, 1)
    };
    match tokio::fs::write(&path, updated.as_bytes()).await {
        Ok(()) => Json(json!({
            "ok": true,
            "path": path.to_string_lossy(),
            "replacements": replaced,
            "bytes": updated.len(),
        }))
        .into_response(),
        Err(e) => err(StatusCode::UNPROCESSABLE_ENTITY, format!("falha ao gravar arquivo: {e}")),
    }
}

// ── Árvore de processos (Linux /proc) ──────────────────────────────────
// O shell precisa matar não só o processo principal, mas também filhos e
// netos (builds, uv, wrappers). O `kill_on_drop` do Command só age no bash
// direto; aqui escaneamos /proc por grupo/sessão e descendência para
// encerrar a árvore inteira e detectar jobs vivos mesmo após o líder sair.

#[derive(Clone, Debug)]
struct ProcInfo {
    pid: u32,
    ppid: u32,
    pgrp: u32,
    sid: u32,
    state: char,
    starttime: String,
}

impl ProcInfo {
    fn is_live(&self) -> bool {
        !matches!(self.state, 'Z' | 'X' | 'x')
    }
}

fn parse_proc_stat(pid: u32) -> Option<ProcInfo> {
    let raw = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // comm pode conter espaços/parênteses; começa depois do último ')'.
    let close = raw.rfind(')')?;
    let after: Vec<&str> = raw[close + 1..].split_whitespace().collect();
    let state = after.first()?.chars().next()?;
    let ppid = after.get(1)?.parse().ok()?;
    let pgrp = after.get(2)?.parse().ok()?;
    let sid = after.get(3)?.parse().ok()?;
    let starttime = after.get(19)?.to_string();
    Some(ProcInfo { pid, ppid, pgrp, sid, state, starttime })
}

fn proc_table() -> Vec<ProcInfo> {
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir("/proc") {
        for entry in rd.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            let Ok(pid) = name.parse::<u32>() else { continue };
            if let Some(info) = parse_proc_stat(pid) {
                out.push(info);
            }
        }
    }
    out
}

fn proc_starttime(pid: u32) -> Option<String> {
    parse_proc_stat(pid).map(|p| p.starttime)
}

/// Coleta os processos vivos do job: líder (se ainda for o mesmo, pelo
/// starttime), membros do mesmo pgrupo/sessão e todos os descendentes
/// (filhos/netos) por PPID. Se o PID líder foi reutilizado por outro
/// processo, a árvore antiga é considerada morta (o kernel não reutiliza o
/// número enquanto houver membros do grupo/sessão antigos).
fn collect_process_tree(root_pid: u32, root_start: Option<&str>) -> Vec<ProcInfo> {
    if root_pid == 0 {
        return Vec::new();
    }
    let table = proc_table();
    if let Some(root) = table.iter().find(|p| p.pid == root_pid) {
        if let Some(st) = root_start.filter(|s| !s.trim().is_empty()) {
            if root.starttime != st {
                return Vec::new();
            }
        }
    }
    let mut selected: HashSet<u32> = table
        .iter()
        .filter(|p| {
            p.is_live()
                && (p.pid == root_pid || p.pgrp == root_pid || p.sid == root_pid)
        })
        .map(|p| p.pid)
        .collect();
    if selected.is_empty() {
        return Vec::new();
    }
    loop {
        let before = selected.len();
        for p in &table {
            if p.is_live() && !selected.contains(&p.pid) && selected.contains(&p.ppid) {
                selected.insert(p.pid);
            }
        }
        if selected.len() == before {
            break;
        }
    }
    let mut out: Vec<ProcInfo> = table
        .into_iter()
        .filter(|p| p.is_live() && selected.contains(&p.pid))
        .collect();
    out.sort_by_key(|p| p.pid);
    out
}

fn absorb_tree(root_pid: u32, root_start: Option<&str>, known: &mut HashMap<u32, String>) {
    for p in collect_process_tree(root_pid, root_start) {
        known.insert(p.pid, p.starttime);
    }
}

fn known_live(known: &HashMap<u32, String>) -> Vec<ProcInfo> {
    proc_table()
        .into_iter()
        .filter(|p| {
            p.is_live()
                && known
                    .get(&p.pid)
                    .map(|st| *st == p.starttime)
                    .unwrap_or(false)
        })
        .collect()
}

fn signal_group(root_pid: u32, sig: &str) {
    if root_pid == 0 {
        return;
    }
    let _ = std::process::Command::new("kill")
        .args([sig, &format!("-{root_pid}")])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

fn signal_pids(pids: &[ProcInfo], sig: &str) {
    for p in pids {
        // Confere o starttime de novo antes do sinal para não atingir um PID
        // reaproveitado por outro processo.
        if let Some(cur) = parse_proc_stat(p.pid) {
            if cur.starttime == p.starttime && cur.is_live() {
                let _ = std::process::Command::new("kill")
                    .args([sig, &p.pid.to_string()])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }
        }
    }
}

async fn terminate_process_tree(root_pid: u32, root_start: Option<String>) {
    let mut known: HashMap<u32, String> = HashMap::new();
    absorb_tree(root_pid, root_start.as_deref(), &mut known);
    if known_live(&known).is_empty() {
        return;
    }
    signal_group(root_pid, "-TERM");
    let live = known_live(&known);
    signal_pids(&live, "-TERM");
    for _ in 0..12 {
        tokio::time::sleep(Duration::from_millis(60)).await;
        absorb_tree(root_pid, root_start.as_deref(), &mut known);
        let live = known_live(&known);
        if live.is_empty() {
            return;
        }
        signal_pids(&live, "-TERM");
    }
    signal_group(root_pid, "-KILL");
    let live = known_live(&known);
    signal_pids(&live, "-KILL");
    for _ in 0..20 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        absorb_tree(root_pid, root_start.as_deref(), &mut known);
        let live = known_live(&known);
        if live.is_empty() {
            break;
        }
        signal_pids(&live, "-KILL");
    }
}

fn terminate_process_tree_sync(root_pid: u32, root_start: Option<&str>) {
    let mut known: HashMap<u32, String> = HashMap::new();
    absorb_tree(root_pid, root_start, &mut known);
    if known_live(&known).is_empty() {
        return;
    }
    signal_group(root_pid, "-TERM");
    let live = known_live(&known);
    signal_pids(&live, "-TERM");
    std::thread::sleep(Duration::from_millis(120));
    absorb_tree(root_pid, root_start, &mut known);
    let live = known_live(&known);
    if !live.is_empty() {
        signal_group(root_pid, "-KILL");
        signal_pids(&live, "-KILL");
    }
}

// Shells SÍNCRONOS ativos por chat: o cancelamento de turno derruba só
// estes (o job background é setsid/arquivo e continua vivo até terminar ou
// ser encerrado manualmente).
static ACTIVE_SYNC_SHELLS: LazyLock<Mutex<HashMap<String, Vec<(u32, String)>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

struct SyncChatGuard {
    chat_id: String,
    pid: u32,
}

impl SyncChatGuard {
    fn register(chat_id: Option<&str>, pid: u32, starttime: Option<&str>) -> Option<Self> {
        let chat = chat_id?.trim();
        if chat.is_empty() || pid == 0 {
            return None;
        }
        let entry = (pid, starttime.unwrap_or("").to_string());
        let mut map = ACTIVE_SYNC_SHELLS
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        map.entry(chat.to_string()).or_default().push(entry);
        Some(Self { chat_id: chat.to_string(), pid })
    }
}

impl Drop for SyncChatGuard {
    fn drop(&mut self) {
        let mut map = ACTIVE_SYNC_SHELLS
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if let Some(list) = map.get_mut(&self.chat_id) {
            list.retain(|(pid, _)| *pid != self.pid);
            if list.is_empty() {
                map.remove(&self.chat_id);
            }
        }
    }
}

/// Encerra todos os shells síncronos ativos do chat (turno cancelado).
/// Retorna quantos shells estavam registrados. Jobs background não entram
/// aqui.
pub async fn cancel_chat_shells(chat_id: &str) -> usize {
    let cid = chat_id.trim();
    if cid.is_empty() {
        return 0;
    }
    let entries = {
        let mut map = ACTIVE_SYNC_SHELLS
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        map.remove(cid).unwrap_or_default()
    };
    let count = entries.len();
    for (pid, starttime) in entries {
        let start = if starttime.trim().is_empty() {
            None
        } else {
            Some(starttime)
        };
        terminate_process_tree(pid, start).await;
    }
    count
}

/// Mata a árvore se a future do shell for cancelada/dropada (cliente
/// desconectou, task abortada). No caminho normal é desarmado.
struct ProcessTreeGuard {
    pid: u32,
    starttime: Option<String>,
    armed: bool,
}

impl ProcessTreeGuard {
    fn new(pid: u32, starttime: Option<String>) -> Self {
        Self { pid, starttime, armed: pid != 0 }
    }
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ProcessTreeGuard {
    fn drop(&mut self) {
        if self.armed {
            terminate_process_tree_sync(self.pid, self.starttime.as_deref());
        }
    }
}

struct SyncShellOutcome {
    success: bool,
    exit_code: Option<i32>,
    timed_out: bool,
    stdout: Vec<u8>,
    stderr: String,
    duration_ms: u64,
}

async fn run_shell_command(
    command: &str,
    cwd: &Path,
    timeout_s: u64,
    chat_id: Option<&str>,
) -> Result<SyncShellOutcome, std::io::Error> {
    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut c = Command::new("cmd");
        c.args(["/C", command]);
        c
    };
    #[cfg(not(target_os = "windows"))]
    let mut cmd = {
        let mut c = Command::new("bash");
        c.args(["-lc", command]);
        c
    };
    cmd.current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(false);
    // O bash vira líder do próprio grupo: filhos/netos herdam o pgrp e são
    // encerrados juntos com `kill -<pgid>`.
    #[cfg(unix)]
    cmd.as_std_mut().process_group(0);

    let started = Instant::now();
    let mut child = cmd.spawn()?;
    let pid = child.id().unwrap_or(0);
    let start = proc_starttime(pid);
    let mut guard = ProcessTreeGuard::new(pid, start.clone());
    let _sync_chat_guard = SyncChatGuard::register(chat_id, pid, start.as_deref());
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_task = tokio::spawn(async move {
        let mut buf = Vec::new();
        if let Some(mut s) = stdout_pipe {
            let _ = s.read_to_end(&mut buf).await;
        }
        buf
    });
    let stderr_task = tokio::spawn(async move {
        let mut buf = Vec::new();
        if let Some(mut s) = stderr_pipe {
            let _ = s.read_to_end(&mut buf).await;
        }
        buf
    });

    let deadline = Instant::now() + Duration::from_secs(timeout_s);
    let mut wait_res: Option<Result<std::process::ExitStatus, std::io::Error>> = None;
    let mut timed_out = false;
    {
        let wait_fut = child.wait();
        tokio::pin!(wait_fut);
        loop {
            tokio::select! {
                res = &mut wait_fut => {
                    wait_res = Some(res);
                    break;
                }
                _ = tokio::time::sleep(Duration::from_millis(100)) => {
                    if Instant::now() >= deadline {
                        timed_out = true;
                        break;
                    }
                }
            }
        }
    }

    if timed_out {
        terminate_process_tree(pid, start).await;
        let _ = child.wait().await;
        guard.disarm();
        stdout_task.abort();
        stderr_task.abort();
        return Ok(SyncShellOutcome {
            success: false,
            exit_code: None,
            timed_out: true,
            stdout: Vec::new(),
            stderr: format!("timeout após {timeout_s}s"),
            duration_ms: started.elapsed().as_millis() as u64,
        });
    }

    let status = wait_res
        .unwrap_or_else(|| {
            Err(std::io::Error::new(
                std::io::ErrorKind::Other,
                "wait do shell falhou sem resultado",
            ))
        })?;
    // O comando principal saiu; se sobrou algum filho/neto no grupo (ex.:
    // `sleep 30 &`), encerra para não deixar órfãos rodando.
    terminate_process_tree(pid, start).await;
    guard.disarm();
    let stdout = match tokio::time::timeout(Duration::from_secs(2), stdout_task).await {
        Ok(Ok(v)) => v,
        _ => Vec::new(),
    };
    let stderr = match tokio::time::timeout(Duration::from_secs(2), stderr_task).await {
        Ok(Ok(v)) => String::from_utf8_lossy(&v).into_owned(),
        _ => String::new(),
    };
    Ok(SyncShellOutcome {
        success: status.success(),
        exit_code: status.code(),
        timed_out: false,
        stdout,
        stderr,
        duration_ms: started.elapsed().as_millis() as u64,
    })
}

pub async fn shell(
    headers: HeaderMap,
    Json(req): Json<ShellRequest>,
) -> Response {
    if let Err(resp) = require_token(&headers) {
        return resp;
    }
    if req.command.trim().is_empty() {
        return err(StatusCode::BAD_REQUEST, "command vazio");
    }
    let cwd = match resolve_cwd(req.cwd.as_deref()) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let timeout_s = match req.timeout_s {
        Some(t) if t > 0 => t,
        _ => {
            return err(
                StatusCode::BAD_REQUEST,
                "timeout_s obrigatório e deve ser > 0 (segundos)",
            )
        }
    };

    match run_shell_command(&req.command, &cwd, timeout_s, req.chat_id.as_deref()).await {
        Ok(out) => {
            let stdout = truncate_chars(&String::from_utf8_lossy(&out.stdout), MAX_OUTPUT_CHARS);
            let stderr = truncate_chars(&out.stderr, MAX_OUTPUT_CHARS);
            Json(json!({
                "ok": out.success,
                "exit_code": out.exit_code,
                "timed_out": out.timed_out,
                "duration_ms": out.duration_ms,
                "cwd": cwd.to_string_lossy(),
                "stdout": stdout,
                "stderr": stderr,
            }))
            .into_response()
        }
        Err(e) => err(StatusCode::BAD_GATEWAY, format!("falha ao executar shell: {e}")),
    }
}

// ════════════════════════════════════════════════════════════════════════
// Shell em background (job desacoplado do Manager)
// ════════════════════════════════════════════════════════════════════════
// O processo nasce via setsid (nova sessão, sem terminal controlador) com
// stdout/stderr redirecionados para arquivos em
// ~/.cache/alpha-ai/shell-jobs/<job_id>/. Sobrevive a restart do Manager e
// do orchestrator: o estado é só arquivo (pid, starttime, exit_code, log).
// O status confere /proc/<pid>/stat (campo starttime) para não confundir
// um pid reutilizado com o job original.

static SHELL_JOB_COUNTER: AtomicU64 = AtomicU64::new(0);

fn shell_jobs_dir() -> PathBuf {
    crate::api::host_home_dir()
        .join(".cache")
        .join("alpha-ai")
        .join("shell-jobs")
}

fn shell_job_dir(job_id: &str) -> Option<PathBuf> {
    // job_id é gerado aqui (timestamp+contador); qualquer coisa fora do
    // alfabeto esperado é rejeitada para não virar path traversal.
    if job_id.is_empty()
        || job_id.len() > 64
        || !job_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return None;
    }
    Some(shell_jobs_dir().join(job_id))
}

fn new_shell_job_id() -> String {
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let seq = SHELL_JOB_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{now_ms:x}-{seq:x}")
}

fn shell_job_read_pid(dir: &Path) -> Option<(u32, String)> {
    let raw = std::fs::read_to_string(dir.join("pid")).ok()?;
    let mut parts = raw.split_whitespace();
    let pid: u32 = parts.next()?.parse().ok()?;
    let starttime = parts.next().unwrap_or("").to_string();
    Some((pid, starttime))
}

fn now_secs_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn shell_job_meta(dir: &Path) -> serde_json::Value {
    std::fs::read_to_string(dir.join("meta.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        .unwrap_or_else(|| json!({}))
}

/// Árvore viva do job de background: inclui o líder e filhos/netos que
/// herdaram o grupo/sessão (mesmo que o líder já tenha saído e eles tenham
/// sido reparentados). Vazio = job realmente terminado.
fn shell_job_tree(dir: &Path) -> (Option<u32>, Vec<ProcInfo>) {
    let Some((pid, starttime)) = shell_job_read_pid(dir) else {
        return (None, Vec::new());
    };
    let start = if starttime.trim().is_empty() {
        None
    } else {
        Some(starttime.as_str())
    };
    (Some(pid), collect_process_tree(pid, start))
}

fn shell_job_exit_code(dir: &Path) -> Option<i32> {
    std::fs::read_to_string(dir.join("exit_code"))
        .ok()?
        .trim()
        .parse()
        .ok()
}

fn shell_job_tail(dir: &Path, tail_chars: usize) -> String {
    let raw = std::fs::read(dir.join("log")).unwrap_or_default();
    let text = String::from_utf8_lossy(&raw).into_owned();
    let total = text.chars().count();
    if total <= tail_chars {
        return text;
    }
    let skip = total - tail_chars;
    let tail: String = text.chars().skip(skip).collect();
    format!("[…{skip} chars anteriores omitidos…]\n{tail}")
}

fn shell_job_status_json(dir: &Path, job_id: &str, tail_chars: usize) -> serde_json::Value {
    let (root_pid, tree) = shell_job_tree(dir);
    let pids: Vec<u32> = tree.iter().map(|p| p.pid).collect();
    let main_alive = root_pid
        .map(|rp| tree.iter().any(|p| p.pid == rp))
        .unwrap_or(false);
    let exit_code = shell_job_exit_code(dir);
    // Enquanto qualquer filho/neto do job estiver vivo o job continua
    // "running", mesmo que o líder já tenha saído e deixado exit_code.
    let status = if !pids.is_empty() {
        "running"
    } else if exit_code.is_some() {
        "done"
    } else {
        "unknown"
    };
    let meta = shell_job_meta(dir);
    json!({
        "ok": true,
        "job_id": job_id,
        "status": status,
        "pid": root_pid,
        "main_pid": root_pid,
        "pids": pids,
        "main_exited": root_pid.map(|_| !main_alive).unwrap_or(false),
        "exit_code": exit_code,
        "log_path": dir.join("log").to_string_lossy(),
        "stdout_tail": shell_job_tail(dir, tail_chars),
        "stderr_tail": "",
        "command": meta.get("command").cloned().unwrap_or(serde_json::Value::Null),
        "cwd": meta.get("cwd").cloned().unwrap_or(serde_json::Value::Null),
        "chat_id": meta.get("chat_id").cloned().unwrap_or(serde_json::Value::Null),
        "created_at": meta.get("created_at").cloned().unwrap_or(serde_json::Value::Null),
    })
}

struct StartedShellJob {
    job_id: String,
    pid: Option<u32>,
    log_path: PathBuf,
}

async fn start_background_shell(
    command: &str,
    cwd: &Path,
    chat_id: Option<&str>,
) -> Result<StartedShellJob, String> {
    let job_id = new_shell_job_id();
    let dir = shell_job_dir(&job_id).ok_or_else(|| "job_id inválido".to_string())?;
    tokio::fs::create_dir_all(&dir)
        .await
        .map_err(|e| format!("falha ao criar diretório do job: {e}"))?;
    let log_path = dir.join("log");
    let pid_path = dir.join("pid");
    let exit_path = dir.join("exit_code");
    // Wrapper: grava pid/starttime do bash interno e o exit_code ao terminar.
    // O setsid externo garante sessão própria (kill do grupo derruba filhos).
    // awk lê o campo 22 de /proc/$$/stat (starttime) para detectar pid reusado.
    let inner = format!(
        "pid=$$; st=$(awk '{{print $22}}' /proc/$pid/stat 2>/dev/null); \
         echo \"$pid $st\" > {}; ( {} ) > {} 2>&1; echo $? > {}",
        sh_quote(&pid_path.to_string_lossy()),
        command,
        sh_quote(&log_path.to_string_lossy()),
        sh_quote(&exit_path.to_string_lossy()),
    );
    let mut cmd = Command::new("setsid");
    #[cfg(target_os = "windows")]
    {
        cmd = Command::new("cmd");
        cmd.args(["/C", command]);
    }
    #[cfg(not(target_os = "windows"))]
    cmd.args(["bash", "-lc", &inner]);
    cmd.current_dir(&cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(false);
    cmd.spawn()
        .map_err(|e| format!("falha ao iniciar shell em background: {e}"))?;
    // O pid/starttime são gravados pelo wrapper; dá uma janela curta para o
    // arquivo aparecer antes de responder.
    for _ in 0..20 {
        if pid_path.exists() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let pid = shell_job_read_pid(&dir).map(|(p, _)| p);
    let meta = json!({
        "job_id": job_id,
        "command": command,
        "cwd": cwd.to_string_lossy(),
        "chat_id": chat_id,
        "created_at": now_secs_f64(),
        "log_path": log_path.to_string_lossy(),
    });
    let _ = std::fs::write(
        dir.join("meta.json"),
        serde_json::to_vec_pretty(&meta).unwrap_or_default(),
    );
    Ok(StartedShellJob { job_id, pid, log_path })
}

pub async fn shell_background(
    headers: HeaderMap,
    Json(req): Json<ShellRequest>,
) -> Response {
    if let Err(resp) = require_token(&headers) {
        return resp;
    }
    if req.command.trim().is_empty() {
        return err(StatusCode::BAD_REQUEST, "command vazio");
    }
    let cwd = match resolve_cwd(req.cwd.as_deref()) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    match start_background_shell(&req.command, &cwd, req.chat_id.as_deref()).await {
        Ok(job) => Json(json!({
            "ok": true,
            "job_id": job.job_id,
            "status": "running",
            "pid": job.pid,
            "cwd": cwd.to_string_lossy(),
            "log_path": job.log_path.to_string_lossy(),
        }))
        .into_response(),
        Err(e) => err(StatusCode::BAD_GATEWAY, e),
    }
}

pub async fn shell_status(
    headers: HeaderMap,
    Json(req): Json<ShellJobRequest>,
) -> Response {
    if let Err(resp) = require_token(&headers) {
        return resp;
    }
    let Some(dir) = shell_job_dir(&req.job_id) else {
        return err(StatusCode::BAD_REQUEST, "job_id inválido");
    };
    if !dir.is_dir() {
        return err(StatusCode::NOT_FOUND, "job não encontrado");
    }
    let tail = req.tail_chars.unwrap_or(8000).min(200_000);
    Json(shell_job_status_json(&dir, &req.job_id, tail)).into_response()
}

async fn kill_shell_job(dir: &Path) {
    let Some((pid, starttime)) = shell_job_read_pid(dir) else {
        return;
    };
    let start = if starttime.trim().is_empty() {
        None
    } else {
        Some(starttime)
    };
    terminate_process_tree(pid, start).await;
}

pub async fn shell_kill(
    headers: HeaderMap,
    Json(req): Json<ShellJobRequest>,
) -> Response {
    if let Err(resp) = require_token(&headers) {
        return resp;
    }
    let Some(dir) = shell_job_dir(&req.job_id) else {
        return err(StatusCode::BAD_REQUEST, "job_id inválido");
    };
    if !dir.is_dir() {
        return err(StatusCode::NOT_FOUND, "job não encontrado");
    };
    kill_shell_job(&dir).await;
    let tail = req.tail_chars.unwrap_or(8000).min(200_000);
    Json(shell_job_status_json(&dir, &req.job_id, tail)).into_response()
}

fn list_shell_jobs(active_only: bool) -> Vec<serde_json::Value> {
    let mut jobs: Vec<serde_json::Value> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(shell_jobs_dir()) {
        for entry in rd.flatten() {
            let Some(name) = entry.file_name().to_str().map(str::to_string) else {
                continue;
            };
            if shell_job_dir(&name).is_none() {
                continue;
            }
            let dir = entry.path();
            if !dir.is_dir() {
                continue;
            }
            let st = shell_job_status_json(&dir, &name, 0);
            if active_only && st.get("status").and_then(|v| v.as_str()) != Some("running") {
                continue;
            }
            jobs.push(st);
        }
    }
    jobs.sort_by(|a, b| {
        let ca = a.get("created_at").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let cb = b.get("created_at").and_then(|v| v.as_f64()).unwrap_or(0.0);
        cb.partial_cmp(&ca).unwrap_or(std::cmp::Ordering::Equal)
    });
    jobs
}

/// Lista jobs de shell em background conhecidos pelo Manager. `active=1`
/// filtra só os que ainda têm processo (líder ou filhos/netos) vivo.
pub async fn shell_jobs(
    headers: HeaderMap,
    Query(q): Query<ShellJobsQuery>,
) -> Response {
    if let Err(resp) = require_token(&headers) {
        return resp;
    }
    let jobs = list_shell_jobs(q.active);
    Json(json!({ "ok": true, "jobs": jobs })).into_response()
}

/// Aspas simples de shell para um caminho (escapa aspas internas).
fn sh_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

// ════════════════════════════════════════════════════════════════════════
// Helpers
// ════════════════════════════════════════════════════════════════════════

async fn run_search(
    bin: &str,
    cwd: &Path,
    target: &Path,
    pattern: &str,
    fixed: bool,
    max: usize,
) -> Result<(String, String, i32), std::io::Error> {
    let mut cmd = Command::new(bin);
    cmd.current_dir(cwd);
    if bin == "rg" {
        cmd.args([
            "--no-heading",
            "--line-number",
            "--color",
            "never",
            "--max-count",
            "500",
        ]);
        if fixed {
            cmd.arg("--fixed-strings");
        }
        cmd.arg("--").arg(pattern).arg(target);
    } else {
        cmd.args(["-R", "-n", "-I"]);
        if fixed {
            cmd.arg("-F");
        }
        cmd.arg("--").arg(pattern).arg(target);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let out = cmd.output().await?;
    let stdout = String::from_utf8_lossy(&out.stdout)
        .lines()
        .take(max)
        .collect::<Vec<_>>()
        .join("\n");
    Ok((
        stdout,
        String::from_utf8_lossy(&out.stderr).into_owned(),
        out.status.code().unwrap_or(-1),
    ))
}

fn err(status: StatusCode, message: impl Into<String>) -> Response {
    (status, Json(json!({ "error": message.into() }))).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_pad_and_alphabet() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foob"), "Zm9vYg==");
        assert_eq!(base64_encode(b"fooba"), "Zm9vYmE=");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn detects_supported_image_mime() {
        assert_eq!(detect_image_mime(b"\x89PNG\r\n\x1a\nrest"), Some("image/png"));
        assert_eq!(detect_image_mime(b"\xff\xd8\xff\xe0rest"), Some("image/jpeg"));
        assert_eq!(detect_image_mime(b"GIF89arest"), Some("image/gif"));
        assert_eq!(detect_image_mime(b"BMrest"), Some("image/bmp"));
        let webp = b"RIFF\x00\x00\x00\x00WEBPVP8 ";
        assert_eq!(detect_image_mime(webp), Some("image/webp"));
        assert_eq!(detect_image_mime(b"not an image"), None);
    }

    fn test_tmp_dir(tag: &str) -> PathBuf {
        let seq = SHELL_JOB_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ava-shell-{tag}-{}-{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn pid_is_dead(pid: u32) -> bool {
        match parse_proc_stat(pid) {
            Some(p) => !p.is_live(),
            None => true,
        }
    }

    async fn wait_until(mut cond: impl FnMut() -> bool, attempts: usize) -> bool {
        for _ in 0..attempts {
            if cond() {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        false
    }

    #[tokio::test]
    async fn sync_shell_timeout_kills_children_and_grandchildren() {
        let dir = test_tmp_dir("sync-timeout");
        let pidfile = dir.join("child.pid");
        let cmd = format!(
            "sleep 30 & echo $! > {}; sleep 30",
            pidfile.to_string_lossy()
        );
        let out = run_shell_command(&cmd, &dir, 1, None).await.unwrap();
        assert!(out.timed_out);
        assert!(!out.success);
        let pid: u32 = std::fs::read_to_string(&pidfile)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        assert!(
            wait_until(|| pid_is_dead(pid), 40).await,
            "filho do shell síncrono continuou vivo após timeout (pid {pid})"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn sync_shell_cleans_up_background_child_on_normal_exit() {
        let dir = test_tmp_dir("sync-leftover");
        let pidfile = dir.join("child.pid");
        let cmd = format!(
            "sleep 30 & echo $! > {}; echo done",
            pidfile.to_string_lossy()
        );
        let out = run_shell_command(&cmd, &dir, 5, None).await.unwrap();
        assert!(!out.timed_out);
        assert!(out.success);
        assert!(String::from_utf8_lossy(&out.stdout).contains("done"));
        let pid: u32 = std::fs::read_to_string(&pidfile)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        assert!(
            wait_until(|| pid_is_dead(pid), 40).await,
            "filho deixado pelo shell síncrono continuou vivo (pid {pid})"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn background_shell_tracks_descendants_after_leader_exit() {
        let dir = test_tmp_dir("bg-tree");
        let pidfile = dir.join("grandchild.pid");
        let cmd = format!(
            "sh -c 'sleep 30 & echo $! > {}; exit 0'",
            pidfile.to_string_lossy()
        );
        let job = start_background_shell(&cmd, &dir, Some("chat-test"))
            .await
            .unwrap();
        let job_dir = shell_job_dir(&job.job_id).unwrap();
        assert!(wait_until(|| pidfile.exists(), 60).await);
        let grandchild: u32 = std::fs::read_to_string(&pidfile)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        // O wrapper/líder já saiu e gravou exit_code, mas o neto (sleep)
        // continua vivo no grupo/sessão: o status não pode dizer "done".
        assert!(wait_until(|| job_dir.join("exit_code").exists(), 60).await);
        let st = shell_job_status_json(&job_dir, &job.job_id, 0);
        assert_eq!(st["status"], "running", "neto vivo deveria manter running: {st}");
        assert_eq!(st["main_exited"], true, "líder deveria constar como saído: {st}");
        let pids: Vec<u64> = st["pids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert!(pids.contains(&(grandchild as u64)), "pids {pids:?} sem o neto {grandchild}");

        let meta = shell_job_meta(&job_dir);
        assert_eq!(meta["chat_id"], "chat-test");
        assert_eq!(meta["command"], cmd);
        let listed = list_shell_jobs(false);
        assert!(
            listed.iter().any(|j| j["job_id"] == job.job_id),
            "job {job_id} ausente em /host/shell/jobs",
            job_id = job.job_id
        );

        kill_shell_job(&job_dir).await;
        assert!(
            wait_until(|| pid_is_dead(grandchild), 60).await,
            "neto continuou vivo após shell_kill (pid {grandchild})"
        );
        let st2 = shell_job_status_json(&job_dir, &job.job_id, 0);
        assert_ne!(st2["status"], "running", "job ainda consta running: {st2}");
        let active = list_shell_jobs(true);
        assert!(
            !active.iter().any(|j| j["job_id"] == job.job_id),
            "job encerrado ainda aparece em active=1"
        );
        let _ = std::fs::remove_dir_all(&job_dir);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn cancel_chat_kills_sync_shell_but_not_background_job() {
        let dir = test_tmp_dir("cancel-chat");
        let sync_pidfile = dir.join("sync-child.pid");
        let sync_cmd = format!(
            "sleep 30 & echo $! > {}; sleep 30",
            sync_pidfile.to_string_lossy()
        );
        let dir_for_task = dir.clone();
        let sync_task = tokio::spawn(async move {
            let _ = run_shell_command(&sync_cmd, &dir_for_task, 30, Some("chat-a")).await;
        });
        assert!(wait_until(|| sync_pidfile.exists(), 60).await);
        let sync_child: u32 = std::fs::read_to_string(&sync_pidfile)
            .unwrap()
            .trim()
            .parse()
            .unwrap();

        // Outro chat não afeta o shell deste chat.
        assert_eq!(cancel_chat_shells("chat-b").await, 0);
        assert!(!pid_is_dead(sync_child));

        // Job background do MESMO chat não é tocado pelo cancelamento de turno.
        let bg_pidfile = dir.join("bg.pid");
        let bg_cmd = format!(
            "sleep 30 & echo $! > {}; wait",
            bg_pidfile.to_string_lossy()
        );
        let bg_job = start_background_shell(&bg_cmd, &dir, Some("chat-a"))
            .await
            .unwrap();
        let bg_dir = shell_job_dir(&bg_job.job_id).unwrap();
        assert!(wait_until(|| bg_pidfile.exists(), 60).await);
        let bg_child: u32 = std::fs::read_to_string(&bg_pidfile)
            .unwrap()
            .trim()
            .parse()
            .unwrap();

        let killed = cancel_chat_shells("chat-a").await;
        assert!(killed >= 1, "shell síncrono do chat deveria ter sido cancelado");
        assert!(
            wait_until(|| pid_is_dead(sync_child), 60).await,
            "filho do shell síncrono continuou vivo após cancelar o chat"
        );
        let _ = tokio::time::timeout(Duration::from_secs(5), sync_task).await;
        assert!(
            !pid_is_dead(bg_child),
            "job background do chat foi morto pelo cancelamento do turno"
        );

        kill_shell_job(&bg_dir).await;
        assert!(wait_until(|| pid_is_dead(bg_child), 60).await);
        let _ = std::fs::remove_dir_all(&bg_dir);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
