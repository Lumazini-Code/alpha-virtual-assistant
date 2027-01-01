// Alpha AI (AVA) — Autenticação de dispositivo móvel
// Copyright (C) 2026  Felipe lumazini
// SPDX-License-Identifier: AGPL-3.0-or-later
//! Pareamento, tokens de dispositivo, grants de shell e senha do host.
//!
//! O listener móvel (:9011) exige um token de dispositivo em todas as rotas
//! de API. O token nasce no pareamento (código de 6 dígitos gerado no
//! desktop) e é guardado só como SHA-256. O shell (e qualquer tool MCP) não
//! é liberado pelo token: exige um grant assinado por HMAC, emitido aqui
//! depois de uma prova do usuário (biometria ou senha do host).
//!
//! Tabelas (SQLite em Modules/mobile/devices.db):
//!   devices       — id, nome, hash do token, pubkey, escopos, revogação
//!   pair_codes    — hash do código, expiração, tentativas
//!   shell_grants  — grants emitidos (auditoria + anti-replay do challenge)
//!   device_audit  — trilha de pareamento, desbloqueio e comandos
//!   settings      — hash argon2id da senha de desbloqueio de shell

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use argon2::password_hash::rand_core::OsRng as PwOsRng;
use argon2::password_hash::{PasswordHash, PasswordHasher, PasswordVerifier, SaltString};
use argon2::Argon2;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use hmac::{Hmac, Mac};
use rand::RngCore;
use rusqlite::{params, Connection, OptionalExtension};
use sha2::{Digest, Sha256};

type HmacSha256 = Hmac<Sha256>;

const PAIR_CODE_TTL_S: f64 = 120.0;
const PAIR_MAX_ATTEMPTS: i64 = 3;
const GRANT_TTL_S: f64 = 900.0;
const SHELL_PASSWORD_MAX_FAILS: i64 = 5;
const SHELL_PASSWORD_LOCK_S: f64 = 300.0;

fn now_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn sha256_hex(input: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input.as_bytes());
    hex::encode(hasher.finalize())
}

fn random_token() -> String {
    let mut buf = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut buf);
    URL_SAFE_NO_PAD.encode(buf)
}

fn random_code() -> String {
    let n: u32 = rand::Rng::gen_range(&mut rand::thread_rng(), 0..1_000_000);
    format!("{n:06}")
}

/// Comparação em tempo constante (evita timing attack no hash do token).
fn constant_time_eq(a: &str, b: &str) -> bool {
    let a = a.as_bytes();
    let b = b.as_bytes();
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

// ── chave HMAC do grant (compartilhada com o orchestrator) ──────────────────

/// Lê AVA_DEVICE_GRANT_KEY do ambiente ou de Modules/.env; se não existir,
/// gera uma chave e grava no .env (0600) para o container receber no próximo
/// boot. O orchestrator lê a mesma chave (env ou o arquivo montado).
pub fn grant_key(project_root: &Path) -> Vec<u8> {
    if let Ok(k) = std::env::var("AVA_DEVICE_GRANT_KEY") {
        let k = k.trim();
        if !k.is_empty() {
            return k.as_bytes().to_vec();
        }
    }
    let env_path = project_root.join("Modules").join(".env");
    if let Ok(content) = std::fs::read_to_string(&env_path) {
        for line in content.lines() {
            let line = line.trim();
            let line = line.strip_prefix("export ").map(str::trim).unwrap_or(line);
            if let Some(rest) = line.strip_prefix("AVA_DEVICE_GRANT_KEY=") {
                let v = rest.trim().trim_matches('"').trim_matches('\'');
                if !v.is_empty() {
                    return v.as_bytes().to_vec();
                }
            }
        }
    }
    let mut buf = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut buf);
    let key = hex::encode(buf);
    let mut content = std::fs::read_to_string(&env_path).unwrap_or_default();
    if !content.is_empty() && !content.ends_with('\n') {
        content.push('\n');
    }
    content.push_str(&format!("AVA_DEVICE_GRANT_KEY={key}\n"));
    if let Some(parent) = env_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if std::fs::write(&env_path, content).is_ok() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&env_path, std::fs::Permissions::from_mode(0o600));
        }
    }
    key.into_bytes()
}

// ── estado ──────────────────────────────────────────────────────────────────

pub struct DeviceAuth {
    db: Mutex<Connection>,
    project_root: PathBuf,
}

#[derive(Debug, Clone)]
pub struct Device {
    pub id: String,
    pub name: String,
    pub scopes: String,
    pub pubkey: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct DeviceView {
    pub id: String,
    pub name: String,
    pub scopes: String,
    pub created_at: f64,
    pub last_seen: Option<f64>,
    pub revoked: bool,
}

#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct GrantClaims {
    pub device_id: String,
    pub session_id: String,
    pub app_instance_id: String,
    pub exp: f64,
    pub jti: String,
}

impl DeviceAuth {
    pub fn new(project_root: &Path) -> rusqlite::Result<Self> {
        let dir = project_root.join("Modules").join("mobile");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("devices.db");
        let conn = Connection::open(&path)?;
        conn.query_row("PRAGMA journal_mode=WAL", [], |r| r.get::<_, String>(0))?;
        conn.execute_batch("PRAGMA synchronous=NORMAL; PRAGMA foreign_keys = ON;")?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS devices (
                id          TEXT PRIMARY KEY,
                name        TEXT NOT NULL,
                token_hash  TEXT NOT NULL,
                pubkey      TEXT,
                scopes      TEXT NOT NULL DEFAULT 'chat,device',
                created_at  REAL NOT NULL,
                last_seen   REAL,
                revoked_at  REAL
            );
            CREATE TABLE IF NOT EXISTS pair_codes (
                code_hash   TEXT PRIMARY KEY,
                expires_at  REAL NOT NULL,
                used_at     REAL,
                attempts    INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS shell_grants (
                id              TEXT PRIMARY KEY,
                device_id       TEXT NOT NULL,
                session_id      TEXT NOT NULL,
                app_instance_id TEXT NOT NULL,
                exp             REAL NOT NULL,
                created_at      REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS device_audit (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id   TEXT,
                kind        TEXT NOT NULL,
                detail      TEXT,
                created_at  REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS settings (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );",
        )?;
        Ok(Self {
            db: Mutex::new(conn),
            project_root: project_root.to_path_buf(),
        })
    }

    fn conn(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.db.lock().unwrap_or_else(|p| p.into_inner())
    }

    // ── pareamento ──────────────────────────────────────────────────────────

    /// Gera um código de 6 dígitos (uso único, TTL 2 min) e devolve o texto
    /// claro — só o hash fica no banco.
    pub fn create_pair_code(&self) -> rusqlite::Result<String> {
        let code = random_code();
        let hash = sha256_hex(&code);
        let now = now_ts();
        let conn = self.conn();
        conn.execute(
            "DELETE FROM pair_codes WHERE expires_at < ?1 OR used_at IS NOT NULL",
            params![now],
        )?;
        conn.execute(
            "INSERT INTO pair_codes (code_hash, expires_at, attempts) VALUES (?1, ?2, 0)",
            params![hash, now + PAIR_CODE_TTL_S],
        )?;
        Ok(code)
    }

    /// Consome o código e cria o dispositivo. Devolve (device_id, token).
    pub fn pair(
        &self,
        code: &str,
        device_name: &str,
        pubkey: Option<&str>,
    ) -> Result<(String, String), String> {
        let code = code.trim();
        if code.len() != 6 || !code.chars().all(|c| c.is_ascii_digit()) {
            return Err("código inválido".into());
        }
        let hash = sha256_hex(code);
        let now = now_ts();
        let conn = self.conn();
        let row: Option<(f64, Option<f64>, i64)> = conn
            .query_row(
                "SELECT expires_at, used_at, attempts FROM pair_codes WHERE code_hash = ?1",
                params![hash],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        let Some((expires_at, used_at, attempts)) = row else {
            return Err("código inválido".into());
        };
        if used_at.is_some() || expires_at < now {
            return Err("código expirado ou já usado".into());
        }
        if attempts >= PAIR_MAX_ATTEMPTS {
            return Err("código bloqueado".into());
        }
        let device_id = format!("dev_{}", &random_token()[..12]);
        let token = random_token();
        let token_hash = sha256_hex(&token);
        let name = if device_name.trim().is_empty() {
            "Celular".to_string()
        } else {
            device_name.trim().chars().take(64).collect()
        };
        conn.execute(
            "UPDATE pair_codes SET used_at = ?1 WHERE code_hash = ?2",
            params![now, hash],
        )
        .map_err(|e| e.to_string())?;
        conn.execute(
            "INSERT INTO devices (id, name, token_hash, pubkey, scopes, created_at) VALUES (?1, ?2, ?3, ?4, 'chat,device', ?5)",
            params![device_id, name, token_hash, pubkey, now],
        )
        .map_err(|e| e.to_string())?;
        let _ = conn.execute(
            "INSERT INTO device_audit (device_id, kind, detail, created_at) VALUES (?1, 'pair', ?2, ?3)",
            params![device_id, name, now],
        );
        Ok((device_id, token))
    }

    // ── autenticação ────────────────────────────────────────────────────────

    /// Valida o token (hash) e devolve o dispositivo ativo.
    pub fn authenticate(&self, token: &str) -> Option<Device> {
        let token = token.trim();
        if token.is_empty() {
            return None;
        }
        let hash = sha256_hex(token);
        let conn = self.conn();
        let row: Option<(String, String, String, Option<String>, Option<f64>)> = conn
            .query_row(
                "SELECT id, name, scopes, pubkey, revoked_at FROM devices WHERE token_hash = ?1",
                params![hash],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .optional()
            .ok()
            .flatten();
        let (id, name, scopes, pubkey, revoked_at) = row?;
        if revoked_at.is_some() {
            return None;
        }
        let _ = conn.execute(
            "UPDATE devices SET last_seen = ?1 WHERE id = ?2",
            params![now_ts(), id],
        );
        Some(Device {
            id,
            name,
            scopes,
            pubkey,
        })
    }

    pub fn list_devices(&self) -> Vec<DeviceView> {
        let conn = self.conn();
        let mut stmt = match conn.prepare(
            "SELECT id, name, scopes, created_at, last_seen, revoked_at FROM devices ORDER BY created_at DESC",
        ) {
            Ok(s) => s,
            Err(_) => return Vec::new(),
        };
        let rows = stmt.query_map([], |r| {
            Ok(DeviceView {
                id: r.get(0)?,
                name: r.get(1)?,
                scopes: r.get(2)?,
                created_at: r.get(3)?,
                last_seen: r.get(4)?,
                revoked: r.get::<_, Option<f64>>(5)?.is_some(),
            })
        });
        match rows {
            Ok(iter) => iter.filter_map(|r| r.ok()).collect(),
            Err(_) => Vec::new(),
        }
    }

    /// Registra/atualiza a pubkey biométrica do dispositivo. O pareamento
    /// pode ter acontecido antes de a chave existir no Keystore (pubkey NULL),
    /// então o app reenvia a pubkey ao abrir.
    pub fn set_pubkey(&self, device_id: &str, pubkey: &str) -> bool {
        let pk = pubkey.trim();
        if pk.is_empty() || pk.len() > 512 {
            return false;
        }
        let conn = self.conn();
        let n = conn
            .execute(
                "UPDATE devices SET pubkey = ?1 WHERE id = ?2 AND revoked_at IS NULL",
                params![pk, device_id],
            )
            .unwrap_or(0);
        if n > 0 {
            let _ = conn.execute(
                "INSERT INTO device_audit (device_id, kind, detail, created_at) VALUES (?1, 'pubkey', '', ?2)",
                params![device_id, now_ts()],
            );
        }
        n > 0
    }

    pub fn revoke(&self, device_id: &str) -> bool {
        let conn = self.conn();
        let n = conn
            .execute(
                "UPDATE devices SET revoked_at = ?1 WHERE id = ?2 AND revoked_at IS NULL",
                params![now_ts(), device_id],
            )
            .unwrap_or(0);
        if n > 0 {
            let _ = conn.execute(
                "INSERT INTO device_audit (device_id, kind, detail, created_at) VALUES (?1, 'revoke', '', ?2)",
                params![device_id, now_ts()],
            );
        }
        n > 0
    }

    // ── senha de desbloqueio de shell ───────────────────────────────────────

    pub fn set_shell_password(&self, password: &str) -> Result<(), String> {
        if password.len() < 6 {
            return Err("a senha precisa de pelo menos 6 caracteres".into());
        }
        let salt = SaltString::generate(&mut PwOsRng);
        let hash = Argon2::default()
            .hash_password(password.as_bytes(), &salt)
            .map_err(|e| format!("argon2: {e}"))?
            .to_string();
        let conn = self.conn();
        conn.execute(
            "INSERT INTO settings (key, value) VALUES ('shell_password_hash', ?1) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![hash],
        )
        .map_err(|e| e.to_string())?;
        let _ = conn.execute(
            "INSERT INTO device_audit (device_id, kind, detail, created_at) VALUES (NULL, 'shell_password_set', '', ?1)",
            params![now_ts()],
        );
        Ok(())
    }

    pub fn has_shell_password(&self) -> bool {
        let conn = self.conn();
        conn.query_row(
            "SELECT value FROM settings WHERE key = 'shell_password_hash'",
            [],
            |r| r.get::<_, String>(0),
        )
        .optional()
        .ok()
        .flatten()
        .map(|v| !v.is_empty())
        .unwrap_or(false)
    }

    /// Verifica a senha com rate limit (5 falhas → bloqueio de 5 min).
    pub fn verify_shell_password(&self, password: &str) -> Result<bool, String> {
        let conn = self.conn();
        let hash: Option<String> = conn
            .query_row(
                "SELECT value FROM settings WHERE key = 'shell_password_hash'",
                [],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        let Some(hash) = hash else {
            return Err("senha de desbloqueio não configurada no host".into());
        };
        let since = now_ts() - SHELL_PASSWORD_LOCK_S;
        let fails: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM device_audit WHERE kind = 'shell_password_fail' AND created_at > ?1",
                params![since],
                |r| r.get(0),
            )
            .unwrap_or(0);
        if fails >= SHELL_PASSWORD_MAX_FAILS {
            return Err("muitas tentativas — aguarde 5 minutos".into());
        }
        let parsed = PasswordHash::new(&hash).map_err(|e| format!("hash inválido: {e}"))?;
        let ok = Argon2::default()
            .verify_password(password.as_bytes(), &parsed)
            .is_ok();
        if !ok {
            let _ = conn.execute(
                "INSERT INTO device_audit (device_id, kind, detail, created_at) VALUES (NULL, 'shell_password_fail', '', ?1)",
                params![now_ts()],
            );
        }
        Ok(ok)
    }

    // ── grants de shell ─────────────────────────────────────────────────────

    /// Emite um grant assinado por HMAC para (device, sessão, instância).
    pub fn issue_grant(
        &self,
        device_id: &str,
        session_id: &str,
        app_instance_id: &str,
    ) -> Result<String, String> {
        let jti = random_token();
        let exp = now_ts() + GRANT_TTL_S;
        let claims = GrantClaims {
            device_id: device_id.to_string(),
            session_id: session_id.to_string(),
            app_instance_id: app_instance_id.to_string(),
            exp,
            jti: jti.clone(),
        };
        let payload = serde_json::to_vec(&claims).map_err(|e| e.to_string())?;
        let payload_b64 = URL_SAFE_NO_PAD.encode(&payload);
        let key = grant_key(&self.project_root);
        let mut mac = HmacSha256::new_from_slice(&key).map_err(|e| e.to_string())?;
        mac.update(payload_b64.as_bytes());
        let sig = URL_SAFE_NO_PAD.encode(mac.finalize().into_bytes());
        let token = format!("{payload_b64}.{sig}");
        let conn = self.conn();
        conn.execute(
            "INSERT INTO shell_grants (id, device_id, session_id, app_instance_id, exp, created_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![jti, device_id, session_id, app_instance_id, exp, now_ts()],
        )
        .map_err(|e| e.to_string())?;
        let _ = conn.execute(
            "INSERT INTO device_audit (device_id, kind, detail, created_at) VALUES (?1, 'shell_grant', ?2, ?3)",
            params![device_id, session_id, now_ts()],
        );
        Ok(token)
    }

    /// Registra o uso de um challenge (anti-replay). Devolve false se já usado.
    /// Grant curto para a pasta do host (escolher cwd pelo celular).
    ///
    /// Reusa o mesmo HMAC dos grants de shell, com session_id/app_instance_id
    /// fixos em "cwd" — assim verify_grant valida e o escopo fica explícito.
    pub fn issue_cwd_grant(&self, device_id: &str) -> Result<String, String> {
        self.issue_grant(device_id, "cwd", "cwd")
    }

    /// Confere um grant de cwd: assinatura, expiração e escopo "cwd".
    pub fn verify_cwd_grant(&self, token: &str) -> Option<GrantClaims> {
        let claims = verify_grant(&self.project_root, token)?;
        if claims.session_id != "cwd" || claims.app_instance_id != "cwd" {
            return None;
        }
        Some(claims)
    }

    pub fn consume_challenge(&self, challenge_id: &str) -> bool {
        let conn = self.conn();
        let n = conn
            .execute(
                "INSERT OR IGNORE INTO settings (key, value) VALUES (?1, ?2)",
                params![format!("challenge:{challenge_id}"), now_ts().to_string()],
            )
            .unwrap_or(0);
        let _ = conn.execute(
            "DELETE FROM settings WHERE key LIKE 'challenge:%' AND CAST(value AS REAL) < ?1",
            params![now_ts() - 3600.0],
        );
        n > 0
    }

    pub fn audit(&self, device_id: Option<&str>, kind: &str, detail: &str) {
        let conn = self.conn();
        let _ = conn.execute(
            "INSERT INTO device_audit (device_id, kind, detail, created_at) VALUES (?1, ?2, ?3, ?4)",
            params![device_id, kind, detail, now_ts()],
        );
    }

    pub fn recent_audit(&self, limit: usize) -> Vec<(String, String, String, f64)> {
        let conn = self.conn();
        let mut stmt = match conn.prepare(
            "SELECT COALESCE(device_id, ''), kind, COALESCE(detail, ''), created_at FROM device_audit ORDER BY id DESC LIMIT ?1",
        ) {
            Ok(s) => s,
            Err(_) => return Vec::new(),
        };
        let rows = stmt.query_map(params![limit as i64], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
        });
        match rows {
            Ok(iter) => iter.filter_map(|r| r.ok()).collect(),
            Err(_) => Vec::new(),
        }
    }
}

/// Verifica um grant (HMAC + expiração). Usado pelo orchestrator via Python;
/// aqui fica a versão Rust para testes e para o próprio Manager conferir.
pub fn verify_grant(project_root: &Path, token: &str) -> Option<GrantClaims> {
    let (payload_b64, sig_b64) = token.trim().split_once('.')?;
    let key = grant_key(project_root);
    let mut mac = HmacSha256::new_from_slice(&key).ok()?;
    mac.update(payload_b64.as_bytes());
    let expected = URL_SAFE_NO_PAD.encode(mac.finalize().into_bytes());
    if !constant_time_eq(&expected, sig_b64) {
        return None;
    }
    let payload = URL_SAFE_NO_PAD.decode(payload_b64).ok()?;
    let claims: GrantClaims = serde_json::from_slice(&payload).ok()?;
    if claims.exp < now_ts() {
        return None;
    }
    Some(claims)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root() -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ava_devtest_{}", random_token()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn pair_and_authenticate() {
        let root = temp_root();
        let auth = DeviceAuth::new(&root).unwrap();
        let code = auth.create_pair_code().unwrap();
        assert_eq!(code.len(), 6);
        let (device_id, token) = auth.pair(&code, "Meu celular", None).unwrap();
        assert!(device_id.starts_with("dev_"));
        let dev = auth.authenticate(&token).expect("token deve autenticar");
        assert_eq!(dev.id, device_id);
        assert_eq!(dev.scopes, "chat,device");
        // código é de uso único
        assert!(auth.pair(&code, "outro", None).is_err());
        // token errado não autentica
        assert!(auth.authenticate("nao-existe").is_none());
        // revogado não autentica
        assert!(auth.revoke(&device_id));
        assert!(auth.authenticate(&token).is_none());
    }

    #[test]
    fn grant_hmac_roundtrip() {
        let root = temp_root();
        let auth = DeviceAuth::new(&root).unwrap();
        let code = auth.create_pair_code().unwrap();
        let (device_id, _token) = auth.pair(&code, "cel", None).unwrap();
        let grant = auth.issue_grant(&device_id, "sess-1", "inst-1").unwrap();
        let claims = verify_grant(&root, &grant).expect("grant deve validar");
        assert_eq!(claims.device_id, device_id);
        assert_eq!(claims.session_id, "sess-1");
        assert_eq!(claims.app_instance_id, "inst-1");
        // assinatura adulterada falha
        let mut bad = grant.clone();
        bad.push('x');
        assert!(verify_grant(&root, &bad).is_none());
    }

    #[test]
    fn shell_password_argon2_and_rate_limit() {
        let root = temp_root();
        let auth = DeviceAuth::new(&root).unwrap();
        assert!(!auth.has_shell_password());
        assert!(auth.set_shell_password("123").is_err());
        auth.set_shell_password("senha-forte").unwrap();
        assert!(auth.has_shell_password());
        assert!(auth.verify_shell_password("senha-forte").unwrap());
        assert!(!auth.verify_shell_password("errada").unwrap());
        // 5 falhas bloqueiam
        for _ in 0..5 {
            let _ = auth.verify_shell_password("errada");
        }
        assert!(auth.verify_shell_password("senha-forte").is_err());
    }

    #[test]
    fn challenge_is_single_use() {
        let root = temp_root();
        let auth = DeviceAuth::new(&root).unwrap();
        assert!(auth.consume_challenge("abc"));
        assert!(!auth.consume_challenge("abc"));
    }
}
