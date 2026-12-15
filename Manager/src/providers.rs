// Alpha AI (AVA) — Cadastro e leitura de provedores de IA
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
//! Catálogo de provedores e configuração persistida em `Modules/.env`.
//!
//! O catálogo (`assets/providers.json`) é gerado a partir do snapshot
//! models.dev do opencode por `scripts/build_provider_catalog.py`; só entram
//! provedores com endpoint OpenAI-compatible — o protocolo que `Modules/LLM.py`
//! fala. `opencode`/`opencode-go` (OpenCode Zen) ficam de fora.
//!
//! A WebUI usa estes dados na primeira execução e em Configurações. A escrita
//! é atômica e preserva o restante do arquivo, com permissão 0600 (o `.env`
//! contém as chaves e os tokens internos).

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::state::SharedState;

/// Catálogo embutido no binário: a instalação não carrega `test/opencode`.
pub const CATALOG: &str = include_str!("../assets/providers.json");

/// Chaves que o cadastro gerencia. `OPENROUTER_API_KEY` é removida porque o
/// fallback antigo do instalador foi descontinuado.
const MANAGED_KEYS: &[&str] = &[
    "LLM_BASE_URL",
    "LLM_API_KEY",
    "LLM_MODEL",
    "LLM_PROVIDER_LOCAL",
    "OPENROUTER_API_KEY",
    "AVA_LLM_PROVIDER",
];

#[derive(Debug, Clone, Serialize)]
pub struct Config {
    /// `true` quando há base URL e credencial utilizável (ou provider local).
    pub configured: bool,
    pub provider_id: Option<String>,
    pub base_url: String,
    pub model: String,
    pub key_set: bool,
    /// Dica mascarada (nunca a chave inteira).
    pub key_hint: Option<String>,
    pub local: bool,
    /// `true` quando o PUT recarregou o provider no LLM sem restart
    /// (preenchido pelo handler; leituras de config vêm `false`).
    #[serde(default)]
    pub llm_reloaded: bool,
}

/// Credencial salva de um provedor (reuso ao trocar de volta, sem redigitar).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Profile {
    pub provider_id: Option<String>,
    pub base_url: String,
    #[serde(default)]
    pub api_key: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub local: bool,
    #[serde(default)]
    pub updated_at: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProfileView {
    pub provider_id: Option<String>,
    pub base_url: String,
    pub model: String,
    pub local: bool,
    pub key_set: bool,
    pub key_hint: Option<String>,
    pub updated_at: u64,
    pub active: bool,
}

#[derive(Debug, Deserialize)]
pub struct ConfigInput {
    #[serde(default)]
    pub provider_id: Option<String>,
    pub base_url: String,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub local: Option<bool>,
}

fn env_path(project_root: &Path) -> PathBuf {
    project_root.join("Modules").join(".env")
}

fn profiles_path(project_root: &Path) -> PathBuf {
    project_root.join("Modules").join("provider_profiles.json")
}

fn normalize_pid(provider_id: Option<String>) -> Option<String> {
    provider_id
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn mask_hint(key: &str) -> Option<String> {
    if key.is_empty() {
        return None;
    }
    let tail: String = key.chars().rev().take(4).collect::<String>()
        .chars().rev().collect();
    Some(format!("••••{tail}"))
}

fn load_profiles(project_root: &Path) -> Vec<Profile> {
    std::fs::read_to_string(profiles_path(project_root))
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default()
}

fn save_profiles(project_root: &Path, profiles: &[Profile]) -> Result<(), String> {
    let path = profiles_path(project_root);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("criar {}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension("json.tmp");
    let content = serde_json::to_string(profiles)
        .map_err(|e| format!("serializar perfis: {e}"))?;
    std::fs::write(&tmp, content).map_err(|e| format!("gravar {}: {e}", tmp.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
    }
    std::fs::rename(&tmp, &path).map_err(|e| format!("gravar {}: {e}", path.display()))
}

pub fn list_profiles(state: &SharedState) -> Vec<ProfileView> {
    list_profiles_at(&state.project_root)
}

fn list_profiles_at(project_root: &Path) -> Vec<ProfileView> {
    let current = read_config_at(project_root);
    load_profiles(project_root)
        .into_iter()
        .map(|p| {
            let hint = mask_hint(&p.api_key);
            ProfileView {
                active: current.base_url == p.base_url
                    && current.provider_id == p.provider_id,
                provider_id: p.provider_id,
                base_url: p.base_url,
                model: p.model,
                local: p.local,
                key_set: !p.api_key.is_empty(),
                key_hint: hint,
                updated_at: p.updated_at,
            }
        })
        .collect()
}

pub fn delete_profile(state: &SharedState, provider_id: Option<String>, base_url: &str) -> bool {
    delete_profile_at(&state.project_root, provider_id, base_url)
}

fn delete_profile_at(project_root: &Path, provider_id: Option<String>, base_url: &str) -> bool {
    let pid = normalize_pid(provider_id);
    let base = base_url.trim().trim_end_matches('/').to_string();
    let mut profiles = load_profiles(project_root);
    let before = profiles.len();
    profiles.retain(|p| !(p.provider_id == pid && p.base_url == base));
    if profiles.len() == before {
        return false;
    }
    save_profiles(project_root, &profiles).is_ok()
}

/// Token interno gravado no `.env` (usado no reload do LLM pelo tray).
pub fn internal_token_at(project_root: &Path) -> String {
    read_value(&env_path(project_root), "AVA_INTERNAL_TOKEN")
}

/// Flags de sistema dos subsistemas opt-in (voz/TTS), lidas do `.env`.
#[derive(Debug, Clone, Serialize)]
pub struct SystemFlags {
    pub tts_enabled: bool,
    pub voice_enabled: bool,
}

fn flag_on(value: &str) -> bool {
    matches!(value.trim().trim_matches('"').trim_matches('\'').to_ascii_lowercase().as_str(),
             "1" | "true" | "yes" | "on")
}

pub fn read_system_flags_at(project_root: &Path) -> SystemFlags {
    let path = env_path(project_root);
    SystemFlags {
        tts_enabled: flag_on(&read_value(&path, "AVA_TTS_ENABLED")),
        voice_enabled: flag_on(&read_value(&path, "AVA_VOICE")),
    }
}

/// Persiste AVA_TTS_ENABLED/AVA_VOICE no `.env` (0600, demais linhas
/// preservadas). Só as flags enviadas são tocadas.
pub fn write_system_flags_at(
    project_root: &Path,
    tts_enabled: Option<bool>,
    voice_enabled: Option<bool>,
) -> Result<SystemFlags, String> {
    let path = env_path(project_root);
    let mut lines: Vec<String> = read_lines(&path)
        .into_iter()
        .filter(|line| {
            key_of(line)
                .map(|key| key != "AVA_TTS_ENABLED" && key != "AVA_VOICE")
                .unwrap_or(true)
        })
        .collect();
    let current = read_system_flags_at(project_root);
    let tts = tts_enabled.unwrap_or(current.tts_enabled);
    let voice = voice_enabled.unwrap_or(current.voice_enabled);
    lines.push(format!("AVA_TTS_ENABLED={}", if tts { "1" } else { "0" }));
    lines.push(format!("AVA_VOICE={}", if voice { "1" } else { "0" }));
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("criar {}: {e}", parent.display()))?;
    }
    let mut content = lines.join("\n");
    content.push('\n');
    std::fs::write(&path, content).map_err(|e| format!("gravar {}: {e}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(SystemFlags { tts_enabled: tts, voice_enabled: voice })
}

pub fn read_system_flags(state: &SharedState) -> SystemFlags {
    read_system_flags_at(&state.project_root)
}

pub fn write_system_flags(
    state: &SharedState,
    tts_enabled: Option<bool>,
    voice_enabled: Option<bool>,
) -> Result<SystemFlags, String> {
    write_system_flags_at(&state.project_root, tts_enabled, voice_enabled)
}

/// Chave efetiva atual do `.env` (primária ou fallback legado).
pub fn current_api_key_at(project_root: &Path) -> String {
    let path = env_path(project_root);
    let primary = read_value(&path, "LLM_API_KEY");
    if primary.is_empty() {
        read_value(&path, "OPENROUTER_API_KEY")
    } else {
        primary
    }
}

fn read_lines(path: &PathBuf) -> Vec<String> {
    std::fs::read_to_string(path)
        .map(|text| text.lines().map(str::to_string).collect())
        .unwrap_or_default()
}

fn key_of(line: &str) -> Option<&str> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') {
        return None;
    }
    let line = line.strip_prefix("export ").map(str::trim).unwrap_or(line);
    line.split_once('=').map(|(key, _)| key.trim())
}

fn read_value(path: &PathBuf, wanted: &str) -> String {
    read_lines(path)
        .iter()
        .filter_map(|line| {
            let line = line.trim();
            let line = line.strip_prefix("export ").map(str::trim).unwrap_or(line);
            let (key, value) = line.split_once('=')?;
            (key.trim() == wanted)
                .then(|| value.trim().trim_matches(|c| c == '"' || c == '\'').to_string())
        })
        .next_back()
        .unwrap_or_default()
}

/// URL local (localhost/loopback) não exige API key — mesmo critério do
/// instalador e de `Modules/LLM.py`.
pub fn url_is_local(base: &str) -> bool {
    let lower = base.trim().to_ascii_lowercase();
    ["http://localhost", "https://localhost", "http://127.", "https://127.",
     "http://[::1]", "https://[::1]"]
        .iter()
        .any(|prefix| lower.starts_with(prefix))
        || lower
            .split('/')
            .nth(2)
            .map(|host| host == "localhost" || host.ends_with(".local"))
            .unwrap_or(false)
}

pub fn read_config(state: &SharedState) -> Config {
    read_config_at(&state.project_root)
}

fn read_config_at(project_root: &Path) -> Config {
    let path = env_path(project_root);
    let base_url = read_value(&path, "LLM_BASE_URL");
    let model = read_value(&path, "LLM_MODEL");
    let key = {
        let primary = read_value(&path, "LLM_API_KEY");
        if primary.is_empty() {
            read_value(&path, "OPENROUTER_API_KEY")
        } else {
            primary
        }
    };
    let local = read_value(&path, "LLM_PROVIDER_LOCAL") == "1" || url_is_local(&base_url);
    let provider_id = {
        let saved = read_value(&path, "AVA_LLM_PROVIDER");
        (!saved.is_empty()).then_some(saved)
    };
    let key_hint = mask_hint(&key);

    Config {
        configured: !base_url.is_empty() && (local || !key.is_empty()),
        provider_id,
        base_url,
        model,
        key_set: !key.is_empty(),
        key_hint,
        local,
        llm_reloaded: false,
    }
}

pub fn write_config(state: &SharedState, input: ConfigInput) -> Result<Config, String> {
    write_config_at(&state.project_root, input)
}

fn write_config_at(project_root: &Path, input: ConfigInput) -> Result<Config, String> {
    let path = env_path(project_root);
    let base_url = input.base_url.trim().trim_end_matches('/').to_string();
    if !(base_url.starts_with("http://") || base_url.starts_with("https://")) {
        return Err("O endereço base deve começar com http:// ou https://.".into());
    }
    if base_url.len() <= "https://".len() {
        return Err("Informe o endereço base completo da API.".into());
    }

    let api_key = input.api_key.unwrap_or_default().trim().to_string();
    let model = input
        .model
        .unwrap_or_default()
        .trim()
        .to_string();
    let local = input.local.unwrap_or(false) || url_is_local(&base_url);
    let existing_key = current_api_key_at(project_root);
    let provider_id = normalize_pid(input.provider_id.clone());
    // Reuso sem redigitar: chave salva deste provedor+base. A chave do .env
    // so e reaproveitada para a MESMA base (trocar de provedor com chave em
    // branco nao pode vazar a credencial do anterior para o novo destino).
    let mut profiles = load_profiles(project_root);
    let profile_key = profiles
        .iter()
        .find(|p| p.provider_id == provider_id && p.base_url == base_url)
        .map(|p| p.api_key.clone())
        .unwrap_or_default();
    let existing_base = read_value(&path, "LLM_BASE_URL");
    let key_to_write = if !api_key.is_empty() {
        api_key.clone()
    } else if !profile_key.is_empty() {
        profile_key
    } else if existing_base == base_url {
        existing_key.clone()
    } else {
        String::new()
    };
    if !local && key_to_write.is_empty() {
        return Err("Informe a API key do provedor (ou cadastre o provedor uma vez para reutilizar a chave salva).".into());
    }

    let mut lines: Vec<String> = read_lines(&path)
        .into_iter()
        .filter(|line| {
            key_of(line)
                .map(|key| !MANAGED_KEYS.contains(&key))
                .unwrap_or(true)
        })
        .collect();

    lines.push(format!("LLM_BASE_URL={base_url}"));
    if !model.is_empty() {
        lines.push(format!("LLM_MODEL={model}"));
    }
    if !key_to_write.is_empty() {
        lines.push(format!("LLM_API_KEY={key_to_write}"));
    }
    if let Some(provider_id) = provider_id.as_deref() {
        lines.push(format!("AVA_LLM_PROVIDER={provider_id}"));
    }
    if local {
        lines.push("LLM_PROVIDER_LOCAL=1".into());
    }

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("criar {}: {e}", parent.display()))?;
    }
    let mut content = lines.join("\n");
    content.push('\n');
    std::fs::write(&path, content).map_err(|e| format!("gravar {}: {e}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    }

    // Salva/atualiza o perfil deste provedor para reuso sem redigitar a
    // chave. Best-effort: a configuracao ativa ja foi gravada acima.
    if !key_to_write.is_empty() || local {
        let updated_at = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let profile = Profile {
            provider_id: provider_id.clone(),
            base_url: base_url.clone(),
            api_key: key_to_write.clone(),
            model: model.clone(),
            local,
            updated_at,
        };
        profiles.retain(|p| !(p.provider_id == profile.provider_id && p.base_url == profile.base_url));
        profiles.push(profile);
        if let Err(e) = save_profiles(project_root, &profiles) {
            eprintln!("[providers] aviso: nao salvou o perfil do provedor: {e}");
        }
    }

    // Mantém o processo atual coerente para consumidores que leem env.
    let updates = [
        ("LLM_BASE_URL", base_url.as_str()),
        ("LLM_MODEL", model.as_str()),
        ("LLM_API_KEY", key_to_write.as_str()),
        ("AVA_LLM_PROVIDER", provider_id.as_deref().unwrap_or("")),
    ];
    for (key, value) in updates {
        if !value.is_empty() {
            // SAFETY: chamado durante o handler, depois do boot single-threaded.
            unsafe { std::env::set_var(key, value) };
        }
    }
    if local {
        unsafe { std::env::set_var("LLM_PROVIDER_LOCAL", "1") };
    } else {
        unsafe { std::env::remove_var("LLM_PROVIDER_LOCAL") };
    }
    unsafe { std::env::remove_var("OPENROUTER_API_KEY") };

    Ok(read_config_at(project_root))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(tag: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "ava-providers-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(root.join("Modules")).unwrap();
        root
    }

    #[test]
    fn saves_and_reads_provider_config() {
        let root = temp_root("save");
        let config = write_config_at(
            &root,
            ConfigInput {
                provider_id: Some("zai".into()),
                base_url: "https://api.z.ai/api/paas/v4/".into(),
                api_key: Some("sk-test-1234".into()),
                model: Some("glm-5.3-flash".into()),
                local: None,
            },
        )
        .unwrap();

        assert!(config.configured);
        assert_eq!(config.provider_id.as_deref(), Some("zai"));
        assert_eq!(config.base_url, "https://api.z.ai/api/paas/v4");
        assert_eq!(config.model, "glm-5.3-flash");
        assert_eq!(config.key_hint.as_deref(), Some("••••1234"));

        let content = std::fs::read_to_string(env_path(&root)).unwrap();
        assert!(content.contains("LLM_BASE_URL=https://api.z.ai/api/paas/v4"));
        assert!(!content.contains("OPENROUTER_API_KEY"));
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn local_provider_needs_no_key_and_preserves_other_lines() {
        let root = temp_root("local");
        let env = env_path(&root);
        std::fs::write(&env, "AVA_INTERNAL_TOKEN=abc
OPENROUTER_API_KEY=old
").unwrap();
        let config = write_config_at(
            &root,
            ConfigInput {
                provider_id: Some("custom".into()),
                base_url: "http://127.0.0.1:11434/v1".into(),
                api_key: None,
                model: Some("llama3".into()),
                local: None,
            },
        )
        .unwrap();
        assert!(config.configured);
        assert!(config.local);
        let content = std::fs::read_to_string(&env).unwrap();
        assert!(content.contains("AVA_INTERNAL_TOKEN=abc"));
        assert!(content.contains("LLM_PROVIDER_LOCAL=1"));
        assert!(!content.contains("OPENROUTER_API_KEY"));
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn blank_key_keeps_the_existing_credential() {
        let root = temp_root("keep");
        write_config_at(
            &root,
            ConfigInput {
                provider_id: Some("zai".into()),
                base_url: "https://api.z.ai/api/paas/v4".into(),
                api_key: Some("sk-keep-9999".into()),
                model: Some("glm-5.3-flash".into()),
                local: None,
            },
        )
        .unwrap();

        let config = write_config_at(
            &root,
            ConfigInput {
                provider_id: Some("zai".into()),
                base_url: "https://api.z.ai/api/paas/v4".into(),
                api_key: None,
                model: Some("glm-4.6".into()),
                local: None,
            },
        )
        .unwrap();

        assert!(config.configured);
        assert!(config.key_set);
        assert_eq!(config.model, "glm-4.6");
        let content = std::fs::read_to_string(env_path(&root)).unwrap();
        assert!(content.contains("LLM_API_KEY=sk-keep-9999"));
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn profile_key_is_reused_without_leaking_between_providers() {
        let root = temp_root("profile");
        let a = ConfigInput {
            provider_id: Some("zai".into()),
            base_url: "https://api.z.ai/api/paas/v4".into(),
            api_key: Some("sk-a-1111".into()),
            model: Some("glm-5.3".into()),
            local: None,
        };
        write_config_at(&root, a).unwrap();

        // Trocar para outro provedor sem chave nao vaza a chave anterior.
        let leaked = write_config_at(
            &root,
            ConfigInput {
                provider_id: Some("groq".into()),
                base_url: "https://api.groq.com/openai/v1".into(),
                api_key: None,
                model: None,
                local: None,
            },
        );
        assert!(leaked.is_err());

        write_config_at(
            &root,
            ConfigInput {
                provider_id: Some("groq".into()),
                base_url: "https://api.groq.com/openai/v1".into(),
                api_key: Some("sk-b-2222".into()),
                model: Some("llama-3.3".into()),
                local: None,
            },
        )
        .unwrap();

        // Voltar ao primeiro sem digitar a chave reutiliza o perfil salvo.
        let back = write_config_at(
            &root,
            ConfigInput {
                provider_id: Some("zai".into()),
                base_url: "https://api.z.ai/api/paas/v4".into(),
                api_key: None,
                model: Some("glm-4.6".into()),
                local: None,
            },
        )
        .unwrap();
        assert!(back.configured);
        let content = std::fs::read_to_string(env_path(&root)).unwrap();
        assert!(content.contains("LLM_API_KEY=sk-a-1111"));

        let views = list_profiles_at(&root);
        assert_eq!(views.len(), 2);
        let zai = views.iter().find(|v| v.provider_id.as_deref() == Some("zai")).unwrap();
        assert!(zai.active);
        assert_eq!(zai.key_hint.as_deref(), Some("••••1111"));

        assert!(delete_profile_at(&root, Some("zai".into()), "https://api.z.ai/api/paas/v4"));
        assert_eq!(list_profiles_at(&root).len(), 1);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn system_flags_roundtrip_preserves_other_lines() {
        let root = temp_root("sysflags");
        std::fs::write(env_path(&root), "AVA_INTERNAL_TOKEN=abc\nAVA_VOICE=0\n").unwrap();
        let flags = write_system_flags_at(&root, Some(true), None).unwrap();
        assert!(flags.tts_enabled);
        assert!(!flags.voice_enabled);
        let content = std::fs::read_to_string(env_path(&root)).unwrap();
        assert!(content.contains("AVA_INTERNAL_TOKEN=abc"));
        assert!(content.contains("AVA_TTS_ENABLED=1"));
        assert!(content.contains("AVA_VOICE=0"));
        let back = read_system_flags_at(&root);
        assert!(back.tts_enabled && !back.voice_enabled);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn remote_provider_requires_a_key() {
        let root = temp_root("nokey");
        let result = write_config_at(
            &root,
            ConfigInput {
                provider_id: Some("openai".into()),
                base_url: "https://api.openai.com/v1".into(),
                api_key: None,
                model: None,
                local: None,
            },
        );
        assert!(result.is_err());
        let _ = std::fs::remove_dir_all(root);
    }
}