#!/usr/bin/env bash
# Alpha AI — auto-atualização e auto-reinício em runtime.
#
# Executado NO HOST pelo orchestrator (que reconhece a tool `self_update` e
# chama `/host/shell` no Manager). Aplica o código já presente em disco e
# reinicia o stack; em `release` delega ao scripts/local-release.sh
# (modo --local-only), que compila, monta os zips e reinstala. No boot, o
# orchestrator retoma o turno interrompido (session_resume).
#
# Uso:
#   ./scripts/self-update.sh --mode reload|build|release [opções]
#
#   --mode reload    força a recriação dos containers (aplica bind mounts:
#                    orchestrator, Modules, mcp_servers). Sem build. Rápido.
#   --mode build     docker compose build dos serviços + recriação. Necessário
#                    quando muda Dockerfile, dependências ou o Manager (Rust).
#   --mode release   roda scripts/local-release.sh --local-only no repositório
#                    de origem (build completo + zips + reinstalação local).
#
#   --install-dir DIR  instalação ativa (default: $AVA_SELF_INSTALL_DIR ou
#                      ~/.local/opt/alpha-ai)
#   --source DIR       repositório-fonte para o modo release (default:
#                      $AVA_SELF_SOURCE, o marcador .alpha-source da
#                      instalação, ou a própria instalação se for um repo git)
#   --services "A B"   serviços do compose (default: "ava alpha-mcp")
#   --version VER      versão usada no zip do modo release (default v5.1-local)
#   --delay S          espera antes de agir (default 0). Dá tempo do turno que
#                      chamou a tool terminar antes de derrubar o orchestrator.
#   --log FILE         arquivo de log (default: <install>/logs/self-update.log)
#
# Segurança: não há interação. O Manager só chama com o Bearer interno.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

MODE="reload"
INSTALL_DIR="${AVA_SELF_INSTALL_DIR:-$HOME/.local/opt/alpha-ai}"
SOURCE=""
SERVICES="ava alpha-mcp"
VERSION="v5.1-local"
DELAY=0
LOG_FILE=""

info() { printf '[self-update] %s\n' "$*"; }
die()  { printf '[self-update][erro] %s\n' "$*" >&2; exit 1; }

while (($#)); do
    case "$1" in
        --mode)        MODE="${2:?--mode requer um valor}"; shift 2 ;;
        --install-dir) INSTALL_DIR="${2:?--install-dir requer um valor}"; shift 2 ;;
        --source)      SOURCE="${2:?--source requer um valor}"; shift 2 ;;
        --services)    SERVICES="${2:?--services requer um valor}"; shift 2 ;;
        --version)     VERSION="${2:?--version requer um valor}"; shift 2 ;;
        --delay)       DELAY="${2:?--delay requer um valor}"; shift 2 ;;
        --log)         LOG_FILE="${2:?--log requer um valor}"; shift 2 ;;
        -h|--help)     sed -n '2,40p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "argumento desconhecido: $1" ;;
    esac
done

case "$MODE" in
    reload|build|release) ;;
    *) die "modo inválido: $MODE (use reload, build ou release)" ;;
esac

# ── Caminhos ─────────────────────────────────────────────────────────────────
_install_abs="$(cd -- "$INSTALL_DIR" 2>/dev/null && pwd || true)"
[[ -n "$_install_abs" ]] || die "instalação não encontrada: $INSTALL_DIR"
INSTALL_DIR="$_install_abs"
[[ -f "$INSTALL_DIR/docker-compose.yml" ]] || die "docker-compose.yml ausente em $INSTALL_DIR"

if [[ -z "$SOURCE" ]]; then
    if [[ -n "${AVA_SELF_SOURCE:-}" ]]; then
        SOURCE="$AVA_SELF_SOURCE"
    elif [[ -s "$INSTALL_DIR/.alpha-source" ]]; then
        SOURCE="$(<"$INSTALL_DIR/.alpha-source")"
    elif [[ -d "$INSTALL_DIR/.git" ]]; then
        SOURCE="$INSTALL_DIR"
    fi
fi

if [[ "$MODE" == "release" ]]; then
    [[ -n "$SOURCE" ]] || die "modo release exige o repositório-fonte (--source ou arquivo .alpha-source)"
    _source_abs="$(cd -- "$SOURCE" 2>/dev/null && pwd || true)"
    [[ -n "$_source_abs" ]] || die "repositório-fonte não encontrado: $SOURCE"
    SOURCE="$_source_abs"
    [[ -d "$SOURCE/.git" ]] || die "$SOURCE não é um repositório git (necessário para o local-release)"
    [[ -f "$SOURCE/scripts/local-release.sh" ]] || die "scripts/local-release.sh ausente em $SOURCE"
fi

mkdir -p "$INSTALL_DIR/logs"
if [[ -z "$LOG_FILE" ]]; then
    LOG_FILE="$INSTALL_DIR/logs/self-update.log"
else
    mkdir -p "$(dirname -- "$LOG_FILE")"
fi

# ── Execução única ───────────────────────────────────────────────────────────
LOCK="$INSTALL_DIR/logs/.self-update.lock"
exec 9>"$LOCK"
if command -v flock >/dev/null 2>&1 && ! flock -n 9; then
    echo "[self-update] já existe uma atualização em andamento ($LOCK)." >&2
    exit 0
fi

exec >>"$LOG_FILE" 2>&1
info "início: mode=$MODE install=$INSTALL_DIR source=${SOURCE:-—} services='$SERVICES'"

if (( DELAY > 0 )); then
    info "aguardando ${DELAY}s antes de aplicar (o turno atual precisa terminar)…"
    sleep "$DELAY"
fi

# Lê o token interno para re-sincronizar o alpha-mcp após o restart.
read_env_token() {
    local env_file="$INSTALL_DIR/Modules/.env"
    [[ -f "$env_file" ]] || return 1
    sed -n 's/^AVA_INTERNAL_TOKEN=//p' "$env_file" | head -n1
}

sync_mcp() {
    local token; token="$(read_env_token || true)"
    [[ -n "$token" ]] || return 0
    local i
    for i in $(seq 1 20); do
        if curl -fsS --max-time 8 -X POST \
             -H "Authorization: Bearer $token" \
             "http://127.9.12.22:9001/servers/alpha-mcp/sync" >/dev/null 2>&1; then
            info "alpha-mcp re-sincronizado no mcp_manager."
            return 0
        fi
        sleep 3
    done
    info "aviso: não consegui re-sincronizar o alpha-mcp (o manager re-tenta no boot)."
}

compose() {
    # docker-start.sh injeta --env-file Modules/.env e o override linux.
    ( cd "$INSTALL_DIR" && bash ./docker-start.sh "$@" )
}

if [[ "$MODE" == "release" ]]; then
    info "modo release: rodando local-release.sh --local-only em $SOURCE"
    ( cd "$SOURCE" && ALPHA_INSTALL_DIR="$INSTALL_DIR" bash ./scripts/local-release.sh \
        --version "$VERSION" --local-only --yes )
    info "release local concluído; verifique o /status do orchestrator após o boot."
    sync_mcp || true
    exit 0
fi

[[ -f "$INSTALL_DIR/docker-start.sh" ]] || die "docker-start.sh ausente (modo $MODE é Linux/macOS)"
command -v docker >/dev/null 2>&1 || die "docker não encontrado no PATH do host"

read -r -a SVC_ARR <<<"$SERVICES"

if [[ "$MODE" == "build" ]]; then
    info "build: docker compose build ${SVC_ARR[*]}"
    compose build "${SVC_ARR[@]}"
fi

info "recriando containers: ${SVC_ARR[*]}"
compose up -d --force-recreate "${SVC_ARR[@]}"

if [[ " ${SVC_ARR[*]} " == *" alpha-mcp "* ]]; then
    sync_mcp || true
fi

info "concluído: ${SVC_ARR[*]} recriado(s)."
