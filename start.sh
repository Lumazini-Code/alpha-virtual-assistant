#!/bin/bash
# Alpha AI (AVA) — PID 1 do container — sobe todos os serviços do AVA
# Copyright (C) 2026  Felipe lumazini
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as
# published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
# Remove o set -e — não queremos que um serviço derrube os outros
# set -e  ← REMOVIDO

# ─────────────────────────────────────────
# CORREÇÃO: propaga SIGTERM/SIGINT do Docker para todo o grupo de
# processos. Sem isso, este script (PID 1) morre e deixa os filhos
# órfãos até o Docker mandar SIGKILL — o que costuma deixar sockets
# em TIME_WAIT/portas presas, causando falhas em cascata no boot
# seguinte (visto no log: vários serviços reiniciando juntos).
# ─────────────────────────────────────────
_shutting_down=0
export ALPHA_ENABLE_GIT=0

# ── Otimização de memória/CPU (onnxManager, TTS, vision) ──────────────────────
# MALLOC_ARENA_MAX=2 — glibc aloca 1 arena heap por thread; serviços ONNX têm
#   dezenas de threads e isso inflava o RSS (regiões anônimas fantasma).
# OMP_NUM_THREADS — teto de segurança para libs que consultam OpenMP.
export MALLOC_ARENA_MAX=2
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

# cwd fixo do Memory Server — isolado do resto do script (nenhum outro `cd`
# depende dele nem é afetado por ele; ver uso em `restart_on_fail` abaixo).
MEMORY_API_CWD="/app/Modules/memory"

_cleanup() {
    if [ "$_shutting_down" -eq 1 ]; then return; fi
    _shutting_down=1
    echo "🛑 Sinal de parada recebido — encerrando processos filhos..."
    kill -TERM -- -$$ 2>/dev/null
    wait
    exit 0
}
trap _cleanup SIGTERM SIGINT

# ── TTS é opt-in (AVA_TTS_ENABLED, default 0) ────────────────────────────────
# O engine é o zonos3-server (binário ggml/Vulkan, ~460MB RSS) + o TTS.py como
# cliente HTTP. Com a flag em 0 (default), nenhum dos dois sobe — economia de
# ~500MB. Quem usa fala liga AVA_TTS_ENABLED=1 no Modules/.env.
# Pesos em Modules/Models/zonos3/ (vêm no Models.zip); binário em
# Modules/TTS/bin/ (overlay do release, como o transcribe).
ZONOS3_DIR="/app/Modules/TTS/bin"
ZONOS3_MODELS="/app/Modules/Models/zonos3"
ZONOS3_PORT="${AVA_ZONOS3_PORT:-1919}"
if [ "${AVA_TTS_ENABLED:-0}" = "1" ]; then
    export AVA_TTS_ENGINE="${AVA_TTS_ENGINE:-zonos3}"
else
    echo "  • TTS desligado (AVA_TTS_ENABLED=0) — economia de ~500MB de RAM"
fi
echo "🚀 Iniciando AVA..."

# Função que reinicia serviços que caem.
# Exit code 78 (EX_CONFIG) = falha irrecuperável de config/dados (ex.:
# modelo ONNX corrompido detectado pelo onnxManager) — reiniciar em loop
# NÃO resolve; para e grita no log. Correção: rodar
# `python3 scripts/verify_models.py` e reiniciar o container.
restart_on_fail() {
    local name="$1"
    local cmd="$2"
    while true; do
        echo "  [START] $name"
        eval "$cmd"
        local rc=$?
        if [ "$rc" -eq 78 ]; then
            echo "  [FATAL] $name saiu com código 78 (config/dados inválidos) — SEM auto-restart."
            echo "  [FATAL] Rode python3 scripts/verify_models.py dentro do container e reinicie."
            return 78
        fi
        echo "  [WARN] $name caiu (rc=$rc) — reiniciando em 5s..."
        sleep 5
    done
}

echo "  • Orchestrator..."
# CORREÇÃO: agora protegido por restart_on_fail como todo o resto —
# antes, se caísse uma vez, nunca mais voltava.
# ── Modo unificado (AVA_SINGLE_PROCESS, default 1) ───────────────────────────
# launcher.py roda orchestrator (:9000) + memory (:3000) + onnx (:2002) +
# LLM (:4003) em THREADS de um único processo — uma só cópia de
# interpreter+libs (~200-300MB a menos), portas/contratos idênticos. TTS e
# Vision seguem como processos standalone nos blocos abaixo (nativos pesados —
# segfault neles não derruba o resto). Fallback: AVA_SINGLE_PROCESS=0 devolve
# o comportamento antigo (um processo por serviço).
if [ "${AVA_SINGLE_PROCESS:-1}" = "1" ]; then
    echo "  • Modo unificado (AVA_SINGLE_PROCESS=1): launcher único p/ todos os serviços"
    restart_on_fail "AVA unified" "python3 /app/launcher.py" &
else
    restart_on_fail "Orchestrator" "python3 /app/orchestrator.py" &
fi
sleep 1

# ── Modo mesclado (AVA_MERGED_SERVICES, default 1) ───────────────────────────
# O orchestrator sobe o LLM (:4003) em thread do PRÓPRIO processo — um único
# interpreter Python (~60-100MB economizados). Com a flag em 0, o LLM volta a
# ser processo standalone (abaixo) — fallback em caso de problema de
# import/config no modo mesclado.
# O grafo NÃO tem mais processo/porta aqui: o WebUI do Manager sobe o worker
# graph_activation.py sob demanda via `docker exec` (stdio).
if [ "${AVA_MERGED_SERVICES:-1}" = "1" ]; then
    echo "  • LLM mesclado no processo do orchestrator (AVA_MERGED_SERVICES=1)"
fi
sleep 1



cd /app/Modules

echo "  • onnx Manager..."
# No modo unificado (:2002) sobe dentro do launcher (thread) — ver AVA_SINGLE_PROCESS
if [ "${AVA_SINGLE_PROCESS:-1}" = "1" ]; then
    echo "    (mesclado no launcher — AVA_SINGLE_PROCESS=1)"
else
    restart_on_fail "onnx Manager" "python3 onnxManager.py" &
fi

# Deep Search removido — busca web agora é um servidor MCP próprio
# (mcp_servers/alpha-mcp, serviço alpha-mcp no docker-compose).
# LLM não sobe aqui no modo mesclado (default): ele roda dentro do processo
# do orchestrator — ver bloco AVA_MERGED_SERVICES acima.
if [ "${AVA_MERGED_SERVICES:-1}" = "0" ]; then
    echo "  • LLM (standalone)..."
    restart_on_fail "LLM" "python3 LLM.py" &
fi

# ── TTS (ver gate AVA_TTS_ENABLED no topo do script) ─────────────────────────
# O engine é o zonos3-server (binário ggml/Vulkan, ~460MB RSS) + o TTS.py como
# cliente HTTP. Por default (AVA_TTS_ENABLED=0) nenhum dos dois sobe; quem usa
# fala liga a flag no Modules/.env.
if [ "${AVA_TTS_ENABLED:-0}" = "1" ]; then
    if [ -x "$ZONOS3_DIR/zonos3-server" ] && [ -f "$ZONOS3_MODELS/backbone-ptq.gguf" ]; then
        echo "  • ZONOS3 server (Vulkan/CPU)..."
        # --gpu escolhe GPU/IGPU e cai para CPU sozinho se não houver Vulkan.
        restart_on_fail "ZONOS3" "cd '$ZONOS3_DIR' && LD_LIBRARY_PATH='$ZONOS3_DIR' ./zonos3-server '$ZONOS3_MODELS/backbone-ptq.gguf' --tts-default-voices-dir '$ZONOS3_MODELS/voices' --spk-encoder '$ZONOS3_MODELS/spk-encoder.gguf' --host 127.9.12.22 --port $ZONOS3_PORT --gpu" &
        # Espera o /v2/health (startup ~6s) antes de o TTS.py começar a sintetizar.
        for _ in $(seq 1 30); do
            python3 -c "import urllib.request; urllib.request.urlopen('http://127.9.12.22:$ZONOS3_PORT/v2/health', timeout=2)" 2>/dev/null && break
            sleep 1
        done
    else
        echo "  ⚠ ZONOS3: binário ou pesos ausentes ($ZONOS3_DIR/zonos3-server, $ZONOS3_MODELS/backbone-ptq.gguf)"
    fi
    echo "  • TTS API..."
    restart_on_fail "TTS" "cd /app/Modules/TTS && AVA_ZONOS3_URL=http://127.9.12.22:$ZONOS3_PORT python3 TTS.py" &
fi

# ── Vision (gate VISION_OBJECTS_ENABLED, default 0) ──────────────────────────
# Pipeline pesado (Depth Anything V2 + EdgeSAM + DINOv3). O vision.py só faz
# sentido com VISION_OBJECTS_ENABLED=1 no orchestrator (que então oferece a
# tool vision_objects); a forma autônoma ainda não é suportada.
if [ "${VISION_OBJECTS_ENABLED:-0}" = "1" ]; then
    echo "  • Vision API..."
    restart_on_fail "Vision" "python3 vision.py" &
fi





echo "  • Memory Server..."
# No modo unificado (:3000) sobe dentro do launcher (thread) — ver AVA_SINGLE_PROCESS
if [ "${AVA_SINGLE_PROCESS:-1}" = "1" ]; then
    echo "    (mesclada no launcher — AVA_SINGLE_PROCESS=1)"
else
    restart_on_fail "Memory Server" "cd '$MEMORY_API_CWD' && python3 memory_api.py" &
fi


echo "✓ Todos os serviços iniciados"
echo ""
echo "Aguardando processos..."

wait -n
echo "⚠️  Um serviço saiu (normal se foi reiniciado pelo restart_on_fail)"
wait