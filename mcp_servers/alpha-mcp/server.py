# Alpha AI (AVA) — alpha-mcp — tools self-hosted do AVA (busca web + memória)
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
"""alpha-mcp — tools self-hosted do AVA (busca web + memória).

Tools MCP expostas:
  - `web_search(query, max_results)` → trechos relevantes com fontes.
    O LLM não vê as etapas internas — recebe só o resultado final.
  - `math_calculate(expression)` → avalia uma expressão matemática com avaliador
    AST seguro (nunca `eval`): aritmética, potências, raiz, logaritmos,
    trigonometria e constantes pi/e/tau. A sintaxe está na skill
    `math-calculator` (.agents/skills).
  - `memory_write_batch(facts)` → grava múltiplos fatos PERMANENTES na
    memória de longo prazo (LT) via a memory_api — o análogo da extração
    automática de memórias, mas disparado pelo próprio modelo (ex.: extrair
    fatos de um documento ou fonte que o usuário pediu para memorizar).
    Mesmo contrato de gravação do extrator de LLM.py (_MEMORY_EXTRACTION_SCHEMA):
    fatos semânticos, forgettable=False, source=tool:memory_write_batch.
  - `memory_people_card_create(person_name, ...)` → cria um card de pessoa
    (people card) na memória — nome, descrição, gostos, religião e
    informações adicionais. Card textual puro sobre a mesma tabela unificada
    `people` dos dicionários de rosto/voz; recusa duplicado por nome.
  - `memory_people_card_edit(person_id, ...)` → edita campos de um card
    existente (só os campos enviados; None mantém o valor atual).
  - `memory_people_card_list()` → lista os cards para o modelo descobrir
    person_ids e evitar duplicados antes de criar.
  - `memory_identity_get()` → lê o card de IDENTIDADE da própria Alpha
    (quem É a assistente — nome, descrição, papéis/valores, infos extras).
    Card singleton semeado no boot da memory a partir da persona.
  - `memory_identity_edit(description?, roles?, ...)` → edita campos do
    card de identidade (só os campos enviados; None mantém o atual).
    Mesma autenticação do write LT: client persistente com Bearer token
    interno (Modules.internal_auth / AVA_INTERNAL_TOKEN).
  - `skill_create(name, description, content, files?, overwrite?)` → cria
    uma skill do AGENTE (playbook SKILL.md em .agents/skills-created/) e
    re-sincroniza o índice semântico na hora — disponível na próxima
    pergunta. Via orchestrator (POST /skills/create).
  - `skill_list()` → catálogo de TODAS as skills (CLI do projeto, globais e
    criadas pelo agente) com nome, descrição, origem e status de índice.
  - `artifact_preview(path, title?, description?, kind?)` → publica na aba
    Artefatos da WebUI um arquivo já gravado em disco (path dentro do cwd da
    sessão): HTML, PDF, imagem, modelo 3D (glb/gltf/stl/obj), documento
    (md/txt/json/csv/yaml/xml) ou mídia. O Manager valida e serve o arquivo +
    assets irmãos; o preview recarrega quando o arquivo muda. Não copia o
    conteúdo para o histórico do LLM. `html_preview` continua como alias.
  - `host_read_file`, `host_list_dir`, `host_glob`, `host_grep`,
    `host_write_file`, `host_edit`, `host_shell`
    → leitura, escrita, edição, busca e execução de shell NO HOST (via
    orchestrator → Manager), sem o isolamento do filesystem do container.

Fluxo da busca web:
  1. Cache de busca no Valkey (hash da query, TTL de horas) → hit retorna direto
  2. SearXNG `GET /search?format=json` (~15 resultados, timeout curto)
  3. Filtro: dedup por domínio, blocklist de SEO/spam/paywall
  4. BM25 sobre os snippets → top 3-5 URLs (crawlear pouco e bem)
  5. Fetch em camadas por URL: HTTP simples + trafilatura (estático) e, se
     falhar/vazio, Crawl4AI (navegador reutilizado, text_mode) — concorrência
     limitada, timeout por página, falha descartada sem travar o lote
  6. Markdown da página cacheado no Valkey (TTL de ~1 dia)
  7. Chunking por headers markdown → BM25 dos chunks contra a query → envia
     só os melhores trechos até o orçamento de tokens, ≥1 chunk por página
  8. Retorno: texto plano com [n] título / url / trecho (fontes pra citação)

Transporte: streamable-http em /mcp (o mcp_manager do AVA registra via
`POST /servers {"transport":"http","url":...}`).

Config: resource/alpha-mcp/config.json — caminho via env ALPHA_MCP_CONFIG;
no container default é /app/resource/alpha-mcp/config.json, em dev cai no
relativo ../../resource/alpha-mcp/config.json. A memory_api é apontada via
env MEMORY_API_URL (default http://127.9.12.22:3000; no compose, http://ava:3000).
"""

import asyncio
import hashlib
import ipaddress
import json
import logging
import os
import re
import socket
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx
import trafilatura
from rank_bm25 import BM25Plus
import redis.asyncio as aioredis

from mcp.server.mcpserver import MCPServer, Context

from math_eval import safe_eval

logging.basicConfig(
    level=logging.DEBUG if os.environ.get("AVA_DEBUG") else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("ava.alpha_mcp")

# ══════════════════════════════════════════════════════════════════════════════
# Config
# ══════════════════════════════════════════════════════════════════════════════

_DEFAULTS = {
    "searxng": {"url": "http://127.9.12.22:8081", "results": 15, "timeout_s": 3.0, "language": "pt-BR"},
    "crawl4ai": {"url": "http://127.9.12.22:11235", "concurrency": 5, "timeout_s": 15.0},
    "static_fetch": {"timeout_s": 8.0, "min_chars": 400},
    "valkey": {"url": "redis://127.9.12.22:6379/0", "search_ttl_s": 21600, "page_ttl_s": 86400},
    "filter": {"top_urls": 5, "max_per_domain": 1, "block_domains": []},
    "chunks": {"max_chunk_chars": 1200, "min_chunk_chars": 80, "max_per_page": 3, "max_tokens_total": 4000},
    "fetch": {"min_pages": 3},
}


def _load_config() -> dict:
    import copy
    cfg = copy.deepcopy(_DEFAULTS)
    path = os.getenv("ALPHA_MCP_CONFIG")
    if not path:
        candidates = [
            Path("/app/resource/alpha-mcp/config.json"),
            Path(__file__).resolve().parent.parent.parent / "resource" / "alpha-mcp" / "config.json",
        ]
        path = next((str(p) for p in candidates if p.is_file()), None)
    if path and Path(path).is_file():
        try:
            user = json.loads(Path(path).read_text(encoding="utf-8"))
            for section, values in user.items():
                if isinstance(values, dict) and section in cfg:
                    cfg[section] = {**cfg[section], **values}
                else:
                    cfg[section] = values
            log.info(f"config carregada de {path}")
        except Exception as e:
            log.warning(f"config inválida em {path} ({e}) — usando defaults")
    else:
        log.warning("config.json não encontrado — usando defaults")

    # Env sobrepõe config (docker-compose aponta pros serviços vizinhos)
    if v := os.getenv("SEARXNG_URL"):
        cfg["searxng"]["url"] = v
    if v := os.getenv("CRAWL4AI_URL"):
        cfg["crawl4ai"]["url"] = v
    if v := os.getenv("VALKEY_URL"):
        cfg["valkey"]["url"] = v
    return cfg


CFG = _load_config()
_UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")

# ══════════════════════════════════════════════════════════════════════════════
# Crawl4AI on-demand — o container (~490MB: Playwright + Chromium) só roda
# quando o fetch estático não resolve. Sobe/para via socket do Docker montado
# no compose. CRAWL4AI_ON_DEMAND=0 volta ao comportamento "sempre ligado".
# ══════════════════════════════════════════════════════════════════════════════

C4_CONTAINER    = os.getenv("CRAWL4AI_CONTAINER", "ava-crawl4ai")
C4_ON_DEMAND    = os.getenv("CRAWL4AI_ON_DEMAND", "1").strip().lower() in ("1", "true", "yes", "on")
C4_IDLE_STOP_S  = max(60, int(os.getenv("CRAWL4AI_IDLE_STOP_S", "600")))
C4_BOOT_TIMEOUT = max(30, int(os.getenv("CRAWL4AI_BOOT_TIMEOUT_S", "120")))

_docker_client: object | None | bool = None   # None=uninit, False=indisponível
_started_by_us  = False
_last_crawl_use = 0.0
_crawl_watchdog: asyncio.Task | None = None


def _docker():
    global _docker_client
    if _docker_client is False:
        return None
    if _docker_client is None:
        try:
            import docker
            _docker_client = docker.from_env()
        except Exception as e:
            log.warning(f"Docker SDK indisponível ({e}) — crawl4ai permanece gerenciado manualmente")
            _docker_client = False
    return _docker_client or None


async def _crawl4ai_healthy() -> bool:
    try:
        async with httpx.AsyncClient(timeout=3.0) as c:
            r = await c.get(f"{CFG['crawl4ai']['url']}/health")
            return r.status_code == 200
    except Exception:
        return False


async def _ensure_crawl4ai() -> bool:
    """Garante o crawl4ai no ar (subindo on-demand se necessário).
    Retorna True se saudável; False = pipeline segue só com fetch estático."""
    global _started_by_us, _last_crawl_use
    _last_crawl_use = time.monotonic()
    if await _crawl4ai_healthy():
        return True
    if not C4_ON_DEMAND:
        return False
    d = _docker()
    if d is None:
        return False
    try:
        c = d.containers.get(C4_CONTAINER)
        if c.status != "running":
            log.info(f"[crawl4ai] indisponível — subindo {C4_CONTAINER} on-demand "
                     f"(1ª vez pode levar até {C4_BOOT_TIMEOUT}s)...")
            c.start()
            _started_by_us = True
        deadline = time.monotonic() + C4_BOOT_TIMEOUT
        while time.monotonic() < deadline:
            if await _crawl4ai_healthy():
                log.info("[crawl4ai] pronto")
                _schedule_crawl_stop()
                return True
            await asyncio.sleep(2)
        log.warning("[crawl4ai] não ficou saudável dentro do timeout — seguindo sem ele")
    except Exception as e:
        log.warning(f"[crawl4ai] falha ao subir container ({e}) — seguindo sem ele")
    return False


async def _stop_crawl4ai() -> None:
    global _started_by_us
    try:
        d = _docker()
        if d is None:
            return
        c = d.containers.get(C4_CONTAINER)
        if c.status == "running":
            c.stop(timeout=30)
            log.info(f"[crawl4ai] parado após {C4_IDLE_STOP_S}s sem uso (economia de RAM)")
    except Exception as e:
        log.debug(f"[crawl4ai] stop falhou ({e})")
    finally:
        _started_by_us = False


def _schedule_crawl_stop() -> None:
    """Watchdog idempotente: para o container após TTL sem uso — só se NÓS
    o subimos (não interfere em quem subiu manualmente)."""
    global _crawl_watchdog
    if _crawl_watchdog and not _crawl_watchdog.done():
        return

    async def _watch():
        while True:
            await asyncio.sleep(C4_IDLE_STOP_S)
            if time.monotonic() - _last_crawl_use < C4_IDLE_STOP_S:
                continue  # houve uso recente — segue esperando
            if _started_by_us:
                await _stop_crawl4ai()
            return

    _crawl_watchdog = asyncio.create_task(_watch())


# ══════════════════════════════════════════════════════════════════════════════
# Web stack on-demand (searxng + valkey) — o mesmo padrão do crawl4ai.
# Os dois containers (~250-350MB somados) só rodam quando há busca web; sobem
# na 1ª web_search e são parados após WEB_STACK_IDLE_STOP_S sem uso, via
# docker-socket-proxy (allowlist: start/stop de containers apenas).
# WEB_STACK_ON_DEMAND=0 volta ao comportamento "sempre ligado" (compose).
# ══════════════════════════════════════════════════════════════════════════════

SEARXNG_CONTAINER   = os.getenv("SEARXNG_CONTAINER", "ava-searxng")
VALKEY_CONTAINER    = os.getenv("VALKEY_CONTAINER", "ava-valkey")
WEB_STACK_ON_DEMAND = os.getenv("WEB_STACK_ON_DEMAND", "1").strip().lower() in ("1", "true", "yes", "on")
WEB_STACK_IDLE_STOP_S  = max(120, int(os.getenv("WEB_STACK_IDLE_STOP_S", "300")))
WEB_STACK_BOOT_TIMEOUT = max(30, int(os.getenv("WEB_STACK_BOOT_TIMEOUT_S", "90")))

_web_stack_watchdog: asyncio.Task | None = None
_web_stack_last_use = 0.0
_web_stack_started_by_us = False
_web_stack_ensure_lock = asyncio.Lock()


async def _searxng_healthy() -> bool:
    try:
        async with httpx.AsyncClient(timeout=3.0) as c:
            # Sem format=json: dependeria da flag formats da config — qualquer
            # resposta HTTP do SearXNG (mesmo 403 de bot detection) prova que
            # o serviço está de pé.
            r = await c.get(CFG["searxng"]["url"], follow_redirects=False)
            return r.status_code < 500
    except Exception:
        return False


async def _valkey_healthy() -> bool:
    # RESP binário não é HTTP — health check real é TCP connect na porta.
    try:
        u = urlparse(CFG["valkey"]["url"])
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(u.hostname or "127.9.12.22", u.port or 6379),
            timeout=3.0,
        )
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass
        return True
    except Exception:
        return False


async def _ensure_web_stack() -> None:
    """Garante searxng + valkey no ar (subindo on-demand se necessário).
    Falha NUNCA quebra a busca: o pipeline já degrada sem cache e sem
    searxng (retorna 'Nenhum resultado encontrado')."""
    global _web_stack_last_use, _web_stack_started_by_us, _redis
    _web_stack_last_use = time.monotonic()
    if not WEB_STACK_ON_DEMAND:
        return
    searxng_ok = await _searxng_healthy()
    valkey_ok = await _valkey_healthy()
    if searxng_ok and valkey_ok:
        return
    d = _docker()
    if d is None:
        return
    async with _web_stack_ensure_lock:  # só 1 buscas simultâneas sobem o stack
        # Recheck sob o lock (N buscas chegando juntas)
        if not searxng_ok:
            searxng_ok = await _searxng_healthy()
        if not valkey_ok:
            valkey_ok = await _valkey_healthy()
        if searxng_ok and valkey_ok:
            return
        try:
            started_any = False
            for name in (SEARXNG_CONTAINER, VALKEY_CONTAINER):
                try:
                    c = d.containers.get(name)
                    if c.status != "running":
                        log.info(f"[web-stack] subindo {name} on-demand...")
                        c.start()
                        started_any = True
                except Exception as e:
                    log.warning(f"[web-stack] {name} não pôde ser iniciado ({e})")
            if started_any:
                _web_stack_started_by_us = True
                deadline = time.monotonic() + WEB_STACK_BOOT_TIMEOUT
                while time.monotonic() < deadline:
                    if await _searxng_healthy() and await _valkey_healthy():
                        log.info("[web-stack] searxng + valkey prontos")
                        break
                    await asyncio.sleep(1)
                else:
                    log.warning("[web-stack] stack não ficou saudável dentro do timeout — busca segue degradada")
                # Valkey voltou: limpa o sentinel de falha do _cache() para a
                # conexão ser retentada (o cache volta a valer sem restart).
                if _redis is False:
                    _redis = None
                _schedule_web_stack_stop()
        except Exception as e:
            log.warning(f"[web-stack] falha ao subir stack ({e}) — busca segue degradada")


async def _stop_web_stack() -> None:
    global _web_stack_started_by_us
    try:
        d = _docker()
        if d is None:
            return
        for name in (VALKEY_CONTAINER, SEARXNG_CONTAINER):
            try:
                c = d.containers.get(name)
                if c.status == "running":
                    c.stop(timeout=10)
            except Exception as e:
                log.debug(f"[web-stack] stop de {name} falhou ({e})")
        log.info(f"[web-stack] searxng + valkey parados após {WEB_STACK_IDLE_STOP_S}s sem busca (economia de RAM)")
    finally:
        _web_stack_started_by_us = False


def _schedule_web_stack_stop() -> None:
    """Watchdog idempotente: para o stack após TTL sem busca — só se NÓS o
    subimos (não interfere em quem subiu manualmente/com WEB_STACK_ON_DEMAND=0)."""
    global _web_stack_watchdog
    if _web_stack_watchdog and not _web_stack_watchdog.done():
        return

    async def _watch():
        while True:
            await asyncio.sleep(WEB_STACK_IDLE_STOP_S)
            if time.monotonic() - _web_stack_last_use < WEB_STACK_IDLE_STOP_S:
                continue  # houve busca recente — segue esperando
            if _web_stack_started_by_us:
                await _stop_web_stack()
            return

    _web_stack_watchdog = asyncio.create_task(_watch())


async def _bootstrap_stop_web_stack() -> None:
    """Boot: o `docker compose up` nasce subindo searxng + valkey (e o
    crawl4ai) — com on-demand ligado, derruba quem já nasceu rodando para a
    RAM ficar livre desde o boot. Eles voltam on-demand na 1ª busca. Só
    encerra se ninguém usou o stack (nenhum web_search em curso)."""
    if not (WEB_STACK_ON_DEMAND or C4_ON_DEMAND):
        return
    await asyncio.sleep(5)  # margem p/ o compose assentar (evita corrida no start)
    if _web_stack_last_use or _last_crawl_use:
        return  # já houve uso — alguém está buscando agora
    try:
        d = _docker()
        if d is None:
            return
        stopped = []
        for name, enabled in (
            (SEARXNG_CONTAINER,  WEB_STACK_ON_DEMAND),
            (VALKEY_CONTAINER,   WEB_STACK_ON_DEMAND),
            (C4_CONTAINER,       C4_ON_DEMAND),
        ):
            if not enabled:
                continue
            try:
                c = d.containers.get(name)
                if c.status == "running":
                    c.stop(timeout=10)
                    stopped.append(name)
            except Exception as e:
                log.debug(f"[web-stack] boot-stop de {name} falhou ({e})")
        if stopped:
            log.info(f"[web-stack] boot: containers parados até a 1ª busca: {', '.join(stopped)}")
    except Exception as e:
        log.debug(f"[web-stack] boot-stop falhou ({e})")


# ══════════════════════════════════════════════════════════════════════════════
# Valkey (cache) — degrada com graça se indisponível
# ══════════════════════════════════════════════════════════════════════════════

_redis: aioredis.Redis | None = None


async def _cache() -> aioredis.Redis | None:
    global _redis
    if _redis is None:
        try:
            r = aioredis.from_url(CFG["valkey"]["url"], decode_responses=True,
                                  socket_timeout=2.0, socket_connect_timeout=2.0)
            await r.ping()
            _redis = r
            log.info(f"Valkey conectado em {CFG['valkey']['url']}")
        except Exception as e:
            log.warning(f"Valkey indisponível ({e}) — pipeline segue sem cache")
            _redis = False  # type: ignore[assignment]
    return _redis or None


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:24]


async def cache_get(key: str) -> str | None:
    r = await _cache()
    if not r:
        return None
    try:
        return await r.get(key)
    except Exception as e:
        log.warning(f"cache_get falhou ({e})"); return None


async def cache_set(key: str, value: str, ttl: int) -> None:
    r = await _cache()
    if not r:
        return
    try:
        await r.set(key, value, ex=ttl)
    except Exception as e:
        log.warning(f"cache_set falhou ({e})")


# ══════════════════════════════════════════════════════════════════════════════
# BM25 helpers
# ══════════════════════════════════════════════════════════════════════════════

_STOPWORDS = set("""
a o os as de da do das dos e é em no na nos nas um uma uns umas por para com sem
que se ao aos à às pelo pela como mais menos muito pouco sobre entre até desde
the of and to in on for with is are was were be been it this that as at by from
""".split())


def _tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"\w{2,}", text.lower(), re.UNICODE)
            if t not in _STOPWORDS]


def _bm25_rank(query: str, docs: list[str]) -> list[float]:
    """Scores BM25 dos docs contra a query; lista vazia/1 doc → scores triviais.
    BM25Plus (não Okapi) porque em corpus pequenos o idf do Okapi vira 0
    pra termo presente em metade dos docs — e é exatamente o nosso caso."""
    if not docs:
        return []
    if len(docs) == 1:
        return [1.0]
    corpus = [_tokenize(d) for d in docs]
    corpus = [d if d else ["vazio"] for d in corpus]
    try:
        bm25 = BM25Plus(corpus)
        return list(bm25.get_scores(_tokenize(query)))
    except Exception as e:
        log.warning(f"BM25 falhou ({e}) — ordem original mantida")
        return [1.0 / (i + 1) for i in range(len(docs))]


# ══════════════════════════════════════════════════════════════════════════════
# Etapa 1-2: SearXNG (descoberta)
# ══════════════════════════════════════════════════════════════════════════════


async def searxng_search(query: str) -> list[dict]:
    sx = CFG["searxng"]
    async with httpx.AsyncClient(timeout=sx["timeout_s"]) as client:
        r = await client.get(f"{sx['url']}/search", params={
            "q": query, "format": "json", "safesearch": 0, "language": sx["language"],
        })
        r.raise_for_status()
        return r.json().get("results", [])


def filter_results(results: list[dict], max_urls: int) -> list[dict]:
    """Dedup por domínio + blocklist + ordenação por score do SearXNG."""
    blocked = tuple(CFG["filter"]["block_domains"])
    max_per_domain = CFG["filter"]["max_per_domain"]
    seen_domain: dict[str, int] = {}
    seen_url: set[str] = set()
    kept = []
    for item in sorted(results, key=lambda x: x.get("score", 0), reverse=True):
        url = item.get("url") or ""
        if not url or url in seen_url or not url.startswith("http"):
            continue
        domain = re.sub(r"^www\.", "", url.split("//", 1)[-1].split("/", 1)[0].lower())
        if domain.endswith(blocked):
            continue
        if seen_domain.get(domain, 0) >= max_per_domain:
            continue
        seen_url.add(url)
        seen_domain[domain] = seen_domain.get(domain, 0) + 1
        kept.append(item)
        if len(kept) >= max_urls * 2:  # folga: crawl pode descartar falhas
            break
    return kept


# ══════════════════════════════════════════════════════════════════════════════
# Etapa 3-4: Fetch em camadas (HTTP estático → Crawl4AI)
# ══════════════════════════════════════════════════════════════════════════════

def _is_private_ip(ip_str: str) -> bool:
    """Verifica se um IP é privado/loopback/link-local/reserved (T6 — SSRF)."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    # IPv4-mapped IPv6 (ex: ::ffff:127.9.12.22)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return (ip.is_private or ip.is_loopback or ip.is_link_local
            or ip.is_reserved or ip.is_multicast or ip.is_unspecified)


def _assert_public_url(url: str) -> None:
    """
    T6 — SSRF guard.
    Resolve o hostname da URL e bloqueia IPs privados, loopback, link-local,
    metadata (ex: 169.254.169.254), etc.
    Raises ValueError se a URL for considerada insegura.
    """
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError("URL deve usar http ou https")
        if not parsed.hostname:
            raise ValueError("URL sem hostname")
        try:
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            infos = socket.getaddrinfo(parsed.hostname, port)
        except socket.gaierror:
            raise ValueError(f"Não foi possível resolver hostname: {parsed.hostname}")
        for info in infos:
            if _is_private_ip(info[4][0]):
                raise ValueError(f"URL resolve para IP bloqueado ({info[4][0]}) — SSRF suspeito")
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Validação de URL falhou: {e}")


async def _ssrf_guard_hook(request: httpx.Request) -> None:
    """httpx event hook: valida a URL de CADA request (inclui redirects)."""
    _assert_public_url(str(request.url))


_static_client: httpx.AsyncClient | None = None


def _get_static_client() -> httpx.AsyncClient:
    """Client HTTP persistente do fetch estático (connection pooling, mesmo
    padrão do _memory_client). Criado sob demanda e reutilizado por TODAS as
    buscas — nunca fechado no meio de uma busca em curso (o padrão antigo,
    `async with` em fetch_pages + global, fechava o client enquanto outra
    busca concorrente ainda o usava → RuntimeError). TLS reutilizado:
    ~50-150ms economizados por página."""
    global _static_client
    if _static_client is None or _static_client.is_closed:
        _static_client = httpx.AsyncClient(
            timeout=CFG["static_fetch"]["timeout_s"],
            event_hooks={"request": [_ssrf_guard_hook]},
        )
    return _static_client



async def _static_fetch(url: str) -> str | None:
    """Página estática? HTTP puro + trafilatura resolve em milissegundos."""
    sf = CFG["static_fetch"]
    try:
        r = await _get_static_client().get(url, headers={"User-Agent": _UA}, follow_redirects=True)
        if r.status_code != 200 or "text/html" not in r.headers.get("content-type", ""):
            return None
        # T6: trafilatura é CPU-bound puro — rodando fora do event loop para
        # não bloquear concorrência (o semáforo do caller segue limitando).
        md = await asyncio.to_thread(
            trafilatura.extract, r.text, output_format="markdown",
            include_comments=False, include_links=False,
            favor_recall=True,
        )
        if md and len(md) >= sf["min_chars"]:
            return md
    except Exception:
        pass
    return None


_crawl4ai_client: httpx.AsyncClient | None = None


def _get_crawl4ai_client() -> httpx.AsyncClient:
    """Client persistente do lote crawl4ai (connection pooling). SEM o hook
    SSRF de propósito: o serviço roda na rede docker interna e o hook do
    fetch estático bloquearia o IP dele. Timeout é passado por-request —
    varia com o tamanho do lote."""
    global _crawl4ai_client
    if _crawl4ai_client is None or _crawl4ai_client.is_closed:
        _crawl4ai_client = httpx.AsyncClient()
    return _crawl4ai_client


async def _crawl4ai_batch(urls: list[str]) -> dict[str, str]:
    """Lote pro Crawl4AI (navegador reutilizado). Falha individual vira
    ausência no dict retornado — nunca trava o resto do lote."""
    if not await _ensure_crawl4ai():
        log.info("[crawl4ai] ausente — batch ignorado (só fetch estático nesta busca)")
        return {}
    c4 = CFG["crawl4ai"]
    payload = {
        "urls": urls,
        "browser_config": {"type": "BrowserConfig", "params": {
            "headless": True, "text_mode": True,
        }},
        "crawler_config": {"type": "CrawlerRunConfig", "params": {
            "stream": False, "cache_mode": "ENABLED",
            "page_timeout": int(c4["timeout_s"] * 1000),
            "exclude_external_images": True, "exclude_social_media_links": True,
        }},
    }
    timeout = c4["timeout_s"] * (len(urls) // c4["concurrency"] + 1) + 10.0
    headers = {}
    if token := os.getenv("CRAWL4AI_API_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    out: dict[str, str] = {}
    try:
        # Client persistente próprio (_get_crawl4ai_client) — o _static_client
        # tem hook SSRF que bloquearia o IP interno do crawl4ai (rede docker
        # privada). Timeout por-request: varia com o tamanho do lote.
        r = await _get_crawl4ai_client().post(
            f"{c4['url']}/crawl", json=payload, headers=headers, timeout=timeout,
        )
        r.raise_for_status()
        data = r.json()
        results = data.get("results") or ([data["result"]] if data.get("result") else [])
        for res in results:
            if not res.get("success"):
                continue
            md = res.get("markdown")
            if isinstance(md, dict):
                md = md.get("fit_markdown") or md.get("raw_markdown") or ""
            text = (md or "").strip()
            if text and res.get("url"):
                out[res["url"]] = text
    except Exception as e:
        log.warning(f"crawl4ai falhou ({e})")
    return out


async def fetch_pages(pages: list[dict]) -> list[dict]:
    """Cache → HTTP estático → Crawl4AI. Preenche `markdown` em cada page."""
    sem = asyncio.Semaphore(CFG["crawl4ai"]["concurrency"])

    async def one(page: dict) -> None:
        key = f"ws:page:{_hash(page['url'])}"
        cached = await cache_get(key)
        if cached:
            page["markdown"] = cached
            return
        async with sem:
            page["markdown"] = await _static_fetch(page["url"]) or ""
        if page["markdown"]:
            await cache_set(key, page["markdown"], CFG["valkey"]["page_ttl_s"])

    # T7: client persistente do módulo (_get_static_client) — sem `async with`,
    # o client nunca é fechado sob buscas concorrentes.
    await asyncio.gather(*(one(p) for p in pages))

    # Estático resolveu pouco? Manda o lote inteiro de uma vez pro
    # Crawl4AI (mais eficiente que N chamadas unitárias de browser).
    fetched = [p for p in pages if p.get("markdown")]
    missing = [p for p in pages if not p.get("markdown")]
    if len(fetched) < CFG["fetch"]["min_pages"] and missing:
        got = await _crawl4ai_batch([p["url"] for p in missing])
        for p in missing:
            if p["url"] in got:
                p["markdown"] = got[p["url"]]
                await cache_set(f"ws:page:{_hash(p['url'])}", p["markdown"],
                                CFG["valkey"]["page_ttl_s"])
        fetched = [p for p in pages if p.get("markdown")]
    return fetched


# ══════════════════════════════════════════════════════════════════════════════
# Etapa 5: Chunking + seleção de trechos
# ══════════════════════════════════════════════════════════════════════════════

_HEADER_RE = re.compile(r"^(#{1,6})\s+(.*)$")


def chunk_markdown(md: str, title: str, url: str) -> list[dict]:
    """Quebra o markdown por seção (headers); seções gigantes são fatiadas
    por parágrafos. Cada chunk carrega url+title pra citação."""
    cc = CFG["chunks"]
    chunks: list[dict] = []
    section, buf = "intro", []

    def flush():
        text = "\n\n".join(buf).strip()
        buf.clear()
        if len(text) < cc["min_chunk_chars"]:
            return
        while len(text) > cc["max_chunk_chars"]:
            cut = text.rfind("\n\n", 0, cc["max_chunk_chars"])
            cut = cut if cut > cc["max_chunk_chars"] // 2 else cc["max_chunk_chars"]
            chunks.append({"url": url, "title": title, "section": section,
                           "text": text[:cut].strip()})
            text = text[cut:].strip()
        if len(text) >= cc["min_chunk_chars"]:
            chunks.append({"url": url, "title": title, "section": section, "text": text})

    for line in md.splitlines():
        m = _HEADER_RE.match(line)
        if m:
            flush()
            section = m.group(2).strip()[:80] or section
        else:
            buf.append(line)
    flush()
    return chunks


def select_chunks(chunks: list[dict], query: str) -> list[dict]:
    """BM25 dos chunks contra a query. Garante ≥1 chunk por página (o melhor
    de cada), respeita max_per_page e para no orçamento de tokens."""
    cc = CFG["chunks"]
    if not chunks:
        return []
    scores = _bm25_rank(query, [c["text"] for c in chunks])
    for c, s in zip(chunks, scores):
        c["score"] = s

    best_per_page: dict[str, dict] = {}
    for c in sorted(chunks, key=lambda x: x["score"], reverse=True):
        best_per_page.setdefault(c["url"], c)
    picked: list[dict] = []
    budget = cc["max_tokens_total"]
    per_page_count: dict[str, int] = {}  # inclui o passo 1 — max_per_page é TOTAL por página

    def take(c: dict) -> bool:
        nonlocal budget
        if any(c is p for p in picked) or budget <= 0:
            return False
        est = len(c["text"]) // 4 + 1
        if est > budget and picked:
            return False
        picked.append(c)
        budget -= est
        per_page_count[c["url"]] = per_page_count.get(c["url"], 0) + 1
        return True

    for c in best_per_page.values():  # 1) melhor chunk de cada página
        take(c)
    for c in sorted(chunks, key=lambda x: x["score"], reverse=True):  # 2) preenche por score
        if per_page_count.get(c["url"], 0) >= cc["max_per_page"]:
            continue
        take(c)
    return picked


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline completa
# ══════════════════════════════════════════════════════════════════════════════


def _format(chunks: list[dict], query: str) -> str:
    parts = [f'Resultados da busca por "{query}":', ""]
    for i, c in enumerate(chunks, 1):
        parts.append(f"[{i}] {c['title']}")
        parts.append(c["url"])
        parts.append(c["text"])
        parts.append("")
    return "\n".join(parts).strip()


async def run_pipeline(query: str, max_results: int) -> str:
    # 0) web stack on-demand — sobe searxng + valkey antes de qualquer acesso
    #    (sem isso a 1ª busca após o boot degrada sem cache/sem resultados)
    await _ensure_web_stack()

    # 0.1) cache da busca inteira
    ck = f"ws:search:{_hash(f'{query}::{max_results}')}"
    cached = await cache_get(ck)
    if cached:
        log.info(f"cache hit: {query!r}")
        return cached

    # 1) descoberta
    results = await searxng_search(query)
    if not results:
        return "Nenhum resultado encontrado."
    candidates = filter_results(results, max(CFG["filter"]["top_urls"], max_results))

    # 2) rerank pelos snippets → top N URLs
    top = min(max_results, CFG["filter"]["top_urls"])
    if len(candidates) <= top:
        # T9: candidatos já cabem no top — rerank por snippets é redundante.
        ranked = [(c, 0.0) for c in candidates]
    else:
        scores = _bm25_rank(query, [(c.get("title") or "") + " " + (c.get("content") or "")
                                    for c in candidates])
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    pages = [{"url": c["url"], "title": c.get("title") or c["url"],
              "snippet": c.get("content") or ""} for c, _ in ranked[:top]]

    # 3) conteúdo
    fetched = await fetch_pages(pages)
    if not fetched:
        # sem crawl: devolve só os snippets (melhor que nada)
        fallback = "\n\n".join(f"[{i}] {p['title']}\n{p['url']}\n{p['snippet']}"
                               for i, p in enumerate(pages, 1))
        return f"Não foi possível acessar o conteúdo das páginas; snippets:\n\n{fallback}"

    # 4) chunks + seleção
    chunks = [c for p in fetched for c in chunk_markdown(p["markdown"], p["title"], p["url"])]
    picked = select_chunks(chunks, query)
    if not picked:
        return "As páginas foram acessadas mas nenhum trecho relevante foi extraído."

    out = _format(picked, query)
    await cache_set(ck, out, CFG["valkey"]["search_ttl_s"])
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Memory API — gravação de fatos em memória de longo prazo (LT)
# ══════════════════════════════════════════════════════════════════════════════

MEMORY_API_URL = os.getenv("MEMORY_API_URL", "http://127.9.12.22:3000")
# Orchestrator (:9000) — projetos (escopos de memória) e criação de skills
# pelo agente (.agents/skills-created + re-sync do índice). No compose é o
# serviço `ava`; em dev cai no default com a porta do orchestrator.
ORCHESTRATOR_URL = os.getenv("ORCHESTRATOR_URL", "http://127.9.12.22:9000")

_memory_client: httpx.AsyncClient | None = None


def _get_memory_client() -> httpx.AsyncClient:
    """Client persistente para a memory_api (connection pooling, mesmo padrão
    do LLM.py). Recria de forma segura se a anterior foi fechada."""
    global _memory_client
    if _memory_client is None or _memory_client.is_closed:
        try:
            from Modules.internal_auth import internal_token as _tok_fn  # type: ignore
        except Exception:
            _tok_fn = lambda: os.getenv("AVA_INTERNAL_TOKEN", "").strip() or None  # type: ignore
        _tok = _tok_fn()
        _h: dict[str, str] = {"Authorization": f"Bearer {_tok}"} if _tok else {}
        _memory_client = httpx.AsyncClient(
            base_url=MEMORY_API_URL,
            timeout=httpx.Timeout(30.0, connect=5.0),
            limits=httpx.Limits(max_keepalive_connections=2, max_connections=4),
            headers=_h,
        )
    return _memory_client


async def _resolve_possible_update(item: dict, res: dict) -> dict:
    """Espelha `_resolve_possible_update` de Modules/LLM.py: quando o write é
    recusado com reason="possible_update:<score>" e o servidor devolve
    candidate_id, reenvia a escrita com action="update" + memory_id para
    efetivar a correção na memória candidata em vez de descartar o fato.
    Sem candidate_id, o fato NÃO vira registro solto (por design, uma correção
    não deve criar fato desancorado) — mas o descarte é logado em WARNING."""
    reason = str(res.get("reason") or "")
    if not reason.startswith("possible_update:"):
        return res
    candidate_id = res.get("candidate_id")
    if candidate_id is None:
        log.warning(
            f"[memory] possible_update sem candidate_id — fato descartado "
            f"(reason={reason!r}, text={str(item.get('text'))[:80]!r})"
        )
        return res
    log.info(
        f"[memory] possible_update — candidate_id={candidate_id}, "
        f"candidate_score={res.get('candidate_score')}, "
        f"candidate_text={str(res.get('candidate_text'))[:80]!r}"
    )
    try:
        r = await _get_memory_client().post("/write", json={
            **item, "action": "update", "memory_id": candidate_id,
        })
        r.raise_for_status()
        data = r.json()
        data["resolved"] = "update" if data.get("stored") else "not_applied"
        if not data.get("stored"):
            log.info(
                f"[memory] update LT não efetivado (candidate_id={candidate_id}): "
                f"{data.get('reason')}"
            )
        return data
    except Exception as e:
        log.warning(
            f"[memory] possible_update resolve falhou (candidate_id={candidate_id}): {e}"
        )
        return res


async def _memory_write_facts(texts: list[str]) -> list[dict]:
    """Grava os fatos em LT via POST /write/batch (1 round-trip) e resolve
    possible_update por item. Mesmo contrato do extrator de LLM.py para
    memórias semânticas não-esquecíveis: forgettable=False (isenta de decay),
    confidence=0.9 (prioridade na busca) e sequential=True (o servidor cria
    cadeia de arestas temporal_precedence entre fatos consecutivos — o PPR
    propaga contexto entre memórias do mesmo episódio)."""
    items = [
        {
            "text":        t,
            "source":      "tool:memory_write_batch",
            "confidence":  0.9,
            "forgettable": False,
            "ttl_days":    None,
        }
        for t in texts
    ]
    r = await _get_memory_client().post(
        "/write/batch", json={"items": items, "sequential": True},
    )
    r.raise_for_status()
    data = r.json()
    results = data.get("results", [])
    # T8: resoluções de possible_update em paralelo (gather).
    return await asyncio.gather(*(
        _resolve_possible_update(item, res)
        for item, res in zip(items, results)
    ))


# ══════════════════════════════════════════════════════════════════════════════
# Servidor MCP
# ══════════════════════════════════════════════════════════════════════════════

mcp = MCPServer("alpha-mcp")


@mcp.tool()
async def web_search(query: str, max_results: int = 5) -> str:
    """Busca na web e retorna os trechos mais relevantes das melhores páginas,
    cada um com título e URL de origem para citação. Use para fatos atuais,
    verificação de informações ou qualquer coisa fora do seu conhecimento.
    Para pesquisar a fundo, chame várias vezes refinando a query."""
    if not query.strip():
        return "Erro: query vazia."
    max_results = max(1, min(max_results, 10))
    try:
        return await run_pipeline(query, max_results)
    except Exception as e:
        log.exception("pipeline falhou")
        return f"Erro na busca web: {e}"


@mcp.tool()
async def math_calculate(expression: str) -> str:
    """Avalia uma expressão matemática e devolve SOMENTE o resultado.

    Use para qualquer conta: aritmética, porcentagem, potências, raiz,
    logaritmos, trigonometria, fatorial e constantes pi/e/tau. Passe apenas a
    expressão — sem texto, sem "=" e sem unidades. Exemplos válidos:
    `2 + 3 * 4`, `1500 * (1 + 0.1) ** 3`, `sqrt(81) + log(100, 10)`,
    `sin(pi/2)`, `round(355/113, 4)`, `factorial(10)`.

    Aceita `^` como potência (equivalente a `**`), `×`, `÷` e `π`. Não aceita
    variáveis, strings, comparações nem funções arbitrárias: a avaliação é
    feita por AST com allowlist, nunca por `eval`. Limites: expoente até 1000
    e fatorial até 1000. Em caso de erro devolve `Erro: ...` em português."""
    return safe_eval(expression)


@mcp.tool()
async def memory_write_batch(facts: list[str]) -> str:
    """Grava múltiplos fatos na memória de LONGO prazo (permanente) do usuário.
    Cada item de `facts` deve ser um fato AUTOCONTIDO em terceira pessoa
    (ex.: "O usuário chama-se João", "O usuário é alérgico a amendoim",
    "O autor do livro X é Y") — sem referências a "esta conversa" nem
    pronomes soltos. Use ao extrair informações úteis de documentos, páginas
    da web ou qualquer fonte que o usuário pedir para memorizar; não use
    para eventos transitórios da conversa em andamento."""
    if not isinstance(facts, list):
        return "Erro: `facts` deve ser uma lista de strings."
    cleaned = [f.strip() for f in facts if isinstance(f, str) and f.strip()]
    if not cleaned:
        return "Erro: nenhum fato válido fornecido."
    try:
        results = await _memory_write_facts(cleaned)
    except Exception as e:
        log.exception("memory_write_batch falhou")
        return f"Erro ao gravar memórias: {e}"
    stored = sum(1 for r in results if r.get("stored"))
    lines = []
    for i, (f, r) in enumerate(zip(cleaned, results), 1):
        if r.get("stored") and r.get("resolved") == "update":
            lines.append(f"[{i}] Atualizada memória candidata #{r.get('memory_id')}: {f[:100]}")
        elif r.get("stored"):
            lines.append(f"[{i}] Gravada (memory_id={r.get('memory_id')}): {f[:100]}")
        else:
            lines.append(f"[{i}] Recusada ({r.get('reason')}): {f[:100]}")
    log.info(f"[memory] memory_write_batch: {stored}/{len(cleaned)} fato(s) gravado(s)")
    return (
        f"{stored}/{len(cleaned)} fato(s) gravados na memória de longo prazo (permanente):\n"
        + "\n".join(lines)
    )


# ══════════════════════════════════════════════════════════════════════════════
# People Cards — criar/editar cards de pessoa na memória (mesma auth do write)
# ══════════════════════════════════════════════════════════════════════════════

class MemoryToolError(Exception):
    """Erro de negócio devolvido pela memory_api (HTTP 400, JSON {"error": ...}).
    O `detail` vira o texto de erro da tool — mesmo espírito do
    MemoryToolError da camada de memória, mas definido aqui para o servidor
    MCP não depender do pacote Modules."""  # noqa: matching-memory-models-name
    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


async def _memory_api_request(method: str, path: str, payload: dict | None = None) -> dict:
    """Request autenticada à memory_api (mesmo client/Bearer do write LT).
    Levanta MemoryToolError com o `detail` do servidor em erro 400."""
    r = await _get_memory_client().request(method, path, json=payload)
    try:
        r.raise_for_status()
    except httpx.HTTPStatusError:
        detail = None
        try:
            detail = r.json().get("error") or r.json().get("detail")
        except Exception:
            pass
        raise MemoryToolError(detail or f"memory_api respondeu HTTP {r.status_code}")
    return r.json()


def _format_card(c: dict) -> str:
    """Card de pessoa em linha compacta: '#id Nome — descrição (gostos/religião/info)'."""
    extra = " / ".join(
        f"{label}: {c[label]}" for label in ("likes", "religion", "additional_info")
        if c.get(label)
    )
    desc = c.get("description") or "sem descrição"
    return f"#{c['person_id']} {c['person_name']} — {desc}" + (f" ({extra})" if extra else "")


@mcp.tool()
async def memory_people_card_create(
    person_name: str,
    description: str = "",
    likes: str = "",
    religion: str = "",
    additional_info: str = "",
) -> str:
    """Cria um card de pessoa na memória do usuário (Pessoas). Use ao aprender
    sobre alguém novo e estável na vida do usuário — quem é a pessoa
    (`description`), gostos/preferências (`likes`), crenças (`religion`) e
    outros fatos persistentes (`additional_info`). NÃO crie cards para fatos
    soltos sobre pessoas sem relevância duradoura — para isso use
    memory_write_batch. Se a pessoa já existir, o servidor recusa a criação:
    use memory_people_card_list para descobrir o person_id e
    memory_people_card_edit para atualizar o card dela."""
    if not person_name.strip():
        return "Erro: person_name vazio."
    try:
        data = await _memory_api_request("POST", "/people-card/write", {
            "person_name":     person_name.strip(),
            "description":     description.strip(),
            "likes":           likes.strip(),
            "religion":        religion.strip(),
            "additional_info": additional_info.strip(),
            "link_to_memory":  True,
        })
    except MemoryToolError as e:
        return f"Erro ao criar card de pessoa: {e.detail}"
    except Exception as e:
        log.exception("memory_people_card_create falhou")
        return f"Erro ao criar card de pessoa: {e}"
    if not data.get("stored"):
        if data.get("reason") == "duplicate":
            pid = data.get("person_id")
            return (
                f"Card duplicado: '{person_name.strip()}' já existe "
                f"(person_id={pid}). Use memory_people_card_edit para atualizar "
                f"o card dela."
            )
        return f"Card não criado ({data.get('reason')})."
    log.info(f"[people] card criado: #{data.get('person_id')} '{person_name.strip()}'")
    return (
        f"Card de pessoa criado (person_id={data.get('person_id')}, "
        f"identity_memory_id={data.get('memory_id')}): "
        f"{_format_card({'person_id': data.get('person_id'), 'person_name': person_name.strip(), 'description': description, 'likes': likes, 'religion': religion, 'additional_info': additional_info})}"
    )


@mcp.tool()
async def memory_people_card_edit(
    person_id: int,
    person_name: str | None = None,
    description: str | None = None,
    likes: str | None = None,
    religion: str | None = None,
    additional_info: str | None = None,
) -> str:
    """Edita um card de pessoa existente por person_id (descubra com
    memory_people_card_list). Campos enviados SOBRESCREVEM o valor atual
    (string vazia limpa o campo); campos deixados em None NÃO são alterados.
    Mudar description ou person_name também atualiza a memória de identidade
    da pessoa na memória de longo prazo. Use ao corrigir/complementar
    informações de alguém já cadastrado — para fatos soltos prefira
    memory_write_batch."""
    payload = {
        k: v for k, v in {
            "person_name":     person_name,
            "description":     description,
            "likes":           likes,
            "religion":        religion,
            "additional_info": additional_info,
        }.items() if v is not None
    }
    if not payload:
        return "Erro: nenhum campo para editar (todos em None)."
    try:
        c = await _memory_api_request("PATCH", f"/people-card/{person_id}", payload)
    except MemoryToolError as e:
        return f"Erro ao editar card de pessoa: {e.detail}"
    except Exception as e:
        log.exception("memory_people_card_edit falhou")
        return f"Erro ao editar card de pessoa: {e}"
    log.info(f"[people] card editado: #{person_id}")
    return f"Card atualizado: {_format_card(c)}"


@mcp.tool()
async def memory_people_card_list() -> str:
    """Lista todas as pessoas cadastradas na memória do usuário (people cards).
    Use antes de memory_people_card_create para descobrir se a pessoa já
    existe (evitar duplicado) e obter o person_id para edição. Retorna uma
    linha por pessoa: '#person_id Nome — descrição (extras)'."""
    try:
        data = await _memory_api_request("GET", "/people-card/list")
    except MemoryToolError as e:
        return f"Erro ao listar cards de pessoa: {e.detail}"
    except Exception as e:
        log.exception("memory_people_card_list falhou")
        return f"Erro ao listar cards de pessoa: {e}"
    people = data.get("people", [])
    if not people:
        return "Nenhuma pessoa cadastrada."
    lines = [_format_card(c) for c in people]
    return f"{len(people)} pessoa(s) cadastrada(s):\n" + "\n".join(lines)


def _format_identity(c: dict) -> str:
    """Card de identidade em linha compacta: 'Nome — descrição (papéis/info)'."""
    extra = " / ".join(
        f"{label}: {c[label]}" for label in ("roles", "additional_info")
        if c.get(label)
    )
    desc = c.get("description") or "sem descrição"
    return f"{c.get('name', '?')} — {desc}" + (f" ({extra})" if extra else "")


@mcp.tool()
async def memory_identity_get() -> str:
    """Lê o card de IDENTIDADE da Alpha — quem VOCÊ é (nome, descrição,
    papéis/valores e informações extras persistentes). Use para responder
    perguntas sobre si mesma e antes de memory_identity_edit. O card é
    único (singleton) e nasce no boot da memória a partir da persona."""
    try:
        c = await _memory_api_request("GET", "/identity")
    except MemoryToolError as e:
        return f"Erro ao ler card de identidade: {e.detail}"
    except Exception as e:
        log.exception("memory_identity_get falhou")
        return f"Erro ao ler card de identidade: {e}"
    return (
        f"memory_id={c.get('memory_id')} — {_format_identity(c)}"
    )


@mcp.tool()
async def memory_identity_edit(
    name: str | None = None,
    description: str | None = None,
    roles: str | None = None,
    additional_info: str | None = None,
) -> str:
    """Edita o card de identidade da Alpha (card único/singleton — quem a
    própria assistente É). Campos enviados SOBRESCREVEM o valor atual
    (string vazia limpa o campo); campos deixados em None NÃO são alterados.
    Mudar name ou description também atualiza a memória de identidade LT
    dela na memória de longo prazo (o nó no grafo permanece estável). Use ao
    aprender algo duradouro sobre si mesma (papéis, valores, relações,
    preferências próprias) — para fatos soltos use memory_write_batch."""
    payload = {
        k: v for k, v in {
            "name":            name,
            "description":     description,
            "roles":           roles,
            "additional_info": additional_info,
        }.items() if v is not None
    }
    if not payload:
        return "Erro: nenhum campo para editar (todos em None)."
    try:
        c = await _memory_api_request("PATCH", "/identity", payload)
    except MemoryToolError as e:
        return f"Erro ao editar card de identidade: {e.detail}"
    except Exception as e:
        log.exception("memory_identity_edit falhou")
        return f"Erro ao editar card de identidade: {e}"
    log.info(f"[identity] card editado: campos={sorted(payload)}")
    return f"Card de identidade atualizado: {_format_identity(c)}"


# Renderizadores da aba Artefatos. Manter em sincronia com `artifact_kind()`
# de Manager/src/preview.rs (o Manager é quem valida e serve o arquivo).
_ARTIFACT_EXTENSIONS: dict[str, str] = {}
for _kind, _exts in {
    "html": ("html", "htm"),
    "pdf": ("pdf",),
    "image": ("png", "jpg", "jpeg", "gif", "webp", "svg", "bmp", "avif", "ico"),
    "model": ("glb", "gltf", "stl", "obj"),
    "document": (
        "md", "markdown", "txt", "text", "json", "jsonl", "csv", "tsv",
        "yaml", "yml", "xml", "log", "rst",
    ),
    "media": ("mp4", "webm", "ogv", "mov", "mp3", "wav", "ogg", "m4a", "flac"),
    "code": (
        "py", "js", "mjs", "ts", "tsx", "jsx", "css", "rs", "go", "java",
        "c", "cpp", "h", "hpp", "sql", "sh", "ps1", "toml", "ini",
    ),
}.items():
    for _ext in _exts:
        _ARTIFACT_EXTENSIONS[_ext] = _kind


def _artifact_kind_for_path(path: str) -> str | None:
    ext = Path(str(path or "")).suffix.lstrip(".").lower()
    return _ARTIFACT_EXTENSIONS.get(ext)


def _artifact_payload(path: str, title: str, description: str,
                      kind: str | None = None) -> str:
    """Monta o marcador JSON que o orchestrator repassa como evento de UI."""
    raw_path = str(path or "").strip()
    if not raw_path:
        return "Erro: `path` vazio."
    detected = _artifact_kind_for_path(raw_path)
    if detected is None:
        return (
            "Erro: extensão não suportada no preview. Use html/pdf/imagem/"
            "modelo 3D (glb, gltf, stl, obj)/documento/mídia/código."
        )
    clean_kind = str(kind or "").strip().lower() or detected
    clean_title = str(title or "").strip() or Path(raw_path).stem or "Artefato"
    payload = {
        "kind": "ava_artifact_preview",
        "artifact_kind": clean_kind,
        "path": raw_path,
        "title": clean_title,
        "description": str(description or "").strip(),
    }
    log.info(f"[artifact_preview] publicado para a WebUI: {raw_path!r} "
             f"({clean_kind!r}, {clean_title!r})")
    return json.dumps(payload, ensure_ascii=False)


@mcp.tool()
async def artifact_preview(path: str, title: str = "", description: str = "",
                           kind: str = "") -> str:
    """Publica na aba Artefatos da WebUI um arquivo já gravado em disco.
    Use SEMPRE depois de escrever/atualizar o arquivo com as tools de
    arquivo: o preview lê do disco e recarrega sozinho quando ele muda.

    Formatos aceitos (o renderizador é inferido da extensão):
      - HTML/HTM: página interativa, com CSS/JS/imagens irmãos;
      - PDF: visualizador nativo do navegador;
      - Imagens: png/jpg/gif/webp/svg/bmp/avif/ico;
      - Modelos 3D: glb/gltf (com texturas irmãs), stl e obj — girar com
        o mouse, zoom com a roda, botão de reset no canto;
      - Documentos: md/txt/json/csv/yaml/xml/log (markdown renderizado);
      - Mídia: mp4/webm/mov/ogv e mp3/wav/ogg/m4a/flac;
      - Código: py/js/ts/css/rs/go/sql/sh/etc. em visualização de texto.

    `path` é relativo ao cwd da sessão (ou absoluto DENTRO dele) — o Manager
    valida e serve o arquivo sem copiar o conteúdo para o histórico do LLM.
    `title`/`description` aparecem na lista; `kind` pode forçar o
    renderizador quando a extensão é ambígua. Retorne ao usuário que o
    artefato está na aba Artefatos; NÃO cole o conteúdo no chat."""
    return _artifact_payload(path, title, description, kind)


@mcp.tool()
async def html_preview(path: str, title: str = "", description: str = "") -> str:
    """Alias compatível de `artifact_preview` para páginas HTML.
    Publica na aba Artefatos da WebUI um HTML já gravado em disco; use a
    nova `artifact_preview` para qualquer outro tipo de arquivo."""
    return _artifact_payload(path, title, description)


# ══════════════════════════════════════════════════════════════════════════════
# Ferramentas de HOST — leitura, busca e shell no computador do usuário
# ══════════════════════════════════════════════════════════════════════════════
# O alpha-mcp vive no container; estas tools chamam /host/* no orchestrator,
# que faz proxy para o Manager (processo do HOST, mesmo usuário do desktop).
# Segurança: todas exigem o Bearer interno; o Manager recusa sem ele.

def _chat_headers_from_ctx(ctx: Context | None) -> dict[str, str]:
    """Repassa o X-Ava-Chat-Id da sessão MCP (injetado pelo Manager por
    chat) para o orchestrator/Manager nas tools de host."""
    if ctx is None:
        return {}
    try:
        headers = ctx.headers or {}
    except Exception:
        return {}
    cid = headers.get("x-ava-chat-id") or headers.get("X-Ava-Chat-Id") or ""
    cid = str(cid).strip()
    return {"X-Ava-Chat-Id": cid} if cid else {}


async def _host_tool(action: str, payload: dict, timeout: float = 60.0,
                     ctx: Context | None = None) -> str:
    try:
        data = await _orchestrator_request(
            "POST", f"/host/{action}", payload, timeout=timeout,
            headers=_chat_headers_from_ctx(ctx) or None,
        )
    except MemoryToolError as e:
        return f"Erro: {e.detail}"
    except Exception as e:
        log.exception("host tool %s falhou", action)
        return f"Erro: {e}"
    return json.dumps(data, ensure_ascii=False)


@mcp.tool()
async def host_read_file(path: str, cwd: str = "", offset: int = 1,
                         limit: int = 2000, ctx: Context | None = None) -> str:
    """Lê um arquivo de texto NO HOST (computador do usuário), não no
    container. Use para inspecionar código, configs, logs, JSON etc.
    `path` aceita caminho relativo ao `cwd` (padrão: pasta home) ou absoluto.
    `offset` é 1-based; `limit` é o máximo de linhas (até 10000). Retorna
    `content`, `total_lines` e `truncated`."""
    return await _host_tool("read", {
        "path": path, "cwd": cwd or None,
        "offset": int(offset or 1), "limit": int(limit or 2000),
    }, ctx=ctx)


@mcp.tool()
async def host_list_dir(path: str = ".", cwd: str = "",
                        ctx: Context | None = None) -> str:
    """Lista um diretório NO HOST. Retorna nome, caminho, se é diretório e
    tamanho de cada entrada. Use antes de ler arquivos para descobrir a
    estrutura; `path` é relativo ao `cwd` (padrão: home) ou absoluto."""
    return await _host_tool("list", {"path": path, "cwd": cwd or None}, ctx=ctx)


@mcp.tool()
async def host_glob(pattern: str, cwd: str = "", max_results: int = 500,
                    ctx: Context | None = None) -> str:
    """Busca arquivos/diretórios NO HOST por padrão glob (ex.:
    `src/**/*.ts`, `**/package.json`). `cwd` é a base (padrão: home) e
    `pattern` pode ser absoluto. Retorna caminhos, `is_dir` e `size`."""
    return await _host_tool("glob", {
        "pattern": pattern, "cwd": cwd or None,
        "max_results": int(max_results or 500),
    }, ctx=ctx)


@mcp.tool()
async def host_grep(pattern: str, path: str = ".", cwd: str = "",
                    max_results: int = 200, fixed_strings: bool = False,
                    ctx: Context | None = None) -> str:
    """Busca o CONTEÚDO de arquivos NO HOST (equivalente a `rg`/`grep`).
    `pattern` é regex por padrão; use `fixed_strings=true` para texto literal.
    `path` é o arquivo/diretório alvo (relativo ao `cwd` ou absoluto).
    Retorna as linhas no formato `arquivo:linha:texto`."""
    return await _host_tool("grep", {
        "pattern": pattern, "path": path, "cwd": cwd or None,
        "max_results": int(max_results or 200),
        "fixed_strings": bool(fixed_strings),
    }, ctx=ctx)


@mcp.tool()
async def host_write_file(path: str, content: str, cwd: str = "",
                         create_dirs: bool = True,
                         ctx: Context | None = None) -> str:
    """Grava (cria ou sobrescreve) um arquivo NO HOST. Use para gerar HTML,
    código, configs e documentos. `path` é relativo ao `cwd` (padrão: home)
    ou absoluto; `create_dirs=true` cria os diretórios-pai. Retorna `path`,
    `bytes` e `ok`."""
    return await _host_tool("write", {
        "path": path, "content": content, "cwd": cwd or None,
        "create_dirs": bool(create_dirs),
    }, ctx=ctx)


@mcp.tool()
async def host_edit(path: str, old_string: str, new_string: str,
                    cwd: str = "", replace_all: bool = False,
                    ctx: Context | None = None) -> str:
    """Edita um arquivo NO HOST substituindo um trecho EXATO. `old_string`
    precisa existir; se aparecer mais de uma vez, informe
    `replace_all=true` ou um trecho mais específico. Use para correções
    cirúrgicas sem reescrever o arquivo inteiro. Retorna `replacements`."""
    return await _host_tool("edit", {
        "path": path, "old_string": old_string, "new_string": new_string,
        "cwd": cwd or None, "replace_all": bool(replace_all),
    }, ctx=ctx)


@mcp.tool()
async def host_shell(command: str, timeout_s: int, cwd: str = "",
                     background: bool = False,
                     ctx: Context | None = None) -> str:
    """Executa um comando de shell NO HOST (bash -lc; cmd no Windows), com o
    mesmo usuário do desktop — sem isolamento do container. Use para build,
    testes, git, scripts e inspeção do sistema. `cwd` é o diretório de
    trabalho (padrão: home). `timeout_s` é OBRIGATÓRIO e escolhido por você
    conforme o comando (segundos > 0; não há default nem teto fixo). Escolha
    um valor que cubra a execução real: comando curto use algo como 60;
    build/treino/download longo use o tempo estimado com folga.
    Retorna `ok`, `exit_code`, `stdout`, `stderr`, `timed_out` e `duration_ms`.
    Prefira comandos não interativos e limites de saída.

    IMPORTANTE: para qualquer comando que possa demorar mais que alguns
    segundos (build, instalação/download, testes, servidor, script de dados,
    treino) use SEMPRE `background=true`. O modo background retorna `job_id`
    na hora e NÃO ocupa a fila de tools do MCP Manager; o processo continua
    rodando depois do fim do turno até terminar sozinho ou ser encerrado com
    `host_shell_kill`, e aparece na aba Shell / faixa de progresso do chat.
    Não use sleep/poll em loop: consulte com `host_shell_status` só quando
    precisar. Use o modo síncrono apenas para comandos rápidos (~20s ou menos);
    o shell síncrono pode ser encerrado automaticamente quando o turno termina.

    Com `background=true`, o comando roda desacoplado e a tool retorna na
    hora com `job_id`, `pid` e `log_path`; nesse modo `timeout_s` não limita
    o job — o processo continua até terminar/ser encerrado e sobrevive ao fim
    do turno e a restarts dos serviços. Consulte o progresso com
    `host_shell_status` e encerre com `host_shell_kill`."""
    try:
        timeout_s_val = int(timeout_s)
    except (TypeError, ValueError):
        return "Erro: timeout_s deve ser um inteiro positivo (segundos)."
    if timeout_s_val <= 0:
        return "Erro: timeout_s deve ser > 0 (segundos)."
    if background:
        return await _host_tool("shell/background", {
            "command": command, "cwd": cwd or None,
            "timeout_s": timeout_s_val,
        }, timeout=30.0, ctx=ctx)
    return await _host_tool("shell", {
        "command": command, "cwd": cwd or None,
        "timeout_s": timeout_s_val,
    }, timeout=float(timeout_s_val) + 15.0, ctx=ctx)


@mcp.tool()
async def host_shell_status(job_id: str, tail_chars: int = 8000,
                            ctx: Context | None = None) -> str:
    """Consulta um job de shell em background iniciado com
    `host_shell(background=true)`. Retorna `job_id`, `status`
    (`running`/`done`/`unknown`), `pid`, `exit_code`, `log_path` e o tail
    da saída em `stdout_tail` (o log completo está em `log_path`)."""
    return await _host_tool("shell/status", {
        "job_id": job_id,
        "tail_chars": int(tail_chars or 8000),
    }, timeout=30.0, ctx=ctx)


@mcp.tool()
async def host_shell_kill(job_id: str, ctx: Context | None = None) -> str:
    """Encerra um job de shell em background (SIGTERM no grupo do processo,
    com SIGKILL de reserva). Retorna o mesmo formato de `host_shell_status`."""
    return await _host_tool("shell/kill", {"job_id": job_id}, timeout=30.0, ctx=ctx)


# ══════════════════════════════════════════════════════════════════════════════
# Tool Tips — dicas de execução que VOCÊ grava sobre suas próprias tools
# ══════════════════════════════════════════════════════════════════════════════
# Memória de USO REAL, aditiva à description (fonte da verdade da tool continua
# sendo o MCP): as dicas voltam no bloco "Tool tips" do system prompt SÓ das
# tools carregadas na rodada. Cap firme por tool (o servidor recusa a 6ª com
# orientação de remoção) e dedup (refinamento atualiza a dica existente). A
# política de O QUE gravar vive na description das tools abaixo — é o que o
# modelo lê no schema.

@mcp.tool()
async def tool_tip_add(tool: str, tip: str) -> str:
    """Grava uma dica de EXECUÇÃO sobre uma tool, para os seus turnos futuros
    (aparece no bloco "Tool tips" sempre que a tool for carregada). Grave
    APENAS uma limitação não-óbvia e DURÁVEL que você descobriu USANDO a tool
    nesta conversa: modo de falha ("falha com payload > 5MB"), requisito de
    ordem ("chame X antes de Y, senão retorna vazio"), armadilha de parâmetro.
    `tool` é o nome exato da tool: graph_name para MCP ('servidor__tool', ex.:
    'alpha-mcp__host_shell') ou o nome da tool nativa (ex.:
    'memory_search', 'list_plans'). `tip` é UMA frase imperativa e GERAL — não
    o caso específico desta conversa.
    NÃO use para: fatos do usuário/tarefa (memory_write_batch), preferência ou
    ranking entre tools (a seleção é automática), ou o que a description já diz.
    Se a tool já atingiu o limite de dicas, remova a mais fraca antes (tool_tip_remove)."""
    if not tool.strip():
        return "Erro: `tool` vazia."
    if not tip.strip():
        return "Erro: `tip` vazia."
    try:
        data = await _memory_api_request("POST", "/tools/tips", {
            "tool": tool.strip(),
            "tip": tip.strip(),
        })
    except MemoryToolError as e:
        return f"Erro ao gravar dica: {e.detail}"
    except Exception as e:
        log.exception("tool_tip_add falhou")
        return f"Erro ao gravar dica: {e}"
    if data.get("status") == "updated":
        log.info(f"[tips] '{tool}' dica #{data.get('tip_id')} atualizada (refinamento)")
        return (f"Dica existente atualizada (#{data.get('tip_id')}) — "
                f"{data.get('tips_count')} dica(s) ativa(s) para '{tool}'.")
    log.info(f"[tips] '{tool}' dica #{data.get('tip_id')} gravada")
    return (f"Dica gravada (#{data.get('tip_id')}) — "
            f"{data.get('tips_count')} dica(s) ativa(s) para '{tool}'.")


@mcp.tool()
async def tool_tip_remove(tool: str, tip_id: int) -> str:
    """Retira (retrata) uma dica sua sobre uma tool — use quando a dica provou
    estar errada, desatualizada, ou quando você precisa de espaço para uma
    dica melhor. `tool` é o nome completo ('servidor__tool') e `tip_id` é o id
    mostrado no bloco "Tool tips" do system prompt (ex.: [#3] → 3)."""
    if not tool.strip():
        return "Erro: `tool` vazia."
    try:
        data = await _memory_api_request("DELETE", f"/tools/tips/{int(tip_id)}?tool={tool.strip()}")
    except MemoryToolError as e:
        return f"Erro ao remover dica: {e.detail}"
    except Exception as e:
        log.exception("tool_tip_remove falhou")
        return f"Erro ao remover dica: {e}"
    log.info(f"[tips] '{tool}' dica #{tip_id} retratada")
    return f"Dica #{tip_id} de '{tool}' removida."


# ══════════════════════════════════════════════════════════════════════════════
# Agent Skills — criação em runtime via orchestrator (:9000)
# ══════════════════════════════════════════════════════════════════════════════
# A face "criar coisa duradoura" do AVA:
#   - skill_*: playbook SKILL.md reutilizável (.agents/skills-created/); o
#     orchestrator escreve e re-sincroniza o índice semântico na hora — a
#     skill fica selecionável na próxima pergunta (use_skill carrega).

_orchestrator_client: httpx.AsyncClient | None = None


def _get_orchestrator_client() -> httpx.AsyncClient:
    """Client persistente do orchestrator (connection pooling, Bearer interno
    — mesmo padrão do _get_memory_client)."""
    global _orchestrator_client
    if _orchestrator_client is None or _orchestrator_client.is_closed:
        try:
            from Modules.internal_auth import internal_token as _tok_fn  # type: ignore
        except Exception:
            _tok_fn = lambda: os.getenv("AVA_INTERNAL_TOKEN", "").strip() or None  # type: ignore
        _tok = _tok_fn()
        _h: dict[str, str] = {"Authorization": f"Bearer {_tok}"} if _tok else {}
        _orchestrator_client = httpx.AsyncClient(
            base_url=ORCHESTRATOR_URL,
            timeout=httpx.Timeout(30.0, connect=5.0),
            limits=httpx.Limits(max_keepalive_connections=2, max_connections=4),
            headers=_h,
        )
    return _orchestrator_client


async def _orchestrator_request(method: str, path: str, payload: dict | None = None,
                               timeout: float | None = None,
                               headers: dict[str, str] | None = None) -> dict:
    """Request autenticada ao orchestrator. Levanta MemoryToolError com o
    `detail` do servidor em erro HTTP (mesmo contrato da _memory_api_request).
    `timeout` sobrescreve o timeout do client (usado pelo shell do host)."""
    kwargs = {"json": payload}
    if timeout is not None:
        kwargs["timeout"] = timeout
    if headers:
        kwargs["headers"] = headers
    r = await _get_orchestrator_client().request(method, path, **kwargs)
    try:
        r.raise_for_status()
    except httpx.HTTPStatusError:
        detail = None
        try:
            detail = r.json().get("error") or r.json().get("detail")
        except Exception:
            pass
        raise MemoryToolError(detail or f"orchestrator respondeu HTTP {r.status_code}")
    return r.json()


@mcp.tool()
async def skill_create(
    name: str,
    description: str,
    content: str,
    files: dict[str, str] | None = None,
    overwrite: bool = False,
) -> str:
    """Cria uma NOVA skill (playbook reutilizável, formato SKILL.md) que fica
    permanentemente disponível: na PRÓXIMA pergunta ela já entra na seleção
    semântica e pode ser carregada com use_skill. Use quando o usuário pedir
    para salvar um procedimento/fluxo de trabalho para reuso ("transforma
    isso em skill", "salva esse passo a passo") — NÃO para fatos de memória
    (memory_write_batch) nem para instruções de UMA conversa.
    Parâmetros:
    - name: kebab-case (ex.: "deploy-frontend"); espaços/maíusculas viram
      slug automaticamente.
    - description: 1-2 linhas dizendo O QUE a skill faz e QUANDO usar — é
      ELA que o seletor semântico usa para achar a skill; descrição vaga =
      skill nunca selecionada.
    - content: o playbook em markdown (passo a passo, regras, exemplos) —
      SEM frontmatter (o servidor adiciona name/description).
    - files: opcional {"references/api.md": "..."} — arquivos de apoio lidos
      depois com skill_file.
    Se já existir skill com esse nome no diretório de criação, recusa —
    reenvie com overwrite=true para substituir (substituição total: arquivos
    antigos da pasta são apagados). Skill de mesmo nome instalada pelo CLI
    `skills` no projeto NÃO pode ser sombreada — o servidor pede outro nome."""
    if not name.strip():
        return "Erro: nome da skill vazio."
    try:
        data = await _orchestrator_request("POST", "/skills/create", {
            "name": name.strip(),
            "description": description,
            "content": content,
            "files": files,
            "overwrite": overwrite,
        })
    except MemoryToolError as e:
        return f"Erro ao criar skill: {e.detail}"
    except Exception as e:
        log.exception("skill_create falhou")
        return f"Erro ao criar skill: {e}"
    log.info(f"[skills] skill_create OK: {data.get('name')!r} (indexed={data.get('indexed')})")
    note = data.get("note") or ""
    return f"Skill '{data.get('name')}' criada em {data.get('dir')}. {note}"


@mcp.tool()
async def skill_list() -> str:
    """Lista TODAS as skills instaladas (as do projeto via CLI `skills`, as
    globais e as que você criou com skill_create) com nome, descrição, origem
    e se já estão indexadas. Use antes de skill_create (não duplicar o que já
    existe) e quando o usuário perguntar "quais skills você tem?". A seleção
    por pergunta já injeta as relevantes automaticamente — isto é a visão
    geral do catálogo."""
    try:
        data = await _orchestrator_request("GET", "/skills")
    except MemoryToolError as e:
        return f"Erro ao listar skills: {e.detail}"
    except Exception as e:
        log.exception("skill_list falhou")
        return f"Erro ao listar skills: {e}"
    skills = data.get("skills") or []
    if not skills:
        return "Nenhuma skill instalada (nem via `npx skills add`, nem criada com skill_create)."
    lines = [f"{data.get('count')} skill(s):"]
    for s in skills:
        desc = (s.get("description") or "").strip()
        if len(desc) > 120:
            desc = desc[:117] + "..."
        origin = "criada pelo agente" if "skills-created" in str(s.get("dir")) else (s.get("source") or "sem proveniência")
        lines.append(
            f"  {s.get('name')} — {desc} [{origin}]"
            + ("" if s.get("indexed") else " [fora do índice]")
        )
    return "\n".join(lines)



# ══════════════════════════════════════════════════════════════════════════════
# Livros — leitura da Alpha (Etapa 2): descoberta, sumário e leitura unificada
# ══════════════════════════════════════════════════════════════════════════════

def _fmt_book_chunk(c: dict) -> str:
    head = f"[chunk {c.get('ordinal')}"
    if c.get("book_title"):
        head += f" · {c['book_title']}"
    if c.get("section_title"):
        head += f" · {c['section_title']}"
    head += "]"
    if c.get("role") == "context":
        head += " (contexto)"
    if c.get("activated"):
        head += f" [ativado {c.get('confidence_before')}→{c.get('confidence_after')}]"
    elif c.get("score") is not None:
        head += f" [score {c.get('score')}]"
    return f"{head}\n{c.get('text') or ''}"


# ══════════════════════════════════════════════════════════════════════════════
# MCP Manager — configuração de servidores MCP e exemplos de acionamento
# ══════════════════════════════════════════════════════════════════════════════
# Falam com o orchestrator (que faz proxy autenticado para o mcp_manager do
# tray). O alpha-mcp nunca guarda token do manager; o objetivo é o agente
# configurar/atualizar MCPs e gerar exemplos em pt-BR para a seleção semântica.

def _mcp_public_server(s: dict) -> dict:
    return {
        "name": s.get("name"),
        "transport": s.get("transport"),
        "enabled": s.get("enabled"),
        "always_on": s.get("always_on"),
        "url": s.get("url") or "",
        "command": s.get("command") or "",
        "args": s.get("args") or [],
        "skill_summary": s.get("skill_summary") or "",
        "tools_count": s.get("tools"),
        "examples_tools": len(s.get("examples") or {}),
        "unhealthy": bool(s.get("unhealthy")),
    }


@mcp.tool()
async def mcp_servers_list() -> str:
    """Lista os servidores MCP cadastrados no Alpha (nome, transporte, resumo,
    quantidade de tools e se já têm exemplos de acionamento). Use antes de
    adicionar um MCP (para não duplicar) e no início das configurações
    iniciais para saber quais servidores/tools precisam de exemplos em
    português."""
    try:
        data = await _orchestrator_request("GET", "/mcp/servers")
    except MemoryToolError as e:
        return f"Erro ao listar servidores MCP: {e.detail}"
    except Exception as e:
        log.exception("mcp_servers_list falhou")
        return f"Erro ao listar servidores MCP: {e}"
    servers = [_mcp_public_server(s) for s in (data.get("servers") or [])]
    return json.dumps({"servers": servers}, ensure_ascii=False, indent=2)


@mcp.tool()
async def mcp_server_tools(server: str) -> str:
    """Lista as tools de um servidor MCP cadastrado com descrição real,
    input_schema e exemplos atuais em português. Use para descobrir o nome
    exato de cada tool e gerar exemplos de acionamento corretos (baseados na
    descrição/schema, sem inventar funcionalidades)."""
    if not str(server or "").strip():
        return "Erro: informe o nome do servidor MCP."
    try:
        data = await _orchestrator_request(
            "GET", f"/mcp/servers/{server.strip()}/tools")
    except MemoryToolError as e:
        return f"Erro ao listar tools de '{server}': {e.detail}"
    except Exception as e:
        log.exception("mcp_server_tools falhou")
        return f"Erro ao listar tools de '{server}': {e}"
    return json.dumps({
        "server": data.get("server") or server,
        "tools": data.get("tools") or [],
    }, ensure_ascii=False)


@mcp.tool()
async def mcp_server_add(
    name: str,
    transport: str = "http",
    url: str = "",
    command: str = "",
    args: list[str] | None = None,
    env: dict[str, str] | None = None,
    headers: dict[str, str] | None = None,
    package: str = "",
    skill_summary: str = "",
    always_on: bool = False,
    enabled: bool = True,
    autostart: dict | None = None,
) -> str:
    """Registra (ou atualiza) um servidor MCP no Alpha e sincroniza as tools
    dele no grafo. Use quando o usuário pedir para adicionar/configurar um MCP.
    Tipos:
    - transport="http": informe `url` (http/https) e, se precisar, `headers`
      (ex.: {"Authorization": "Bearer ..."}).
    - transport="npm" (ou informe `package`): pacote npm executado com
      `npx -y <package>`; `args` extras opcionais.
    - transport="stdio": informe `command` (allowlist: npx, uvx, python3,
      node, python, uv), `args` opcionais e `env` opcional.
    `skill_summary` é a descrição curta do servidor para a seleção; após
    registrar, chame mcp_server_tools(name) e gere os exemplos em português
    com mcp_server_set_examples. Retorna o resumo do servidor e as tools
    (nome/descrição) para você criar os exemplos."""
    name = str(name or "").strip()
    if not name:
        return "Erro: informe `name` do servidor MCP."
    t = str(transport or "").strip().lower()
    args_list = [str(a) for a in (args or [])]
    env_map = {str(k): str(v) for k, v in (env or {}).items()}
    headers_map = {str(k): str(v) for k, v in (headers or {}).items()}
    payload: dict = {
        "name": name,
        "skill_summary": str(skill_summary or "").strip(),
        "enabled": bool(enabled),
        "always_on": bool(always_on),
    }
    if package.strip():
        pkg = package.strip()
        payload.update({
            "transport": "stdio",
            "command": "npx",
            "args": ["-y", pkg, *args_list],
            "env": env_map,
        })
    elif t in ("http", "streamable-http", "streamable_http"):
        if not str(url or "").strip():
            return "Erro: servidor HTTP exige `url` (http:// ou https://)."
        payload.update({
            "transport": "http",
            "url": str(url).strip(),
            "headers": headers_map,
        })
    elif t in ("npm", "npx"):
        return "Erro: para instalar pacote npm informe `package` (ex.: '@playwright/mcp')."
    elif t == "stdio":
        if not str(command or "").strip():
            return "Erro: servidor stdio exige `command`."
        payload.update({
            "transport": "stdio",
            "command": str(command).strip(),
            "args": args_list,
            "env": env_map,
        })
    else:
        return f"Erro: transport inválido '{transport}'. Use 'http', 'npm' ou 'stdio'."
    if autostart:
        payload["autostart"] = autostart
    try:
        reg = await _orchestrator_request("POST", "/mcp/servers", payload)
    except MemoryToolError as e:
        return f"Erro ao registrar MCP '{name}': {e.detail}"
    except Exception as e:
        log.exception("mcp_server_add register falhou")
        return f"Erro ao registrar MCP '{name}': {e}"
    try:
        sync = await _orchestrator_request(
            "POST", f"/mcp/servers/{name}/sync", {}, timeout=180.0)
    except MemoryToolError as e:
        return (f"MCP '{name}' registrado, mas o sync falhou: {e.detail}. "
                f"Corrija a conexão/configuração e chame mcp_server_add de novo ou "
                f"mcp_server_set_examples depois do sync.")
    except Exception as e:
        log.exception("mcp_server_add sync falhou")
        return f"MCP '{name}' registrado, mas o sync falhou: {e}"
    return json.dumps({
        "registered": True,
        "updated": bool(reg.get("updated")),
        "name": name,
        "skill_summary": sync.get("skill_summary") or payload.get("skill_summary") or "",
        "synced": sync.get("synced", 0),
        "tools": sync.get("tools") or [],
        "next_step": "Gere 3-5 exemplos em português para cada tool e chame mcp_server_set_examples.",
    }, ensure_ascii=False)


@mcp.tool()
async def mcp_server_set_examples(
    server: str,
    examples: dict[str, list[str]],
    replace: bool = False,
) -> str:
    """Salva exemplos (frases-gatilho em português que o usuário digitaria)
    por tool de um servidor MCP e re-sincroniza o grafo de seleção. `examples`
    é um mapa {nome_da_tool: ["frase 1", "frase 2", ...]} — 3 a 5 frases curtas
    e naturais por tool, baseadas na descrição e no input_schema reais da tool.
    Com replace=false (padrão) faz merge por tool (só sobrescreve as tools
    enviadas); replace=true limpa os exemplos anteriores do servidor."""
    name = str(server or "").strip()
    if not name:
        return "Erro: informe `server`."
    if not isinstance(examples, dict) or not examples:
        return "Erro: `examples` deve ser um mapa {tool: [frases]}."
    clean: dict[str, list[str]] = {}
    for tool, phrases in examples.items():
        key = str(tool or "").strip()
        if not key:
            continue
        if isinstance(phrases, str):
            val = [phrases]
        elif isinstance(phrases, list):
            val = [str(p).strip() for p in phrases if str(p or "").strip()]
        else:
            continue
        if val:
            clean[key] = val[:10]
    if not clean:
        return "Erro: nenhum exemplo válido enviado."
    try:
        data = await _orchestrator_request(
            "POST", f"/mcp/servers/{name}/examples",
            {"examples": clean, "replace": bool(replace)}, timeout=180.0,
        )
    except MemoryToolError as e:
        return f"Erro ao salvar exemplos de '{name}': {e.detail}"
    except Exception as e:
        log.exception("mcp_server_set_examples falhou")
        return f"Erro ao salvar exemplos de '{name}': {e}"
    return json.dumps({
        "updated": True,
        "server": name,
        "tools_updated": sorted(clean.keys()),
        "synced": data.get("synced", 0),
        "examples_tools": len(data.get("examples") or {}),
    }, ensure_ascii=False)


@mcp.tool()
async def book_list() -> str:
    """Lista os livros importados para leitura da Alpha (título, autor,
    nº de capítulos/seções e chunks). Use para descobrir o book_id antes de
    book_toc/book_read, ou quando o usuário perguntar quais livros você tem
    para ler. NÃO use para ler conteúdo — para isso use book_read."""
    try:
        data = await _memory_api_request("GET", "/books")
    except MemoryToolError as e:
        return f"Erro ao listar livros: {e.detail}"
    except Exception:
        log.exception("book_list falhou")
        return "Erro ao listar livros."
    books = data.get("books") or []
    if not books:
        return "Nenhum livro importado ainda."
    lines = []
    for b in books:
        autor = f" — {b['author']}" if b.get("author") else ""
        lines.append(
            f"#{b['book_id']} {b.get('title') or '?'}{autor} "
            f"({b.get('section_count', 0)} seções, {b.get('chunk_count', 0)} chunks)"
        )
    return "\n".join(lines)


@mcp.tool()
async def book_toc(book_id: int) -> str:
    """Mostra o sumário de um livro: capítulos/seções com a faixa de chunks
    de cada uma. Use antes de ler sequencialmente (book_read sem query) para
    saber onde cada capítulo começa. NÃO devolve o texto dos chunks."""
    try:
        data = await _memory_api_request("GET", f"/books/{int(book_id)}")
    except MemoryToolError as e:
        return f"Erro ao ler sumário: {e.detail}"
    except Exception:
        log.exception("book_toc falhou")
        return "Erro ao ler sumário."
    lines = [f"{data.get('title') or '?'}"
             + (f" — {data['author']}" if data.get("author") else "")]
    for s in data.get("sections") or []:
        indent = "  " * max(0, int(s.get("level") or 1) - 1)
        rng = ""
        if s.get("chunk_end"):
            rng = f" [chunks {s.get('chunk_start')}–{s.get('chunk_end')}]"
        lines.append(f"{indent}- {s.get('title') or '(início)'}{rng}")
    return "\n".join(lines)


@mcp.tool()
async def book_import_file(
    file_path: str,
    title: str | None = None,
    author: str = "",
) -> str:
    """Importa um livro (PDF ou EPUB) do disco para a memória da Alpha.
    Converte o arquivo para Markdown e o segmenta em chunks por headings.
    `file_path` é o caminho absoluto ou relativo ao cwd da sessão.
    `title` opcional (padrão: nome do arquivo); `author` opcional.
    Retorna o book_id se bem-sucedido ou o motivo da falha."""
    try:
        data = await _memory_api_request("POST", "/books/import-file", {
            "file_path": file_path,
            "title": title,
            "author": author,
        })
    except MemoryToolError as e:
        return f"Erro ao importar livro: {e.detail}"
    except Exception:
        log.exception("book_import_file falhou")
        return "Erro ao importar livro."
    if data.get("stored"):
        return f"Livro importado com sucesso! book_id={data.get('book_id')} ({data.get('chunk_count')} chunks, {data.get('section_count')} seções)"
    return f"Falha ao importar: {data.get('reason', 'desconhecido')}"


@mcp.tool()
async def book_read(
    book_id: int | None = None,
    ordinal: int | None = None,
    count: int = 1,
    query: str | None = None,
    literal: bool = False,
    context_before: int = 0,
    context_after: int = 0,
    activate: bool | None = None,
    top_k: int = 5,
) -> str:
    """Lê trechos de livros importados. UMA tool, três modos:

    - Sequencial (sem query): lê count chunks a partir de ordinal do livro
      book_id — leitura contínua, capítulo por capítulo. Ativa os chunks
      lidos por padrão.
    - Busca semântica (query, literal=false): encontra trechos por sentido
      em todos os livros (ou só no book_id). NÃO ativa por padrão.
    - Busca literal (query, literal=true): encontra trechos com o texto
      exato (FTS). NÃO ativa por padrão.

    context_before/context_after (0–3) incluem chunks vizinhos de cada
    resultado como contexto — marcados "(contexto)" e nunca ativados.
    activate força liga/desliga a ativação (boost de leitura + evento):
    deixe None para o padrão do modo; só ative quando você realmente leu/
    usou o trecho de forma deliberada. Use book_list para descobrir ids e
    book_toc para o sumário antes de ler sequencialmente."""
    payload: dict = {
        "book_id": book_id,
        "ordinal": ordinal,
        "count": count,
        "query": query,
        "literal": literal,
        "context_before": context_before,
        "context_after": context_after,
        "activate": activate,
        "top_k": top_k,
    }
    try:
        data = await _memory_api_request("POST", "/books/read", payload)
    except MemoryToolError as e:
        return f"Erro ao ler livro: {e.detail}"
    except Exception:
        log.exception("book_read falhou")
        return "Erro ao ler livro."
    chunks = data.get("chunks") or []
    if not chunks:
        return "Nenhum trecho encontrado."
    mode = data.get("mode") or "?"
    header = f"Modo: {mode}" + (" · ativado" if data.get("activated") else "")
    body = header + "\n\n" + "\n\n".join(_fmt_book_chunk(c) for c in chunks)
    # Marcador estruturado p/ a barra lateral da WebUI (Etapa 6): o
    # orchestrator extrai, emite o evento book_excerpt e remove o marcador
    # do texto que vai para o histórico do modelo.
    import json as _json
    marker = {
        "mode": mode,
        "activated": bool(data.get("activated")),
        "chunks": [
            {
                "book_title": c.get("book_title") or "",
                "section_title": c.get("section_title") or "",
                "ordinal": c.get("ordinal"),
                "role": c.get("role") or "main",
                "score": c.get("score"),
                "confidence_before": c.get("confidence_before"),
                "confidence_after": c.get("confidence_after"),
                "activated": bool(c.get("activated")),
                "text": (c.get("text") or "")[:2000],
            }
            for c in chunks
        ],
    }
    return "AVA_BOOK_EXCERPTS:" + _json.dumps(marker, ensure_ascii=False) + "\n" + body


if __name__ == "__main__":
    # Boot: com on-demand ligado, derruba searxng/valkey/crawl4ai que o
    # `docker compose up` nasceu subindo — RAM livre desde o boot; sobem
    # on-demand na 1ª busca. Thread própria: mcp.run() bloqueia o event loop.
    threading.Thread(
        target=lambda: asyncio.run(_bootstrap_stop_web_stack()), daemon=True
    ).start()
    mcp.run(
        transport="streamable-http",
        host=os.getenv("ALPHA_MCP_HOST", "127.9.12.22"),
        port=int(os.getenv("ALPHA_MCP_PORT", "4010")),
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
    )
