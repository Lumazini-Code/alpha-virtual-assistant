# Alpha AI (AVA) — TTS API — ZONOS3-Mini + Arquitetura Piper Battle-Tested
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
"""
AVA TTS API — ZONOS3-Mini + Arquitetura Piper Battle-Tested
===========================================================
Engine   : ZONOS3-Mini (zonos3-server, binário ggml/Vulkan em :1919) via HTTP
Playback : miniaudio 40ms, heap ordenado por seq_idx (do módulo Piper)
Pipeline : FastAPI REST + cliente HTTP + fila de texto + heap de áudio

Endpoints:
  POST /speak   — sintetiza texto e toca (blocking por sentença)
  POST /stream  — divide em chunks, sintetiza em paralelo, toca em ordem
  POST /synthesize — devolve o áudio (WAV/PCM base64) sem tocar
  POST /cancel  — interrompe fala e limpa filas
  GET  /voices  — lista vozes (default do servidor + clones persistidos)
  POST /voices/clone — clona voz a partir de um áudio (até 60 s)
  PATCH/DELETE /voices/{id} — renomeia/ajusta controls ou remove um clone
  POST /voices/preview — amostra WAV de uma voz
  GET  /voices/controls — documento de controls do servidor
  GET  /status  — status do servidor

Dependências:
  pip install fastapi uvicorn numpy miniaudio pydantic markdown-it-py mdit-py-plugins

Uso:
  uvicorn tts_api:app --host localhost --port 3004 --log-level info
"""

from __future__ import annotations

import base64
import ctypes
import io
import os
import re
import sys
import time
import heapq
import queue
import threading
import datetime
import logging
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

import json
import urllib.error
import urllib.request

import numpy as np
import miniaudio
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from markdown_it import MarkdownIt
from mdit_py_plugins.texmath import texmath_plugin

# ════════════════════════════════════════════════════════════════════════════
# CONFIGURAÇÃO
# ════════════════════════════════════════════════════════════════════════════

# Engine: ZONOS3-Mini via cliente HTTP do zonos3-server (binário ggml/Vulkan
# residente em :1919). O contrato HTTP do TTS.py é o mesmo de sempre.
TTS_ENGINE       = "zonos3"
ZONOS3_URL       = os.getenv("AVA_ZONOS3_URL", "http://127.0.0.1:1919").rstrip("/")
ZONOS3_TIMEOUT   = float(os.getenv("AVA_ZONOS3_TIMEOUT", "60"))
ZONOS3_SEED      = int(os.getenv("AVA_ZONOS3_SEED", "42"))
# Preset medido no benchmark (WER 2,1 % em pt-BR, RTF ~0,26). pitch.* exige
# speaker_mode=embedding; com reference o servidor devolve 400.
ZONOS3_CONTROLS  = {
    "expressive.expressive": 2.0,
    "delivery.conversational": 2.0,
    "pitch.pitch_range": 1.5,
}
ZONOS3_DEFAULT_VOICE = "default_e11f53895cad62fa"   # Leonor pt F 1
# Sessão fixa do TTS.py no zonos3-server: vozes clonadas são registradas nela
# (POST /v2/speakers) e resolvidas por X-TTS-Session-ID em toda requisição.
ZONOS3_SESSION   = os.getenv("AVA_ZONOS3_SESSION", "ava")
# Registro persistente das vozes clonadas (embedding + controls por voz).
VOICES_FILE      = Path(os.getenv(
    "AVA_TTS_VOICES_FILE",
    str(Path(__file__).resolve().parent / "voices.json"),
))

DEFAULT_VOICE    = ZONOS3_DEFAULT_VOICE
DEFAULT_LANG     = "pt_br"
# O ZONOS3 gera 44100 (o header 48000 anterior era bug: áudio ~8,8 % rápido).
SAMPLE_RATE      = 44100
# 1 worker = 1 cliente HTTP (o servidor já faz batching interno). A fila de
# fala é sequencial de qualquer forma (sentenças em ordem).
NUM_WORKERS      = max(1, int(os.getenv("TTS_NUM_WORKERS", "1")))
WORKER_TIMEOUT   = 30.0

# Playback
BUFFER_MS        = 40       # buffer miniaudio — 40ms = mínima latência audível
SKIP_TIMEOUT_MS  = 5000     # ms máximos esperando chunk atrasado antes de pular

# Chunking para /stream
MIN_PALAVRAS     = 4        # mínimo de palavras por chunk


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] [TTS] %(message)s")
log = logging.getLogger("ava.tts")

# ════════════════════════════════════════════════════════════════════════════
# NORMALIZAÇÃO DE TEXTO PT-BR (portado do módulo Piper)
# ════════════════════════════════════════════════════════════════════════════

_RE_DIMENSAO       = re.compile(r"(\d+)[xX×](\d+)")
_RE_MULTI_EXCL     = re.compile(r"[!]{2,}")
_RE_MULTI_QUEST    = re.compile(r"[?]{2,}")
_RE_ESPACO_MULTI   = re.compile(r" {2,}")
# @ e # ficam: fazem parte de e-mail e de "C#" (o markdown-it já tratou os
# marcadores de título); remover os dois corrompia os dois casos.
_RE_CHARS_ILEGAIS  = re.compile(r"[<>|\\^~]")
_RE_RETICENCIAS    = re.compile(r"\.{2,}")
_RE_LATEX_CMD_BARE = re.compile(
    r'\\(?:frac|sqrt|sum|prod|int|lim|infty?|alpha|beta|gamma|delta|theta|lambda|mu|'
    r'pi|sigma|omega|sin|cos|tan|log|ln|exp|partial|nabla|forall|exists|in|notin|'
    r'subset|supset|cup|cap|vec|hat|bar|dot|ddot|tilde|overline|underline|'
    r'mathbb|mathbf|mathrm|left|right|begin|end|text|operatorname)\b'
)
_RE_EMOJIS = re.compile(
    "[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF\U00002700-\U000027BF\U0001F900-\U0001F9FF"
    "\U00002600-\U000026FF\uFE0F\u200D]+",
    flags=re.UNICODE,
)
_RE_SPLIT_SENTENCA = re.compile(
    r'(?<!\w\.\w)'
    r'(?<![A-Z][a-z]\.)'
    r'(?<![A-Z]\.)'
    r'(?<=\.|\!|\?)'
    r'(?!\.)'
    r'\s+'
)


def _latex_para_fala(expr: str) -> str:
    expr = re.sub(r'\\text\{([^}]+)\}',             r'\1',           expr)
    expr = re.sub(r'\\math\w+\{([^}]+)\}',          r'\1',           expr)
    expr = re.sub(r'\\frac\{([^}]+)\}\{([^}]+)\}', r'\1 sobre \2', expr)
    expr = re.sub(r'\\sqrt\{([^}]+)\}',              r'raiz de \1',   expr)
    expr = re.sub(r'_\{([^}]+)\}',                  r'\1',           expr)
    expr = re.sub(r'\^\{([^}]+)\}',                 r'\1',           expr)
    expr = re.sub(r'_(\w)',                           r'\1',           expr)
    expr = re.sub(r'\^(\w)',                          r'\1',           expr)
    expr = expr.replace('\\times',  ' vezes ')
    expr = expr.replace('\\cdot',   ' vezes ')
    expr = expr.replace('\\div',    ' dividido por ')
    expr = expr.replace('\\pm',     ' mais ou menos ')
    expr = expr.replace('\\geq',    ' maior ou igual a ')
    expr = expr.replace('\\leq',    ' menor ou igual a ')
    expr = expr.replace('\\neq',    ' diferente de ')
    expr = expr.replace('\\approx', ' aproximadamente ')
    expr = expr.replace('\\infty',  ' infinito ')
    expr = expr.replace('=',        ' igual a ')
    expr = expr.replace('+',        ' mais ')
    expr = expr.replace('-',        ' menos ')
    expr = re.sub(r'\\[a-zA-Z]+',  '', expr)
    expr = re.sub(r'[{}$]',        '', expr)
    return re.sub(r' {2,}', ' ', expr).strip()


def _tem_bloco_aberto(texto: str) -> bool:
    return texto.count("```") % 2 != 0


# ── Limpeza de Markdown/HTML/LaTeX via markdown-it-py + texmath ──────────────
# O parser CommonMark/GFM evita os erros do regex: R$ 10,00 e US$ 5 (o $...$ do
# LaTeX engolia o R$), a < b e c > d (o <...> do HTML comia o meio), snake_case,
# C#, email@x.com e tabelas colando células. Custo ~0,43 ms por chunk.

_MD = MarkdownIt("gfm-like").use(texmath_plugin)

_MD_CLOSE_NEWLINE = {
    "paragraph_close", "heading_close", "list_item_close", "tr_close",
    "blockquote_close", "table_close", "thead_close", "tbody_close",
}
_MD_CELL_OPEN = {"td_open", "th_open"}
_RE_HTML_BR_ONLY = re.compile(r"<br\s*/?>", re.IGNORECASE)


def _md_para_texto(texto: str) -> str:
    """Percorre os tokens do markdown-it e devolve só o que deve ser falado."""
    out: list[str] = []
    for tok in _MD.parse(texto):
        t = tok.type
        if t in ("fence", "code_block", "html_block"):
            continue  # código e bloco HTML não se falam
        if t == "math_block":
            out.append(_latex_para_fala(tok.content))
            out.append("\n")
            continue
        if t == "inline":
            for c in (tok.children or []):
                ct = c.type
                if ct in ("text", "code_inline"):
                    out.append(c.content)
                elif ct == "math_inline":
                    out.append(_latex_para_fala(c.content))
                elif ct == "html_inline":
                    if _RE_HTML_BR_ONLY.fullmatch(c.content.strip()):
                        out.append(" ")
                elif ct in ("softbreak", "hardbreak"):
                    out.append(" ")
                elif ct in _MD_CELL_OPEN:
                    out.append(" ")
                elif ct in _MD_CLOSE_NEWLINE:
                    out.append("\n")
                # strong_open/em_open/s_open/link_open/... : marcação ignorada
            continue
        if t in _MD_CELL_OPEN:
            out.append(" ")
        elif t in _MD_CLOSE_NEWLINE:
            out.append("\n")
    return "".join(out)


def normalizar_texto(texto: str) -> str:
    """Limpa Markdown, LaTeX, HTML e normaliza PT-BR para síntese de voz."""
    if not texto:
        return ""

    # Fecha ``` incompleto antes do parse (flush no meio de bloco)
    if _tem_bloco_aberto(texto):
        texto += "```"

    texto = _md_para_texto(texto)

    # LaTeX bare (sem $) — converte linha inteira se detectar comando
    def _converter_linha_latex(linha: str) -> str:
        return _latex_para_fala(linha) if _RE_LATEX_CMD_BARE.search(linha) else linha

    texto = "\n".join(_converter_linha_latex(l) for l in texto.split("\n"))

    texto = texto.replace("\r\n", " ").replace("\n", " ").replace("\t", " ")
    texto = texto.replace("R$",     "reais ")
    texto = texto.replace("US$",    "dolares ")
    texto = texto.replace("\u20ac", "euros ")
    texto = texto.replace("%",      " por cento")
    texto = texto.replace("&",      " e ")
    texto = texto.replace("\u2192", ", ")
    texto = texto.replace("\u2022", ", ")
    texto = texto.replace("\u2026", "...")
    texto = _RE_DIMENSAO.sub(r"\1 por \2", texto)
    texto = _RE_MULTI_EXCL.sub("!", texto)
    texto = _RE_MULTI_QUEST.sub("?", texto)
    texto = _RE_CHARS_ILEGAIS.sub("", texto)
    texto = _RE_EMOJIS.sub("", texto)
    return _RE_ESPACO_MULTI.sub(" ", texto).strip()


# Substitua as duas regex e a função split_chunks inteiras

_RE_RETICENCIAS    = re.compile(r"\.{2,}")
_RE_SPLIT_SENTENCA = re.compile(
    r'(?<!\w\.\w)'          # não corta abreviações tipo e.g.
    r'(?<![A-Z][a-z]\.)'    # não corta Dr. Sr. etc.
    r'(?<![A-Z]\.)'         # não corta siglas tipo U.S.A.
    r'(?<=\.|\!|\?)'        # só corta APÓS . ! ?
    r'(?!\.)'               # não corta reticências
    r'\s+'
)

# _RE_SPLIT_SUBPARTE removida — não usamos mais vírgula como corte primário

MIN_PALAVRAS = 12   # sobe para forçar frases mais longas antes de aceitar corte


def split_chunks(texto: str) -> list[str]:
    """
    Divide texto em chunks naturais para TTS.
    
    Estratégia:
    - Corte primário: fim de sentença (. ! ?)
    - Corte secundário: só em vírgula/; se o chunk já tiver MIN_PALAVRAS
      E a vírgula estiver seguida de conjunção/pronome (pausa oracional real)
    - Chunks curtos são fundidos com o próximo
    """
    if not texto:
        return []

    # Protege reticências
    texto_prot = _RE_RETICENCIAS.sub("\u2026", texto)

    # Corte primário: sentenças completas
    partes = _RE_SPLIT_SENTENCA.split(texto_prot)
    partes = [p.replace("\u2026", "...").strip() for p in partes if p.strip()]

    if not partes:
        return [texto.strip()] if texto.strip() else []

    # Sem corte por vírgula: partir uma frase no meio reinicia a prosódia e
    # soa como outro locutor. O corte é só em fim de sentença.
    resultado = list(partes)

    # Fusão: chunks com menos de MIN_PALAVRAS são fundidos com o próximo
    fundidos = []
    acum = ""
    for chunk in resultado:
        if acum:
            acum = acum + " " + chunk
        else:
            acum = chunk
        if len(acum.split()) >= MIN_PALAVRAS:
            fundidos.append(acum.strip())
            acum = ""

    if acum:  # sobra do final — junta com o último ou adiciona sozinho
        if fundidos:
            fundidos[-1] = fundidos[-1] + " " + acum.strip()
        else:
            fundidos.append(acum.strip())

    return fundidos if fundidos else ([texto.strip()] if texto.strip() else [])


# ════════════════════════════════════════════════════════════════════════════
# PLAYBACK — heap ordenado + miniaudio 40ms
# ════════════════════════════════════════════════════════════════════════════

from dataclasses import dataclass as _dc

@_dc(order=False)
class _Chunk:
    seq:       int
    wav:       object   # np.ndarray | None
    is_end:    bool = False
    # FIX #1: sentinel carrega o seq base da próxima fala para o generator
    # saber onde esperar — sem isso, após is_end o generator reseta para 0
    # mas state._seq já avançou, causando espera eterna no heap.
    next_base: int  = 0

    def __lt__(self, o): return self.seq < o.seq
    def __le__(self, o): return self.seq <= o.seq
    def __gt__(self, o): return self.seq > o.seq
    def __ge__(self, o): return self.seq >= o.seq
    def __eq__(self, o): return self.seq == o.seq


class HeapPlayer:
    def __init__(self):
        self._heap:       list              = []
        self._heap_lock                     = threading.Lock()
        self._cancel_flag                   = threading.Event()
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="tts-play"
        )

    def start(self):
        self._thread.start()

    def push(self, seq_idx: int, wav: np.ndarray):
        with self._heap_lock:
            heapq.heappush(self._heap, _Chunk(seq=seq_idx, wav=wav))

    def push_sentinel(self, sentinel_seq: int, next_base: int):
        """
        sentinel_seq : base + n_chunks  (posição do sentinel no heap)
        next_base    : state._seq após reserva  (FIX #1: informa generator
                       onde começa a próxima fala)
        """
        with self._heap_lock:
            heapq.heappush(self._heap, _Chunk(
                seq=sentinel_seq, wav=None, is_end=True, next_base=next_base
            ))

    def cancel(self):
        self._cancel_flag.set()
        time.sleep(0.06)  # aguarda o generator perceber (> 1 ciclo de 40ms)
        with self._heap_lock:
            self._heap.clear()
        self._cancel_flag.clear()
        log.info("[PLAY] Cancelado e heap limpo")

    def reset_seq(self):
        pass  # seq é gerenciado pelo AppState; HeapPlayer só ordena

    def _loop(self):
        heap      = self._heap
        heap_lock = self._heap_lock
        cancel    = self._cancel_flag

        def _stream_gen():
            # FIX #1 + #3: prox_seq começa em 0 (correto para a 1ª fala).
            # Ao encontrar sentinel, é atualizado para chunk.next_base em vez
            # de resetar para 0 fixo — permite falas consecutivas sem cancel.
            prox_seq    = 0
            audio_buf   = None
            pos         = 0
            ultimo_av   = time.monotonic()

            required_frames = yield b""  # handshake miniaudio

            while True:
                # ── Cancel ──────────────────────────────────────────────
                if cancel.is_set():
                    audio_buf = None
                    pos       = 0
                    # Após cancel, state._seq foi resetado para 0 —
                    # sincroniza o generator com o novo estado global.
                    prox_seq  = 0
                    required_frames = yield np.zeros(required_frames, dtype=np.int16).tobytes()
                    continue

                output  = np.zeros(required_frames, dtype=np.int16)
                out_pos = 0

                while out_pos < required_frames:
                    # Consome buffer atual
                    if audio_buf is not None:
                        disp   = len(audio_buf) - pos
                        copiar = min(disp, required_frames - out_pos)
                        output[out_pos:out_pos + copiar] = audio_buf[pos:pos + copiar]
                        out_pos += copiar
                        pos     += copiar
                        if pos >= len(audio_buf):
                            audio_buf = None
                            pos       = 0
                        continue

                    # Tenta pegar próximo chunk
                    with heap_lock:
                        if not heap:
                            break
                        topo = heap[0]

                    if topo.seq == prox_seq:
                        with heap_lock:
                            chunk = heapq.heappop(heap)

                        if chunk.is_end:
                            log.info("[PLAY] Fala completa")
                            # FIX #1/#3: usa next_base do sentinel para saber
                            # onde começa a próxima fala — não assume 0.
                            prox_seq  = chunk.next_base
                            ultimo_av = time.monotonic()
                            break

                        # Conversão float32 → int16, com trim de borda e
                        # pausa fixa entre chunks (evita silêncio empilhado).
                        pcm = (np.clip(chunk.wav, -1.0, 1.0) * 32767).astype(np.int16)
                        pcm = _trim_silence(pcm)
                        if pcm.size:
                            pcm = np.concatenate([
                                pcm,
                                np.zeros(int(SAMPLE_RATE * max(0.0, CHUNK_PAUSE_S)), dtype=np.int16),
                            ])
                        audio_buf = pcm
                        pos       = 0
                        ultimo_av = time.monotonic()
                        log.info(f"[PLAY] seq={chunk.seq} ({len(pcm)} samples)")
                        prox_seq += 1
                        continue

                    elif topo.seq > prox_seq:
                        elapsed_ms = (time.monotonic() - ultimo_av) * 1000
                        if elapsed_ms > SKIP_TIMEOUT_MS:
                            log.warning(
                                f"[PLAY] seq={prox_seq} atrasado {elapsed_ms:.0f}ms"
                                f" — pula para seq={topo.seq}"
                            )
                            prox_seq  = topo.seq
                            ultimo_av = time.monotonic()
                        break

                    else:
                        # Chunk obsoleto — descarta
                        with heap_lock:
                            if heap and heap[0].seq < prox_seq:
                                heapq.heappop(heap)

                required_frames = yield output.tobytes()

        # Backoff: falha de device (sem /dev/snd, ALSA sem card — caso do
        # container no Windows/WSLg) NÃO mata a thread de playback: avisa
        # uma vez com traceback, re-tenta com backoff crescente (10s → 60s)
        # e retoma sozinho se o device aparecer. A API segue de pé (o modo
        # client de áudio nem usa este path).
        fail_n = 0
        while True:
            try:
                with miniaudio.PlaybackDevice(
                    output_format   = miniaudio.SampleFormat.SIGNED16,
                    nchannels       = 1,
                    sample_rate     = SAMPLE_RATE,
                    buffersize_msec = BUFFER_MS,
                ) as device:
                    gen = _stream_gen()
                    next(gen)
                    device.start(gen)
                    fail_n = 0
                    threading.Event().wait()
            except Exception as e:
                fail_n += 1
                if fail_n == 1:
                    log.error(f"[PLAY] Erro fatal no playback: {e}", exc_info=True)
                    log.error("[PLAY] playback local indisponível — re-tentando com backoff (o modo client de áudio não é afetado)")
                else:
                    log.info(f"[PLAY] device ainda indisponível (retry {fail_n}, {e})")
                time.sleep(min(10.0 * fail_n, 60.0))


# ════════════════════════════════════════════════════════════════════════════
# WORKER TTS (ZONOS3)
# ════════════════════════════════════════════════════════════════════════════

# ════════════════════════════════════════════════════════════════════════════
# CLIENTE ZONOS3 (engine HTTP — zonos3-server em :1919)
# ════════════════════════════════════════════════════════════════════════════

# Vozes legadas (M1..F5) → voz padrão do ZONOS3 (alias de compatibilidade:
# o WebUI e o orchestrator ainda mandam "M1" por default).
_ZONOS3_LEGACY_VOICES = {"M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5"}

# delivery.tempo: dose 1.0 → duração ×0,779 (tabela de /v2/controls). Inverter
# para que speed=2.0 (2× mais rápido) vire a dose correspondente.
_ZONOS3_TEMPO_AT_DOSE1 = 0.779


def _zonos3_lang(lang: str) -> str:
    """Normaliza o código de idioma para o que o servidor espera (pt_br/en_us)."""
    l = (lang or "").strip().lower()
    if l in ("pt", "pt-br", "pt_br", "portuguese"):
        return "pt_br"
    if l in ("en", "en-us", "en_us", "english"):
        return "en_us"
    return l or "pt_br"


def _zonos3_tempo_dose(speed: float) -> float:
    """Converte o fator de velocidade do TTS.py numa dose de delivery.tempo."""
    if speed <= 0 or abs(speed - 1.0) < 1e-3:
        return 0.0
    import math
    dose = math.log(1.0 / speed) / math.log(_ZONOS3_TEMPO_AT_DOSE1)
    return max(-4.0, min(4.0, dose))


class Zonos3Client:
    """Cliente HTTP do zonos3-server. Sem modelo no processo Python."""

    def __init__(self, url: str = ZONOS3_URL, timeout: float = ZONOS3_TIMEOUT,
                 session: str = ZONOS3_SESSION):
        self.url     = url.rstrip("/")
        self.timeout = timeout
        self.session = session

    def _request(self, method: str, path: str, payload: dict | None = None,
                 timeout: float | None = None, session: str | None = None) -> bytes:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        sess = self.session if session is None else session
        if sess:
            headers["X-TTS-Session-ID"] = sess
        req = urllib.request.Request(self.url + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:500]
            raise RuntimeError(f"zonos3 {e.code}: {body}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"zonos3 inacessível em {self.url}: {e.reason}") from e

    def health(self) -> bool:
        try:
            self._request("GET", "/v2/health", timeout=3.0)
            return True
        except Exception:
            return False

    def speakers(self) -> list[dict]:
        raw = self._request("GET", "/v2/speakers", timeout=5.0)
        return json.loads(raw).get("speakers", [])

    def controls_doc(self) -> dict:
        raw = self._request("GET", "/v2/controls", timeout=5.0)
        return json.loads(raw)

    def register_audio(self, audio_b64: str, label: str, name: str = "voice.wav") -> dict:
        """POST /v2/speakers com um clipe de áudio (até 60 s)."""
        raw = self._request("POST", "/v2/speakers", {
            "label": label,
            "speaker_audio_base64": audio_b64,
            "speaker_audio_name": name,
        }, timeout=180.0)
        return json.loads(raw)

    def register_embedding(self, embedding_b64: str, label: str,
                           name: str = "voice.npy") -> dict:
        """POST /v2/speakers com um embedding .npy (float32 [192])."""
        raw = self._request("POST", "/v2/speakers", {
            "label": label,
            "speaker_embedding_base64": embedding_b64,
            "speaker_embedding_name": name,
        }, timeout=60.0)
        return json.loads(raw)

    def embedding(self, speaker_id: str) -> list[float]:
        raw = self._request("GET", f"/v2/speakers/{speaker_id}/embedding", timeout=30.0)
        return json.loads(raw).get("embedding", [])

    def synthesize(self, text: str, voice: str, lang: str, speed: float,
                   controls: dict | None = None) -> tuple[np.ndarray, float]:
        """POST /v1/audio/speech (pcm float32 LE mono 44,1 kHz) → (float32, duração)."""
        if voice in _ZONOS3_LEGACY_VOICES or not voice:
            voice = ZONOS3_DEFAULT_VOICE

        merged = dict(ZONOS3_CONTROLS)
        if controls:
            merged.update(controls)
        dose = _zonos3_tempo_dose(speed)
        if dose:
            merged["delivery.tempo"] = dose

        payload = {
            "model": "zonos3-mini",
            "input": text,
            "voice": voice,
            "response_format": "pcm",
            "language": _zonos3_lang(lang),
            "seed": ZONOS3_SEED,
            "speaker_mode": "embedding",
            "controls": merged,
        }
        raw = self._request("POST", "/v1/audio/speech", payload)
        if len(raw) % 4:
            raise RuntimeError(f"zonos3: PCM float32 com tamanho inválido ({len(raw)} bytes)")
        wav = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
        return wav, float(len(wav) / SAMPLE_RATE)


# ════════════════════════════════════════════════════════════════════════════
# REGISTRO DE VOZES (default do servidor + clones persistidos em voices.json)
# ════════════════════════════════════════════════════════════════════════════

_voices_lock = threading.Lock()
_voices_data: dict | None = None          # cache do voices.json
_server_ids: dict[str, str] = {}          # id local (clone_*) -> id da sessão do servidor
_zonos3_speakers_cache: tuple[float, list[dict]] = (0.0, [])


def _voices_load() -> dict:
    """Lê voices.json (cria a estrutura vazia se não existir)."""
    global _voices_data
    if _voices_data is not None:
        return _voices_data
    data = {"version": 1, "voices": {}}
    try:
        if VOICES_FILE.exists():
            data = json.loads(VOICES_FILE.read_text(encoding="utf-8"))
            data.setdefault("voices", {})
    except Exception as e:
        log.warning(f"[VOICES] voices.json ilegível ({VOICES_FILE}): {e}")
    _voices_data = data
    return data


def _voices_save() -> None:
    data = _voices_load()
    try:
        VOICES_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = VOICES_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(VOICES_FILE)
    except Exception as e:
        log.error(f"[VOICES] falha ao gravar {VOICES_FILE}: {e}")


def _embedding_to_npy_b64(embedding: list[float]) -> str:
    """float32 [192] → .npy em base64 (formato que o servidor aceita)."""
    arr = np.asarray(embedding, dtype=np.float32)
    buf = io.BytesIO()
    np.save(buf, arr)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _clone_register_server(voice: dict) -> str:
    """Registra o embedding de um clone na sessão do servidor e devolve o id."""
    client = Zonos3Client()
    sp = client.register_embedding(
        _embedding_to_npy_b64(voice["embedding"]),
        voice.get("label") or voice["id"],
        f"{voice['id']}.npy",
    )
    sid = sp["id"]
    _server_ids[voice["id"]] = sid
    return sid


def _clone_ensure_registered(voice_id: str) -> str | None:
    """Garante que o clone está na sessão do servidor (re-registra após restart)."""
    if voice_id in _server_ids:
        return _server_ids[voice_id]
    data = _voices_load()
    voice = data["voices"].get(voice_id)
    if not voice or not voice.get("embedding"):
        return None
    try:
        return _clone_register_server(voice)
    except Exception as e:
        log.warning(f"[VOICES] clone {voice_id} não registrou no servidor: {e}")
        return None


def _resolve_voice(voice: str) -> str:
    """Traduz o id local (clone_*) para o id da sessão do servidor."""
    if not voice or voice in _ZONOS3_LEGACY_VOICES:
        return ZONOS3_DEFAULT_VOICE
    if voice in _server_ids:
        return _server_ids[voice]
    sid = _clone_ensure_registered(voice)
    return sid or voice


def _voice_controls(voice: str) -> dict:
    """Controls efetivos da voz: preset padrão + ajustes salvos do clone."""
    data = _voices_load()
    v = data["voices"].get(voice)
    if not v:
        return {}
    return dict(v.get("controls") or {})


def _zonos3_speakers() -> list[dict]:
    """Lista de speakers do servidor (cache 60 s)."""
    global _zonos3_speakers_cache
    ts, sps = _zonos3_speakers_cache
    if sps and (time.monotonic() - ts) < 60.0:
        return sps
    try:
        sps = Zonos3Client().speakers()
        if sps:
            _zonos3_speakers_cache = (time.monotonic(), sps)
            return sps
    except Exception as e:
        log.warning(f"[VOICES] zonos3 /v2/speakers falhou: {e}")
    return sps


def _voice_items() -> list[dict]:
    """Vozes disponíveis para a UI: default do servidor + clones persistidos."""
    items: list[dict] = []
    for sp in _zonos3_speakers():
        if sp.get("scope") != "default":
            continue
        items.append({
            "id": sp["id"],
            "label": sp.get("label") or sp["id"],
            "source": "default",
            "controls": {},
        })
    data = _voices_load()
    for vid, v in data["voices"].items():
        items.append({
            "id": vid,
            "label": v.get("label") or vid,
            "source": "clone",
            "controls": dict(v.get("controls") or {}),
            "created_at": v.get("created_at"),
        })
    return items


def _voice_list() -> list[str]:
    """Ids válidos: default do servidor + clones persistidos."""
    ids = [it["id"] for it in _voice_items()]
    return ids or [DEFAULT_VOICE]


def _voice_ok(voice: str) -> bool:
    # Alias legado (M1..F5) é resolvido para a voz padrão no cliente.
    return voice in _ZONOS3_LEGACY_VOICES or voice in _voice_list()


class TTSWorker(threading.Thread):
    """
    Worker dedicado: cliente HTTP do zonos3-server. Recebe (task_id, seq_idx,
    text, voice, lang, speed, event, holder) da task_queue.
    """

    def __init__(self, worker_id: int, task_queue: queue.Queue):
        super().__init__(daemon=True, name=f"tts-worker-{worker_id}")
        self.worker_id  = worker_id
        self._task_q    = task_queue
        self._zonos3: Zonos3Client | None = None

    def _load(self):
        self._zonos3 = Zonos3Client()
        if not self._zonos3.health():
            log.warning(f"[W{self.worker_id}] zonos3-server não respondeu em {ZONOS3_URL} — "
                        "sínteses vão falhar até o servidor subir")
        else:
            log.info(f"[W{self.worker_id}] Cliente ZONOS3 pronto ({ZONOS3_URL})")

    def _synth(self, text: str, voice: str, lang: str, speed: float) -> tuple[np.ndarray, float]:
        return self._zonos3.synthesize(
            text, _resolve_voice(voice), lang, speed, controls=_voice_controls(voice)
        )

    def run(self):
        self._load()

        # Pre-warm: aquece o servidor e valida o caminho HTTP no start
        try:
            self._synth(".", DEFAULT_VOICE, DEFAULT_LANG, 1.0)
            log.info(f"[W{self.worker_id}] Pronto (pré-aquecido)")
        except Exception as e:
            log.warning(f"[W{self.worker_id}] Warmup falhou: {e}")

        while True:
            item = self._task_q.get()
            if item is None:
                break

            task_id, seq_idx, text, voice, lang, speed, done_event, holder = item

            try:
                wav, duration = self._synth(text, voice, lang, speed)
                holder["wav"]      = wav
                holder["duration"] = duration
                holder["error"]    = None
                log.info(f"[W{self.worker_id}] seq={seq_idx} ok ({duration:.2f}s) '{text[:50]}'")
            except Exception as e:
                log.error(f"[W{self.worker_id}] seq={seq_idx} erro: {e}")
                holder["error"] = str(e)
            finally:
                done_event.set()
                self._task_q.task_done()
                # Devolve buffers do ORT/numpy ao OS na hora (padrão do watchdog)
                try:
                    _libc.malloc_trim(0)
                except Exception:
                    pass


# ════════════════════════════════════════════════════════════════════════════
# POOL TTS
# ════════════════════════════════════════════════════════════════════════════

class TTSPool:
    """Pool de workers (clientes HTTP do zonos3-server) com fila compartilhada."""

    def __init__(self, num_workers: int = NUM_WORKERS):
        self._q:        queue.Queue  = queue.Queue()
        self._workers:  list[TTSWorker] = []
        self._counter:  int          = 0
        self._lock      = threading.Lock()
        self._n         = num_workers

    def start(self):
        for i in range(self._n):
            w = TTSWorker(i, self._q)
            w.start()
            self._workers.append(w)
        log.info(f"TTSPool iniciado com {self._n} workers")

    def stop(self):
        for _ in self._workers:
            self._q.put(None)

    def synthesize(
        self,
        text:    str,
        voice:   str   = DEFAULT_VOICE,
        lang:    str   = DEFAULT_LANG,
        speed:   float = 1.0,
        seq_idx: int   = 0,
        timeout: float = WORKER_TIMEOUT,
    ) -> tuple[np.ndarray, float]:
        """Bloqueia até o worker retornar. Thread-safe via run_in_executor."""
        with self._lock:
            task_id = self._counter
            self._counter += 1

        done   = threading.Event()
        holder = {"wav": None, "duration": 0.0, "error": None}

        self._q.put((task_id, seq_idx, text, voice, lang, speed, done, holder))

        if not done.wait(timeout=timeout):
            raise TimeoutError(f"TTS timeout após {timeout}s: '{text[:40]}'")
        if holder["error"]:
            raise RuntimeError(holder["error"])

        return holder["wav"], holder["duration"]


# ════════════════════════════════════════════════════════════════════════════
# ESTADO GLOBAL + CANCEL
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class AppState:
    pool:   TTSPool    = field(default=None)
    player: HeapPlayer = field(default=None)

    _seq:      int             = field(default=0, init=False)
    _seq_lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def next_seq(self) -> int:
        with self._seq_lock:
            v = self._seq
            self._seq += 1
            return v

    def reset_seq(self):
        with self._seq_lock:
            self._seq = 0


state = AppState()


def cancelar_fala():
    """
    Cancela fala em andamento: limpa heap, reseta sequência.
    Thread-safe — pode ser chamado de qualquer contexto.
    Após reset_seq(), state._seq=0; o generator também volta a prox_seq=0
    via o branch cancel.is_set() no _stream_gen.
    """
    state.reset_seq()
    if state.player:
        state.player.cancel()
    log.info("[CANCEL] Fala cancelada")


# ════════════════════════════════════════════════════════════════════════════
# MODELOS PYDANTIC
# ════════════════════════════════════════════════════════════════════════════

class SpeakRequest(BaseModel):
    text:  str
    voice: str   = DEFAULT_VOICE
    lang:  str   = DEFAULT_LANG
    speed: float = 1.0
    # Formato do áudio devolvido pelo /synthesize:
    #   wav — WAV mono 16-bit completo (header incluído; um arquivo tocável)
    #   pcm — PCM cru s16le SEM header (chunks de streaming — a TUI abre o
    #         player uma vez e empurra os chunks no stdin; gapless)
    format: str  = "wav"

class SpeakResponse(BaseModel):
    duration_s: float
    latency_ms: float
    text:       str
    chunks:     int

class StreamRequest(BaseModel):
    text:  str
    voice: str = DEFAULT_VOICE
    lang:  str = DEFAULT_LANG

class StreamResponse(BaseModel):
    sentences:        int
    total_duration_s: float
    latency_ms:       float

class VoiceItem(BaseModel):
    id:       str
    label:    str
    source:   str = "default"          # default | clone
    controls: dict = {}
    created_at: float | None = None

class VoicesResponse(BaseModel):
    voices:  list[str]
    default: str
    items:   list[VoiceItem] = []
    controls_default: dict = {}

class CloneVoiceRequest(BaseModel):
    label:      str
    audio_b64:  str
    audio_name: str = "voice.wav"

class VoicePatchRequest(BaseModel):
    label:    str | None = None
    controls: dict | None = None      # {} ou null = volta ao preset padrão

class VoicePreviewRequest(BaseModel):
    voice: str = DEFAULT_VOICE
    text:  str = "Olá! Esta é uma amostra da minha voz."


def _malloc_trim_watchdog(interval_s: float = 60.0) -> None:
    """Thread daemon: devolve ao OS o heap glibc liberado pelo free().

    Medição real no container: após sintetizar e liberar sessões ORT, ~305MB
    ficavam presos em arenas glibc (free() não devolve ao OS exceto nas pontas
    do heap). malloc_trim(0) devolve — TTS idle cai de ~530MB para ~120MB."""
    global _libc
    try:
        _libc = ctypes.CDLL("libc.so.6")
        _libc.malloc_trim(0)
    except Exception:
        _libc = None
        return

    def _loop():
        while True:
            time.sleep(interval_s)
            try:
                _libc.malloc_trim(0)
            except Exception:
                return

    threading.Thread(target=_loop, daemon=True, name="malloc-trim").start()


# ════════════════════════════════════════════════════════════════════════════
# LIFESPAN
# ════════════════════════════════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Iniciando AVA TTS API...")

    _malloc_trim_watchdog()

    state.player = HeapPlayer()
    state.player.start()

    state.pool = TTSPool(num_workers=NUM_WORKERS)
    state.pool.start()

    log.info("TTS API pronta")

    yield

    state.pool.stop()
    log.info("AVA TTS API encerrada")


# ════════════════════════════════════════════════════════════════════════════
# APP
# ════════════════════════════════════════════════════════════════════════════

# O TTS.py vive em Modules/TTS/: o internal_auth está um nível acima.
_MODULES_DIR = str(Path(__file__).resolve().parent.parent)
if _MODULES_DIR not in sys.path:
    sys.path.insert(0, _MODULES_DIR)

try:
    from Modules.internal_auth import install_internal_auth, internal_bind_host
except ImportError:
    import internal_auth as _ia
    install_internal_auth = _ia.install_internal_auth
    internal_bind_host = _ia.internal_bind_host

app = FastAPI(title="AVA TTS API", lifespan=lifespan)
install_internal_auth(app, service_name="TTS")


# ════════════════════════════════════════════════════════════════════════════
# POST /speak
# ════════════════════════════════════════════════════════════════════════════

@app.post("/speak", response_model=SpeakResponse)
async def speak(req: SpeakRequest):
    texto = normalizar_texto(req.text.strip())
    if not texto:
        raise HTTPException(status_code=400, detail="texto vazio após normalização")
    if not _voice_ok(req.voice):
        raise HTTPException(status_code=400, detail=f"voz inválida — use: {_voice_list()}")

    chunks = split_chunks(texto)
    if not chunks:
        chunks = [texto]

    t0   = time.perf_counter()
    loop = asyncio.get_event_loop()

    total_dur = 0.0

    # FIX #2: reserva bloco contíguo de seq_idx atomicamente em lock único,
    # eliminando race condition do path multi-chunk original.
    # FIX #1: captura next_base (state._seq após reserva) para o sentinel.
    with state._seq_lock:
        base       = state._seq
        state._seq += len(chunks)
    sentinel_seq = base + len(chunks)
    next_base    = state._seq   # seq que a próxima fala vai usar

    async def _synth_and_push(seq_idx: int, chunk: str):
        nonlocal total_dur
        try:
            wav, dur = await loop.run_in_executor(
                None,
                lambda: state.pool.synthesize(chunk, req.voice, req.lang, req.speed, seq_idx)
            )
            state.player.push(seq_idx, wav)
            total_dur += dur
        except TimeoutError:
            log.error(f"[SPEAK] Timeout seq={seq_idx}")
        except Exception as e:
            log.error(f"[SPEAK] Erro seq={seq_idx}: {e}")

    tasks = [_synth_and_push(base + i, c) for i, c in enumerate(chunks)]
    await asyncio.gather(*tasks)

    # FIX #1: passa next_base para o sentinel informar o generator
    state.player.push_sentinel(sentinel_seq, next_base)

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    log.info(f"[SPEAK] {len(chunks)} chunk(s) enfileirados em {latency_ms}ms")

    return SpeakResponse(
        duration_s = round(total_dur, 3),
        latency_ms = latency_ms,
        text       = texto,
        chunks     = len(chunks),
    )


# ════════════════════════════════════════════════════════════════════════════
# POST /stream
# ════════════════════════════════════════════════════════════════════════════

@app.post("/stream", response_model=StreamResponse)
async def stream(req: StreamRequest):
    texto = normalizar_texto(req.text.strip())
    if not texto:
        raise HTTPException(status_code=400, detail="texto vazio após normalização")
    if not _voice_ok(req.voice):
        raise HTTPException(status_code=400, detail=f"voz inválida — use: {_voice_list()}")

    sentencas = split_chunks(texto)
    if not sentencas:
        raise HTTPException(status_code=400, detail="nenhum chunk encontrado")

    t0   = time.perf_counter()
    loop = asyncio.get_event_loop()
    n    = len(sentencas)

    # FIX #1: captura next_base junto com a reserva do bloco
    with state._seq_lock:
        base       = state._seq
        state._seq += n
    sentinel_seq = base + n
    next_base    = state._seq   # seq que a próxima fala vai usar

    durations: list[float]         = [0.0] * n
    events:    list[asyncio.Event] = [asyncio.Event() for _ in range(n)]

    async def _synth_and_signal(i: int, sentenca: str):
        try:
            wav, dur = await loop.run_in_executor(
                None,
                lambda: state.pool.synthesize(sentenca, req.voice, req.lang, seq_idx=base + i)
            )
            durations[i] = dur
            state.player.push(base + i, wav)
        except Exception as e:
            log.error(f"[STREAM] Erro seq={base + i}: {e}")
        finally:
            events[i].set()

    async def _aguardar_todos():
        for i in range(n):
            await events[i].wait()
        # FIX #1: passa next_base para o sentinel
        state.player.push_sentinel(sentinel_seq, next_base)

    synth_tasks   = [asyncio.create_task(_synth_and_signal(i, s)) for i, s in enumerate(sentencas)]
    sentinel_task = asyncio.create_task(_aguardar_todos())

    try:
        await asyncio.gather(*synth_tasks, sentinel_task)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    log.info(f"[STREAM] {n} sentenças enfileiradas em {latency_ms}ms")

    return StreamResponse(
        sentences        = n,
        total_duration_s = round(sum(durations), 3),
        latency_ms       = latency_ms,
    )


# ════════════════════════════════════════════════════════════════════════════
# POST /synthesize — áudio RETORNADO (sem player local)
# ════════════════════════════════════════════════════════════════════════════

# Pausa entre chunks concatenados (s). O silêncio de borda de cada chunk é
# cortado e substituído por esta pausa fixa — evita o silêncio empilhado
# (0,2 s de prefill + cauda do chunk anterior) e o encosto sem pausa.
CHUNK_PAUSE_S = float(os.getenv("AVA_TTS_CHUNK_PAUSE_S", "0.35"))
_SILENCE_THRESH = 0.008          # amplitude (float32) abaixo disso é silêncio
_SILENCE_MARGIN_S = 0.012        # margem preservada nas bordas do corte


def _trim_silence(pcm: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Corta o silêncio das bordas de um chunk PCM int16 (mantém uma margem)."""
    a = np.asarray(pcm, dtype=np.int16)
    if a.size == 0:
        return a
    win = max(1, int(sr * 0.01))
    n = (a.size // win) * win
    if n == 0:
        return a
    env = np.abs(a[:n].astype(np.float32) / 32768.0).reshape(-1, win).max(axis=1)
    nz = np.where(env > _SILENCE_THRESH)[0]
    if nz.size == 0:
        return a[:0]
    margin = int(sr * _SILENCE_MARGIN_S)
    start = max(0, nz[0] * win - margin)
    end = min(a.size, (nz[-1] + 1) * win + margin)
    return a[start:end]


def _join_pcm(pcms: list[np.ndarray], sr: int = SAMPLE_RATE,
              pause_s: float = CHUNK_PAUSE_S) -> list[np.ndarray]:
    """Trim de borda em cada chunk e insere uma pausa fixa entre eles."""
    if len(pcms) <= 1:
        return pcms
    pause = np.zeros(int(sr * max(0.0, pause_s)), dtype=np.int16)
    out: list[np.ndarray] = []
    for i, p in enumerate(pcms):
        t = _trim_silence(p, sr)
        if t.size == 0:
            continue
        if out:
            out.append(pause)
        out.append(t)
    return out or pcms


def _wav_bytes(pcms: list[np.ndarray]) -> bytes:
    """Empacota chunks PCM int16 mono num único WAV (RIFF/fmt PCM 16-bit
    @ SAMPLE_RATE — mesmo formato do tts_to_bytes)."""
    import struct

    buf       = io.BytesIO()
    data_size = sum(p.nbytes for p in pcms)
    byte_rate = SAMPLE_RATE * 2
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + data_size))
    buf.write(b"WAVE")
    buf.write(b"fmt ")
    buf.write(struct.pack("<IHHIIHH", 16, 1, 1, SAMPLE_RATE, byte_rate, 2, 16))
    buf.write(b"data")
    buf.write(struct.pack("<I", data_size))
    for p in pcms:
        buf.write(p.tobytes())
    return buf.getvalue()


@app.post("/synthesize")
async def synthesize(req: SpeakRequest):
    """Sintetiza e DEVOLVE o áudio (WAV mono 16-bit, base64) — NÃO toca no
    player local. É o caminho do modo tts_output=client: o orchestrator
    embute o payload num evento SSE `audio` e a TUI toca no HOST (uniforme
    Linux/Windows — o container não precisa de device de áudio; o playback
    local via miniaudio vira opt-in). Chunks sintetizados EM SEQUÊNCIA num
    único executor call — ordem determinística num só WAV."""
    texto = normalizar_texto(req.text.strip())
    if not texto:
        raise HTTPException(status_code=400, detail="texto vazio após normalização")
    if not _voice_ok(req.voice):
        raise HTTPException(status_code=400, detail=f"voz inválida — use: {_voice_list()}")
    if req.format not in ("wav", "pcm"):
        raise HTTPException(status_code=400, detail="format inválido — use 'wav' ou 'pcm'")

    chunks = split_chunks(texto) or [texto]
    t0   = time.perf_counter()
    loop = asyncio.get_event_loop()

    def _synth_all() -> tuple[list[np.ndarray], float]:
        pcms: list[np.ndarray] = []
        total = 0.0
        for i, c in enumerate(chunks):
            wav, dur = state.pool.synthesize(c, req.voice, req.lang, req.speed, seq_idx=i)
            wav = np.asarray(wav, dtype=np.float32).squeeze()
            pcms.append((np.clip(wav, -1.0, 1.0) * 32767).astype(np.int16))
            total += float(dur)
        joined = _join_pcm(pcms)
        total = sum(len(p) for p in joined) / float(SAMPLE_RATE)
        return joined, total

    try:
        pcms, total_dur = await loop.run_in_executor(None, _synth_all)
    except Exception as e:
        log.error(f"[SYNTH] erro: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"falha na síntese: {e}") from e

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    log.info(f"[SYNTH] {len(chunks)} chunk(s), {total_dur:.2f}s de áudio em {latency_ms}ms")

    if req.format == "pcm":
        raw = b"".join(p.tobytes() for p in pcms)
        audio_b64 = base64.b64encode(raw).decode("ascii")
        mime = "audio/pcm"
    else:
        audio_b64 = base64.b64encode(_wav_bytes(pcms)).decode("ascii")
        mime = "audio/wav"

    return {
        "mime":        mime,
        "sample_rate": SAMPLE_RATE,
        "duration_s":  round(total_dur, 3),
        "latency_ms":  latency_ms,
        "text":        texto,
        "chunks":      len(chunks),
        "audio_b64":   audio_b64,
    }


# ════════════════════════════════════════════════════════════════════════════
# POST /cancel
# ════════════════════════════════════════════════════════════════════════════

@app.post("/cancel")
async def cancel():
    cancelar_fala()
    return {"cancelled": True}


# ════════════════════════════════════════════════════════════════════════════
# GET /voices  |  GET /status
# ════════════════════════════════════════════════════════════════════════════

@app.get("/voices", response_model=VoicesResponse)
async def voices():
    items = _voice_items()
    return VoicesResponse(
        voices=[it["id"] for it in items],
        default=DEFAULT_VOICE,
        items=[VoiceItem(**it) for it in items],
        controls_default=dict(ZONOS3_CONTROLS),
    )


@app.get("/voices/controls")
async def voice_controls_doc():
    """Documento de controls do servidor (direções, faixas e UI)."""
    try:
        return Zonos3Client().controls_doc()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"zonos3 /v2/controls falhou: {e}")


@app.post("/voices/clone")
async def clone_voice(req: CloneVoiceRequest):
    """Clona uma voz a partir de um clipe (até 60 s): registra no servidor,
    extrai o embedding e persiste em voices.json."""
    label = (req.label or "").strip()
    if not label:
        raise HTTPException(status_code=400, detail="informe um nome para a voz")
    if not req.audio_b64:
        raise HTTPException(status_code=400, detail="áudio vazio")

    loop = asyncio.get_event_loop()

    def _do_clone() -> dict:
        client = Zonos3Client()
        sp = client.register_audio(req.audio_b64, label, req.audio_name or "voice.wav")
        emb = client.embedding(sp["id"])
        if not emb:
            raise RuntimeError("servidor não devolveu embedding para a voz clonada")
        vid = "clone_" + sp["id"].removeprefix("spk_")
        with _voices_lock:
            data = _voices_load()
            data["voices"][vid] = {
                "id": vid,
                "label": label,
                "embedding": emb,
                "controls": {},
                "created_at": time.time(),
                "original_name": req.audio_name or "voice.wav",
            }
            _voices_save()
            _server_ids[vid] = sp["id"]
        return {"id": vid, "label": label, "source": "clone", "controls": {},
                "created_at": data["voices"][vid]["created_at"]}

    try:
        item = await loop.run_in_executor(None, _do_clone)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"clonagem falhou: {e}")
    return item


@app.patch("/voices/{voice_id}")
async def patch_voice(voice_id: str, req: VoicePatchRequest):
    """Renomeia um clone e/ou ajusta os controls de geração ({} = padrão)."""
    with _voices_lock:
        data = _voices_load()
        v = data["voices"].get(voice_id)
        if not v:
            raise HTTPException(status_code=404, detail=f"voz clonada '{voice_id}' não encontrada")
        if req.label is not None:
            label = req.label.strip()
            if not label:
                raise HTTPException(status_code=400, detail="nome vazio")
            v["label"] = label
        if req.controls is not None:
            v["controls"] = {k: float(x) for k, x in req.controls.items() if float(x) != 0.0}
        _voices_save()
        return {"id": voice_id, "label": v["label"], "source": "clone",
                "controls": dict(v.get("controls") or {}),
                "created_at": v.get("created_at")}


@app.delete("/voices/{voice_id}")
async def delete_voice(voice_id: str):
    """Remove um clone persistido (vozes default do servidor não são apagáveis)."""
    with _voices_lock:
        data = _voices_load()
        if voice_id not in data["voices"]:
            raise HTTPException(status_code=404, detail=f"voz clonada '{voice_id}' não encontrada")
        data["voices"].pop(voice_id, None)
        _voices_save()
        _server_ids.pop(voice_id, None)
    return {"deleted": voice_id}


@app.post("/voices/preview")
async def preview_voice(req: VoicePreviewRequest):
    """Sintetiza uma frase curta com a voz (e controls atuais) e devolve WAV base64."""
    if not _voice_ok(req.voice):
        raise HTTPException(status_code=400, detail=f"voz inválida — use: {_voice_list()}")
    texto = normalizar_texto(req.text.strip()) or "Olá."
    loop = asyncio.get_event_loop()

    def _synth_preview() -> tuple[np.ndarray, float]:
        return state.pool.synthesize(texto, req.voice, DEFAULT_LANG, 1.0, seq_idx=0)

    try:
        wav, dur = await loop.run_in_executor(None, _synth_preview)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"síntese falhou: {e}")
    pcm = (np.clip(np.asarray(wav, dtype=np.float32), -1.0, 1.0) * 32767).astype(np.int16)
    return {
        "mime": "audio/wav",
        "sample_rate": SAMPLE_RATE,
        "duration_s": round(float(dur), 3),
        "audio_b64": base64.b64encode(_wav_bytes([pcm])).decode("ascii"),
    }


@app.get("/status")
async def status():
    client = Zonos3Client()
    return {
        "engine":          TTS_ENGINE,
        "workers":         NUM_WORKERS,
        "default_voice":   DEFAULT_VOICE,
        "sample_rate":     SAMPLE_RATE,
        "buffer_ms":       BUFFER_MS,
        "skip_timeout_ms": SKIP_TIMEOUT_MS,
        "voices":          _voice_list(),
        "zonos3_url":      ZONOS3_URL,
        "zonos3_healthy":  client.health(),
    }


# ════════════════════════════════════════════════════════════════════════════
# UTILITÁRIOS (linha de comando / testes)
# ════════════════════════════════════════════════════════════════════════════

def tts_to_bytes(text: str, voice: str = DEFAULT_VOICE) -> bytes:
    """Sintetiza para WAV em memória — útil para testes unitários."""
    import struct

    text = normalizar_texto(text)
    pool = TTSPool(num_workers=1)
    pool.start()

    try:
        wav, _ = pool.synthesize(text, voice=voice)
    finally:
        pool.stop()

    pcm         = (np.clip(wav, -1.0, 1.0) * 32767).astype(np.int16)
    buf         = io.BytesIO()
    data_size   = pcm.nbytes
    byte_rate   = SAMPLE_RATE * 2
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + data_size))
    buf.write(b"WAVE")
    buf.write(b"fmt ")
    buf.write(struct.pack("<IHHIIHH", 16, 1, 1, SAMPLE_RATE, byte_rate, 2, 16))
    buf.write(b"data")
    buf.write(struct.pack("<I", data_size))
    buf.write(pcm.tobytes())
    return buf.getvalue()


# ════════════════════════════════════════════════════════════════════════════
# ENTRYPOINT
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=internal_bind_host(), port=3004, log_level="info")