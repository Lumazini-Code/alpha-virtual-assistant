<p align="center">
  <img src="Manager/assets/alpha-ai-taskbar.png" alt="Alpha AI" width="120">
</p>

<h1 align="center">Alpha AI</h1>

<p align="center"><strong>Any model. Every tool. Zero limits.</strong></p>

<p align="center">
  <a href="LICENSE"><img alt="License: AGPL-3.0" src="https://img.shields.io/badge/license-AGPL--3.0-blue.svg"></a>
  <img alt="Platform" src="https://img.shields.io/badge/platform-Linux%20%7C%20Windows-lightgrey.svg">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776AB.svg">
  <img alt="Rust" src="https://img.shields.io/badge/Rust-ava--tray%20%2B%20ava--web-orange.svg">
</p>

Assistente de IA pessoal que roda na sua máquina: **WebUI nativa** em Rust/WebKit (`Manager/ava-web`), **Manager** em Rust na bandeja do sistema (com chat widget ativado por wake word), backend Python de microserviços em Docker, **mcp_manager embutido no tray** e **pipeline de voz em C++** no host. Inferência via **qualquer API OpenAI-compatible** (OpenRouter, Ollama, vLLM, llama.cpp, LM Studio…), memória de longo prazo em **grafo hebbiano** extraída por **MESS (Memory Extraction by Semantic Segmentation)**, voz (wake word + ASR streaming + identificação de falante + TTS streaming), busca web como servidor MCP próprio e **tools MCP extensíveis em runtime**.

---

## Índice

- [Quick start](#quick-start)
- [Arquitetura](#arquitetura)
- [Capacidades](#capacidades)
- [Memória](#memória)
- [Segurança](#segurança)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Serviços e portas](#serviços-e-portas)
- [Requisitos](#requisitos)
- [Instalação](#instalação)
- [Uso](#uso)
- [Configuração](#configuração)
- [Roadmap](#roadmap)
- [Stack técnica](#stack-técnica)
- [Licença](#licença)

---

## Quick start

**Linux**
```bash
curl -fsSL -o /tmp/alpha-install.sh \
  https://raw.githubusercontent.com/Lumazini-Code/alpha-virtual-assistant/main/install.sh \
  && bash /tmp/alpha-install.sh
```

**Windows**
```bat
curl -fsSL -o "%TEMP%\install.bat" https://raw.githubusercontent.com/Lumazini-Code/alpha-virtual-assistant/main/install.bat -o "%TEMP%\install.ps1" https://raw.githubusercontent.com/Lumazini-Code/alpha-virtual-assistant/main/install.ps1 && call "%TEMP%\install.bat"
```

Depois:

```bash
alpha-ai          # abre a WebUI nativa (Manager/ava-web)
```

Na primeira execução a WebUI cadastra o **provider de inferência** (catálogo baseado no models.dev, qualquer API OpenAI-compatible) e o **modelo** é escolhido no seletor sob a caixa de escrita — trocar de modelo não reinicia o stack. Digite a pergunta, escolha a pasta de trabalho dos MCPs no botão `📁` ou simplesmente **fale "Alpha"**.

> [!TIP]
> O instalador gera os tokens internos (`AVA_INTERNAL_TOKEN`, `CRAWL4AI_API_TOKEN`) em `Modules/.env` — o stack não sobe sem eles. O perfil **econômico** (default) deixa voz/TTS desligados e mantém o stack em ~500 MB de RAM.

---

## Arquitetura

O sistema é dividido entre o **container Docker** (serviços Python sem acesso a microfone/Chrome/servidores MCP stdio) e o **host** (WebUI nativa `ava-web`, tray, mcp_manager Rust embutido e pipeline de voz C++ — coisas que precisam de microfone, navegador, filesystem e execução real na máquina do usuário).

```
┌──────────────────────────────── HOST ────────────────────────────────────────┐
│                                                                              │
│  WebUI nativa (Manager/ava-web, WebKitGTK/WebView2)  Manager Rust (ava-tray)│
│  comando: alpha-ai (chat, grafo, CWD dos MCPs)       tray + API REST :9001   │
│    │  POST :9001/docker/start (a cada pergunta)      /docker /browser /mcp   │
│    │  POST :9000/execute (SSE, por turno, cwd opcional)                      │
│    │  + Bearer AVA_INTERNAL_TOKEN em tudo                                    │
│    ▼                                                     │                   │
│  ┌────────────── Container "ava" (Python, FastAPI) ──────┼────────────────┐  │
│  │  orchestrator.py :9000   engine de tool-calling (SSE) │                │  │
│  │  LLM.py :4003            inferência (OpenRouter)      │                │  │
│  │  memory_api.py :3000     memória (SQLite+LanceDB+grafo)│               │  │
│  │  TTS/TTS.py :3004         fala (ZONOS3-Mini, streaming)│                │  │
│  │  onnxManager.py :2002    embeddings E5 + reranker ONNX │                │  │
│  │  graph_activation.py       worker do grafo (stdio, on-demand)│          │  │
│  └────────────────────────────────────────────────────────┘                │
│    │ :9001 no host (tray API + rotas MCP no MESMO listener)                     │
│    ▼                                                                        │
│  mcp_manager (EMBUTIDO no tray, :9001)  — ÚNICO executor de servidores MCP; │
│    stdio (npx/uvx) + http, no processo do tray (sem binário standalone)     │
│    │                                                                        │
│    ▼                                                                        │
│  transcript (C++, :9100 /health + /speaker/embed) — voz contínua no host:   │
│    miniaudio → TEN VAD → wake word (sherpa-onnx KWS) → ASR streaming       │
│    (nemotron 0.6B GGUF) → speaker embedding CAM++ → POST /voice/ingest     │
│                                                                             │
│  Chrome normal do usuário (perfil padrão) p/ Playwright MCP (--extension)   │
│                                                                             │
│  Stack de busca web: searxng :8081 · valkey :6379 · crawl4ai :11235         │
│    alpha-mcp :4010 · docker-socket-proxy (allowlist p/ crawl4ai)            │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Fluxo de uma pergunta (texto)

1. **Entrada**: a **WebUI nativa (`ava-web`)** ou o chat da bandeja envia o turno ao orchestrator: `POST :9000/execute` (SSE), com `source` (`"chat"`) e Bearer token interno. A WebUI envia também `cwd` — a pasta de trabalho escolhida, usada pelos MCPs stdio daquele turno.
2. **Pré-loop**: o orchestrator garante a sessão de memória, consome o cache de contexto de voz (se houver embedding de falante pré-ingestado) e faz o recall inicial de memórias.
3. **Inferência**: o histórico + tools vão ao **LLM.py** (:4003), que chama o provider com function-calling nativo.
4. **Tools**: o loop resolve as chamadas em duas frentes:
   - **Nativas** (`subagent`, `subagent_status`, `skill`, `list_plans`, `run_plan`, `memory_search`, `view_image`, `vision_objects` quando habilitada) — registradas direto no orchestrator;
   - **MCP** — descoberta em duas etapas via mcp_manager :9001 (grafo de co-uso escolhe os servidores → carrega as tools reais → executa via REST). O `cwd` do turno vai junto na chamada; o tray valida o caminho no host e spawna/respawna o servidor stdio nele. Antes de tools de browser, o orchestrator pede o Chrome ao tray (que o abre apenas se não estiver aberto). Em **Code Mode** (`AVA_CODEMODE=1`, default), as tools MCP saem do schema nativo e ficam num catálogo JS chamado pela tool `execute`.
5. **Memória**: leituras/escritas no **grafo hebbiano** (memory_api :3000) durante o loop — recall, correção e extração de novas memórias.
6. **Resposta final**: o texto encerra o turno (não existe tool "finish") e dispara **TTS automático** quando o cliente pediu áudio. Todos os eventos (delta, tool_call, done) são espelhados no **Conversation Hub** (`GET /conversation/stream`, SSE), que alimenta o chat widget do Manager em tempo real.

### Fluxo de voz (integrado ao pipeline principal)

1. O binário `transcript` (C++, **no host**, supervisionado pelo tray) abre o microfone via miniaudio e roda o **VAD** (ten-vad).
2. A **wake word** ("Alpha", via sherpa-onnx KeywordSpotter) é detectada; com `WAKE_GATE_ASR=true` o ASR só abre depois dela — o áudio acumulado da frase (incluindo a wake word) é reenviado ao ASR de uma vez. Frases sem wake word não gastam nenhuma inferência.
3. O ASR streaming (nemotron 0.6B GGUF, cache-aware com lookahead) transcreve o comando; a wake word **abre o chat widget do Manager**.
4. O **speaker embedding CAM++ (192 dims)** é enviado ao orchestrator via `POST /voice/ingest` — fora do caminho crítico do turno. O orchestrator pré-busca a memória de voz (kNN no `voice_dict`) e injeta no próximo `/execute` com custo 0 ms.
5. Cadastro de voz: pela WebUI (Configurações → Vozes), o microfone é gravado N segundos (`arecord`/`parec`/`ffmpeg`, Linux) e o embedding é gerado via `POST /voice/register` → `POST /speaker/embed` (:9100) → gravado no `voice_dict` (memory :3000).
6. A resposta final dispara **TTS automático** (ZONOS3-Mini :3004) quando habilitado — o modelo nunca chama TTS.

O único jeito de encerrar o turno é **responder em texto puro** — não existe tool de "finish".

---

## Capacidades

### Núcleo (orchestrator + LLM)
- **Tool-calling nativo** via chat template (sem grammar manual): o loop recebe `tool_calls` estruturados, executa e realimenta o histórico como `role="tool"`, sem limite artificial de rodadas.
- **Qualquer modelo OpenAI-compatible** — o modelo é resolvido pelo backend; trocar modelo = trocar uma chave/config, sem rebuild.
- **Tools nativas** (`TOOLS` registry no orchestrator): `memory_search` (recall pessoal antes de inventar), `list_plans` + `run_plan` (planos híbridos de browser), `view_image` (abre uma imagem do host e a injeta no contexto como bloco multimodal — permite ao modelo ler fotos dentro de pastas usando `host_glob`/`host_list_dir`), `subagent` + `subagent_status` (delegação em background), `skill` + `skill_file` (playbooks) e `vision_objects` (gate por `VISION_OBJECTS_ENABLED`, default 0 — veja Visão abaixo).
- **Code Mode** (`AVA_CODEMODE=1`, default): uma única tool nativa `execute` roda JavaScript num `vm` do Node (sem `require`, `process`, fs, rede ou timers) e chama as tools MCP pelo catálogo (`tools["servidor__tool"]({...})` ou `tools.servidor.tool({...})`); `search("...")` encontra tools fora do catálogo. As tools MCP saem do schema nativo, o que mantém o prompt pequeno e determinístico. No Code Mode o teto de tools MCP não se aplica: o catálogo recebe todas as tools carregadas (o prompt mostra até 80, em rodízio entre servidores) e `search()` alcança o resto. O processo Node é reutilizado entre chamadas de `execute` (pool de até 2 workers ociosos, TTL 300 s): o spawn custa ~100 ms e era pago a cada chamada.
- **Subagentes em background**: a tool `subagent` cria uma sessão filha (`parent_id`), roda o loop em background e devolve `{sessionID, status, jobID}` na hora; `subagent_status` lê o job e o transcript sem polling. Cada filho que pode escrever código roda num `git worktree` próprio (`ava/sub/<slug>-<token>`, criado no host via `/host/shell`), com branch própria e `diffstat` no resumo — nada é mesclado automaticamente. `AVA_SUBAGENTS=1`, `AVA_SUBAGENT_MAX=3`.
- **Shell em background**: `host_shell(background=true)` devolve `job_id` na hora; `host_shell_status` e `host_shell_kill` consultam e encerram. O processo sobrevive ao fim do turno e a restarts; quando o job termina, a notificação entra no histórico ou retoma o turno (`AVA_SHELL_BACKGROUND=1`).
- **Imagens direto no modelo principal** (default): imagens anexadas pela WebUI (um ou vários arquivos) vão como blocos multi-parte `image_url` (MIME detectado por magic bytes) verbatim ao provider — sem tool, sem vision.py. O orçamento de imagens (`AVA_IMAGE_BUDGET_TRIGGER_BYTES`/`_TARGET_BYTES`) remove as mais antigas quando o total passa do gatilho, cobrindo todos os anexos do turno.

### Leitura de livros (a Alpha lê, não o usuário)
- Livros importados (Markdown, PDF via PyMuPDF4LLM ou EPUB via spine) viram átomos de memória (source='book') ligados pela estrutura do livro (contains/part_of/temporal_precedence, sem decay). Indexar não é ler: chunk recém-importado nasce com confidence baixa; a leitura deliberada da Alpha (book_read sequencial) ativa com boost maior que o de recall e registra evento.
- Três modos numa tool só: leitura sequencial (ativa por padrão), busca literal (texto exato) e busca semântica (não ativam por padrão), com contexto vizinho opcional (0–3 chunks, nunca ativado). Átomos e arestas de livro nunca são excluídos — decaem até um piso e ficam recuperáveis.
- Recall (/read) devolve chunks de livros com posição (livro, seção, chunk) e score combinado com a ativação de leitura. Livros se ligam entre si apenas por arestas explícitas (cites, same_concept, contradicts) — nunca por co-ativação automática. PDF escaneado (sem texto) é recusado; OCR é trilha futura separada.
- Na WebUI, os trechos recuperados aparecem ao vivo na barra lateral #bookbar (livro, seção, posição, via de recuperação e texto expandível), alimentada pelo evento SSE book_excerpt. A aba **Livros** (full-screen) tem sumário por capítulo, leitura contínua do Markdown, busca literal/semântica no livro e marcação de trecho (POST /books/mark → evento manual_mark, que ativa o chunk como leitura deliberada). Nós de livro/seção/chunk são átomos LT comuns (source='book') e aparecem no grafo Hebbiano existente. Playbook de uso: skills/book-reading/SKILL.md. Flag AVA_BOOKS=1 (opt-out 0).

### Agent Skills (SKILL.md) — playbooks no padrão skills.sh
- Skills no padrão **Agent Skills** (o mesmo do CLI `skills` do npm: `npx skills add owner/repo`) são lidas **direto do disco** (mounts ro no container — `npx skills` roda no host, o container enxerga na hora). Os dois instaladores já fazem a instalação automática: etapa 3b instala o pacote hyperframes (`npx --yes skills add heygen-com/hyperframes -a universal -y` — `-a universal` grava só em `.agents/skills` (store canônico, sem linkar em `.claude`/`.cursor`/etc), `-y` pula os prompts, re-run é idempotente e falha (rede) é aviso, não morte) e a etapa 3c instala o **OfficeCLI** (`npm install -g @officecli/officecli`, prefix do usuário; no Linux com node de apt/pacman usa `as_root`) + a skill `officecli` baixada de `officecli.ai/SKILL.md` direto para o store (temp + `mv` — SKILL.md truncado não entra no índice). Duas origens instaladas pelo usuário + uma criada em runtime, mesma mecânica:
  - **Projeto**: `.agents/skills/` + lock `skills-lock.json` na raiz do repo;
  - **Global**: `npx skills add -g` instala em `~/.agents/skills/` + lock `~/.agents/.skill-lock.json` (ou `$XDG_STATE_HOME/skills/` — variante do próprio CLI), montado em `/root/.agents/skills` no container;
  - **Criadas em runtime**: `skill_create` (alpha-mcp) grava em `.agents/skills-created/` e re-sincroniza o índice na hora.
- O catálogo completo (`<available_skills>`) entra no system prompt como uma fonte de instrução versionada (`core/skills`); o modelo carrega um playbook sob demanda com a tool `skill` (aceita `id` + `file` opcional; `skill://<id>/<file>` funciona em `skill`, `skill_file` e no argumento de arquivo). `AVA_SKILL_CATALOG=1` (default) também desliga a pré-seleção semântica antiga; `AVA_SKILL_ALLOW`/`AVA_SKILL_DENY` filtram por glob.
- Skills próprias da Alpha: a fonte versionada é `skills/<nome>/SKILL.md` (boardview, math-calculator, book-reading, cadquery-mcp…); os instaladores copiam cada pasta para `.agents/skills/<nome>/`.

### Visão (vision.py) — desligada por padrão
O pipeline completo (**Depth Anything V2** → clusterização por camadas → **EdgeSAM** → crops → **DINOv3** → consulta ao dicionário visual, mais **YuNet** + **EdgeFace** para rostos, tudo ONNX/CPU) existe e funciona, mas **não sobe por default**: a forma como foi projetado para ser usado (agente totalmente autônomo com visão constante) ainda não é suportada. Com `VISION_OBJECTS_ENABLED=0` (default), `start.sh` não inicia vision.py, a tool `vision_objects` não é oferecida e as imagens vão embutidas direto no contexto do modelo principal. Com a flag em `1`, o fluxo antigo volta (face recognition + segmentação → crops → resposta do modelo multimodal).

### Voz
- **Opt-in**: `AVA_VOICE=1` em `Modules/.env` (o instalador pergunta o perfil — econômico deixa desligado). O ASR nemotron GGUF fica residente no host (~600 MB); desligado, o tray pula o transcript no auto-init e `POST /transcript/start` sobe manualmente.
- **Pipeline C++ no host** (transcribe): wake word + ASR streaming + speaker verification, com gate de ASR por wake word (nenhuma inferência gasta sem comando). Supervisionado pelo tray como um processo do host (liveness por pid, restart-on-fail).
- **Build do transcript**: `./Modules/transcribe/build.sh` compila `main.cpp` para Linux (nativo) e/ou Windows x64 (cross-compile MinGW) contra os binários pré-compilados em `linux/`/`windows/`; detalhes e pré-requisitos em `Modules/transcribe/README.md`.
- **Identificação de falante**: embeddings CAM++ pré-ingestados injetam "quem está falando" no turno — o assistente sabe diferenciar usuários cadastrados no `voice_dict`.
- **TTS** (ZONOS3-Mini, :3004): pipeline estilo Piper (cliente HTTP do `zonos3-server`, fila de texto, heap de áudio ordenado, miniaudio 40 ms): `/speak`, `/stream` (síntese paralela por sentença em ordem), `/synthesize`, `/cancel`, `/voices` (clones + controls). Disparado automaticamente sobre a resposta final; o modelo nunca decide chamar TTS.
- **Cadastro de vozes pela WebUI** (Configurações → Vozes): gravação local de microfone, edição de descrição, listagem — tudo via `voice_dict` na memory API.

### Tools nativas da Alpha (alpha-mcp)

O `alpha-mcp` (`mcp_servers/alpha-mcp`, :4010) é o servidor MCP próprio e **always-on** da Alpha: as ferramentas que ele expõe ficam disponíveis em qualquer turno, sem depender de servidor externo. São 27 tools, agrupadas por função:

**Busca e cálculo**
- `web_search(query, max_results)` — pipeline: **cache Valkey (TTL 6h) → SearXNG → dedup/blocklist SEO → BM25 → fetch em camadas (trafilatura estático, Crawl4AI com navegador para os difíceis) → chunking por headers markdown → BM25 final**; devolve trechos com fontes `[n]`. O crawl4ai sobe **on-demand** via **docker-socket-proxy** com allowlist mínima (start/stop de container apenas) — sem socket do Docker exposto.
- `math_calculate(expression)` — avaliador AST seguro (nunca `eval`): aritmética, potências, raiz, logaritmos, trigonometria, fatorial e constantes pi/e/tau.

**Memória**
- `memory_write_batch(facts)` — grava fatos permanentes em terceira pessoa, autocontidos, com cadeia `temporal_precedence` no grafo.
- `memory_people_card_create/edit/list` — cards de pessoa (nome, descrição, gostos, religião, informações adicionais).
- `memory_identity_get/edit` — card de identidade da própria Alpha (singleton).

**Leitura de livros**
- `book_list`, `book_toc`, `book_import_file`, `book_read` — importar (PDF/EPUB/Markdown), sumário, leitura sequencial/literal/semântica com contexto vizinho.

**Artefatos e skills**
- `artifact_preview(path, title, description, kind)` — publica na aba Artefatos um arquivo já gravado no cwd da sessão (HTML, PDF, imagem, modelo 3D, documento ou mídia); o Manager valida e serve o arquivo + assets irmãos, nada de conteúdo no histórico do LLM. `html_preview` é alias compatível para HTML.
- `skill_create`, `skill_list` — cria skill SKILL.md em `.agents/skills-created/` com re-sync do índice na hora (ver **Agent Skills**) e lista o catálogo completo.

**Dicas de uso**
- `tool_tip_add`, `tool_tip_remove` — o modelo grava e retira notas de execução sobre as tools (limitações duráveis descobertas no uso).

**Host (leitura, escrita, busca e shell no HOST)**
- `host_read_file`, `host_list_dir`, `host_glob`, `host_grep`, `host_write_file`, `host_edit` — leitura, listagem, busca e edição de arquivos no computador do usuário, sem o isolamento de filesystem do container.
- `host_shell` (com `background=true`), `host_shell_status`, `host_shell_kill` — shell no host (`bash -lc`; `cmd` no Windows), com jobs em background que sobrevivem ao fim do turno.

As tools de memória falam direto com a memory API (:3000); as de criação duradoura e as de host falam com o **orchestrator** (:9000, Bearer interno), que repassa ao Manager. No Linux o `alpha-mcp` usa `network_mode: host` para alcançar o orchestrator/memory/Manager em `127.9.12.22`.

### Tools MCP (extensibilidade)
- **mcp_manager reescrito em Rust e EMBUTIDO no tray** (`Manager/src/mcp_server.rs`) rodando **NO HOST**, fora do container — para que os servidores MCP tenham acesso real à máquina do usuário (npx/node/uvx do host, filesystem, Chrome do usuário). Suas rotas são servidas no mesmo listener da API do tray (:9001): `/mcp/*` (registro, sync, start/stop/status) e `/servers/{name}/tools` + `/servers/{name}/call`.
- **CWD por turno**: a WebUI envia `cwd` no `/execute`; o orchestrator repassa o valor em cada `/servers/{name}/call`. O tray valida o caminho no host (o orchestrator roda no container e não enxerga o filesystem do host) e aplica `current_dir` no spawn do servidor **stdio**. Sem seleção, o padrão é a pasta base do usuário (`HOME`/`USERPROFILE`). Trocar de pasta derruba e respawna a sessão stdio daquele servidor; servidores **http** ignoram o CWD.
- A pasta escolhida **persiste** em `cache/webui_cwd.json` (chave única `general`) e é restaurada entre sessões. Os endpoints `GET/PUT/DELETE /fs/cwd` do tray gerenciam esse estado e só aceitam conexões loopback.
- Servidores são registrados/sincronizados/removidos **em runtime** — inclusive pela **WebUI** (instalação assistida de servidores remotos, comandos locais pip/uv e endpoints localhost), sem reiniciar nada.
- **Playwright MCP** pré-configurado com `--extension`: conecta ao **Chrome real do usuário** via extensão "Playwright MCP Bridge" (instalada no perfil padrão). O orchestrator pede o Chrome ao tray, que o abre **apenas se ele não estiver aberto** — em modo normal, sem CDP nem cópia de perfil — e **o Chrome fica aberto** após as ações (processo detached do host, sobrevive ao docker). Suas sessões/logins do Chrome valendo. A autenticação da extensão é automática: o token `PLAYWRIGHT_MCP_EXTENSION_TOKEN` (`Modules/.env`) é injetado pelo tray no mcp_manager e herdado pelo servidor MCP — sem diálogo de aprovação por conexão.
- **Boardview MCP** (`mcp_servers/boardview/`) pré-configurado: servidor Python (stdio, `python -m boardview_mcp`) para diagnósticos de placa a partir de um boardview **GenCAD `.cad`** — rails, curtos, caminhos de alimentação, vizinhança e cruzamento com medições do técnico. Os instaladores criam o venv `.venv-boardview`, instalam o pacote (`mcp` + `pillow`) e cadastram o servidor no mcp_manager. **Skills próprias da Alpha:** a fonte versionada é `skills/<nome>/SKILL.md` (inclui `skills/boardview/SKILL.md` e `skills/math-calculator/SKILL.md`); os instaladores copiam cada pasta para `.agents/skills/<nome>/`, o store canônico (gitignored) lido pelo scanner e carregado pela tool `skill`. O recurso `boardview://skill` serve o playbook a partir de `mcp_servers/boardview/SKILL.md`. `load_board` aceita o arquivo, a pasta que o contém (`.` = cwd escolhido na WebUI) ou um glob (`*.cad`), então a placa da pasta selecionada é encontrada sem depender de outra tool de listagem. Sem `python3`/`venv` ou rede, a etapa é pulada com aviso. Alternativa Docker: `./scripts/setup-docker-mcps.sh` builda uma imagem Alpine (~161 MB) e registra o servidor como HTTP com autostart sob demanda, montando `$HOME` no mesmo path dentro do container.
- **CadQuery MCP** (`mcp_servers/3d_modeling/`): servidor Python **stdio** para modelagem CAD paramétrica e peças de impressão 3D (CadQuery + OCP). Os instaladores criam o venv `.venv-cadquery` (preferindo Python 3.12/3.11 para as wheels), instalam o pacote e cadastram o servidor com exemplos em português para a seleção semântica. Tools: `create_primitive`, `create_profile_extrusion`, `boolean_operation`, `make_hole`, `edge_treatment`, `shell_object`, `pattern`, `transform_object`, `inspect_object`, `measure_objects`, `validate_printability`, `export_object`, `import_step`, `save_manifest`, `execute_cadquery_script`. `CQ_WORKDIR` controla onde exportar/importar (default: cwd do processo = pasta escolhida na WebUI). Alternativa Docker: imagem `python:3.12-slim` multi-stage com autostart sob demanda (`scripts/setup-docker-mcps.sh`, porta 4011).
- **Autostart de servidores HTTP**: servidores registrados com `autostart_json` (imagem, container, volume, portas, timeout) sobem sozinhos quando a porta não responde — `docker start` se o container existe, `docker run -d` se não — e o `session_keeper` espera a porta aceitar conexão. `skills_select` dispara o start em background e trata servidor com autostart declarado como always-on no filtro de unhealthy.

### Manager Rust (ava-tray)
- Ícone na **bandeja do sistema** (GTK/Linux, tray nativo no Windows) + janela de status (egui) com start/stop do docker, status do mcp_manager e do transcript.
- **Chat widget**: abre com a wake word "Alpha" (detectada pelo pipeline de voz) ou manualmente; envia turnos escritos ao orchestrator (`source="chat"`, sem TTS — a fala é papel da WebUI/voz) e consome o Conversation Hub (SSE) para renderizar a resposta em tempo real.
- API REST (:9001): `/status`, `/docker/start`, `/docker/stop`, `/browser/start`, `/browser/stop`, `/browser/status`, `/mcp/*` (start/stop/status do mcp_manager), `/transcript/*` (start/stop/status do pipeline de voz), `/fs/cwd` (GET/PUT/DELETE do CWD, loopback-only) e `POST /ui/chat-open` (wake word do transcribe → abre o chat widget).
- **Preview de artefatos** (`/preview/*`, `/preview-stat/*`, loopback-only): registro por sessão do caminho de um arquivo no cwd — HTML, PDF, imagem, modelo 3D (glb/gltf/stl/obj), documento (md/txt/json/csv/yaml/xml), mídia e código. Serve o arquivo e assets irmãos direto do disco e devolve `kind` para a WebUI escolher o renderizador; `/preview-stat` (mtime/size) dispara o recarregamento quando o arquivo muda. O Manager é o único que lê arquivos do host — orchestrator/alpha-mcp só transportam `{path,title,kind}`.
- **Supervisão de processos do host**: transcript (:9100) — discover → spawn → health check periódico → restart-on-fail. (O mcp_manager não é mais um processo: é embutido no tray.) Variáveis de auth/config lidas do `Modules/.env`.
- **Inicialização automática**: o stack sobe no boot do tray; a WebUI exibe um popup enquanto o ambiente está subindo. O Docker só é encerrado quando o usuário pede (`/docker/stop` ou a UI).
- **Chrome do usuário** sob demanda: aberto em **modo normal** (perfil padrão, sem `--remote-debugging-port`) apenas **se o Chrome não estiver aberto** — spawn detached, sem cópia de perfil e sem cache `chrome-profile-cdp`.

### WebUI (Manager/ava-web)
- Janela nativa com WebView (`ava-web`) carregando o WebUI servido pelo tray em `:9001`: chat com streaming SSE, grafo hebbiano embutido, aba de livros, artefatos e configurações (servidores MCP, vozes, planos, Docker).
- **Anexos múltiplos**: `📎` aceita vários arquivos/imagens de uma vez (ou colagem/arrastar); `📂` anexa **todas as fotos/arquivos de uma pasta**. Cada imagem vira um bloco `image_url` e cada arquivo de texto é injetado como documento nomeado. Limites por turno: 12 anexos, 7 MiB por imagem e 1,5 MB por documento; bits excedentes são ignorados com aviso. O modelo também pode buscar fotos sozinho com `host_glob`/`host_list_dir` e abri-las com `view_image`.
- **Vários chats ao mesmo tempo**: cada chat é uma sessão raiz (histórico, uso e subagentes próprios). A lista **Chats** fica na barra lateral; chats que continuam respondendo em background mostram o ponto âmbar e o contador de subagentes. `Ctrl+T` abre um chat novo, `Ctrl+I` abre/fecha os detalhes.
- **Faixa de sessão na tela do chat**: sessão, tokens de entrada/saída, cache hit, custo e subagentes ativos. O botão *Detalhes* (ou `Ctrl+I`) abre o drawer com a sessão completa, os subagentes (clicáveis para abrir o chat filho) e ações (`compactar contexto`, `fechar conversa`).
- **Timeline do turno**: pensamento e execuções de tools intercalados; cada resposta mostra tokens de entrada/saída, cache hit, custo e latência.
- **Grafo de memória**: nós de memória/tool/plano/pessoa/identidade **e blocos de memória** (ids negativos, `contains`/`part_of`, guia e hierarquia); revelação em onda no primeiro carregamento; filtros de arestas fracas/`part_of`, rótulos sob demanda e filtro por tipo. O worker é pré-aquecido no boot (`AVA_GRAPH_PREWARM`, default 1) e o snapshot traz `rev` para não ser aplicado duas vezes.
- **Aba Artefatos (full-screen)**: a tool `artifact_preview` publica um arquivo já gravado no cwd (`html_preview` segue como alias); a aba escolhe o renderizador pelo `kind`: iframe sandboxed para HTML, visualizador de PDF, `<img>` para imagens, `<video>`/`<audio>` para mídia, markdown/texto para documentos e código, e um visualizador 3D local (three.js vendorizado, órbita/zoom) para glb/gltf/stl/obj. Lista os artefatos daquela sessão num menu expansível no topo esquerdo e recarrega sozinha quando o arquivo muda (polling de `mtime`/`size` em `/preview-stat`) ou quando o usuário volta de Chat/Grafo. Assets irmãos (texturas de GLTF, CSS/JS de HTML) são servidos pelo Manager.
- **Seletor de pasta de trabalho dos MCPs**: o botão `📁`/chip de pasta abre o **diálogo nativo do sistema** (GTK na thread principal no Linux; `rfd` nativo no Windows/macOS). A escolha é enviada no `cwd` de cada `/execute`.
- O CWD é persistido entre sessões em `cache/webui_cwd.json`. Sem pasta configurada, usa a base do usuário (`~`/`C:\Users\%USERNAME%`).
- A seleção nativa existe apenas dentro do `ava-web`; não há fallback de navegador de pastas em HTML.

---

## Memória

O subsistema de memória tem documento próprio: **[docs/MEMORY.md](docs/MEMORY.md)** — as camadas, o MESS (extração por segmentação semântica), o funil de escrita, o recall de cada turno, os blocos de memória, episódios e task state, a manutenção (decaimento, reforço, poda), a memória de tools e o mapa de arquivos.

Em resumo: a AVA **decide o que merece ser lembrado** (segmentação semântica + veto de importância + cross-encoder), **guarda de forma estruturada** (átomos LT + grafo hebbiano + blocos), **traz de volta na hora certa** (recall em camadas com PPR, cross-encoder e MMR) e **se corrige com o uso** (reforço, decaimento, poda, correção com evidência).

- **Histórico de conversa durável** (`Modules/session`) para continuidade literal; **LT curada** (SQLite + LanceDB) para o que foi aprendido; **grafo hebbiano** para associação indireta; **episódios** de vida curta.
- **Dicionários sensoriais** integrados: `visual_dict` (significado de objetos), `face_dict` (rostos) e `voice_dict` (vozes) — consultados por similaridade e pesquisáveis pela leitura normal de memória.
- **Cards de pessoa** (rostos + vozes + descrição) e **card de identidade da Alpha** (`GET/PATCH /identity`) ancorados por um nó estável no grafo.
- **RAG de arquivos locais** (`indexed-file`, hash SHA-256, chunking com posição) e **planos persistidos** (`/plans/*`), ambos recuperáveis junto com as memórias.
- **Grafo de tools (ToolsDB)**: o mesmo mecanismo escolhe quais servidores MCP carregar por turno, aprende com o uso real e guarda dicas escritas pelo próprio modelo.
- Visualização **em tempo real** do grafo no WebUI do Manager (`graph_activation.py` + `vis-network`), com memórias, tools como hexágonos e planos como diamantes.

---

## Segurança

- **Token interno compartilhado** (`AVA_INTERNAL_TOKEN`, gerado pelo install.sh em `Modules/.env` com chmod 600): memory (:3000), orchestrator (:9000) e as rotas MCP do tray (:9001) exigem `Bearer` — middleware dedicado em todos os serviços internos.
- **Sem portas expostas à LAN**: no Windows, todas as portas do container são publicadas apenas em `127.9.12.22`; no Linux, `network_mode: host` mantém os serviços em localhost. O tray (:9001) nunca é publicado.
- **docker-socket-proxy**: o alpha-mcp não tem acesso direto ao socket do Docker — apenas allowlist mínima (listar/inspecionar containers e start/stop do crawl4ai). Sem exec, images, volumes, networks ou build. No Linux, o proxy é publicado só em `127.9.12.22:2375`.
- **Host tools** (`host_read_file/list/glob/grep/write/edit/shell` do alpha-mcp): executam no processo do Manager, como o usuário do desktop, e exigem `Authorization: Bearer <AVA_INTERNAL_TOKEN>`; sem token a rota falha fechada. O shell é intencionalmente sem isolamento de container — é o acesso ao host pedido pelo usuário.
- **crawl4ai com token** (`CRAWL4AI_API_TOKEN`): sem ele o servidor só escuta no loopback do container.
- **SSRF guard**: `POST /search` e `POST /read-url` (orchestrator) e o fetch do alpha-mcp resolvem o DNS e bloqueiam IP privado/loopback/link-local/metadata — a validação acompanha redirects.

---

## Estrutura do projeto

```
├── orchestrator.py          # Engine de tool-calling (FastAPI/SSE, :9000) + Conversation Hub
├── graph_activation.py      # Worker headless do grafo hebbiano (JSON via stdio; render no WebUI)
├── Modules/
│   ├── LLM.py               # Cliente OpenRouter + prompts + confidence-watch (:4003)
│   ├── TTS/TTS.py           # ZONOS3-Mini streaming (:3004) — cliente HTTP do zonos3-server
│   ├── vision.py            # Depth/SAM/DINOv3/YuNet/EdgeFace (:4002) — desligado por padrão
│   ├── onnxManager.py       # E5 embed + ms-marco rerank, API única (:2002)
│   ├── onnx_client.py       # Cliente httpx do onnxManager (embed/rerank/score)
│   ├── internal_auth.py     # Bearer token interno compartilhado (middleware)
│   ├── mcp_manager/         # Registry + db do MCP manager (o CÓDIGO agora vive no tray: Manager/src/mcp_server.rs)
│   ├── memory/              # Memória: grafo, vetores, dicionários, planos
│   │   ├── memory.py        #   fachada que reexporta os submódulos (API plana)
│   │   ├── memory_api.py    #   FastAPI (:3000)
│   │   └── memory_*.py      #   config/db/graph/vector/search/ops/status…
│   ├── segment_memory/      # MESS — extração por segmentação semântica
│   │   ├── service.py       #   execução no processo da memória (/segment/process_turn)
│   │   ├── segmenters.py    #   SaT (sat-3l-sm) via wtpsplit_onnx
│   │   ├── writer.py        #   funil: tamanho+hash → veto → cosine+CE → insert/update
│   │   ├── importance.py    #   modelo de veto + treino online
│   │   ├── expander.py      #   expansão de contexto no /read
│   │   └── wtpsplit_onnx/   #   SaT ONNX-only (onnxruntime + tokenizers)
│   ├── session/             # Session store durável: eventos, mensagens, usage, jobs, worktree
│   ├── instructions/        # AGENTS.md: descoberta, baseline e deltas versionados
│   ├── codemode/            # Tool execute: JS sandbox + catálogo de tools MCP
│   ├── skills/              # Catálogo de SKILL.md + carregamento sob demanda
│   ├── observability/       # Métricas em memória + render Prometheus
│   ├── tools/               # Registry unificado de tools (validação/permissões/hooks)
│   ├── transcribe/          # Pipeline de voz em C++ (integrado!) — NO HOST
│   │   ├── main.cpp         #   VAD + wake word + ASR streaming + CAM++ (:9100)
│   │   └── linux/ windows/  #   builds por plataforma
│   └── Models/              # Pesos ONNX/GGUF (gitignored; via Models.zip)
├── mcp_servers/alpha-mcp/   # alpha-mcp — tools nativas da Alpha (busca web, memória, livros, host tools, :4010)
├── mcp_servers/boardview/   # Boardview MCP (GenCAD .cad, stdio no host)
├── mcp_servers/3d_modeling/ # CadQuery MCP (CAD paramétrico + impressão 3D)
├── Manager/                 # ava-tray (Rust: axum + eframe + tray-icon, :9001) + ava-web (WebUI nativa)
│   └── src/                 #   api, chat (widget), transcript, mcp_manager…
├── resource/                # ícones, settings do SearXNG, config alpha-mcp
├── docker-compose.yml       # stack base (+ overrides .linux/.windows)
├── start.sh                 # supervisor do container (restart-on-fail por serviço)
├── install.sh / install.bat # instaladores (baixam o release, geram tokens, models)
├── scripts/                 # bench_cache, run_segmentation_bakeoff, train_segment_importance, patch/empacotamento da extensão Playwright
└── docs/                    # MEMORY, CONFIGURATION

---

## Serviços e portas

| Serviço | Onde roda | Porta | Papel |
|---|---|---|---|
| orchestrator.py | container | 9000 | API de chat (SSE) + tool loop + Conversation Hub |
| ava-tray (Manager) | host | 9001 | Controle do docker/browser/mcp_manager + chat widget |
| memory_api.py | container | 3000 | Memória (grafo/vetores/dicionários/planos) + serviço MESS |
| TTS/TTS.py | container | 3004 | Síntese e playback de fala (ZONOS3-Mini) — **opt-in** (`AVA_TTS_ENABLED=1`) |
| LLM.py | container | 4003 | Inferência (OpenRouter) — mesclado no processo do orchestrator (`AVA_MERGED_SERVICES=1`) |
| onnxManager.py | container | 2002 | E5 embeddings + rerank (API única ONNX) |
| graph_activation.py | container | — | Worker do grafo (stdio, sob demanda via `docker exec`); renderização embutida no WebUI |
| **mcp_manager (Rust)** | **host (embutido no tray)** | 9001 | Registro + execução de servidores MCP (mesmo listener da API do tray) |
| **transcript (C++)** | **host** | 9100 | `/health` + `/speaker/embed` (voz contínua, VAD/ASR/CAM++) |
| searxng | container | 8081 | Meta-busca (loopback) — on-demand (`WEB_STACK_ON_DEMAND=1`: sobe na 1ª busca, dorme após 5 min) |
| valkey | container | 6379 | Cache da busca web (loopback) — on-demand junto com o searxng |
| crawl4ai | container | 11235 | Crawl com navegador (loopback, on-demand) |
| alpha-mcp | container | 4010 | Tools nativas da Alpha (busca web, memória, livros, host tools) — loopback |
| docker-socket-proxy | container | — (rede interna) | Allowlist do socket Docker p/ alpha-mcp |
| Chrome do usuário | host | — | Aberto pelo tray em modo normal (só se já não estiver aberto) |

---

## Requisitos

- **Linux** (recomendado; `network_mode: host`, áudio via PulseAudio, GPU opcional via Vulkan `/dev/dri`) ou **Windows** (Docker Desktop + WSL2; portas publicadas em `127.9.12.22` no override).
- Docker Engine + plugin compose v2; arquitetura **x86_64**.
- ~2,5 GB livres além do Docker (pesos extraídos) e internet no primeiro boot (build da imagem).
- Áudio e GPU são **opcionais** — tudo roda em CPU (ONNX Runtime; o zonos3-server cai para CPU sem Vulkan). Otimizações de memória já embutidas (`MALLOC_ARENA_MAX`, threads limitados do ONNX): o stack rodou de ~4,5 GB para ~1,4 GB — e, com o **perfil econômico** do instalador (default), fica em **~500 MB** sem voz (LLM + grafo mesclados no processo do orchestrator, TTS/graph UI/voz desligados, web stack on-demand). Voz ligada: ~1,1 GB.
- Para voz: microfone + `arecord`/`parec`/`ffmpeg` no Linux (gravação de voz pela WebUI ainda não suportada no Windows — o pipeline C++ de voz contínua tem build para ambas as plataformas). A voz é **opt-in**: `AVA_VOICE=1` em `Modules/.env` (o tray pulando o transcript economiza ~600 MB de RAM no host; `POST /transcript/start` sobe manualmente sem reiniciar nada).

---

## Instalação

**Linux**
```bash
curl -fsSL -o /tmp/alpha-install.sh \
  https://raw.githubusercontent.com/Lumazini-Code/alpha-virtual-assistant/main/install.sh \
  && bash /tmp/alpha-install.sh
```
**Windows**
```bat
curl -fsSL -o "%TEMP%\install.bat" https://raw.githubusercontent.com/Lumazini-Code/alpha-virtual-assistant/main/install.bat -o "%TEMP%\install.ps1" https://raw.githubusercontent.com/Lumazini-Code/alpha-virtual-assistant/main/install.ps1 && call "%TEMP%\install.bat"
```

O instalador gera os tokens internos (`AVA_INTERNAL_TOKEN`, `CRAWL4AI_API_TOKEN`) em `Modules/.env` — o stack não sobe sem eles. O **provider de inferência é cadastrado na primeira execução da WebUI**: um catálogo baseado no models.dev (sem o OpenCode Zen) lista os provedores OpenAI-compatible, e a escolha grava `LLM_BASE_URL`/`LLM_API_KEY`/`AVA_LLM_PROVIDER` no `.env` antes de reiniciar o ambiente. O **modelo é escolhido na tela de chat**, no seletor sob a caixa de escrita (favoritos fixados no topo; lista agrupada por provedor no formato "Modelo - Provedor"), e é enviado por turno como override — trocar de modelo não reinicia o stack. O cadastro deprecated do OpenRouter saiu dos instaladores. No Linux o instalador cria o comando `alpha-ai` apontando para `Manager/ava-web`; no Windows, um wrapper `alpha-ai.cmd` que abre `Manager\ava-web.exe`.

**Modo teste (antes do release oficial)**: com a env var `ALPHA_RELEASE_ZIP` apontando para um zip local, o instalador pula o GitHub inteiro e instala desse zip — mesmo fluxo, mesma validação:

```bash
# Linux
export ALPHA_RELEASE_ZIP=/caminho/alpha-ai-linux.zip && ./install.sh
```
```powershell
# Windows
$env:ALPHA_RELEASE_ZIP = 'C:\caminho\alpha-ai-windows.zip'; .\install.ps1
```

---

## Uso

```bash
alpha-ai          # abre a WebUI nativa (Manager/ava-web)
```
Digite a pergunta no chat da WebUI (o ambiente sobe sozinho sob demanda) e use o botão `📁` para escolher a pasta de trabalho dos MCPs. Ou simplesmente **fale "Alpha"** — o pipeline de voz detecta a wake word, transcreve o comando e abre o chat do Manager. Configurações, servidores MCP, vozes, planos, logs do Docker e o grafo ficam no próprio WebUI.

Logs e manutenção:
```bash
cd ~/.local/opt/alpha-ai
./docker-start.sh logs -f ava    # logs do backend
./docker-start.sh down           # derruba o stack manualmente
curl -s localhost:9001/status    # tray: docker + mcp_manager + transcript
curl -s localhost:9001/browser/status   # Chrome do host
```

---

## Configuração

A referência completa de variáveis de ambiente e dos providers de inferência está em **[docs/CONFIGURATION.md](docs/CONFIGURATION.md)**.

As mais usadas:

| Variável | Onde | Default | O que faz |
|---|---|---|---|
| `LLM_BASE_URL` | `Modules/.env` | runtime: OpenRouter | Provider cadastrado na WebUI (qualquer API OpenAI-compatible) |
| `LLM_API_KEY` | `Modules/.env` | — | API key do provider (opcional em provider local) |
| `LLM_MODEL` | `Modules/.env` | `z-ai/glm-5.3-flash:floor` | Modelo fallback (a WebUI envia o modelo escolhido por chat como override) |
| `AVA_INTERNAL_TOKEN` | `Modules/.env` | — | Bearer token interno (memory/orchestrator/mcp_manager) |
| `AVA_TTS_ENABLED` | `start.sh` | `0` | Liga o serviço de TTS (zonos3-server, ~460 MB na RAM) |
| `AVA_VOICE` | tray | `0` | Liga o pipeline de voz no host (wake word + ASR, ~600 MB) |
| `AVA_MERGED_SERVICES` | orchestrator/start.sh | `1` | LLM (:4003) mesclado no processo do orchestrator |
| `AVA_CONTEXT_MODE` | orchestrator | `conversational` | Modo padrão do composer; `execution` restaura o histórico completo |
| `AVA_CODEMODE` | orchestrator | `1` | Expõe a tool `execute` e move tools MCP para o catálogo JS |
| `AVA_SUBAGENTS` | orchestrator | `1` | Liga subagentes em background (`AVA_SUBAGENT_MAX=3`) |
| `AVA_BOOKS` | memory | `1` | Liga o sistema de leitura de livros |
| `AVA_SEGMENT_MEMORY` | orchestrator | `1` | Liga o MESS (extração por segmentação semântica) |
| `AVA_MEMORY_BLOCKS` | memory | `1` | Liga blocos de memória (ponteiros para grupos de átomos) |
| `AVA_COMPACTION` | orchestrator | `1` | Liga a compactação automática (resumo + cauda verbatim) |
| `AVA_STEP_RECALL_BG` | orchestrator | `1` | Dispara o recall por step em background (coletado no step seguinte); `0` volta a coletar no mesmo step |

---

## Roadmap

- [ ] Empacotar o release automatizado (CI com build do `ava-tray` + `ava-web`)
- [ ] Gravação de voz no Windows pela WebUI (dshow exige nome de device localizado)
- [ ] Modo "agente autônomo" com visão constante (reabilitar vision.py por padrão)
- [ ] Autoupdate do `install.sh` (diff entre releases)
- [ ] Suporte a GPU via ONNX Runtime (CUDA/ROCm) além de CPU
- [ ] Monitoramento contínuo do MESS: juiz LLM sobre amostra de vetos, deriva do score e recalibração periódica com dados reais
- [ ] Expansão do corpus de segmentação PT-BR (~200 turnos) e ajuste fino do limiar com uso real

---

## Stack técnica

| Camada | Tecnologias |
|---|---|
| Orquestração | Python 3.11, FastAPI, httpx, SSE |
| IA/ML | OpenRouter (LLM), ONNX Runtime (E5, ms-marco, DINOv3, EdgeSAM, Depth Anything V2, YuNet, EdgeFace, nemotron-ASR, sherpa-onnx KWS, CAM++, SaT/wtpsplit), ZONOS3-Mini (TTS), LanceDB, SQLite |
| Voz | C++ (miniaudio, ten-vad, sherpa-onnx, GGUF streaming) — host |
| Tools | MCP (mcp_manager próprio em Rust, **embutido no tray**, com CWD por turno), Playwright MCP (extensão), SearXNG + Valkey + Crawl4AI + docker-socket-proxy |
| Code Mode | Node `vm` (JS sandbox) + catálogo de tools MCP |
| Manager / WebUI | Rust, axum, tokio, eframe/egui, tray-icon; `ava-web` com WebKitGTK/WebView2 |
| Infra | Docker Compose (base + overrides Linux/Windows) |

---

## Licença

GNU Affero General Public License v3.0 — veja [LICENSE](LICENSE).
