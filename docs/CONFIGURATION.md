# Configuração

> Parte do [README](../README.md). Todas as variáveis de ambiente e os providers de inferência.

| Variável | Onde | Default | O que faz |
|---|---|---|---|
| `OPENROUTER_API_KEY` | `Modules/.env` | — | **Deprecated**: removida no próximo salvamento do cadastro; use `LLM_API_KEY` |
| `LLM_BASE_URL` | `Modules/.env` | runtime: OpenRouter | Provider cadastrado na WebUI (qualquer API OpenAI-compatible — tabela abaixo) |
| `LLM_API_KEY` | `Modules/.env` | — | API key do provider (opcional em provider local: localhost/127.0.0.1) |
| `LLM_MODEL` | `Modules/.env` | `z-ai/glm-5.3-flash:floor` | Modelo fallback (a WebUI envia o modelo escolhido por chat como override) |
| `AVA_LLM_PROVIDER` | `Modules/.env` | — | ID do provedor escolhido no catálogo (exibição na WebUI) |
| `AVA_INTERNAL_TOKEN` | `Modules/.env` | — | Bearer token interno (memory/orchestrator/mcp_manager) |
| `CRAWL4AI_API_TOKEN` | `Modules/.env` | — | Token do crawl4ai (falha de boot se ausente) |
| `AVA_TTS_ENABLED` | `start.sh` | `0` | Liga o serviço de TTS (zonos3-server, ~460 MB na RAM). Desligado = fala não sintetiza |
| `AVA_VOICE` | tray | `0` | Liga o pipeline de voz no host (wake word + ASR, ~600 MB). Desligado = transcript não sobe no auto-init; `POST /transcript/start` sobe à mão |
| `AVA_MERGED_SERVICES` | orchestrator/start.sh | `1` | LLM (:4003) mesclado no processo do orchestrator (um interpreter Python). `0` volta ao modo standalone |
| `AVA_SESSION_STORE` | LLM.py (CHAT) | `1` | Fallback do modo CHAT; o orchestrator usa o session store sempre |
| `AVA_SESSION_DB_PATH` | orchestrator | `Modules/session/db/ava_sessions.db` | Caminho do SQLite de sessões/mensagens |
| `AVA_HISTORY_MAX_CHARS` | orchestrator | `0` | Teto opcional do histórico injetado; `0` deixa a compactação controlar o tamanho |
| `AVA_CONTEXT_BUDGET` | orchestrator | `1` | Medição ancorada no `usage` do provider para a compactação; `0` reestimula o prefixo inteiro por caracteres |
| `AVA_CONTEXT_RESERVE` | orchestrator | `0.15` | Folga da janela do modelo antes de compactar (aceita `20%` ou tokens); piso de 16k |
| `AVA_MODEL_CONTEXT_TOKENS` | orchestrator | — | Override manual da janela de contexto; ignorado quando vazio (usa `model_limits.json` do models.dev) |
| `AVA_MODEL_INPUT_TOKENS` | orchestrator | — | Override manual do limite de input; combinado com a janela por `min(input, context)` |
| `AVA_CONTEXT_MODE` | orchestrator | `conversational` | Modo padrão do composer; `execution` restaura o histórico completo |
| `AVA_ST_WINDOW_TURNS` | orchestrator | `6` | Turnos verbatim na janela conversacional (com histerese de +2) |
| `AVA_ST_WINDOW_MAX_TOKENS` | orchestrator | `12000` | Orçamento de tokens da janela conversacional |
| `AVA_ST_KEEP_PRIOR_TOOLS` | orchestrator | `0` | `1` mantém tool calls de turnos anteriores na janela |
| `AVA_CACHE_BREAK_TTL_SECONDS` | orchestrator | `120` | Janela de TTL usada para classificar uma quebra de cache como `ttl` |
| `AVA_EPISODES` | memory | `1` | Liga a gravação/recuperação de episódios por turno |
| `EPISODE_TOP_K` | memory | `4` | Episódios recuperados por recall |
| `EPISODE_MIN_SCORE` | memory | `0.35` | Piso de similaridade para um episódio entrar no recall |
| `EPISODE_MAX_CHARS` | memory | `1200` | Teto do texto do episódio |
| `AVA_TASK_STATE` | orchestrator | `1` | Liga o objeto explícito de tarefa atual |
| `AVA_MEMORY_BLOCKS` | memory | `1` | Liga blocos de memória (ponteiros para grupos de átomos); `0` desliga sem apagar dados |
| `AVA_BOOKS` | memory | `1` | Liga o sistema de leitura de livros; `0` desliga |
| `AVA_SEGMENT_MEMORY` | orchestrator | `1` | Liga o MESS (extração por segmentação semântica); `0` volta ao extrator LLM |
| `AVA_SEGMENT_MEMORY_STAGE` | orchestrator/memory | `4` | Estágio do MESS: 4 = produção (segmentos aprovados entram no grafo real) |
| `AVA_SEGMENT_MEMORY_CONTROL_RATE` | memory | `0.10` | Fração amostral de segmentos vetados que entram como coorte de controle |
| `AVA_SEGMENT_EXTRACT_TIMEOUT` | orchestrator | `300` | Timeout (s) da chamada `POST /segment/process_turn` |
| `AVA_SEGMENT_USAGE_JUDGE` | orchestrator | `1` | Liga o juiz LLM na faixa ambígua da verificação de uso dos segmentos |
| `AVA_SEGMENT_USAGE_JUDGE_MODEL` | orchestrator | — | Modelo do juiz de uso (vazio = modelo padrão) |
| `AVA_SEGMENT_MEMORY_MODEL_DIR` | memory | `Modules/segment_memory/models` | Onde ficam os artefatos `importance_v{N}.json` |
| `AVA_IMPORTANCE_RETRAIN_EVERY_SAMPLES` | memory | `100` | Amostras novas para re-treinar o modelo de importância online |
| `AVA_IMPORTANCE_RETRAIN_EVERY_HOURS` | memory | `24` | Intervalo (h) do re-treino online do modelo de importância |
| `AVA_SAT_MODEL_DIR` | segment_memory | `Modules/Models/sat-3l-sm` | Pasta do modelo SaT (ONNX + config) |
| `AVA_SAT_TOKENIZER_DIR` | segment_memory | `Modules/Models/tokenizer-xlm-roberta-base` | Pasta do `tokenizer.json` do SaT |
| `AVA_SAT_ALLOW_DOWNLOAD` | segment_memory | `0` | `1` permite baixar pesos do SaT do HuggingFace (só desenvolvimento) |
| `BLOCK_MIN_MEMBERS` | memory | `3` | Mínimo de átomos para consolidar um bloco |
| `BLOCK_MIN_DENSITY` | memory | `0.5` | Densidade mínima de co-ativação do cluster |
| `BLOCK_MIN_AVG_WEIGHT` | memory | `0.25` | Peso médio mínimo das arestas internas |
| `BLOCK_MIN_EVOCATIONS` | memory | `2` | Uso mínimo do cluster antes de consolidar |
| `BLOCK_TOP_K` | memory | `4` | Blocos semeáveis por leitura |
| `BLOCK_MIN_SCORE` | memory | `0.78` | Piso de similaridade para semear um bloco |
| `BLOCK_EXPAND_MAX_MEMBERS` | memory | `3` | Membros desdobrados por bloco no recall |
| `BLOCK_EXPAND_MAX_CHARS` | memory | `1200` | Orçamento de desdobramento por bloco |
| `BLOCK_MEMBER_DECAY_FACTOR` | memory | `0.5` | Fator de desaceleração do decaimento de membros de bloco |
| `BLOCK_PRUNE_THRESHOLD` | memory | `0.15` | Confiança abaixo da qual o bloco é podado |
| `BLOCK_CONSOLIDATE_INTERVAL_S` | memory | `900` | Intervalo do job de consolidação |
| `BLOCK_PARENT_MIN_CHILDREN` | memory | `3` | Filhos necessários para formar um bloco-pai |
| `BLOCK_PARENT_OVERLAP` | memory | `0.3` | Sobreposição (Jaccard) para agrupar irmãos sob um pai |
| `BLOCK_GUIDE_MAX_CHARS` | memory | `1200` | Tamanho máximo do guia do bloco |
| `BLOCK_GUIDE_MAX_BULLETS` | memory | `6` | Máximo de bullets no guia |
| `BLOCK_GUIDE_INJECT_MIN_LEVEL` | memory | `2` | Nível a partir do qual o guia entra no prompt |
| `AVA_COMPACTION` | orchestrator | `1` | Liga a compactação automática (resumo + cauda verbatim) |
| `AVA_COMPACTION_CONTEXT_TOKENS` | orchestrator | `128000` | Janela assumida para o gatilho de compactação |
| `AVA_COMPACTION_BUFFER` | orchestrator | `0.15` | Fração da janela mantida livre antes de compactar |
| `AVA_COMPACTION_KEEP_TOKENS` | orchestrator | `15000` | Tokens recentes mantidos verbatim |
| `AVA_COMPACTION_PRECOMPUTE` | orchestrator | `1` | Escreve o resumo em background com 60k tokens de folga e o troca na compactação; `0` volta ao resumo síncrono |
| `AVA_COMPACTION_TRANSCRIPT_LEVELS` | orchestrator | `1` | Degrada o transcript do resumo em 5 níveis (integral → cortado → sem outputs → só usuário → omitido) e degrada (não remove) as tool calls antigas no modo conversacional; `0` volta ao transcript legado (recorta só o início) |
| `AVA_CONTEXT_SHRINK_STEPS` | orchestrator | `1` | Após overflow de tokens, encolhe o histórico em degraus (0.85, 0.7, 0.5, 0.35 da 1ª rejeição); payload em bytes (413) reenvia sem imagens sem consumir degrau; `0` mantém só a compactação única |
| `AVA_INSTRUCTIONS` | orchestrator | `1` | Liga a descoberta/injeção de AGENTS.md e instruções configuradas |
| `AVA_INSTRUCTIONS_DIRS` | orchestrator | repo + CWD | Diretórios onde procurar AGENTS.md (separados por `:` ou vírgula) |
| `AVA_INSTRUCTION_FILES` | orchestrator | — | Arquivos/globs extras de instruções |
| `AVA_GLOBAL_AGENTS_MD` | orchestrator/tray | `~/.config/alpha-ai/AGENTS.md` (Linux/macOS) ou `%APPDATA%\alpha-ai\AGENTS.md` (Windows) | Arquivo global de instruções |
| `AVA_TOOL_REGISTRY` | orchestrator | `1` | Registry unificado de tools (validação, permissões, hooks) |
| `AVA_TOOL_ALLOW` / `AVA_TOOL_DENY` | orchestrator | — | Padrões glob de allow/deny de tools (ex.: `browser__*`) |
| `AVA_ALWAYS_ON_MCP_SERVERS` | orchestrator | `alpha-mcp` | Servidores MCP sempre carregados e nunca descartados pelo teto de tools |
| `AVA_GRAPH_PREWARM` | tray | `1` | Pré-aquece o worker do grafo no boot (snapshot em cache ao abrir a aba Grafo); `0` desliga |
| `AVA_MCP_STARTUP_SYNC` | tray | `1` | Re-sincroniza as tools dos servidores MCP no boot quando a memory_api já está online (necessário após reset/recriação do ToolsDB); `0` desliga |
| `AVA_CODEMODE` | orchestrator | `1` | Expõe a tool `execute` e move tools MCP para o catálogo JS |
| `AVA_CODEMODE_MAX_TOOL_CALLS` | orchestrator | `0` | Máximo de chamadas de tool dentro de um `execute`; `0` = sem limite |
| `AVA_CODEMODE_MAX_OUTPUT_CHARS` | orchestrator | `200000` | Teto de saída de uma execução Code Mode |
| `AVA_EXECUTE_MAX_STEPS` | orchestrator | `0` | Teto opcional de passos do loop ReAct; `0` = sem limite (o turno termina quando o modelo responde sem tools) |
| `AVA_ANTI_LOOP` | orchestrator | `1` | Guarda-corpo anti-loop estrito: só atua quando tools + argumentos + resultados são idênticos; `0` desliga (não impõe teto de passos) |
| `AVA_ANTI_LOOP_NUDGE_AT` | orchestrator | `3` | Passos idênticos seguidos para injetar um aviso pedindo resposta ou abordagem diferente |
| `AVA_ANTI_LOOP_HARD_LIMIT` | orchestrator | `5` | Passos idênticos seguidos para encerrar com `_force_finish`; polling com saída que muda não conta |
| `AVA_ANTI_LOOP_SILENT_AT` | orchestrator | `12` | Passos seguidos só com tool calls, sem texto nem raciocínio, para pedir uma nota de progresso (não encerra) |
| `AVA_SKILL_CATALOG` | orchestrator | `1` | Injeta o catálogo completo de skills e usa a tool `skill` |
| `AVA_SKILL_ALLOW` / `AVA_SKILL_DENY` | orchestrator | — | Filtro glob de skills no catálogo e no carregamento |
| `AVA_SKILLS_DIRS` | orchestrator | projeto + skills-created + global | Diretórios de Agent Skills (ordem = prioridade; substitui a lista inteira) |
| `AVA_ALWAYS_ON_AGENT_SKILLS` | orchestrator | — | Skills "core" que entram em toda seleção |
| `AVA_SKILLS_TOP_K` | orchestrator | `3` | Skills casadas por turno no trilho semântico |
| `AVA_IMAGE_BUDGET_TRIGGER_BYTES` | orchestrator | `26214400` (25 MiB) | Gatilho para remover as imagens mais antigas do request |
| `AVA_IMAGE_BUDGET_TARGET_BYTES` | orchestrator | `15728640` (15 MiB) | Alvo após o corte de imagens |
| `AVA_SESSION_RUNNER` | orchestrator | `1` | Recarrega histórico do store por step e trata `finish_reason=length` |
| `AVA_SUBAGENTS` | orchestrator | `1` | Liga a tool `subagent` e jobs em background |
| `AVA_SUBAGENT_MAX` | orchestrator | `3` | Máximo de subagentes simultâneos por sessão pai |
| `AVA_SHELL_BACKGROUND` | orchestrator | `1` | Liga o shell em background (`host_shell(background=true)`) e a notificação de término |
| `EDGE_INITIAL_WEIGHT` | memory | `0.35` | Peso inicial de aresta nova de co-ativação (visível no grafo) |
| `MAX_NEIGHBOR_DEGREE` | memory | `48` | Teto de grau de co-ativação para auto-link/backfill e ligações do `/read` |
| `HEBBIAN_LINK_PER_NODE` | memory | `2` | Vizinhos ligados por id por leitura (kNN leve, anti-hub) |
| `AUTO_LINK_TOP_K` / `AUTO_LINK_MAX_EDGES` / `AUTO_LINK_MIN_CROSS` | memory | `8` / `3` / `0.25` | Candidatos, arestas por escrita e gate cross-encoder do auto-link |
| `AVA_RESUME_MAX_ATTEMPTS` | orchestrator | `2` | Tentativas de retomar um turno adiado (ex.: shell job em background) |
| `AVA_MAX_CONCURRENT_TURNS` | orchestrator | `8` | Teto de turnos concorrentes no processo (`0` desliga o limite) |
| `AVA_MCP_MAX_SESSIONS` | tray/mcp_manager | `16` | Teto de sessões MCP vivas (chave servidor + cwd); a mais antiga é derrubada |
| `AVA_MCP_EXCLUSIVE_SERVERS` | tray/mcp_manager | `playwright,playwright-mcp` | Servidores cujas chamadas são serializadas (automação de browser) |
| `ONNX_EMBED_HI_WORKERS` / `ONNX_RERANK_HI_WORKERS` | onnxManager | `1` / `1` | Workers dedicados ao recall interativo (não competem com indexação em background) |
| `WEB_STACK_ON_DEMAND` | alpha-mcp | `1` | searxng + valkey sobem na 1ª `web_search` e dormem após 5 min sem busca (`WEB_STACK_IDLE_STOP_S`) |
| `CRAWL4AI_ON_DEMAND` | alpha-mcp | `1` | crawl4ai sobe na 1ª busca que precisa de navegador e para após `CRAWL4AI_IDLE_STOP_S` (600 s) |
| `AVA_CHROME_PATH` | tray | autodetect | Caminho do Chrome (aberto pelo tray em modo normal) |
| `PLAYWRIGHT_MCP_EXTENSION_TOKEN` | `Modules/.env` | — | Token da extensão "Playwright MCP Bridge" (injetado no @playwright/mcp; conexão sem aprovação manual) |
| `AVA_PLAYWRIGHT_PATCHED_EXTENSION` | `install.sh` | `1` | Linux: empacota/instala a extensão Playwright patcheada (aba ativa, sem tab group) como external CRX. `0` usa a extensão da Chrome Web Store |
| `AVA_CDP_SERVERS` | orchestrator | `playwright` | Servidores MCP que usam o Chrome do host |
| `MCP_MANAGER_URL` | orchestrator | `localhost:9001` | Onde o mcp_manager está (embutido no tray) |
| `TRANSCRIBE_HTTP_URL` | orchestrator | `localhost:9100` | Mini HTTP do transcript (host) p/ `/speaker/embed` |
| `VISION_OBJECTS_ENABLED` | orchestrator | `0` | Liga o fluxo vision_objects (sobe vision.py à parte) |
| `MCP_CALL_TIMEOUT` | orchestrator | 180 s | Teto de execução de tools MCP sem override |
| `AVA_ORCHESTRATOR_URL` | Manager | `:9000` | Endpoint do orchestrator usado pelo chat widget |
| `ONNX_PROVIDERS` | compose | `CPUExecutionProvider` | Provedores do ONNX Runtime |

**CWD dos MCPs stdio**: não é variável de ambiente — é escolhido pela WebUI (`📁`) e persistido em `cache/webui_cwd.json`. Sem seleção, o padrão é a pasta base do usuário (`HOME`/`USERPROFILE`). O mcp_manager mantém uma sessão por par **(servidor, cwd)**: chats em pastas diferentes coexistem sem derrubar um ao outro, limitados por `AVA_MCP_MAX_SESSIONS` (LRU). Servidores `http` compartilham uma sessão por nome. O tray expõe `GET/PUT/DELETE /fs/cwd` (loopback-only) para ler/gravar esse estado.

## Providers de inferência (OpenAI-compatible)

Todos os endpoints que requisitam LLM diretamente (`/chat`, `/chat/stream`,
`/chat/tools`, `/memories/extract` + episódio/task state e classificador do
confidence-watch) falam com **um provider ativo por vez**, escolhido no
cadastro da WebUI e persistido em `Modules/.env` — trocar de provider =
Configurações → *Provedor de IA* (ou a tela de primeira execução), que salva a
env e reinicia o ambiente (sem rebuild, sem código). O catálogo
(`Manager/assets/providers.json`) é gerado do models.dev por
`scripts/build_provider_catalog.py` e só lista endpoints `chat-completions`.
O **modelo** é independente do provider: a WebUI mantém um seletor por chat
(barra sob a caixa de escrita, com favoritos e agrupamento por provedor) e
envia `model` em cada `/execute`; `Modules/LLM.py` aceita esse override sem
alterar `LLM_MODEL`. Qualquer API que implemente `POST /v1/chat/completions`
também serve via "Outro provedor OpenAI-compatible":

| Provider | `LLM_BASE_URL` | `LLM_API_KEY` | Exemplo de `LLM_MODEL` |
|---|---|---|---|
| OpenRouter | `https://openrouter.ai/api/v1` | obrigatória | `z-ai/glm-5.3-flash:floor` |
| Ollama | `http://localhost:11434/v1` | não precisa | `llama3.1:8b-instruct` |
| vLLM | `http://localhost:8000/v1` | opcional | nome do modelo servido |
| llama.cpp server | `http://localhost:8080/v1` | não precisa | nome do modelo servido |
| LM Studio | `http://localhost:1234/v1` | não precisa | nome do modelo servido |
| Groq | `https://api.groq.com/openai/v1` | obrigatória | `llama-3.3-70b-versatile` |
| DeepSeek | `https://api.deepseek.com/v1` | obrigatória | `deepseek-chat` |
| Together | `https://api.together.xyz/v1` | obrigatória | `meta-llama/Llama-3-70b-chat-hf` |

- **Capability gating**: campos que o backend não aceita (`logprobs`,
  `reasoning`, `response_format`, bloco `provider`) recebem 400 → strip
  automático + reenvio, e ficam omitidos nos requests seguintes (aviso único
  no log). O confidence-watch se desliga sozinho em backend sem logprobs.
- **Modelos extras**: `MEMORY_EXTRACTOR_MODEL`/`MEMORY_EXTRACTOR_FALLBACK_MODEL`
  já são env; em provider ≠ OpenRouter o default do extrator vira o próprio
  `LLM_MODEL`.
- **Key opcional**: provider local não exige key (o cadastro da WebUI pergunta
  a base URL primeiro e só cobra a key se o provider não for local; `/health`
  reporta `llm_key: "not-required"`). `LLM_PROVIDER_LOCAL=1` marca como local
  qualquer outra url (ex.: servidor de inferência na LAN — a WebUI oferece a
  opção quando a key é deixada em branco).
