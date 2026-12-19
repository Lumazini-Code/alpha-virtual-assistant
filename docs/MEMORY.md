# Memória — como a AVA lembra

> Parte do [README](../README.md). Documento de referência do subsistema de memória.

A memória é o centro do projeto: não é um histórico de chat com busca por cima, e sim um sistema que **decide o que merece ser lembrado, guarda isso de forma estruturada, traz de volta na hora certa e se corrige com o uso**. Ela responde a três perguntas o tempo todo:

1. **O que vale a pena guardar?** — extração pós-turno por segmentação semântica (MESS), não despejo de tudo o que foi dito.
2. **Como isso volta quando importa?** — recall automático antes de responder, mais consulta ativa durante o trabalho.
3. **Como continua confiável?** — duplicatas, correções, conflitos, esquecimento e reforço fazem parte do ciclo.

O mesmo mecanismo vale para as **ferramentas**: a AVA também "lembra" quais tools existem, quando cada uma costuma ser útil e o que aprendeu usando cada uma.

## As camadas (e por que não é só um banco de fatos)

| Camada | O que guarda | Para que serve |
|---|---|---|
| **Histórico durável** (`Modules/session`) | Cada mensagem, tool call e resultado, na ordem | Continuidade literal da conversa, retomada exata, compactação de contexto |
| **Memória de longo prazo (LT)** | Fatos, preferências, decisões e instruções, um por ideia | O que a AVA *sabe* sobre o usuário, o ambiente e o trabalho |
| **Grafo hebbiano** | Arestas tipadas entre memórias (e entre tools) | Associação indireta: o que foi ativado junto tende a ser lembrado junto |
| **Blocos de memória** | Ponteiros para grupos coesos de átomos, com `gist`, `guide` e hierarquia | Ocupar 1 slot de recall por assunto, não 1 por fato; o detalhe fica a uma expansão de distância |
| **Episódios de curta duração (ST)** | Turnos/resumos episódicos com TTL curto | Contexto episódico no caminho CHAT legado; o fluxo principal usa o histórico durável |
| **Coleções laterais** | Dicionários (objetos, rostos, vozes), cards de pessoa, identidade da Alpha, arquivos indexados, planos | Contexto sensorial e material de referência que também é recuperável |
| **Catálogo de tools (ToolsDB)** | Cada tool MCP/skill: descrição, exemplos, queries aprendidas, dicas de uso | Escolher *quais* ferramentas carregar em cada turno, em vez de despejar todas |

O histórico é literal e não é "curado"; a memória de longo prazo é curada e vive no grafo. É essa separação que permite responder "o que eu acabei de dizer?" sem confundir com "o que eu sei sobre você?" — e vice-versa.

## Memória comum de agentes vs. memória de grafo

Quase todo agente hoje tenta lembrar de uma destas formas: um arquivo de instruções, o histórico inteiro no contexto, uma busca vetorial sobre conversas ou uma tool que o modelo precisa chamar para salvar e consultar. Os nomes e as bibliotecas mudam, mas o padrão se repete — inclusive nos assistentes de código que usam `CLAUDE.md`/`AGENTS.md` e nas bibliotecas de memória que expõem um `add`/`search` para o modelo chamar. Todas funcionam até certo ponto. O problema aparece quando a memória cresce.

| Abordagem | Como guarda | Como lembra | Onde quebra |
|---|---|---|---|
| **`AGENTS.md` / `CLAUDE.md` / regras do projeto** | Texto plano versionado, carregado inteiro | Está sempre no prompt | Orçamento fixo pago em todo turno; crescer demais faz o arquivo competir com a tarefa; fato velho e fato novo pesam igual; sem relevância, confiança, escopo ou esquecimento |
| **Contexto longo / histórico completo** | Mensagens acumuladas | Tudo vai no prompt; compacta quando estoura | Janela finita; custo e diluição de atenção; informação no meio do contexto se perde; compactar resume e destrói detalhe; não atravessa sessões |
| **RAG vetorial sobre conversas** | Chunks + embeddings | Top-k por similaridade | Parecido não é relevante; duplicatas e contradições convivem; um fato antigo pode voltar com o mesmo peso do atual; não existe associação entre fatos |
| **Memória por tool (salvar/consultar)** | Registros + busca | O modelo decide quando gravar e quando buscar | A qualidade depende da disciplina do modelo naquele turno; ele gasta contexto decidindo o que salvar; esquecer de salvar é silencioso; correção e duplicata ficam por conta dele |
| **Grafo (AVA)** | Fatos curados + arestas tipadas + escopo único | Extração automática pós-turno (MESS) + recall por similaridade e propagação + poda/reforço | Tem custo de extração e embedding; a extração pode errar; precisa de calibração; não substitui um arquivo de regras |

**O primeiro gargalo: quem gerencia a memória?** Na memória por tool, o modelo ganha um segundo trabalho: perceber que algo importa, lembrar de chamar a ferramenta no meio da tarefa, escrever bem, não duplicar, e mais tarde achar e corrigir. Isso consome exatamente o recurso que ele deveria usar para resolver o problema — a memória de trabalho. E a gravação fica dependente da disciplina do modelo naquele turno: tarefa longa, modelo distraído ou troca de modelo e o fato simplesmente não é salvo. Na AVA, a gravação não é uma decisão dentro do loop: é uma passada separada, depois da resposta, com segmentador próprio, funil próprio e limiar próprio. O modelo principal não precisa "lembrar de lembrar" — ele só conversa e executa. A extração ainda pode falhar, mas a falha é registrada, tem fallback e reaparece como aviso no turno seguinte; não é um silêncio.

**O segundo gargalo: memória de trabalho é finita.** Um `AGENTS.md` não é infinito, e o contexto do modelo também não. Um arquivo é tudo-ou-nada: 20 linhas custam pouco; 20 mil linhas não cabem, e se coubessem diluiriam a atenção e empurrariam a tarefa para fora. É por isso que "manter um arquivo atualizado" não escala como memória: cada linha ocupa janela em todo turno — mesmo com cache de prompt, ela desloca a tarefa — e não existe recall seletivo: ou o arquivo inteiro entra, ou nada entra. A memória humana não funciona assim: ela não guarda tudo, ela reconstrói o que importa no momento em que importa.

**Onde a analogia para.** Não é um cérebro: não há emoção, corpo, replay episódico real nem consciência. A extração é um segmentador e pode errar; o auto-link pode criar associação fraca; o decaimento pode apagar algo que ainda seria útil se nunca foi evocado. Por isso o sistema é conservador onde importa: evidência literal, gate por cross-encoder, correção com `update`/`conflict`, arestas estruturais que não decaem e um piso de confiança antes de apagar. A memória é tratada como um organismo que envelhece — não como um log imutável nem como uma promessa de onisciência.

**O que muda na prática.** A pergunta deixa de ser "quanto cabe no prompt?" e passa a ser "o que merece voltar agora?". O limite deixa de ser o armazenamento — que é barato e, na escala pessoal, cresce sem ocupar contexto — e passa a ser a curadoria do que merece ser gravado. O usuário pode contar detalhes de dez assuntos, mudar de ferramenta, corrigir um fato de meses atrás: o armazenamento cresce, mas o custo por turno continua limitado ao que o recall ativa. É o oposto do arquivo: guarda-se muito mais do que caberia em qualquer `AGENTS.md`, mas lembra-se por vez apenas o recorte que a situação pede. E as ferramentas seguem a mesma lógica: um catálogo grande de servidores MCP não precisa caber no contexto — só os poucos schemas relevantes entram, e o resto permanece disponível na memória de tools.

## O que vira memória: MESS — Memory Extraction by Semantic Segmentation

Depois que a resposta é entregue, o **MESS** (`Modules/segment_memory/`) analisa a dupla pergunta-resposta em background. Ele substitui o antigo extrator por LLM: em vez de pedir ao modelo que "decida" o que é memória, ele **segmenta o turno em unidades semânticas** e deixa um funil determinístico decidir o que entra. A resposta ao usuário nunca espera por isso.

**Segmentação.** O segmentador é o **SaT** (`sat-3l-sm`, classificador de fronteira de 85 idiomas) rodando em **ONNX CPU** pelo pacote embutido `Modules/segment_memory/wtpsplit_onnx/` (`onnxruntime` + `tokenizers`, sem `transformers`/`torch`), com limiar 0,1. No corpus PT-BR de 100 turnos ele marca fronteiras com F1 0,861 (0,991 em texto pontuado, 0,718 em transcrição sem pontuação) — contra 0,510 da heurística anterior. Os pesos ficam em `Modules/Models/sat-3l-sm/` e `Modules/Models/tokenizer-xlm-roberta-base/`; o runtime não acessa a rede.

**Espinha narrativa.** Cada turno ganha um átomo-pai (`source='segment:turn'`, `forgettable=0`) e os segmentos são ligados a ele por `part_of`/`contains`, encadeados por `temporal_precedence` (anterior → seguinte) e ligados ao antecedente por `context_of` quando o segmento é dêitico ("ele", "aquilo", "o arquivo"). Todas essas arestas são estruturais e não decaem.

**O funil de escrita.** Para cada segmento, nesta ordem:

1. **Tamanho + hash exato** — segmento curto ou duplicata exata é descartado na hora.
2. **Veto de importância** — um modelo de regressão logística calibrado (features de tamanho, ordinal, dêitico, antecedente, novidade, tópico, papel e idade) estima a chance de o segmento ser usado depois; abaixo do limiar, o segmento é vetado. O modelo tem `authority="veto"`: ele só bloqueia, nunca decide gravar.
3. **Cosine + cross-encoder** — a busca vetorial sugere um candidato e o cross-encoder decide: mesma informação → descarta; mesmo assunto com informação nova → `possible_update` vira `update` no nó existente; apenas parecido → fato novo.
4. **Insert/update** via `_store_long_term_text`, com proveniência completa (`insert_turn_id`, `insert_session_id`, `segment_ordinal`, `extractor_version`).

**Coorte de controle.** Uma fração amostral dos segmentos vetados entra mesmo assim (`source='segment:control'`, `AVA_SEGMENT_MEMORY_CONTROL_RATE`, default 0,10) para medir falsos negativos; todo veto fica registrado em `veto_decisions`.

**Uso real como rótulo.** Depois da resposta, o orchestrator verifica se os segmentos recuperados foram de fato usados (sobreposição lexical alta → `used`; zero → `surfaced`; faixa ambígua → juiz LLM, `AVA_SEGMENT_USAGE_JUDGE=1`) e envia ao `POST /segment/record_usage`, que alimenta `atom_usage` e as amostras de treino. O modelo de importância é re-treinado online a cada 100 amostras novas ou 24 h, grava um novo artefato `importance_v{N}.json` e a API recarrega o modelo a quente, sem reiniciar.

**Expansão na leitura.** Quando um segmento é recuperado, o `/read` anexa seus vizinhos narrativos (`context_of`, `temporal_precedence`, irmãos do turno) com `role="context"`, sem boost de confiança, dentro de um orçamento global (3 itens / 2400 chars). O átomo-pai é excluído dos resultados e do contexto.

**O que o LLM ainda faz.** Só episódio e `task_state` (`episode_only=true` no `/memories/extract`), e como backup completo se o serviço de segmentos falhar. Nenhum trecho de memória é delegado ao LLM no caminho normal.

**O que não entra.** Segmento curto, duplicata exata, duplicata semântica confirmada pelo cross-encoder e segmento vetado pelo modelo de importância. O funil é conservador por desenho: é melhor deixar passar um segmento útil na coorte de controle do que encher o grafo de ruído.

**Permanente ou temporária.** Cada memória nasce como `permanent` (identidade, preferência, decisão estrutural) ou `temporal` (versão atual, local, status). Isso muda a confiança inicial e, principalmente, se ela **decai** com o tempo. O tipo (`fact`, `preference`, `decision`, `instruction`) orienta como ela é lida depois.

**Quando a extração falha, isso não é silencioso.** Se o serviço de segmentos não responde, o orchestrator cai no extrator LLM completo (fatos + episódio + task_state) e registra a falha; o turno seguinte recebe um aviso interno de que a memória do turno anterior não foi salva — o modelo pode agir de acordo em vez de fingir que lembrou. Falha de memória é tratada como bug, não como detalhe.

Além do MESS, a memória recebe entradas por outros caminhos: o usuário pedindo explicitamente para lembrar (tools de memória do `alpha-mcp`, sempre disponíveis), importação de arquivos, dicionários sensoriais, cards de pessoa e o card de identidade da própria Alpha. Todos passam pelo mesmo pipeline de escrita.

## O que acontece no momento da gravação

A qualidade começa antes do grafo: a escrita é conservadora por desenho.

- **Duplicata exata** é recusada na hora.
- **Quase-duplicata** passa por dois estágios: a busca vetorial apenas *sugere* um candidato (o bi-encoder é bom de recall, mas grosseiro); quem **decide** é um cross-encoder, que compara o texto novo com o candidato de verdade. Se for a mesma informação → descarta. Se for o mesmo assunto com informação nova → não grava um fato solto: devolve um `possible_update` com o candidato, e o chamador reenvia a escrita como `update`, substituindo a memória certa. Se for apenas parecido → é fato novo.
- **Atualização não é "apagar e recriar"**: o nó mantém o mesmo ID e as arestas antigas; o texto e o vetor são trocados, e o conteúdo novo acrescenta associações. Quem apontava para aquela memória continua apontando.
- **Toda memória nova nasce conectada.** Uma task de auto-link busca vizinhos semânticos e só cria aresta quando o cross-encoder confirma relação. Sem isso, o grafo começaria cheio de nós ilhados esperando uma leitura futura que talvez nunca aconteça.
- **A ordem narrativa é preservada.** Fatos extraídos da mesma troca são gravados em lote e encadeados com arestas de precedência temporal (antes → depois), para que o contexto de um episódio não se perca.
- **Relações explícitas têm tipo**: `updates`, `temporal_precedence`, `contradicts`, `co_activation`, `part_of`, `contains` e `context_of`. Arestas de correção, contradição e da espinha narrativa são estruturais e não decaem.
- 
## Como o passado volta: o recall de cada turno

O recall começa **antes do primeiro token** e roda em paralelo com a descoberta de ferramentas, para não custar tempo de resposta.

1. **A pergunta é preparada.** Se o input é curto ou deítico ("faz isso", "e agora?", "continua"), ele é enriquecido com os últimos turnos — sem isso a busca semântica erra o alvo.
2. **Uma leitura só consulta fontes diferentes**: memória de longo prazo por semelhança, associações do grafo, episódios, dicionários (objeto/rosto/voz) e arquivos indexados. Consultas compostas são divididas em sub-pedidos e os resultados fundidos — "quero fazer X usando Y para conseguir Z" não deixa X ou Z afogados pelo termo mais central.
3. **O grafo entra em ação.** Os hits diretos viram sementes de um Personalized PageRank: a ativação se espalha pelas arestas e traz memórias que não casaram na busca, mas estão associadas às que casaram. Essas entradas vêm marcadas como **evidência fraca**, separadas dos fatos diretos.
4. **Ruído é cortado em camadas.** Um piso de relevância mais rígido que o normal tira o que só passou de raspão; um cross-encoder reordena os candidatos principais; uma inibição lateral (MMR) remove memórias redundantes do bloco "related"; e um orçamento de caracteres limita o total. O objetivo é lembrar o suficiente, não despejar o grafo inteiro no prompt.
5. **O bloco entra no system prompt como memória própria**, com confiança, idade e relevância por item. A instrução é explícita: usar naturalmente, sinalizar quando algo pode estar desatualizado ("pelo que eu lembro…"), verificar com uma tool quando o assunto importa e **nunca mencionar notas, scores ou o mecanismo interno** ao usuário.
6. **A voz tem um atalho.** O embedding do falante é processado fora do caminho crítico e a memória pré-buscada é consumida em O(1); o contexto de "quem está falando" entra antes do recall, com dedup contra os fatos já recuperados.

**O histórico não vem da memória de longo prazo.** A conversa literal vem do session store; a memória LT é o que foi aprendido. O contexto enviado ao modelo é montado por `Modules/session/context.py` em dois modos escolhidos pelo usuário no composer (`Conversacional` / `Execução`, alternável com clique ou `Shift+Tab`):

- **Conversacional** (padrão): últimos 6 turnos + orçamento de tokens (`AVA_ST_WINDOW_MAX_TOKENS`, 12000), episódios recuperados, fatos, blocos e task state. Tool calls de turnos anteriores saem do prompt; o episódio guarda o que foi útil delas. A janela é **ancorada com histerese** (mantém até 8 turnos e só avança a âncora quando estoura, cortando de volta para 6) para não quebrar o prefixo cacheável a cada turno.
- **Execução**: histórico durável completo, com compactação por overflow — o comportamento antigo, indicado para tarefas longas com muitas tool calls.

Quando o histórico cresce demais no modo execução, a compactação resume os turnos antigos e mantém uma cauda recente verbatim — o bloco de memória recuperada continua estável durante todo o loop.

**Cache de prompt.** O system prompt é dividido em duas saídas: um `static_prompt` (persona, base, AGENTS.md, catálogo de skills, catálogo Code Mode, resumo de compactação) que é idêntico entre turnos e steps, e um `dynamic_tail` (data, recall, task state, tool tips, planos, skills casadas, aviso de memória) que vira uma **mensagem `system` cronológica no fim do histórico**, nunca na mensagem 0. Assim o prefixo estático (system + tools) continua cacheável byte a byte. A métrica `ava_cache_break_total{reason=mid_turn|turn|ttl|model_switch}` registra cada quebra de cache, comparando o `cache_read` do passo com o `prompt` do passo anterior.

**Recall ativo durante o trabalho.** O modelo também pode consultar a memória no meio do loop com a tool nativa `memory_search`. É o mesmo pipeline, com um orçamento menor e sem injeção automática.

## Blocos de memória: um assunto, um slot

Quando um conjunto de fatos vive sendo lembrado junto — "o deploy do cliente X", um procedimento, uma pessoa — o sistema pode promovê-lo a **bloco**. O bloco é um **ponteiro**, não um resumo substituto: ele guarda um `gist` de 1–2 frases, aponta para os átomos originais e ocupa **um único item** no orçamento de recall. Os fatos continuam sendo a fonte da verdade; o bloco é a unidade que a memória de trabalho enxerga.

- **Consolidação em background.** Um job agrupa clusters densos de co-ativação e cadeias temporais, aplica um gate (mínimo de membros, peso, evocações) e pede ao LLM um nome, `gist`, `cues` e `guide`. O mesmo conjunto de membros nunca vira dois blocos: o upsert é idempotente por hash dos IDs e por sobreposição (Jaccard).
- **Recall em duas etapas.** A busca vetorial consulta os blocos junto com os átomos; um bloco que casa entra como semente do PPR e desce para os membros. O prompt recebe o bloco como uma linha; até 3 átomos entram como sub-bullets quando o orçamento permite. `memory_search(block="nome", expand=true)` devolve o bloco inteiro sob demanda.
- **Hierarquia.** Blocos irmãos com membros sobrepostos ganham um bloco-pai (`parent_block_id` + `level`). O pai não copia membros: aponta para os filhos. O recall para no nível que couber e desce só se precisar.
- **Guia do bloco (o "AGENTS.md" do bloco).** Cada bloco pode carregar um `guide`: instruções curtas de **como interagir** com aquelas memórias (o que verificar, tom, precedência, quando usar `run_plan`). É **advisory e escopado**: só entra no prompt quando o bloco é ativado, nunca sobrepõe o sistema, o AGENTS.md global/projeto ou os próprios átomos. A consolidação gera o guia; `PUT /blocks/{id}/guide` permite edição manual e um guia `manual` nunca é sobrescrito automaticamente. O histórico de versões fica em `memory_block_guide_history`.
- **Comportamento.** `kind=behavior` agrupa um plano, as tools usadas e as dicas de uso; `_recall_plans` consulta esses blocos antes de despejar a lista de planos no prompt. `kind=person|project` reaproveita cards e dicionários existentes, sem criar um sistema paralelo.
- **Decaimento e poda.** A confiança do bloco decai com o tempo; membros de um bloco vivo decaem mais devagar. Bloco abaixo do piso é podado — **os átomos permanecem** e voltam ao decaimento normal. Blocos-pai são estruturais e não são podados enquanto tiverem filhos.
- **Observabilidade.** `GET /blocks`, `GET /blocks/{id}`, `POST /blocks/consolidate` e `PUT /blocks/{id}/guide`; `/status` expõe a seção `memory_blocks`; `/metrics` inclui contadores de recall, expansão, consolidação, poda e guias.

## Episódios e tarefa atual

- **Episódio por turno.** Todo turno gera um episódio: resumo, intenção, resultado, ferramentas usadas, resultados úteis, entidades, decisões e pendências. Ele é gravado em `memory_episodes` (SQLite) + vetor LanceDB e funciona como a memória autobiográfica do turno. O ledger bruto continua guardando o texto completo; o episódio é o destilado que entra no recall.
- **Bloco de arco.** Vários episódios de uma mesma tarefa podem ser consolidados em um bloco `kind=episode`, formando o arco da conversa. O átomo (episódio) continua sendo a fonte da verdade; o bloco é o ponteiro.
- **Task state explícito.** O objeto `session_task_state` guarda `goal`, `status`, `decisions`, `open_questions`, `constraints` e entra no system prompt como `## Current task`. O extrator atualiza depois de cada turno; `GET/PUT /session/{id}/task-state` permite inspeção e edição manual.
- **Custo controlado.** O LLM grava episódio e task state na mesma chamada (`episode_only`); os fatos vêm do MESS. O modo conversacional troca o histórico completo por uma janela curta + episódios, reduzindo tokens sem perder o fio da conversa.

**Correção em voo (opt-in).** No caminho de streaming do `LLM.py`, um vigia de confiança acompanha os logprobs por frase. Se a geração fica insegura no meio de uma frase, ela é pausada, a memória é consultada com o trecho em andamento, um classificador decide se a evidência confirma, complementa ou contradiz, e a resposta é retomada já corrigida — sem que o usuário veja o bloco interno. É opt-in porque adiciona latência; ligado, evita que uma resposta longa continue teimosa depois de contrariar o que a memória já sabia.

## Manutenção: esquecer também é projeto

Memória que só cresce vira ruído. O sistema tem um ciclo de vida:

- **Decaimento por inatividade.** A confiança de uma memória esquecível cai com o tempo (meia-vida configurável, por memória ou global). Memórias marcadas como não esquecíveis — identidade, preferência estável — ficam fora do decaimento.
- **Reforço pelo uso.** Cada recall que traz uma memória aumenta sua confiança de forma saturante e atualiza o último acesso. O que é usado com frequência fica forte; o que nunca volta enfraquece. É o "use e melhore" na prática.
- **Poda.** Abaixo de um piso de confiança, a memória é removida — e as arestas que apontavam para ela também, para o grafo nunca referenciar um nó morto.
- **Arestas também esquecem.** Arestas comuns decaem e são podadas; arestas de correção/contradição e da espinha narrativa não, porque a história de uma mudança de fato importa.
- **Episódios expiram** depois de um TTL curto; os índices vetoriais são compactados periodicamente.
- **Correção preserva a história.** Não existe "última escrita ganha" cego: um `UPDATE` é uma decisão com evidência; um `CONFLICT` guarda as duas versões e marca a antiga, em vez de destruir o que havia. O usuário pode mudar de ideia sem que a memória reescreva o passado silenciosamente.
- **O grafo aprende com a leitura.** Memórias que aparecem juntas em um recall criam/reforçam arestas de co-ativação; o subgrafo percorrido pelo PPR também é reforçado. Usar a memória a reorganiza.

O resultado é uma memória que envelhece: fatos estáveis permanecem, fatos temporários somem, associações fortes ficam e ligações casuais se desfazem.

## O outro lado do carro-chefe: a memória de tools

O mesmo problema aparece nas ferramentas: dezenas de servidores MCP, cada um com dezenas de tools, não cabem no contexto nem devem ser todos carregados em toda pergunta. A AVA trata tools como memória — e aprende com o uso.

**Catálogo.** Cada tool MCP (e cada Agent Skill) vira um registro no mesmo tipo de grafo, com nome, descrição real, exemplos de acionamento e um embedding. O registro é idempotente por hash: mudou a descrição, re-indexa; não mudou, não faz nada; o vetor sumiu do índice, re-embeda (self-heal); a tool desapareceu do servidor, é podada. A descrição em inglês continua sendo a fonte da verdade; os exemplos em português existem para que pedidos como "liste os arquivos da pasta" encontrem a tool certa.

**Seleção por turno, em duas etapas.** Primeiro, uma busca semântica no catálogo (com max-pooling por tool e cota por servidor — um servidor grande não pode ocupar todos os slots) mais uma expansão pelo grafo de co-uso escolhe **quais servidores** têm a ver com o pedido. Se a confiança do topo é baixa, a rede abre em vez de arriscar uma escolha só. Ferramentas "core" e servidores always-on entram sempre. Só então, na segunda etapa, o orchestrator carrega o **schema real** apenas dos servidores escolhidos, já priorizando as tools que justificaram a escolha — o teto de contexto nunca descarta justamente a tool relevante. Skills têm um trilho próprio e não competem por slots de servidor, mas compartilham o grafo: usar uma skill e uma tool no mesmo turno cria arestas cruzadas.

**Aprendizado depois do turno.** As tools realmente usadas, na ordem, viram arestas de co-uso e de sequência; o texto do pedido vira um **exemplo aprendido** daquelas tools (com dedup e limite). Na próxima vez, uma pergunta parecida chega mais perto da ferramenta certa. É por isso que "as novidades anunciadas na última MineCon" passa a puxar a busca web depois de algumas experiências bem-sucedidas, mesmo sem nenhuma regra escrita ligando um termo ao outro.

**Dicas de uso (Tool Tips).** O próprio modelo grava notas sobre o uso real das ferramentas — "falha com payload acima de X", "chame A antes de B". Elas são **aditivas** à descrição do MCP (nunca a substituem), aparecem só para as tools carregadas naquele turno, têm limite por tool e o modelo é quem cura: para gravar uma nova, remove a mais fraca. Duplicata semântica vira atualização em vez de gastar slot. É a memória operacional da ferramenta, escrita por quem a usa.

## Na prática

- **Primeira conversa:** "prefiro respostas curtas e uso Postgres 16". O MESS segmenta o turno e grava as duas memórias; a versão tende a ser marcada como temporal e a preferência como permanente. Na conversa seguinte, o bloco de recall já traz as duas antes de o usuário repetir qualquer coisa.
- **Correção:** "na verdade troquei para o Postgres 17". O fato novo não vira uma terceira memória: a memória de versão é atualizada no mesmo nó, com o texto novo, e a associação antiga permanece.
- **Contexto:** "aquele prato que eu fiz uns dias atrás". O segmento dêitico é ligado ao antecedente por `context_of`; recuperar o segmento traz o antecedente como contexto, e o modelo monta a frase completa.
- **Ferramenta:** um pedido de planilha usa uma skill de Office; no turno seguinte, um pedido parecido é selecionado mais rápido, e uma dica prática gravada no primeiro uso evita repetir o mesmo erro no segundo.

## Onde isso vive

| Peça | Onde |
|---|---|
| API de memória | `Modules/memory/memory_api.py` (:3000): `/read`, `/write`, `/write/batch`, `/read-short-term`, `/tools/select`, `/tools/record-usage`, `/tools/tips`, `/segment/process_turn`, `/segment/record_usage`, `/segment/status` |
| Pipeline de busca e grafo | `Modules/memory/memory_search.py`, `memory_graph.py`, `memory_ops_memory.py` |
| Extração (MESS) | `Modules/segment_memory/` — `service.py` (execução no processo da memória), `segmenters.py` (SaT), `writer.py` (funil), `importance.py` (modelo de veto), `expander.py` (expansão no `/read`), `wtpsplit_onnx/` (SaT ONNX-only) |
| Episódio e task state (LLM) | `Modules/LLM.py` → `/memories/extract` (`episode_only`) |
| Recall e injeção no prompt | `orchestrator.py` → `_recall_for_turn`, `_format_recall_block`, `_tool_memory_search` |
| Histórico durável e compactação | `Modules/session/` |
| Modos de contexto (conversa × execução) | `Modules/session/context.py` |
| Task state explícito | `Modules/session/task_state.py` |
| Episódios por turno | `Modules/memory/memory_episodes.py` |
| Tools e dicas | `Modules/memory/memory_ops_tools.py`, `memory_ops_tips.py` |
| Visualização do grafo | `graph_activation.py` + WebUI do Manager |
