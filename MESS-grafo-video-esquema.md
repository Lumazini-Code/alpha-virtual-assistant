# Vídeo explicativo — MESS e a memória em grafo

> Esquema de desenvolvimento para um vídeo curto que acompanha o release (o
> `alpha-promo` continua sendo o teaser de 7 s; este é o "como funciona").
> Pasta atual: raiz do repositório.

## 0. Autoria (dizer no vídeo)

O vídeo foi **feito pela própria Alpha**, usando o mesmo sistema que ele explica
(MESS + memória em grafo). Isso entra como fala de fechamento e como crédito na
tela final: "Este vídeo fui eu que fiz, com o mesmo sistema que ele explica."

## 1. Ideia em uma frase

**"Toda conversa tem cem coisas. Só três merecem ser lembradas — e é o MESS que
decide quais."**

O vídeo não vende o produto (isso o teaser já faz). Ele explica, em linguagem
de conversa, o que acontece **depois** que a resposta aparece na tela: como a
Alpha corta o turno em ideias, filtra o que entra, guarda em fichas ligadas por
linhas e traz de volta só o que importa na hora certa.

## 2. Público e tom

- **Público:** quem já viu o teaser e quer entender o diferencial (memória
  curada, não histórico de chat). Não precisa saber o que é vetor, ONNX ou
  cross-encoder.
- **Tom:** leve, direto, com uma analogia por conceito. Nada de jargão sem
  tradução; quando um termo técnico aparece (MESS, grafo), ele vem depois da
  analogia, como legenda.
- **Narração:** primeira pessoa da Alpha ("eu guardo…", "eu não guardo tudo…"),
  frases curtas. Opcional: voz sintetizada pelo ZONOS3 (pt-BR) ou só texto +
  trilha.

## 3. Formato e duração

| Item | Proposta |
|---|---|
| Resolução | **1920×1080** (YouTube, README, GitHub Release) — o teaser é vertical; este é para assistir sentado |
| FPS | 30 |
| Duração | **~75 s** (6 cenas) |
| Estilo | o mesmo do `alpha-promo`: preto e branco, fonte Outfit, ícone da Alpha, formas geométricas simples |
| Áudio | trilha leve + 3–4 "swooshes" nos cortes (os mesmos arquivos do `alpha-promo`); narração opcional |

Alternativa vertical (1080×1920, ~55 s) para Reels: mesmas cenas, cortando a
cena 2 (o problema) para 4 s.

## 4. As analogias (o coração do vídeo)

| Conceito real | Analogia no vídeo | Por que funciona |
|---|---|---|
| Turno de conversa | Um **recibo comprido** de papel | Todo mundo já viu um recibo; dá para cortar em tiras |
| Segmentação semântica (SaT) | **Cortar o recibo em tiras**, uma ideia por tira | Mostra que a unidade é a ideia, não a frase nem o parágrafo |
| Filtro de tamanho | Tiras curtas ("oi", "valeu") vão para o lixo | Regra simples e visível |
| Veto de importância | Um **porteiro** que só sabe dizer "não" | Explica que o modelo só bloqueia, nunca decide gravar |
| Cross-encoder | **Confronto lado a lado**: a tira nova contra a ficha antiga | "É a mesma coisa? Então rasga. É o mesmo assunto com novidade? Então corrige a ficha. Só parece? Então é ficha nova." |
| Memória de longo prazo | **Fichas** de papel (uma ideia por ficha) | Unidade visível, fácil de animar |
| Grafo hebbiano | **Linhas entre fichas**: o que é lembrado junto fica ligado junto | É a frase que o público leva embora |
| Blocos de memória | Uma **pasta** com um post-it na capa | Um slot de recall por assunto, não um por fato |
| Decaimento | Ficha que **enferruja** se nunca é usada — mas tem um piso, não some | Honesto: a memória envelhece, mas não é apagada por descuido |
| Recall | O **bibliotecário** que traz 3 fichas, não a biblioteca inteira | "Não é o que cabe no prompt, é o que merece voltar agora" |
| Expansão na leitura | O bibliotecário traz também as **fichas vizinhas** | Explica o contexto sem confundir com a memória principal |

## 5. Estrutura cena a cena

| # | Tempo | Cena | Narração (resumo) | Visual |
|---|---|---|---|---|
| 1 | 0–6 s | **Gancho** | "Toda conversa tem cem coisas. Só três merecem ser lembradas." | Muitas tiras de papel caindo; três acendem em preto e o resto apaga |
| 2 | 6–16 s | **O problema** | "Guardar tudo não é lembrar. Um caderno gigante não cabe na cabeça — e o que cabe, atrapalha." | Um caderno aberto enchendo a tela até estourar; a janela de contexto como uma moldura que transborda |
| 3 | 16–36 s | **O MESS** | "Depois que eu respondo, eu volto ao recibo da conversa. Corto em tiras, uma ideia por tira. Tira curta, fora. O porteiro só diz não. A tira que passa é confrontada com as fichas que já tenho: mesma coisa? rasga. Mesmo assunto, novidade? corrige. Parecida? ficha nova." | Recibo → tesoura → tiras → funil com 3 portas (curta / porteiro / confronto) → ficha com carimbo "origem: turno 42" |
| 4 | 36–54 s | **O grafo** | "Cada ficha ganha linhas para as fichas que foram lembradas junto. O que é lembrado junto, fica ligado junto. Umas linhas são de tempo, outras de assunto, outras de pasta. E a ficha que ninguém usa enferruja — devagar, e nunca até sumir." | Fichas surgindo e linhas sendo desenhadas entre elas; um nó central acende e os vizinhos acendem em onda; uma ficha fica cinza e volta ao normal quando é tocada |
| 5 | 54–68 s | **O recall** | "Antes de responder, eu não leio a biblioteca inteira. O bibliotecário traz três fichas — e as vizinhas delas. É isso que volta na hora certa." | Biblioteca de fichas ao fundo; três fichas deslizam para a frente; linhas finas trazem as vizinhas |
| 6 | 68–75 s | **Fechamento** | "Alpha AI. Memória que cuida de si." | Lockup do teaser (ícone + "Alpha AI" + "v6.0") sobre branco; CTA "Baixe agora" |

## 6. Roteiro completo (narração)

**Cena 1 — Gancho**
> Toda conversa tem cem coisas.
> Só três merecem ser lembradas.
> Eu guardo as três.

**Cena 2 — O problema**
> Guardar tudo não é lembrar.
> Um caderno gigante não cabe na cabeça — e o que cabe, atrapalha.
> Memória de verdade não é um arquivo: é uma escolha.

**Cena 3 — O MESS**
> Depois que eu respondo, eu volto ao recibo da conversa.
> Corto em tiras: uma ideia por tira.
> Tira curta, fora. O porteiro só diz não.
> A tira que passa é confrontada com as fichas que já tenho.
> Mesma coisa? Rasga. Mesmo assunto, novidade? Corrige. Parecida? Ficha nova.
> O que fica, fica com origem: de qual conversa, de qual turno.

**Cena 4 — O grafo**
> Cada ficha ganha linhas para as fichas que foram lembradas junto.
> O que é lembrado junto, fica ligado junto.
> Umas linhas são de tempo, outras de assunto, outras de pasta.
> E a ficha que ninguém usa enferruja — devagar, e nunca até sumir.

**Cena 5 — O recall**
> Antes de responder, eu não leio a biblioteca inteira.
> O bibliotecário traz três fichas — e as vizinhas delas.
> É isso que volta na hora certa.

**Cena 6 — Fechamento**
> Alpha AI. Memória que cuida de si.

## 7. Exemplo concreto que atravessa o vídeo

Uma única fala do usuário, usada nas cenas 3 e 4 para o público ver o funil
trabalhando de verdade:

> "Oi! Meu nome é Felipe. Moro em São Paulo. Prefiro respostas curtas. Ah, e
> mudei de editor: agora uso o Neovim."

| Tira | O que acontece | Por quê |
|---|---|---|
| "Oi!" | **fora** | curta demais |
| "Meu nome é Felipe" | **ficha nova** (permanente) | identidade |
| "Moro em São Paulo" | **ficha nova** (temporal) | muda com o tempo, decai |
| "Prefiro respostas curtas" | **ficha nova** (preferência) | instrução estável |
| "mudei de editor: agora uso o Neovim" | **corrige** a ficha "usa VS Code" | mesmo assunto, informação nova |
| "obrigado, valeu" | **porteiro veta** | não é fato sobre ninguém |

Na cena 4, as fichas de Felipe, São Paulo, respostas curtas e Neovim aparecem
ligadas — e a ficha "usa VS Code" some (foi corrigida).

## 8. Ilustrações simples (tudo em SVG/CSS, sem banco de imagens)

- **Recibo:** retângulo branco com linhas cinza; tesoura desenhada com dois
  triângulos.
- **Tiras:** retângulos de 2–3 alturas, com uma linha de texto falsa (barras
  cinza) — nunca texto real pequeno demais para ler.
- **Funil:** três portas em sequência, cada uma com um ícone: régua (curta),
  mão aberta (porteiro), duas fichas lado a lado (confronto).
- **Ficha:** retângulo com cantos arredondados, uma barra de título e duas de
  corpo; carimbo "origem" no canto.
- **Linhas do grafo:** curvas finas; cor por tipo (tempo = cinza, assunto =
  preto, pasta = tracejado).
- **Bibliotecário:** só a silhueta de uma mão empurrando três fichas — evita
  personagem e mantém o estilo geométrico.
- **Paleta:** preto `#000`, branco `#fff`, um cinza `#9a9a9a` para o que
  "enferruja". Sem cor de destaque: o contraste é a própria hierarquia.

## 9. Produção (HyperFrames)

- Projeto novo ao lado do teaser: `alpha-promo-explicativo/` (ou uma
  composição `compositions/mess.html` dentro do `alpha-promo`, se preferir um
  projeto só). Reaproveitar `assets/alpha-icon.svg`, a fonte Outfit e os
  arquivos de swoosh.
- 1920×1080, 30 fps, `data-duration="75"`; uma timeline pausada registrada em
  `window.__timelines["mess"]`; cada cena com `class="clip"`, `data-start` e
  `data-duration`.
- Sem `Date.now()`/`Math.random()`; animações determinísticas (GSAP).
- Fluxo: `npx hyperframes lint` → `npx hyperframes check --json` → `npx
  hyperframes snapshot --at …` para revisar os quadros-chave → `npx hyperframes
  render --quality delivery`.
- Se houver narração: gerar com o ZONOS3 (pt-BR) e embutir como `<audio>`
  separado, com `data-has-audio` no vídeo; a trilha entra por baixo.

## 10. O que NÃO dizer (precisão técnica)

- O porteiro (modelo de importância) **só veta** — nunca decide gravar. Não
  dizer "a IA decide o que é importante".
- O decaimento tem **piso**: nada é apagado por falta de uso.
- O MESS roda **em background**, depois da resposta; o usuário nunca espera.
- A segmentação é feita pelo **SaT** (sat-3l-sm, ONNX CPU, limiar 0,1); o
  número que pode aparecer em legenda é F1 0,861 no corpus PT-BR.
- Uma fração dos vetos (10%) entra mesmo assim como **coorte de controle** —
  é assim que o sistema mede se vetou algo útil. Pode virar um detalhe fofo na
  cena 3 ("de vez em quando eu deixo uma tira passar só para conferir se o
  porteiro está certo").
- O grafo não é "um cérebro": é um mapa de associações com regras explícitas.

## 11. Status — demo entregue (2026-12-19)

Projeto: `alpha-mess/` (HyperFrames, `hyperframes@0.8.205`).

| Arquivo | Formato | Duração |
|---|---|---|
| `alpha-mess/index.html` | 1920×1080 (16:9) | 30,5 s |
| `alpha-mess/compositions/reels.html` | 1080×1920 (9:16) | 30,5 s |
| `alpha-mess/renders/demo-16x9.mp4` | render 16:9 | 30,5 s |
| `alpha-mess/renders/demo-reels.mp4` | render 9:16 | 30,5 s |

- **Narração**: voz "Alpha" do ZONOS3 (`clone_d9e8fb7369ad`), 4 falas em
  `alpha-mess/assets/vo1..vo4.wav` (4,9 / 9,1 / 7,6 / 5,2 s), geradas via
  `POST :3004/synthesize` com `lang=pt_br`.
- **Cenas da demo (v2, 38,5 s)**: 1 gancho (0–5,8 s) · 2 MESS/recibo
  (5,8–15,8) · 3 grafo simplificado (15,8–23,8) · 3b **a rede real**
  (23,8–32) · 4 lockup v6.0 + crédito de autoria (32–38,5).
- **Cena 3b — a rede real**: snapshot do worker `graph_activation.py` (1.602
  nós, 13.626 arestas), com o nó de livro colapsado fora e o filtro padrão da
  WebUI (sem `part_of`, sem arestas fracas < 0,2) → 1.601 nós e 6.540 arestas
  visíveis. Imagem gerada por layout de forças em Python
  (`alpha-mess/assets/rede-real-wide.png` e `rede-real-tall.png`), preto no
  branco, sem rótulos. Narração: "E não é só no desenho. Essa é a minha
  memória de verdade, agora: mil e seiscentos nós, treze mil ligações."
  (`assets/vo3b.wav`, 7,87 s). Legenda na tela: "A rede real · 1.601 nós ·
  6.540 ligações visíveis — de 13.555 no total · retrato de 19/12/2026".
- **Swooshes** nos cortes (5,8 / 15,8 / 24 s), volume 0,35.
- `check --json` limpo (0 erros; só warnings de estrutura).
- A versão vertical vive em `compositions/` porque dois roots na raiz do
  projeto disparam `multiple_root_compositions` no lint.

## 12. Versão completa entregue (2026-12-19, 86,5 s)

| Arquivo | Formato | Duração |
|---|---|---|
| `alpha-mess/index.html` | 1920×1080 (16:9) | 86,5 s |
| `alpha-mess/compositions/reels.html` | 1080×1920 (9:16) | 86,5 s |
| `alpha-mess/renders/completo-16x9.mp4` | render 16:9 | 86,5 s |
| `alpha-mess/renders/completo-reels.mp4` | render 9:16 | 86,5 s |

- **Cenas**: 1 gancho (0–6,5) · 2 o problema (6,5–17,5) · 3 o MESS
  (17,5–43,5) · 4 o grafo (43,5–60) · 4b a rede real (60–68,5) · 5 o recall
  (68,5–78,5) · 6 fechamento (78,5–86,5).
- **Narração**: 7 falas da voz Alpha (`assets/f1..f6.wav`, `f4b.wav`), geradas
  via `POST :3004/synthesize` (`lang=pt_br`, `voice=clone_d9e8fb7369ad`).
  Cada fala é sintetizada **inteira numa requisição** (sem o `split_chunks` do
  TTS.py): o chunking por frase reinicia a prosódia e deixa pausas curtas nas
  emendas (0,19–0,23 s contra 0,4–0,6 s de uma pausa natural).
- **Corte no meio da frase**: o `_StreamedTTS` do orchestrator corta em qualquer
  `.`/`!`/`?`/`\n` — inclusive em `1.601` e `v6.0` — e o `split_chunks` do
  TTS.py corta em vírgula oracional quando a frase passa de 24 palavras.
- **Rede real**: layout de forças refeito com repulsão maior (8.0) e arestas
  mais longas (alvo 120) para abrir o centro; imagens
  `assets/rede-real-wide.png` e `rede-real-tall.png`.
- `check --json` limpo (0 erros).

## 13. Próximos passos

1. Revisar a versão completa (tom, ritmo, voz).
2. Anexar ao release v6.0 ou ao README.
3. Opcional: trilha musical de fundo (hoje só narração + swooshes).
