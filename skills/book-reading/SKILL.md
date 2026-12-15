---
name: book-reading
description: Use quando o usuário pedir para ler, reler, buscar ou citar trechos de um livro importado na memória da Alpha (perguntas sobre o conteúdo de um livro, "o que o livro diz sobre X", continuar a leitura de um capítulo, localizar um trecho exato). Cobre as tools book_list, book_toc e book_read do alpha-mcp: os três modos de leitura (sequencial, busca semântica, busca literal), quando ativar um trecho e como citar a posição no livro.
---

# Leitura de livros com as tools book_*

Os livros importados vivem na memória de longo prazo como átomos
(source='book') ligados pela estrutura do livro. Você lê com três tools
do alpha-mcp. **Quem lê é você** — o usuário manda o livro já lido por
ele; a leitura manual aqui é a sua navegação deliberada pelo texto.

## As três tools

| Tool | Para quê |
|---|---|
| `book_list` | Descobrir quais livros existem e seus `book_id` |
| `book_toc(book_id)` | Sumário: capítulos/seções e a faixa de chunks de cada um |
| `book_read(...)` | Ler trechos — sequencial, busca semântica ou busca literal |

## book_read: uma tool, três modos

A inferência é por parâmetro: **com `query` é busca; sem `query` é
leitura sequencial**.

### Modo sequencial (ler em ordem)

```
book_read(book_id=3, ordinal=40, count=5)
```

- `ordinal` = chunk inicial; `count` = quantos chunks seguir (teto 50).
- Use `book_toc` antes para saber em que chunk cada capítulo começa.
- **Ativa por padrão**: ler sequencialmente é leitura deliberada, então
  os chunks ganham boost de leitura e um evento é registrado. É assim
  que um trecho deixa de ser "só indexado" e vira "lido".
- Para continuar de onde parou, avance o `ordinal` pelo último chunk
  retornado + 1.

### Modo busca semântica (query, literal=false — padrão)

```
book_read(query="como o autor define entropia", top_k=5)
book_read(book_id=3, query="exemplos de realimentação negativa")
```

- Encontra trechos **por sentido**, em todos os livros ou só no `book_id`.
- **Não ativa por padrão** — um hit de busca não é leitura. Só passe
  `activate=true` se você de fato leu e usou o trecho na resposta.
- Sem `book_id`, o resultado pode misturar livros: confira o título em
  cada chunk antes de citar.

### Modo busca literal (query, literal=true)

```
book_read(query="realimentação negativa", literal=true)
```

- Encontra trechos com o **texto exato** (FTS). Use para localizar uma
  citação, um termo ou uma definição literal.
- Também não ativa por padrão.

### Contexto vizinho (context_before / context_after)

```
book_read(query="...", context_before=1, context_after=2)
```

- Inclui chunks vizinhos de cada resultado (0–3 para cada lado), marcados
  como **(contexto)** no retorno.
- Contexto serve para você entender o trecho no entorno — **nunca é
  ativado**, mesmo com `activate=true`. Só os chunks principais ativam.
- Use contexto sempre que um trecho parecer cortado ou fora de contexto:
  a resposta certa costuma estar no parágrafo anterior ou no seguinte.

## Ativação: a regra de ouro

Ativar = boost saturante de leitura + evento em `book_reading_events`.
É o sinal que separa "indexado" de "lido" no grafo — e é o que impede
um trecho de decair como os demais.

- **Sequencial**: ativa sozinho. Não desligue sem motivo.
- **Busca**: não ativa sozinho. Ative (`activate=true`) apenas quando
  você leu o trecho e o usou de forma deliberada (citou, raciocinou a
  partir dele, respondeu com ele).
- **Nunca** ative em lote para "marcar território": ativar tudo que a
  busca retornou destrói o sinal — o grafo passa a tratar hit
  incidental como leitura, e o decaimento perde o sentido.
- O retorno mostra `confidence_before → confidence_after` nos chunks
  ativados; releituras têm retorno decrescente (saturação), o que é
  esperado.

## Como citar o que leu

Ao usar um trecho numa resposta, cite a posição: livro, capítulo/seção
e chunk. O retorno já traz `book_title`, `section_title` e `ordinal`
em cada chunk — use-os, não invente página.

## Erros comuns

- **Ler sequencial sem book_id**: o modo sequencial exige `book_id`.
  Sem ele, use busca ou descubra o id com `book_list`.
- **Confundir busca com leitura**: encontrar um trecho por similaridade
  não é tê-lo lido. Se a pergunta exige compreensão do capítulo, leia
  sequencialmente a partir do sumário.
- **Ignorar o contexto**: trecho isolado pode dizer o contrário do
  capítulo. Na dúvida, `context_before=1, context_after=1`.
- **Ativar vizinhos**: não há parâmetro para isso — e é de propósito.
  Contexto arrastado não é leitura.
