---
name: subagents
description: Use quando o usuário pedir para delegar trabalho em paralelo, rodar uma tarefa longa em segundo plano, isolar mudanças de código em branch própria, ou perguntar como está o andamento de uma tarefa delegada. Cobre a tool subagent, subagent_status, worktree isolation e o merge do resultado.
---

# Subagentes

Delegar é para trabalho **independente e longo**. O filho roda em sessão própria,
em background, e o pai continua trabalhando. O resultado volta como notificação.

## Contrato das tools

### `subagent`
| Campo | Tipo | Obrigatório | Efeito |
|---|---|---|---|
| `description` | string | sim | rótulo curto da tarefa |
| `prompt` | string | sim | instrução completa e autocontida |
| `agent` | string | não | papel, prefixado como `[Papel: ...]` |
| `model` | string | não | sobrescreve o modelo do filho (vazio = herda) |
| `sessionID` | string | não | follow-up numa sessão filha já existente |
| `isolate` | string | não | `auto` (padrão) / `on` / `off` |

Retorna imediatamente `{sessionID, status:"running", jobID}`. **Não espere** —
continue com outra tarefa ou encerre o turno.

### `subagent_status`
Aceita `sessionID` **ou** `jobID`; com nenhum dos dois, lista os jobs do chat.
Devolve status do job, se está vivo, as últimas tool calls, o último texto do
assistente, arquivos tocados e custo. Use quando o usuário perguntar "como está?".

## Regras de uso

1. **Nunca faça polling nem sleep.** A notificação chega sozinha. Se o usuário
   perguntar do andamento, chame `subagent_status` — não fique consultando em loop.
2. **Não duplique o trabalho do filho.** Se delegou a edição de um arquivo, não
   edite o mesmo arquivo no pai.
3. **O prompt precisa ser autocontido.** O filho não vê a conversa do pai. Inclua
   caminhos absolutos, o objetivo, o critério de pronto e o que *não* fazer.
4. **Máximo 3 filhos simultâneos** por pai (`AVA_SUBAGENT_MAX`). Subagente dentro
   de subagente é rejeitado.
5. **Follow-up** só depois que o filho ficar idle: passe o `sessionID` retornado.
   Um novo job roda sobre o histórico daquele filho.

## Worktree isolation

Com `isolate=auto` (padrão), se o cwd for um repositório git o filho ganha um
`git worktree` próprio em `$HOME/.cache/alpha-ai/worktrees/` (override:
`AVA_SUBAGENT_WORKTREE_DIR`), numa branch `ava/sub/<slug>-<token>` criada a
partir do `HEAD`. O `cwd` do filho passa a ser o worktree, então toda escrita
cai na branch dele.

**Pitfall crítico:** o worktree parte do `HEAD`, então **mudanças não commitadas
do pai NÃO chegam ao filho**. Se o pai tem trabalho em andamento que o filho
precisa ver, commite antes de delegar.

`isolate=on` falha se não for repo git; `off` compartilha o diretório do pai
(dois filhos no mesmo repo se sobrescrevem — só use com trabalho disjunto).

## O que volta na notificação

Quando o filho termina, chega `<subagent sessionID=... status=...>` seguido de um
resumo estruturado: tool calls, falhas, arquivos tocados, custo em tokens e, se
houver worktree, `worktree`, `branch`, `changed`, `diffstat` e a dica de merge.

O filho **commita o próprio trabalho** no worktree antes do resumo, então o merge
traz o conteúdo. Nada é mergeado automaticamente.

## Trazer o resultado para o principal

```bash
git merge --no-ff ava/sub/<branch>
```

Confira antes com `git log --oneline <base>..<branch>` e `git diff --stat <base> <branch>`.
Depois de mergear, remova o worktree:

```bash
git worktree remove <path> && git branch -d ava/sub/<branch>
```

## Como verificar que funcionou

- `git worktree list` mostra o worktree do filho durante a execução.
- O arquivo escrito pelo filho **não** aparece no repo principal antes do merge.
- `git log --oneline -1 ava/sub/<branch>` mostra o commit automático do filho.
- Após o merge, `git status` no principal mostra o arquivo e o worktree some da lista.

## Quando NÃO usar

- Tarefa curta que você resolve em 1–2 tool calls: o overhead de sessão não paga.
- Trabalho que depende do estado da conversa atual (o filho não a vê).
- Edições no mesmo arquivo que você está editando agora.
