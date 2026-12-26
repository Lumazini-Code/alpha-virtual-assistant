---
name: mcp-setup
description: Use quando o usuário pedir para adicionar, configurar ou atualizar um servidor MCP, gerar ou revisar os exemplos de acionamento das tools de um MCP, ou quando a conversa começar com "Iniciando configurações iniciais..." (fluxo automático de configuração dos MCPs e exemplos em português).
---

# Configuração de servidores MCP

As tools MCP do Alpha são cadastradas no gerenciador embutido do tray e
selecionadas semanticamente pelos **exemplos em português** de cada tool.
Use as tools do `alpha-mcp` abaixo para configurar servidores e exemplos —
não peça ao usuário para editar arquivos nem use a WebUI (o formulário manual
de adição foi removido; a WebUI só lista e remove servidores).

## Tools disponíveis

- `mcp_servers_list()` — lista os servidores MCP cadastrados (nome, transporte,
  resumo, quantidade de tools, quantas já têm exemplos).
- `mcp_server_tools(server)` — retorna as tools reais do servidor com
  `description`, `input_schema` e `examples` atuais.
- `mcp_server_add(...)` — registra/atualiza um servidor MCP e sincroniza as
  tools no grafo.
  - `transport="http"`: `url` + `headers` opcional (ex.: chave Bearer).
  - `transport="npm"` + `package="@escopo/pacote"`: executa `npx -y <pacote>`.
  - `transport="stdio"`: `command` (allowlist: `npx`, `uvx`, `python3`, `node`,
    `python`, `uv`), `args`, `env`.
  - `skill_summary` descreve o servidor; `always_on=false` no padrão.
  - `autostart` opcional para servidores HTTP em Docker.
- `mcp_server_set_examples(server, examples, replace=false)` — salva o mapa
  `{tool: ["frase 1", ...]}` e re-sincroniza o grafo. Com `replace=false` faz
  merge por tool; só sobrescreve as tools enviadas.

## Adicionar/configurar um MCP a pedido do usuário

1. Se o pedido citar um servidor já cadastrado, chame `mcp_servers_list()` e
   `mcp_server_tools(nome)` antes de alterar qualquer coisa.
2. Monte a configuração conforme o tipo (HTTP local/remoto, pacote npm ou
   comando stdio). Se faltar um dado essencial (URL, chave, pacote ou comando),
   pergunte ao usuário antes de chamar a tool.
3. Chame `mcp_server_add(...)`. Ele já registra e faz o `sync` das tools.
   Se retornar erro de conexão/sync, explique o erro real e não finja sucesso.
4. Chame `mcp_server_tools(nome)` para ler as tools reais (descrição + schema).
5. Gere **3 a 5 exemplos em português por tool** seguindo as regras abaixo e
   salve em lotes (por exemplo 5–10 tools por chamada) com
   `mcp_server_set_examples(nome, {...})`.
6. Responda ao usuário com um resumo curto: servidor, tipo, quantas tools e
   se os exemplos foram salvos.

## Regras para gerar exemplos

- Escreva frases curtas que um usuário brasileiro digitaria pedindo a ação
  (ex.: "crie uma apresentação sobre X", "procure um dataset no kaggle sobre Y",
  "analise esse boardview", "exporte a peça para STL").
- Baseie-se na descrição **e no input_schema** reais da tool; não invente
  capacidades nem parâmetros que a tool não tem.
- Inclua variações naturais (verbos/sinônimos diferentes) e, quando fizer
  sentido, o formato do parâmetro obrigatório (ex.: "procure no kaggle
  datasets de visão computacional").
- Português do Brasil, sem jargão técnico desnecessário; 3 a 5 frases por tool.
- Não use exemplos genéricos como "use a tool X"; eles precisam parecer um
  pedido real do usuário.
- Preserve exemplos já existentes quando estiverem bons; complete apenas os
  que faltam ou estão fracos.

## Configurações iniciais

O fluxo `Iniciando configurações iniciais...` é conduzido **pelo código** do
orchestrator: ele lista os servidores/tools, chama o modelo apenas para gerar
os exemplos em lotes e salva/re-sincroniza tudo. Você (modelo) não precisa
coordenar esse fluxo nem usar `host_shell`/SQLite/Code Mode para isso — apenas
quando o usuário pedir explicitamente para adicionar/configurar um MCP use o
fluxo acima.
