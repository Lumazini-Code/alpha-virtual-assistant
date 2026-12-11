# boardview-mcp

Servidor MCP que permite a uma IA analisar um **boardview GenCAD (`.cad`)** — o mesmo formato `.cad` lido pelo
OpenBoardView — para ajudar a diagnosticar placas reais: rails sem tensão, curtos, caminhos de alimentação,
vizinhança física de componentes e cruzamento com medições do técnico.

* **Parser:** `boardview_mcp/gencad.py` (Python puro, ~0,8 s para 2,5 MB / 2.5k componentes / 9,9k pinos).
* **Linguagem:** Python, por ter o SDK MCP oficial, Pillow para o render e porque o parsing é texto simples.
* **Geometria validada** no arquivo real: lado BOTTOM = espelhar X, depois girar anti-horário (`ROTATION`),
  depois transladar para `PLACE`.

## Instalação

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e .            # instala mcp (<2) e pillow; comando: boardview-mcp
```

### Claude Desktop / qualquer cliente MCP (stdio)

```json
{
  "mcpServers": {
    "boardview": {
      "command": "/caminho/.venv/bin/python",
      "args": ["-m", "boardview_mcp", "--board", "/caminho/placa.cad"]
    }
  }
}
```

### Claude Code

```bash
claude mcp add boardview -- /caminho/.venv/bin/python -m boardview_mcp --board /caminho/placa.cad
```

`--board` é opcional (ou use `BOARDVIEW_FILE`); sem ele a IA chama `load_board(path)`. `path` aceita o arquivo,
a pasta que o contém (`.` = cwd do servidor, útil quando o cliente MCP já está na pasta do projeto) ou um glob
(`*.cad`); se houver mais de um boardview, a resposta lista os candidatos.
Medições ficam em `~/.boardview_mcp/` (mude com `BOARDVIEW_MCP_DATA`).
Outros transportes: `--transport streamable-http|sse`.

## Tools

**Exploração:** `load_board`, `board_info`, `list_power_rails`, `search_parts`, `get_part`, `search_nets`,
`get_net`, `trace_connectivity`, `neighbors`, `power_rail_analysis`, `render_region`.

**Caminho de energia e bloco:** `trace_net` (sobe até a fonte e desce até as cargas, com direção inferida),
`schematic_block` (bloco em volta de uma rede, montado do netlist).

**Medições:** `add_measurement` (com `mode`, `confidence`, `probe_side`), `edit_measurement`,
`mark_measurement`, `supersede_measurement`, `list_measurements`, `clear_measurements`.

**Análise:** `check_physics` (regras de circuito: contradições físicas, bootstrap, divisor, LDO, modo
errado do multímetro), `check_measurements_vs_board` (cruzamento com o nome das redes), `data_quality`
(em que dados confiar), `suggest_next_test` (o que medir em seguida).

**Ledger de hipóteses:** `add_hypothesis`, `resolve_hypothesis`, `list_hypotheses`, `clear_hypotheses`,
`sync_hypotheses_to_task_state` (espelha no estado da tarefa do orchestrator).

O recurso `boardview://skill` serve o `SKILL.md`.

### Por que `check_physics` existe

`check_measurements_vs_board` compara a leitura com o **nome** da rede — útil, mas cego para
incompatibilidades entre leituras. `check_physics` compara as leituras **entre si** pela topologia:
`BST ≈ LX + VCC`, `Vout ≈ LX` com indutor contínuo e saída sem curto, divisor
`Vout = Vref·(1+Rtop/Rbot)`, limiar de enable, e a sanidade da própria medição (valor na faixa de
queda de diodo num rail alto = provável modo errado do instrumento). Cada achado traz a regra violada, a
explicação e o teste que discrimina.

## Limites

Boardview não tem esquemático, valores reais, camadas internas nem trilhas. Classes de componentes, tipo/tensão/estado
das redes e decodificação de valores são heurísticas por nome (calibradas em nomes Dell/Wistron/Quanta). Só GenCAD
por enquanto; para BRD/BV/FZ/ASC basta adicionar outro parser que produza o mesmo `Board` (`gencad.py`).

## Testes

```bash
pip install -e .[dev]
BOARDVIEW_TEST_FILE=/caminho/placa.cad pytest -q     # sem a variável, roda só o fixture sintético
```
