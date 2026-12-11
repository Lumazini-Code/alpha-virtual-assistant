---
name: boardview-repair
description: Use quando o usuário quiser diagnosticar, entender ou reparar uma placa eletrônica (notebook, celular, placa-mãe, fonte) tendo um boardview GenCAD (.cad) e o servidor MCP "boardview" disponível. Cobre rail sem tensão, curto ao GND, placa que não liga, caminho de alimentação, sequenciamento, localização física de componentes e cruzamento com medições feitas pelo técnico. Inclui o método das três camadas (fonte de bancada, amperímetro/assinatura de consumo e teste de EC vivo pelo caminho de Wake-on-LAN).
---

# Reparo de placas com o MCP `boardview`

O servidor lê um boardview GenCAD (`.cad`) e expõe **conectividade + geometria** da placa. Você atua como
assistente de bancada: raciocina sobre a topologia, diz **onde medir** e interpreta o que o técnico mede.

## O que o boardview sabe e o que NÃO sabe

Sabe: componentes (refdes, valor/código, pacote, lado TOP/BOTTOM, posição, rotação), pinos com coordenadas, rede de
cada pino, vias, testpoints, contorno.

NÃO sabe: esquemático, função de cada pino de um CI/FET, tensões esperadas, camadas internas, trilhas, se o
componente está bom. **Nunca afirme que um componente está defeituoso a partir do boardview.** Diga "suspeito",
indique como confirmar (medição) e o nível de confiança.

Tudo marcado como *heurística* (classe de componente, tipo de rede, tensão/estado inferidos do nome) pode estar
errado: trate como hipótese e confirme.

---

# PARTE 1 — Método de diagnóstico

## Ordem de operações (nunca pule etapa)

A causa mais comum de diagnóstico errado é medir fora de ordem e interpretar um sintoma como causa. Siga a
pirâmide: cada nível só faz sentido se o anterior estiver confirmado.

```
0. Segurança e inspeção visual
1. Entrada de energia (adaptador → proteção → DCBATOUT)
2. Standby (S5): rails always + EC/KBC vivo
3. Sequenciamento (S5 → S3 → S0): EN, PG, RSMRST, PWRBTN, SLP_S*
4. Rails de núcleo (VRM: VCORE, VGT, VDDQ)
5. Reset, clock, firmware (PLTRST, 24 MHz, SPI)
6. Sinal / periférico
```

**Regra:** encontre a **primeira** etapa que falha. Não investigue a etapa 4 enquanto a 2 não estiver provada.

## Etapa 0 — Segurança e inspeção

- Desconecte adaptador **e** bateria antes de medir resistência/diodo ou dessoldar. Capacitores de entrada
  seguram ≈19 V.
- Pulseira/ESD, lupa para trinca, oxidação, componente queimado, solda fria, líquido.
- Cheire e olhe: capacitor estufado, CI com marca de calor, trilha rompida.
- **Sempre** registre o estado da placa na medição (`state`: `unpowered` / `standby` / `on`). Resistência medida
  com a placa energizada é lixo.

## Etapa 1 — Entrada de energia

1. Tensão no conector DC com adaptador: deve ser o nominal (≈19 V). Se 0 → adaptador/cabo.
2. Se a tensão **cai** ao conectar → curto na entrada. Vá para o playbook B.
3. Corrente no adaptador (fonte de bancada): curto = corrente alta sem ligar; sequência travada = 0,01–0,05 A
   estável. Esse número sozinho separa "curto" de "sequência parada".
4. `trace_connectivity('<conector>', 'DCBATOUT')` para achar fusível, FET de entrada, resistor shunt, diodo.

## Etapa 2 — Standby (S5)

- `list_power_rails(state='S5')` → os rails always (3V3_AUX, 5V_ALW, VDD_RTC) devem existir com adaptador
  conectado e sem apertar power.
- Sem standby: o problema está no regulador de standby ou no seu enable — não no EC.
- Com standby: confirme que o EC/KBC está vivo (alimentação + clock 32 kHz + reset). `get_part` no EC,
  `search_nets '*KBC*'`.

## Etapa 3 — Sequenciamento

A ordem típica (nomes variam por fabricante — confirme no esquemático):

```
S5:  VCC_ALW, 3V3_AUX, VDD_RTC
      ↓ (EC liga)
     RSMRST#  (reset do PCH liberado)
      ↓ (botão power)
     PWRBTN#  (pulso)
      ↓ (PCH responde)
     SLP_S5# → SLP_S4# → SLP_S3#   (habilita rails S4/S3)
      ↓
S0:  SLP_S0#, rails de núcleo, PLTRST#
      ↓
     clock, firmware, POST
```

- `search_nets 're:RSMRST|PWRBTN|SLP_S'` para localizar os pontos.
- Cada sinal tem um **nível esperado** e um **sentido** (a maioria é ativo-baixo: 3,3 V = liberado).
- Um sinal que não muda quando deveria mudar aponta para quem o gera, não para quem o recebe.

## Etapa 4 — Rails de núcleo (VRM)

Rails de CPU/GPU têm resistência muito baixa ao GND por natureza (poucos ohms, às vezes <1 Ω). **Não confunda
isso com curto.** Compare com um rail irmão e com o valor típico do núcleo.

## Etapa 5 — Reset, clock, firmware

- `PLTRST#` deve subir depois dos rails de núcleo.
- Clock: 24 MHz no cristal do PCH/EC; 32,768 kHz no EC.
- SPI: `search_nets '*SPI*'` → CS#, CLK, MOSI, MISO. Flash com alimentação e sem tráfego = firmware ou PCH.

---

# PARTE 1.5 — As três camadas: energia, consumo e controle

Medir **tensão** responde "o que deveria estar lá". Não responde "quanta energia está sendo consumida" nem
"quem está mandando ligar". Diagnóstico que só olha tensão vira coleta de dados sem eliminação de hipótese —
dezenas de leituras e as mesmas suspeitas de pé. Trate as três camadas como perguntas distintas, com
instrumento próprio, e **execute-as nesta ordem**.

| Camada | Pergunta | Instrumento |
|---|---|---|
| Energia | o rail tem tensão e está limpo? | fonte de bancada (+ osciloscópio para ripple) |
| Consumo | em que estágio o boot parou? | amperímetro na entrada |
| Controle | o EC está vivo e decidindo? | pulso no PME# do caminho de LAN |

## Camada 1 — Fonte de bancada

O que ela dá que nada mais dá é **limite de corrente**. Sem limite, injetar tensão em rail é roleta-russa com o
SoC. Setup típico de notebook: tensão nominal do adaptador, limite inicial baixo (≈0,5 A), subindo só se a placa
não subir e houver motivo. Nunca acima disso sem saber o que está alimentando.

Usos legítimos: medir corrente em repouso e no botão; acompanhar a sequência de rails com proteção; injeção de
tensão para achar curto por aquecimento — **e só depois que o consumo provar que existe curto**.

**Sem fonte de bancada** (alternativas reais, não gambiarra):
- wattímetro DC inline entre carregador e jack — dá tensão e corrente em tempo real;
- shunt de baixo valor (ex.: 10 mΩ 1%) em série com o positivo, multímetro em mV nos terminais (1 mV = 100 mA);
- fonte ATX + módulo buck-boost CC-CV ajustado no nominal com limite de corrente — é o que devolve o limite.

## Camada 2 — Amperímetro: a tabela de assinatura

A medição com melhor relação informação/esforço que existe. Uma leitura de segundos coloca a placa em um de
poucos mundos:

| Corrente | Significado | Onde investigar |
|---|---|---|
| 0,00 A | charger não está vivo | jack, MOSFET de entrada, charger IC |
| ~0,01–0,03 A | standby OK, rail ALW presente | EC provavelmente vivo |
| ~0,05–0,15 A | EC acordou, tentou S3 | enables, rails de S3 |
| ~0,30–0,60 A | chegou em S0 e parou | memória, SoC, firmware |
| pico e cai a zero | curto dinâmico, proteção atuando | injeção + térmica |

São **faixas heurísticas**, não lei — variam com plataforma. O valor absoluto importa menos que **o delta entre
repouso e botão apertado**: se apertar o botão não muda a corrente em nada, o EC não está processando.

## Camada 3 — EC vivo ou morto pelo caminho de LAN (WoL)

Wake-on-LAN é um dos poucos subsistemas que funciona com a placa em standby — mas **não lê a BIOS**. O PHY de
LAN fala com o SoC por PCIe (morto em standby) e o firmware dele mora na própria flash, carregado pelo SoC. O
que o WoL faz é mandar um PME# para o **EC**, e é o EC que decide ligar a placa.

Isso transforma o caminho de WoL numa **sonda do EC**, independente do botão power:

1. `search_nets 're:(LAN_PME|EC_PME|WAKE)'` e `get_net` para achar a cadeia
   `PHY → resistor série → EC_PME# → pino do EC`.
2. Confirme o pull-up de `EC_PME#` (normalmente para o rail always do EC).
3. Com a placa em standby, puxe `EC_PME#` para GND **através de um resistor (~1 kΩ)**, por um instante.
   Se o EC estiver vivo, ele reage (acorda a placa ou muda os enables). Se nada acontecer, o EC está morto.

Por que é melhor que o botão: o botão pode falhar por trilha, pull-up ou conector. O PME# entra direto no pino
do EC, com pull-up próprio — é um caminho independente para a mesma decisão.

**Teste grátis antes disso:** plugue um cabo de rede com a placa desligada. O LED de link do conector deve
acender — o PHY está alimentado em standby e faz link detection sozinho. Acendeu = rail de LAN bom e PHY vivo.
Não acendeu = mais um rail morto, a custo zero.

## Ordem de execução e o que cada resultado prova

1. LED de link do conector de rede — custo zero, risco zero.
2. Corrente em repouso — em qual mundo estamos?
3. Corrente com o botão apertado — o delta existe?
4. Pulso no `EC_PME#` — o EC responde por um caminho independente?
5. Só então tensão de rails, e só se as camadas acima apontarem para lá.

| Resultado | Conclusão |
|---|---|
| Corrente não muda com o botão **e** EC não responde ao PME# | EC morto — duas evidências independentes |
| Corrente muda mas nada sobe | EC vivo; falha adiante (enables, rails de S3, firmware) |
| Corrente em 0,00 A | problema antes do EC; nem adianta testá-lo |
| Corrente alta com pico | curto confirmado; aí sim injeção com fonte limitada |

**Regra:** só aceite "EC morto" com **duas** evidências independentes. Uma leitura isolada não condena CI.

## Erros a evitar nesta parte

- **Medir só tensão.** Tensão presente não significa rail saudável (ripple alto derruba o EC) nem significa que
  o circuito está sendo comandado.
- **Injeção de tensão antes de provar curto pelo consumo.** É o que queima placa.
- **Puxar sinal para GND com jumper direto.** Use resistor; e lembre que se o EC acordar, a placa vai tentar subir.
- **Confundir "WoL funciona" com "LAN dá acesso à flash".** Não dá: o PHY não é mestre do barramento SPI.

---

# PARTE 2 — Playbooks por sintoma

## A) Rail ausente (0 V ou baixo)

1. `power_rail_analysis(rail)` → `possible_sources_or_series_elements` (indutor/FET/fusível) e cargas.
2. `trace_net(rail)` → sobe até a fonte atravessando o regulador. `trace_connectivity(entrada, rail)` para o
   caminho por elementos série.
3. Meça **na ordem do fluxo de energia**, nunca aleatoriamente:

   | # | Ponto | Esperado | Se falhar |
   |---|---|---|---|
   | 1 | VIN do regulador | tensão de entrada | problema a montante |
   | 2 | EN / PG | > limiar (≈0,8–1,2 V) | enable não chega → quem gera o EN |
   | 3 | BST (bootstrap) | ≈ LX + VCC (≈5 V acima) | capacitor de bootstrap / CI |
   | 4 | SW / LX (chaveamento) | ≈ Vout em DC (média) | CI não chaveia |
   | 5 | FB (realimentação) | ≈ Vref (0,6 / 0,8 / 1,2 V) | divisor aberto/alterado |
   | 6 | VOUT | nominal | indutor aberto / curto na saída |

4. **Diagnóstico diferencial do buck** (o que mais erra):

   - `VIN ok + EN ok + LX = 0` → CI não está sendo habilitado de verdade, ou está morto. Confira BST e o
     próprio EN no pino (não no resistor).
   - `LX chaveando + indutor contínuo + saída baixa + sem curto` → **fisicamente impossível**. Uma das leituras
     está errada. Refaça antes de trocar o CI. `check_physics` detecta isso (`BUCK_DEAD_OUT`).
   - `BST ≈ LX + 5 V` → o lado alto está sendo acionado; o CI **não** está morto, mesmo com saída baixa.
   - `FB acima do Vref com saída baixa` → o CI está tentando subir e algo segura; procure curto/carga.
   - `FB em 0 V` → divisor aberto (Rtop aberto) ou pino FB em curto.
   - Tensão sobe e cai (hiccup) → proteção atuando: curto ou sobrecarga na saída.

5. Se ausente só em `_S0`/`_S3`: confirme se a placa passou da fase anterior (verifique os `PG` e o `EN` que
   dependem dos rails de standby).

## B) Curto ao GND num rail

1. **Confirme que é curto**, com a placa desligada, sem bateria nem adaptador:
   - Modo **diodo** (vermelho no ponto, preto no GND): `OL` ou >0,3 V = sem curto franco. `0,00–0,05 V` = curto.
   - Modo **resistência**: <1 Ω = curto franco; 1–10 Ω pode ser normal em rail de núcleo.
   - Registre com `add_measurement(kind='resistance_to_gnd', state='unpowered', mode='diode')`.
2. `power_rail_analysis(rail)` → `short_to_ground_suspects_ranked`: capacitores cerâmicos primeiro, depois
   TVS/ESD, FETs, CIs.
3. Localize fisicamente: `render_region(center=<rail>, highlight_nets=[rail])` e `neighbors` (lembre do **lado
   oposto**, sob BGAs).
4. **Confirmação por injeção de tensão** (a técnica que resolve):
   - Fonte de bancada com **tensão igual ao nominal do rail** e **corrente limitada** (comece em 0,5–1 A).
   - Injete no rail e observe: quem aquece é o culpado. Câmera térmica > álcool isopropílico > dedo (nunca dedo
     em tensão alta).
   - Se a fonte entrar em modo corrente com tensão colapsada, o curto é franco e próximo.
   - **Nunca** injete em rail de núcleo de CPU/GPU sem saber a tensão nominal — você queima o die.
5. Alternativa sem injeção: remover um suspeito por vez e remedir. Mais lento, mais seguro.

## C) Placa não liga / sem sinal de vida

1. `list_power_rails(state='S5')`: standby. Sem standby → etapa 1/2.
2. Com standby: EC/KBC (alimentação, clock, reset), botão de power, `RSMRST`, `PWRBTN`, `SLP_S*`.
3. Depois: rails `_S3`/`_S0` e seus `PG`, então `PLTRST`, clocks e o flash SPI.
4. Use as medições registradas para dizer **até onde a placa chegou** — é o dado mais valioso do caso.

## D) Sinal / periférico (SPI, I2C, USB, PCIe)

`search_nets` pelo prefixo → `get_net` para ver origem, destino, resistores de série e pull-ups (resistor de um
rail até o sinal) → `get_part` do periférico. Para barramentos, compare a rede em todos os pontos de teste.

---

# PARTE 3 — Interpretação de medições (onde se erra mais)

## Modo do multímetro muda tudo

| Modo | O que mede | Armadilha |
|---|---|---|
| **V DC** | tensão média | é o modo para rails; leitura de 0,3–0,7 V num rail de 5 V é suspeita |
| **Diodo** | queda direta com ~1–2 mA | **não é tensão**; `0,55` aqui não significa "rail em 0,55 V" |
| **Resistência** | resistência | tensão de teste baixa (0,3–0,5 V) não polariza junção; leitura pode enganar |
| **Continuidade** | bip | não dá valor; só serve para curto franco |
| **A** | corrente | exige abrir o circuito ou garra |

**A assinatura clássica de erro:** valor entre 0,3 e 0,7 V num rail que deveria ter 3,3 V ou 5 V. Isso é a faixa
de queda de junção — quase sempre leitura no modo diodo, não saída morta. `check_physics` acusa como
`MODE_SUSPECT`. **Antes de condenar o regulador, confirme o modo.**

## Modo diodo: como ler

- Vermelho no ponto, preto no GND. `OL` = sem caminho (normal em rail sem carga).
- `0,3–0,8 V` = há um semicondutor no caminho (normal em muitos rails).
- `0,00–0,05 V` = curto franco.
- Inverta as pontas: se o valor mudar muito, há junção; se ficar igual nos dois sentidos, é curto resistivo.
- Compare com um rail irmão do mesmo tipo — o valor absoluto importa menos que a diferença.

## Resistência: o que é "normal"

- Rail de núcleo (VCORE/VGT): 0,2–5 Ω é **normal**.
- Rail de 3,3 V / 5 V: dezenas a centenas de ohms.
- `OL` em rail de núcleo é suspeito (indutor aberto), não "bom".

## Tensão: o que esperar

- Rail nominal ±5% em DC.
- Nó de chaveamento (LX/SW): a média DC ≈ Vout. Sem osciloscópio você vê a média, não a forma.
- EN/PG: nível lógico definido (0 ou ≈3,3 V). Valor intermediário (1,5 V) = divisor ou vazamento.

---

# PARTE 4 — Usar o MCP do jeito certo

## Fluxo padrão

1. `load_board(path)` → `board_info()`: tamanho, contagens, GND, maiores CIs/conectores.
   `path` pode ser o `.cad`, a pasta que o contém (`.` = pasta de trabalho do servidor) ou um glob (`*.cad`).
2. **`data_quality()` antes de confiar em geometria.** Diz se os testpoints são sintéticos, se os valores foram
   decodificados e se as coordenadas são coerentes. Sem isso você manda o técnico medir num TP que não existe.
3. Oriente-se pelo sintoma (Parte 2).
4. Peça medições (Parte 5) e registre com `add_measurement`.
5. `check_physics` — cruza as medições **entre si** por regras de circuito. `check_measurements_vs_board` —
   cruza com o nome/tipo das redes (heurístico).
6. `add_hypothesis` **antes** de medir, com a previsão. `resolve_hypothesis` depois.
7. `suggest_next_test` ranqueia o que medir em seguida por poder de discriminação.
8. Conclua com: hipótese principal, alternativas, próximo teste, risco.

## Regra de ouro: o ledger de hipóteses

Diagnóstico de bancada é eliminação. Cada hipótese tem **teste**, **previsão** e **veredito**:

```
add_hypothesis(claim="LDO colapsado", test="PC515.1 (+5VLP)", prediction="~3,2 V")
resolve_hypothesis(id=1, measured="5,0 V", verdict="refuted")
```

Registre a previsão **antes** de ver o resultado — é o que impede a interpretação conveniente.
`refuted` é resultado útil, não fracasso. Ao fechar uma hipótese, chame
`sync_hypotheses_to_task_state(session_id)` para espelhar no estado da tarefa (é o único canal
injetado no prompt a cada turno).

## Ferramentas (quando usar)

| Tool | Use para |
|---|---|
| `board_info` | primeira orientação; ICs grandes; quais redes são GND |
| `data_quality` | **antes de tudo que envolva geometria ou valor**: confiabilidade de coordenadas, valores e TPs |
| `list_power_rails` | inventário de rails com tensão/estado inferidos do nome; filtre por `state` ('S5','S3','S0','AUX') ou `contains` |
| `power_rail_analysis(net)` | decoupling, fontes/série (L, FET, fusível), cargas, TVS e **ranking de suspeitos de curto** |
| `search_nets(pattern)` | achar redes por glob (`*PWRGD*`) ou regex (`re:VCC(IO|SA)`); mostra tags (i2c, usb, power_good, enable...) |
| `get_net(name)` | todos os componentes da rede; passivos de 2 pinos mostram a rede do outro lado |
| `get_part(refdes)` | valor decodificado (ex.: `SC10U6D3V…` = 10 µF/6,3 V), papel provável, pinos→redes. Em BGA use `pin_filter` |
| `search_parts(pattern)` | achar por refdes/valor/pacote; `part_class` filtra (mosfet, inductor, ic...) |
| `trace_connectivity(a,b)` | caminho por série (R/L/FB/fusível/0 Ω; FET/diodo marcados **ATIVO**). Segue rail da entrada ao consumidor |
| `trace_net(net)` | **caminho de energia**: sobe até a fonte atravessando o regulador e desce até as cargas |
| `neighbors(target)` | vizinhança física (inclui lado oposto) — dano por calor/líquido, capacitores sob BGA |
| `render_region(center,…)` | PNG da região; destaque redes/componentes. 10–40 mm de largura para ler refdes |
| `schematic_block(net)` | bloco de circuito em volta de uma rede, montado do netlist (exato) |
| `add_measurement` / `list_measurements` / `clear_measurements` | memória de bancada (registre `mode` e `state`) |
| `edit_measurement` / `mark_measurement` / `supersede_measurement` | corrigir, invalidar ou substituir uma leitura sem perder histórico |
| `check_physics` | **regras de circuito** sobre as medições: contradições físicas, bootstrap, divisor, LDO, modo errado do multímetro |
| `check_measurements_vs_board` | cruzamento com o nome/tipo das redes (heurístico) |
| `add_hypothesis` / `resolve_hypothesis` / `list_hypotheses` | ledger de hipóteses com previsão e veredito |
| `sync_hypotheses_to_task_state` | espelha o ledger no estado da tarefa (sobrevive à compactação) |
| `suggest_next_test` | qual medição fazer em seguida, por poder de discriminação |

## Como pedir medições

- Diga **ponto, modo e condição**: "tensão DC em `PL5.2` (modo V), com adaptador conectado, sem pressionar power".
- Resistência/diodo **sempre desligado** e descarregado; indique ponteira vermelha no ponto e preta no GND, e
  espere o valor estabilizar (rails com capacitores sobem lentamente).
- Peça **poucas medições por vez** (1–3), as que mais discriminam. `suggest_next_test` já ranqueia.
- Nunca peça "verifique a alimentação": peça o pino.

## Como relatar

- Cite refdes, pinos, redes; diga se a informação vem de **dado do arquivo** (fato) ou **heurística** (nome/tipo).
- Dê hipótese principal + 1–2 alternativas + próxima medição + o que ela decide.
- Quando a topologia depender de função de pino que o boardview não traz (FET, CI), diga: "confirme no esquemático
  ou datasheet de `<valor do componente>`".
- Se faltar informação (modelo, estado de energia, o que já foi medido), pergunte **uma** coisa por vez.

---

# Armadilhas

## De método

- **Medir fora de ordem.** Investigar o rail de núcleo com o standby ausente é perder tempo.
- **Confundir sintoma com causa.** "Não tem 5 V" é sintoma; a causa pode estar três componentes antes.
- **Trocar componente antes de refazer a medição.** Uma leitura errada custa um CI bom.
- **Ignorar o consumo do adaptador.** Corrente alta sem ligar = curto; corrente baixa e estável = sequência parada.
- **Injeção de tensão sem limite de corrente.** Sempre limite; nunca em rail de núcleo sem saber o nominal.

## De ferramenta

- `trace_connectivity` assume condução por R/L/fusível/jumper; FET e diodo só conduzem conforme polarização/gate.
  Não conclua que há alimentação só porque há caminho.
- `trace_net` não atravessa jumper de 2 pinos quando a direção não é inferível pelo netlist (ex.: `PJ501`):
  ele lista os consumidores, mas não a cadeia. Confirme no esquemático.
- Redes enormes (GND, barramento) não são atravessadas pelo trace; relacione por componentes em série.
- Vista `BOTTOM` do `render_region` é **espelhada** (como virar a placa). Coordenadas em mm, Y para cima.
- 596 pinos sem rede em CIs grandes são normais (NC/pinos sem conexão no arquivo).

## De dados (verifique com `data_quality`)

- **Testpoints `TP1..TPn` sequenciais são sintéticos**: gerados na conversão do boardview, não existem
  impressos na placa. Nunca mande o técnico medir num "TP". Use refdes de componente (pino de capacitor/resistor).
- **Valores de componente podem vir como o próprio refdes** (`PR506='PR506'`): sem valor decodificado,
  não dá para calcular divisor nem conferir nominal. Nesse caso, leia o valor no esquemático ou na serigrafia.
- **Geometria pode estar inconsistente** (ex.: indutor de buck a 117 mm do CI). O **netlist continua válido**;
  as coordenadas, não. Localize pela serigrafia física, não por `render_region`.
- **`0,3–0,7 V` num rail de 5 V é a assinatura de leitura no modo DIODO**, não de saída morta. Antes de
  condenar o regulador, confirme o modo do multímetro. Registre sempre `mode` em `add_measurement`.
- **`BST = LX + VCC`**: se o bootstrap estiver carregado, o lado alto está sendo acionado — o CI não está
  morto, mesmo que a saída esteja baixa. `check_physics` verifica isso automaticamente.
- **Conjunto impossível**: LX chaveando + indutor contínuo + saída sem curto para o GND ⇒ a saída TEM que acompanhar
  LX. Se não acompanha, uma das leituras está errada. Não troque o CI antes de refazer a medição.

## Segurança

- Placa pode ter ≈19 V do adaptador e energia armazenada em capacitores: desconecte bateria e adaptador antes de
  medir resistência ou dessoldar.
- Injeção de corrente: limite sempre; comece baixo.
- ESD: pulseira e bancada aterrada.
