"""Regras de física de circuito aplicadas às medições do técnico.

Diferente de `measurements.check_measurements`, que compara a leitura com o NOME da rede
(heurística), este módulo compara as leituras ENTRE SI usando a topologia do
netlist. É o que detecta um conjunto de medições fisicamente impossível — por
exemplo, um indutor contínuo com 5 V no lado de entrada, saída sem curto para o
GND e ainda assim 0,55 V na saída.

Cada achado traz a regra violada, a explicação em linguagem de bancada e o teste
que discrimina. Nada aqui condena componente: aponta contradição.
"""
from __future__ import annotations

import re
from collections import defaultdict

from .index import BoardIndex
from .measurements import _to_float, _target_net

# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
GND_TOL = 0.05


def _ohm(value, unit: str) -> float | None:
    v = _to_float(value)
    if v is None:
        return None
    u = (unit or "").lower()
    if u.startswith("k"):
        return v * 1e3
    if u.startswith("m") and not u.startswith("meg"):
        return v * 1e6
    if u.startswith("meg"):
        return v * 1e6
    return v


def _by_net(ix: BoardIndex, items: list[dict]) -> dict[str, list[dict]]:
    """Agrupa medições válidas pela rede resolvida."""
    out: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        if it.get("confidence") == "invalid":
            continue
        net = it.get("resolved_net") or _target_net(ix, it.get("target", ""))
        if net:
            out[net].append(it)
    return out


def _volts(items: list[dict], net: str, state: str | None = None) -> float | None:
    """Tensão medida numa rede (a mais recente que casa com o estado)."""
    cands = [i for i in items.get(net, [])
             if i.get("kind") == "voltage" and i.get("mode", "vdc") == "vdc"]
    if state:
        cands = [i for i in cands if i.get("state") == state] or cands
    if not cands:
        return None
    return _to_float(cands[-1].get("value"))


def _ohms_to_gnd(items: list[dict], net: str) -> float | None:
    cands = [i for i in items.get(net, []) if i.get("kind") == "resistance_to_gnd"]
    if not cands:
        return None
    return _ohm(cands[-1].get("value"), cands[-1].get("unit", "ohm"))


def _ids(items: list[dict], net: str, kinds: tuple[str, ...] | None = None) -> list[int]:
    return [i["id"] for i in items.get(net, []) if not kinds or i.get("kind") in kinds]


def _finding(rule: str, severity: str, explanation: str, measurement_ids: list[int],
             suggested_test: str = "", nets: list[str] | None = None) -> dict:
    return {"rule": rule, "severity": severity, "explanation": explanation,
            "measurement_ids": measurement_ids, "suggested_test": suggested_test,
            "nets": nets or []}


# --------------------------------------------------------------------------- #
# Detecção de topologia
# --------------------------------------------------------------------------- #
_LX_RE = re.compile(r"(^|_)LX(_|$)|SWITCH|_SW$|PHASE", re.I)
_BST_RE = re.compile(r"BST|BOOT", re.I)
_FB_RE = re.compile(r"(^|_)FB(_|$)|_FB\d*$|FEEDBACK", re.I)
_EN_RE = re.compile(r"(^|_)EN\d*(_|$)|ENABLE", re.I)


def _series_inductor(ix: BoardIndex, net: str) -> tuple[str, str] | None:
    """Indutor de 2 pinos ligado nesta rede -> (refdes, outra_rede)."""
    for pin in ix.b.nets.get(net, []):
        if ix.cls(pin.part) != "inductor":
            continue
        p = ix.b.parts.get(pin.part)
        if not p or len(p.pins) != 2:
            continue
        other = next((q.net for q in p.pins if q.net and q.net != net), None)
        if other:
            return (pin.part, other)
    return None


def detect_bucks(ix: BoardIndex) -> list[dict]:
    """Encontra reguladores chaveados: CI com >=2 pinos numa rede LX e indutor em série."""
    found = []
    for refdes, p in ix.b.parts.items():
        if ix.cls(refdes) != "ic":
            continue
        lx_nets = sorted({q.net for q in p.pins if q.net and _LX_RE.search(q.net)})
        if not lx_nets:
            continue
        for lx in lx_nets:
            ind = _series_inductor(ix, lx)
            if not ind:
                continue
            ind_ref, vout = ind
            bst = next((q.net for q in p.pins if q.net and _BST_RE.search(q.net)), None)
            fb = next((q.net for q in p.pins if q.net and _FB_RE.search(q.net)), None)
            en = next((q.net for q in p.pins if q.net and _EN_RE.search(q.net)), None)
            vcc = next((q.net for q in p.pins
                        if q.net and re.match(r"^VCC", q.net, re.I)), None)
            found.append({"ic": refdes, "lx": lx, "inductor": ind_ref, "vout": vout,
                          "bst": bst, "fb": fb, "en": en, "vcc": vcc})
    return found


def _divisor_bottom(ix: BoardIndex, fb_net: str) -> tuple[str, float] | None:
    """Resistor do divisor de realimentação ligado de FB ao GND -> (refdes, ohms)."""
    from .semantics import decode_value
    for pin in ix.b.nets.get(fb_net, []):
        if ix.cls(pin.part) != "resistor":
            continue
        p = ix.b.parts.get(pin.part)
        if not p or len(p.pins) != 2:
            continue
        other = next((q.net for q in p.pins if q.net and q.net != fb_net), None)
        if other and ix.is_ground(other):
            dec = decode_value(p.value, "resistor")
            if dec.get("ohms"):
                return (pin.part, dec["ohms"])
    return None


def _divisor_top(ix: BoardIndex, fb_net: str) -> tuple[str, float, str] | None:
    """Resistor do divisor ligado de FB a uma rede de saída -> (refdes, ohms, rede)."""
    from .semantics import decode_value
    for pin in ix.b.nets.get(fb_net, []):
        if ix.cls(pin.part) != "resistor":
            continue
        p = ix.b.parts.get(pin.part)
        if not p or len(p.pins) != 2:
            continue
        other = next((q.net for q in p.pins if q.net and q.net != fb_net), None)
        if other and not ix.is_ground(other):
            dec = decode_value(p.value, "resistor")
            if dec.get("ohms"):
                return (pin.part, dec["ohms"], other)
    return None


# --------------------------------------------------------------------------- #
# Família A — Buck
# --------------------------------------------------------------------------- #
def check_bucks(ix: BoardIndex, items: dict[str, list[dict]]) -> list[dict]:
    out = []
    for b in detect_bucks(ix):
        lx_v = _volts(items, b["lx"])
        vout_v = _volts(items, b["vout"])
        bst_v = _volts(items, b["bst"]) if b["bst"] else None
        vcc_v = _volts(items, b["vcc"]) if b["vcc"] else None
        en_v = _volts(items, b["en"]) if b["en"] else None
        r_out = _ohms_to_gnd(items, b["vout"])
        ids = _ids(items, b["lx"]) + _ids(items, b["vout"])
        if b["bst"]:
            ids += _ids(items, b["bst"])
        if b["vcc"]:
            ids += _ids(items, b["vcc"])
        if b["en"]:
            ids += _ids(items, b["en"])

        # BUCK_BST: BST = LX + VCC (bootstrap carregado)
        if bst_v is not None and lx_v is not None and vcc_v is not None:
            expect = lx_v + vcc_v
            if abs(bst_v - expect) > 1.5:
                if bst_v < lx_v + 1.0:
                    out.append(_finding(
                        "BUCK_BST", "fault",
                        f"{b['ic']}: BST ({b['bst']}) = {bst_v:g} V mas LX = {lx_v:g} V e VCC = {vcc_v:g} V. "
                        f"Esperado ~{expect:g} V. O capacitor de bootstrap não está carregando — "
                        f"lado alto não aciona, saída morre mesmo com o CI bom.",
                        ids, f"Verifique o capacitor de bootstrap entre {b['bst']} e {b['lx']} "
                             f"(aberto/em curto) e o resistor/diodo em série.",
                        [b["bst"], b["lx"], b["vcc"]]))
                else:
                    out.append(_finding(
                        "BUCK_BST", "warn",
                        f"{b['ic']}: BST = {bst_v:g} V, esperado ~{expect:g} V (LX {lx_v:g} + VCC {vcc_v:g}). "
                        f"Confirme o valor nominal do pino VCC antes de concluir.",
                        ids, "", [b["bst"], b["lx"], b["vcc"]]))

        # BUCK_DEAD_OUT: LX chaveando + saída sem curto + indutor contínuo => Vout ~ LX
        if lx_v is not None and vout_v is not None and lx_v > 1.0:
            if r_out is not None and r_out > 10e3 and vout_v < 0.8 * lx_v:
                out.append(_finding(
                    "BUCK_DEAD_OUT", "fault",
                    f"CONTRADIÇÃO FÍSICA em {b['ic']}: LX ({b['lx']}) = {lx_v:g} V (buck chaveando), "
                    f"indutor {b['inductor']} liga LX a {b['vout']}, e {b['vout']} tem {r_out/1e3:g} kΩ para o GND "
                    f"(sem curto) — mas a saída mede {vout_v:g} V. Isso não é possível: com o indutor contínuo e "
                    f"sem carga que justifique a queda, a saída tem que acompanhar LX. "
                    f"Uma das duas leituras está errada.",
                    ids, f"Refaça a tensão em {b['vout']} em V DC (não no modo diodo) e confirme a continuidade "
                         f"do indutor {b['inductor']}.",
                    [b["lx"], b["vout"]]))

        # BUCK_NO_SWITCH: saída morta e LX parado => problema a montante
        if lx_v is not None and vout_v is not None and lx_v < 0.5 and vout_v < 0.5:
            if en_v is not None and en_v > 0.8:
                out.append(_finding(
                    "BUCK_NO_SWITCH", "fault",
                    f"{b['ic']}: EN ({b['en']}) = {en_v:g} V (habilitado) mas LX = {lx_v:g} V e saída = {vout_v:g} V. "
                    f"O CI está habilitado e não chaveia: suspeite de alimentação de entrada (VIN) ou do próprio CI.",
                    ids, f"Meça a tensão de entrada do buck e a resistência de {b['lx']} para o GND.",
                    [b["lx"], b["vout"], b["en"]]))
            elif en_v is not None:
                out.append(_finding(
                    "BUCK_NO_SWITCH", "warn",
                    f"{b['ic']}: EN ({b['en']}) = {en_v:g} V, abaixo do limiar de 0,8 V. O buck está desligado "
                    f"por enable, não por defeito do CI.",
                    ids, f"Investigue o circuito de enable em {b['en']} (divisor, EC, sinal de controle).",
                    [b["en"]]))

        # BUCK_EN: limiar
        if en_v is not None and 0.4 <= en_v <= 0.8:
            out.append(_finding(
                "BUCK_EN", "warn",
                f"{b['ic']}: EN ({b['en']}) = {en_v:g} V está na faixa proibida (0,4–0,8 V). "
                f"O estado do regulador é indefinido nessa faixa.",
                ids, f"Verifique o divisor/filtro do enable em {b['en']}.", [b["en"]]))

        # BUCK_FB_DIVIDER: confere o divisor contra a saída medida
        if b["fb"] and vout_v is not None:
            top = _divisor_top(ix, b["fb"])
            bot = _divisor_bottom(ix, b["fb"])
            if top and bot:
                r_top, r_bot = top[1], bot[1]
                ratio = r_bot / (r_top + r_bot)
                vfb = vout_v * ratio
                if vout_v > 0.5 and vfb < 0.4:
                    out.append(_finding(
                        "BUCK_FB_DIVIDER", "warn",
                        f"{b['ic']}: com saída {vout_v:g} V, o divisor {top[0]}/{bot[0]} entrega "
                        f"{vfb:.3f} V no pino FB — abaixo da referência típica (~0,6 V). "
                        f"O regulador não deveria estar em regulação nesse ponto.",
                        ids, f"Confira os valores de {top[0]} e {bot[0]} e a tensão em {b['fb']}.",
                        [b["fb"], b["vout"]]))
    return out


# --------------------------------------------------------------------------- #
# Família B — Divisores resistivos
# --------------------------------------------------------------------------- #
def check_dividers(ix: BoardIndex, items: dict[str, list[dict]]) -> list[dict]:
    """Para cada nó com resistor para GND e resistor para um rail medido, confere o divisor."""
    from .semantics import decode_value
    out = []
    for net, pins in ix.b.nets.items():
        if ix.is_ground(net):
            continue
        measured = _volts(items, net)
        if measured is None:
            continue
        bot = _divisor_bottom(ix, net)
        if not bot:
            continue
        top = _divisor_top(ix, net)
        if not top:
            continue
        r_top, r_bot, src = top[1], bot[1], top[2]
        v_src = _volts(items, src)
        if v_src is None or v_src < 1.0:
            continue
        expect = v_src * r_bot / (r_top + r_bot)
        if abs(measured - expect) > max(0.35, 0.15 * expect):
            out.append(_finding(
                "DIVIDER", "warn",
                f"Divisor em {net}: {src} ({v_src:g} V) por {top[0]} ({r_top:g}Ω) e {bot[0]} ({r_bot:g}Ω) "
                f"deveria dar {expect:.2f} V, mas mede {measured:g} V. "
                f"Resistor fora do valor, aberto, ou carga no nó puxando a tensão.",
                _ids(items, net) + _ids(items, src),
                f"Meça {top[0]} e {bot[0]} fora do circuito (ou compare com o gêmeo de outro rail).",
                [net, src]))
    return out


# --------------------------------------------------------------------------- #
# Família C — LDO
# --------------------------------------------------------------------------- #
def check_ldos(ix: BoardIndex, items: dict[str, list[dict]]) -> list[dict]:
    """LDO: saída deve estar no nominal quando EN está alto e a entrada presente."""
    out = []
    for refdes, p in ix.b.parts.items():
        if ix.cls(refdes) != "ic":
            continue
        ldo_pins = [q for q in p.pins if q.net and re.search(r"LDO", q.net, re.I)]
        if not ldo_pins:
            continue
        en = next((q.net for q in p.pins if q.net and _EN_RE.search(q.net)), None)
        en_v = _volts(items, en) if en else None
        for q in ldo_pins:
            v = _volts(items, q.net)
            if v is None:
                continue
            hint = ix.net_info[q.net].voltage_hint if q.net in ix.net_info else None
            if en_v is not None and en_v > 0.8 and hint and v < 0.5 * hint:
                out.append(_finding(
                    "LDO_DEAD", "fault",
                    f"{refdes}: LDO habilitado (EN {en} = {en_v:g} V) mas a saída {q.net} mede {v:g} V "
                    f"(esperado ~{hint:g} V). LDO interno colapsado ou saída sobrecarregada.",
                    _ids(items, q.net) + _ids(items, en),
                    f"Meça a resistência de {q.net} para o GND e a corrente consumida.",
                    [q.net, en]))
            elif en_v is not None and en_v > 0.8 and hint and v >= 0.9 * hint:
                out.append(_finding(
                    "LDO_OK", "info",
                    f"{refdes}: LDO saudável — EN {en_v:g} V, saída {q.net} = {v:g} V (~{hint:g} V nominal).",
                    _ids(items, q.net), "", [q.net]))
    return out


# --------------------------------------------------------------------------- #
# Família D — Sanidade da própria medição
# --------------------------------------------------------------------------- #
def check_measurement_sanity(ix: BoardIndex, items: dict[str, list[dict]]) -> list[dict]:
    out = []
    for net, lst in items.items():
        info = ix.net_info.get(net)
        hint = info.voltage_hint if info else None

        # MODE_SUSPECT: valor na faixa de queda de diodo num rail que deveria ser alto
        for it in lst:
            v = _to_float(it.get("value"))
            if v is None or it.get("kind") != "voltage":
                continue
            if it.get("mode") == "diode":
                out.append(_finding(
                    "MODE_SUSPECT", "warn",
                    f"Medição #{it['id']} em {net} foi registrada no modo DIODO ({v:g} V). "
                    f"Isso é queda de junção, não tensão de operação — não use como tensão do rail.",
                    [it["id"]],
                    "Refaça em V DC.", [net]))
            elif hint and hint >= 3.0 and 0.3 <= v <= 0.7 and it.get("mode", "vdc") == "vdc":
                out.append(_finding(
                    "MODE_SUSPECT", "warn",
                    f"Medição #{it['id']}: {v:g} V em {net}, um rail de ~{hint:g} V. "
                    f"Essa faixa (0,3–0,7 V) é exatamente a queda de diodo de um rail saudável — "
                    f"confirme que o multímetro estava em V DC e não em modo diodo.",
                    [it["id"]], "Repita a medição em V DC, em dois pontos diferentes da mesma rede.",
                    [net]))

        # GND_REF: tensão em rede de GND
        if info and info.kind == "ground":
            for it in lst:
                v = _to_float(it.get("value"))
                if it.get("kind") == "voltage" and v is not None and abs(v) > GND_TOL:
                    out.append(_finding(
                        "GND_REF", "warn",
                        f"Medição #{it['id']}: {v:g} V numa rede de GND ({net}). "
                        f"Ponta de referência errada ou GND flutuando.",
                        [it["id"]], "Refaça com a ponta preta no GND da placa.", [net]))

        # OHM_ON_LIVE: resistência medida com a placa energizada
        for it in lst:
            if it.get("kind") == "resistance_to_gnd" and it.get("state") not in ("unpowered", "unknown"):
                out.append(_finding(
                    "OHM_ON_LIVE", "warn",
                    f"Medição #{it['id']}: resistência em {net} registrada no estado '{it['state']}'. "
                    f"Resistência só tem significado com a placa desenergizada.",
                    [it["id"]], "Repita com o adaptador e a bateria desconectados.", [net]))

        # SHORT_VS_VOLT: curto declarado mas há tensão no nó
        r = _ohms_to_gnd(items, net)
        v = _volts(items, net)
        if r is not None and v is not None and r < 5 and v > 1.0:
            out.append(_finding(
                "SHORT_VS_VOLT", "fault",
                f"{net}: resistência ao GND de {r:g}Ω (curto) e ao mesmo tempo {v:g} V medidos. "
                f"Impossível — ou a resistência foi medida com a placa ligada, ou a tensão está errada.",
                _ids(items, net), "Refaça a resistência desenergizado.", [net]))

        # DUP_CONFLICT: mesma rede, mesmo estado, valores divergentes
        volts = [i for i in lst if i.get("kind") == "voltage" and i.get("mode", "vdc") == "vdc"]
        by_state: dict[str, list[dict]] = defaultdict(list)
        for i in volts:
            by_state[i.get("state", "unknown")].append(i)
        for state, group in by_state.items():
            vals = [(i["id"], _to_float(i.get("value"))) for i in group]
            vals = [(i, v) for i, v in vals if v is not None]
            if len(vals) < 2:
                continue
            lo = min(v for _, v in vals)
            hi = max(v for _, v in vals)
            if hi - lo > max(0.5, 0.25 * max(abs(hi), 1e-9)):
                out.append(_finding(
                    "DUP_CONFLICT", "warn",
                    f"{net}: leituras divergentes no mesmo estado '{state}': "
                    + ", ".join(f"#{i}={v:g} V" for i, v in vals)
                    + ". Uma delas está errada (ponto diferente, modo diferente ou medição instável).",
                    [i for i, _ in vals], "Refaça as duas no mesmo ponto e no mesmo modo.", [net]))
    return out


# --------------------------------------------------------------------------- #
# Entrada principal
# --------------------------------------------------------------------------- #
def check_physics(ix: BoardIndex, items: list[dict], only_contradictions: bool = False) -> dict:
    by_net = _by_net(ix, items)
    findings: list[dict] = []
    findings += check_bucks(ix, by_net)
    findings += check_dividers(ix, by_net)
    findings += check_ldos(ix, by_net)
    findings += check_measurement_sanity(ix, by_net)

    if only_contradictions:
        findings = [f for f in findings if f["severity"] in ("fault", "warn")]

    order = {"fault": 0, "warn": 1, "info": 2}
    findings.sort(key=lambda f: order.get(f["severity"], 3))
    counts = defaultdict(int)
    for f in findings:
        counts[f["severity"]] += 1
    return {
        "findings": findings,
        "counts": dict(counts),
        "bucks_detected": detect_bucks(ix),
        "measurements_considered": sum(len(v) for v in by_net.values()),
        "note": "Regras de circuito sobre o netlist. 'fault' = conjunto de leituras fisicamente impossível "
                "ou falha clara; 'warn' = inconsistência que precisa de confirmação.",
    }
