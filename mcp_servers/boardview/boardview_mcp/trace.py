"""Caminho de alimentação: da fonte até as cargas, com direção inferida.

`trace_connectivity` responde "existe caminho entre A e B". Este módulo responde
outra pergunta, a de bancada: "de onde vem a energia deste rail e o que ele
alimenta, em que ordem". A direção é inferida pela topologia (indutor, ferrite,
fusível, jumper, FET, diodo) e pelo nome das redes, não pelo arquivo.
"""
from __future__ import annotations

import re
from collections import defaultdict, deque

from .index import BoardIndex
from .semantics import SERIES_CLASSES

# Classes que conduzem energia em série (a direção é inferida, não a do arquivo).
POWER_SERIES = {"inductor", "ferrite_bead", "fuse", "jumper", "resistor", "mosfet", "diode"}

# Redes de entrada: nome indica origem de energia.
_SOURCE_RE = re.compile(r"^(\+?19V|\+?DCIN|DC_?IN|ADAPTER|VBUS|VSYS|BATT|DCBATOUT|PWR_?DC)", re.I)
# Redes de saída: nome indica rail gerado.
_RAIL_RE = re.compile(r"^\+?\d+D?\d*V|^VCC|^VDD|^VIN|^3V3|^5V0", re.I)


_LX_RE = re.compile(r"(^|_)LX(_|$)|SWITCH|_SW$|PHASE", re.I)


def _direction(ix: BoardIndex, net_a: str, net_b: str, cls: str) -> tuple[str, str]:
    """Devolve (origem, destino) para uma aresta entre duas redes.

    Ordem de precedência: nome de origem de energia > nó de chaveamento (LX) >
    tensão inferida pelo nome > contagem de capacitores (mais caps = saída).
    """
    a_src = bool(_SOURCE_RE.search(net_a))
    b_src = bool(_SOURCE_RE.search(net_b))
    if a_src and not b_src:
        return net_a, net_b
    if b_src and not a_src:
        return net_b, net_a
    # nó de chaveamento é sempre a entrada do elemento de série (indutor, ferrite)
    a_lx = bool(_LX_RE.search(net_a))
    b_lx = bool(_LX_RE.search(net_b))
    if a_lx and not b_lx:
        return net_a, net_b
    if b_lx and not a_lx:
        return net_b, net_a
    # tensão inferida pelo nome (maior -> menor)
    va = ix.net_info.get(net_a).voltage_hint if net_a in ix.net_info else None
    vb = ix.net_info.get(net_b).voltage_hint if net_b in ix.net_info else None
    if va and vb and va != vb:
        return (net_a, net_b) if va > vb else (net_b, net_a)
    # mais capacitores = lado da carga/saída
    ca = ix.count_caps_to_ground(net_a)
    cb = ix.count_caps_to_ground(net_b)
    if ca != cb:
        return (net_b, net_a) if ca > cb else (net_a, net_b)
    return net_a, net_b


def _edges(ix: BoardIndex) -> list[dict]:
    """Arestas de série entre redes, com direção inferida."""
    out = []
    for refdes, p in ix.b.parts.items():
        cls = ix.cls(refdes)
        if cls not in POWER_SERIES:
            continue
        nets = sorted({q.net for q in p.pins if q.net and not ix.is_ground(q.net)})
        if len(nets) < 2:
            continue
        for i in range(len(nets)):
            for j in range(i + 1, len(nets)):
                a, b = nets[i], nets[j]
                src, dst = _direction(ix, a, b, cls)
                out.append({"from": src, "to": dst, "part": refdes, "class": cls,
                            "value": p.value, "pins": [a, b]})
    return out


def _vin_of(ix: BoardIndex, ic: str, lx_net: str) -> str | None:
    """Rede de entrada (VIN) de um regulador, a partir do nó de chaveamento."""
    p = ix.b.parts.get(ic)
    if not p:
        return None
    cands = []
    for q in p.pins:
        if not q.net or q.net == lx_net or ix.is_ground(q.net):
            continue
        if _LX_RE.search(q.net) or re.search(r"BST|BOOT|_FB|EN\d|LDO|SPOK|NC_", q.net, re.I):
            continue
        info = ix.net_info.get(q.net)
        if info and info.kind == "power":
            cands.append((info.voltage_hint or 0, q.net))
    if not cands:
        return None
    cands.sort(reverse=True)
    return cands[0][1]


def trace_net(ix: BoardIndex, net: str, up_hops: int = 6, down_hops: int = 4,
              max_loads: int = 40) -> dict:
    """Sobe até a fonte de energia e desce até as cargas, a partir de uma rede."""
    if net not in ix.b.nets:
        up = {n.upper(): n for n in ix.b.nets}
        if net.upper() not in up:
            raise KeyError(f"Rede '{net}' não existe.")
        net = up[net.upper()]

    edges = _edges(ix)
    fwd: dict[str, list[dict]] = defaultdict(list)
    rev: dict[str, list[dict]] = defaultdict(list)
    for e in edges:
        fwd[e["from"]].append(e)
        rev[e["to"]].append(e)

    # --- subida: cadeia de alimentação até a origem ---
    # Atravessa elementos de série E o próprio regulador: quando a rede atual é
    # um nó de chaveamento (LX), a entrada é o VIN do CI que a gera.
    chain = []
    seen = {net}
    cur = net
    for _ in range(up_hops):
        ups = [e for e in rev.get(cur, []) if e["from"] not in seen]
        if ups:
            # prefere a aresta cuja origem parece fonte de energia
            ups.sort(key=lambda e: (not bool(_SOURCE_RE.search(e["from"])), e["class"] != "inductor"))
            e = ups[0]
            chain.append({"from": e["from"], "to": e["to"], "through": e["part"],
                          "class": e["class"], "value": e["value"]})
            seen.add(e["from"])
            cur = e["from"]
            continue
        # sem elemento de série: se é nó de chaveamento, sobe pelo CI
        if _LX_RE.search(cur):
            ic = next((pin.part for pin in ix.b.nets.get(cur, [])
                       if ix.cls(pin.part) == "ic"), None)
            if not ic:
                break
            vin = _vin_of(ix, ic, cur)
            if not vin or vin in seen:
                break
            chain.append({"from": vin, "to": cur, "through": ic,
                          "class": "ic", "value": "regulador"})
            seen.add(vin)
            cur = vin
            continue
        break

    # --- descida: o que este rail alimenta ---
    loads = []
    dq = deque([(net, 0)])
    visited = {net}
    while dq and len(loads) < max_loads:
        n, depth = dq.popleft()
        if depth >= down_hops:
            continue
        for e in fwd.get(n, []):
            if e["to"] in visited:
                continue
            visited.add(e["to"])
            loads.append({"net": e["to"], "through": e["part"], "class": e["class"],
                          "value": e["value"], "depth": depth + 1})
            dq.append((e["to"], depth + 1))

    # --- consumidores diretos (ICs e conectores ligados nesta rede) ---
    consumers = []
    for pin in ix.b.nets.get(net, []):
        cls = ix.cls(pin.part)
        if cls in ("ic", "connector", "mosfet"):
            consumers.append({"refdes": pin.part, "class": cls, "pin": pin.name})
    consumers.sort(key=lambda c: c["refdes"])

    info = ix.net_info.get(net)
    return {
        "net": net,
        "kind": info.kind if info else None,
        "voltage_hint": info.voltage_hint if info else None,
        "state_hint": info.state_hint if info else None,
        "source_chain": chain,
        "source": chain[-1]["from"] if chain else net,
        "downstream": loads,
        "direct_consumers": consumers[:max_loads],
        "direct_consumer_count": len(consumers),
        "caps_to_ground": ix.count_caps_to_ground(net),
        "note": "Direção inferida por topologia e nome de rede, não pelo arquivo. "
                "'source_chain' sobe até a origem; 'downstream' desce pelos elementos de série.",
    }
