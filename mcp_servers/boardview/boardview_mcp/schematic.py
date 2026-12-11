"""Bloco de circuito em volta de uma rede, montado a partir do netlist.

O texto extraído de um PDF de esquemático é posicional e frágil: colunas viram
linhas de 400 caracteres e a associação entre rótulo e componente se perde.
O netlist, por outro lado, é exato. Então o bloco é montado do netlist e o
texto do esquemático entra apenas como contexto bruto, quando disponível.
"""
from __future__ import annotations

import re
from collections import defaultdict

from .index import BoardIndex
from .semantics import decode_value

PASSIVE_CLASSES = {"resistor", "capacitor", "capacitor_polarized", "inductor",
                   "ferrite_bead", "fuse", "thermistor", "diode", "mosfet", "transistor"}


def _value_of(ix: BoardIndex, refdes: str) -> dict:
    p = ix.b.parts[refdes]
    cls = ix.cls(refdes)
    dec = decode_value(p.value, cls)
    pretty = dec.get("pretty")
    return {"refdes": refdes, "class": cls, "raw": p.value,
            "decoded": pretty or None, "trustworthy": bool(pretty)}


def _schematic_context(net: str, schematic_path: str | None, window: int = 3) -> list[str]:
    """Linhas do dump do esquemático que mencionam a rede (contexto bruto)."""
    if not schematic_path:
        return []
    try:
        with open(schematic_path, encoding="utf-8", errors="ignore") as fh:
            lines = fh.readlines()
    except OSError:
        return []
    hits = []
    for i, line in enumerate(lines):
        if net in line:
            lo = max(0, i - window)
            hi = min(len(lines), i + window + 1)
            for j in range(lo, hi):
                text = re.sub(r"\s+", " ", lines[j]).strip()
                if text:
                    hits.append(f"L{j+1}: {text[:200]}")
            if len(hits) > 40:
                break
    return hits[:40]


def schematic_block(ix: BoardIndex, net: str, schematic_path: str | None = None) -> dict:
    """Bloco estruturado do circuito em volta de `net`."""
    if net not in ix.b.nets:
        up = {n.upper(): n for n in ix.b.nets}
        if net.upper() not in up:
            raise KeyError(f"Rede '{net}' não existe.")
        net = up[net.upper()]

    info = ix.net_info.get(net)
    pins = ix.b.nets.get(net, [])

    # Agrupa por componente
    by_part: dict[str, list] = defaultdict(list)
    for q in pins:
        by_part[q.part].append(q)

    ics, passives, connectors, misc = [], [], [], []
    for refdes, qs in sorted(by_part.items()):
        cls = ix.cls(refdes)
        entry = {
            "refdes": refdes,
            "class": cls,
            "pins_on_net": [q.name for q in qs],
            "side": ix.b.parts[refdes].side,
        }
        if cls == "ic":
            # redes do outro lado do CI: dá o contexto do bloco
            others = sorted({q.net for q in ix.b.parts[refdes].pins
                             if q.net and q.net != net and not ix.is_ground(q.net)})
            entry["other_nets"] = others[:14]
            ics.append(entry)
        elif cls in PASSIVE_CLASSES:
            entry.update(_value_of(ix, refdes))
            # para passivos de 2 pinos, mostra a rede do outro lado
            p = ix.b.parts[refdes]
            if len(p.pins) == 2:
                peer = next((q.net for q in p.pins if q.net and q.net != net), None)
                entry["other_net"] = peer
                entry["to_ground"] = ix.is_ground(peer) if peer else False
            passives.append(entry)
        elif cls == "connector":
            connectors.append(entry)
        else:
            misc.append(entry)

    # Sub-blocos: redes vizinhas que também têm CI (o "resto" do circuito)
    neighbors = sorted({e["other_net"] for e in passives
                        if e.get("other_net") and not e.get("to_ground")})

    return {
        "net": net,
        "kind": info.kind if info else None,
        "voltage_hint": info.voltage_hint if info else None,
        "state_hint": info.state_hint if info else None,
        "tags": info.tags if info else [],
        "pin_count": len(pins),
        "caps_to_ground": ix.count_caps_to_ground(net),
        "ics": ics,
        "passives": passives,
        "connectors": connectors,
        "other": misc,
        "adjacent_nets": neighbors[:20],
        "schematic_context": _schematic_context(net, schematic_path),
        "note": "Estrutura derivada do netlist (exata). 'schematic_context' é texto bruto do PDF, "
                "posicional e não confiável para associação — use só como pista.",
    }
