"""Qual medição fazer em seguida.

A habilidade de bancada é escolher o teste que divide o espaço de hipóteses ao
meio. Este módulo faz isso de forma explícita: para cada hipótese aberta, quais
pontos de medição a confirmam e quais a refutam, e quanto cada ponto ainda
discrimina dado o que já foi medido.

Não inventa hipótese: trabalha sobre o ledger (hypotheses.py) e sobre as
contradições de física (physics.py).
"""
from __future__ import annotations

from collections import defaultdict

from .index import BoardIndex
from .physics import check_physics, detect_bucks
from .measurements import _target_net


def _measured_nets(ix: BoardIndex, items: list[dict]) -> set[str]:
    out = set()
    for it in items:
        if it.get("confidence") == "invalid":
            continue
        net = it.get("resolved_net") or _target_net(ix, it.get("target", ""))
        if net:
            out.add(net)
    return out


def _focus_nets(ix: BoardIndex, items: list[dict], hypotheses: list[dict]) -> set[str]:
    """Redes que importam agora: as das contradições e das hipóteses abertas, mais a vizinhança."""
    focus: set[str] = set()
    phys = check_physics(ix, items, only_contradictions=True)
    for f in phys["findings"]:
        focus.update(f.get("nets", []))
    for h in hypotheses:
        if h.get("verdict") != "open":
            continue
        test = (h.get("test") or "").strip()
        if not test:
            continue
        net = _target_net(ix, test.split()[0])
        if net:
            focus.add(net)
    # vizinhança de 1 salto: o que está ligado por elemento de série
    from .trace import _edges
    near = set(focus)
    for e in _edges(ix):
        if e["from"] in focus:
            near.add(e["to"])
        if e["to"] in focus:
            near.add(e["from"])
    return near


def _candidate_points(ix: BoardIndex, items: list[dict], focus: set[str] | None = None) -> list[dict]:
    """Pontos de medição úteis, com o que cada um revela."""
    done = _measured_nets(ix, items)
    focus = focus or set()
    pts = []

    def add(net: str, why: str, weight: float, kind: str = "voltage", allow_repeat: bool = False):
        if not net:
            return
        repeat = net in done
        if repeat and not allow_repeat:
            return
        info = ix.net_info.get(net)
        pts.append({
            "net": net,
            "kind": kind,
            "why": why,
            "weight": weight,
            "repeat": repeat,
            "in_focus": net in focus,
            "expected": info.voltage_hint if info else None,
            "state_hint": info.state_hint if info else None,
            "caps": ix.count_caps_to_ground(net),
        })

    # 1) nós de buck: os pontos que decidem se o regulador funciona.
    # Bucks fora do foco entram com peso baixo — só viram sugestão se não houver
    # nada mais relevante (não se mede o rail de 1,8 V para achar defeito no de 5 V).
    for b in detect_bucks(ix):
        in_focus = bool({b["lx"], b["vout"], b["bst"], b["vcc"], b["en"]} & focus)
        scale = 1.0 if in_focus else 0.25
        add(b["lx"], f"nó de chaveamento de {b['ic']} — diz se o buck está acionando", 10.0 * scale)
        add(b["vout"], f"saída de {b['ic']} — tensão final do rail", 9.0 * scale)
        if b["bst"]:
            add(b["bst"], f"bootstrap de {b['ic']} — BST deve ser LX + VCC; aberto mata o lado alto", 8.5 * scale)
        if b["vcc"]:
            add(b["vcc"], f"bias interno de {b['ic']} — alimenta o driver do lado alto", 7.0 * scale)
        if b["en"]:
            add(b["en"], f"enable de {b['ic']} — abaixo de 0,8 V o buck fica desligado", 7.5 * scale)
        if b["fb"]:
            add(b["fb"], f"realimentação de {b['ic']} — confere o divisor", 6.0 * scale)

    # 2) contradições de física: o ponto que a resolve. Repetir uma medição
    # contraditória é justamente o que se quer (refazer no modo certo).
    phys = check_physics(ix, items, only_contradictions=True)
    for f in phys["findings"]:
        for net in f.get("nets", []):
            add(net, f"resolve a contradição {f['rule']}", 9.5, allow_repeat=True)

    # 3) enable/sequenciamento: sinais de controle ainda não medidos
    for net, pins in ix.b.nets.items():
        info = ix.net_info.get(net)
        if not info or "enable" not in (info.tags or []):
            continue
        if len(pins) <= 6:
            add(net, "sinal de enable — define se o estágio seguinte liga", 5.0)

    # dedupe por rede, mantendo o maior peso
    best: dict[str, dict] = {}
    for p in pts:
        cur = best.get(p["net"])
        if not cur or p["weight"] > cur["weight"]:
            best[p["net"]] = p
    return sorted(best.values(), key=lambda p: -p["weight"])


def suggest_next_test(ix: BoardIndex, items: list[dict], hypotheses: list[dict] | None = None,
                      limit: int = 8) -> dict:
    """Ranqueia as próximas medições por poder de discriminação."""
    hypotheses = hypotheses or []
    open_hyps = [h for h in hypotheses if h.get("verdict") == "open"]
    focus = _focus_nets(ix, items, hypotheses)
    pts = _candidate_points(ix, items, focus)

    # Hipóteses abertas que citam um teste explícito ganham prioridade máxima:
    # o técnico (ou a IA) já decidiu que aquele ponto discrimina.
    boosted = defaultdict(float)
    for h in open_hyps:
        test = (h.get("test") or "").strip()
        if not test:
            continue
        net = _target_net(ix, test.split()[0]) if test else None
        if net:
            boosted[net] += 12.0

    for p in pts:
        p["weight"] += boosted.get(p["net"], 0.0)
        p["answers_hypotheses"] = [h["claim"] for h in open_hyps
                                   if p["net"] and p["net"] in (h.get("test") or "")]
    pts.sort(key=lambda p: -p["weight"])

    phys = check_physics(ix, items, only_contradictions=True)
    return {
        "next_tests": pts[:limit],
        "open_hypotheses": [h["claim"] for h in open_hyps],
        "contradictions_pending": [f["rule"] for f in phys["findings"]],
        "already_measured_nets": sorted(_measured_nets(ix, items)),
        "note": "Peso = quanto o ponto discrimina dado o que já foi medido. Pontos que respondem a uma "
                "hipótese aberta do ledger vêm primeiro. Meça em V DC salvo indicação contrária.",
    }
