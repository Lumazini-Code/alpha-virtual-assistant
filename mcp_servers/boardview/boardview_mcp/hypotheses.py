"""Ledger de hipóteses de diagnóstico.

Uma nota livre apodrece: ninguém relê, e o que foi refutado volta como se fosse
verdade. Uma hipótese registrada com o teste que a discrimina, a previsão e o
valor medido se auto-verifica — e o veredito fica auditável.

Formato de cada linha:
    claim        o que se suspeita
    test         a medição que distingue
    prediction   o que se espera medir SE a hipótese for verdadeira
    measured     o que foi medido
    verdict      supported | refuted | inconclusive | open

Persistido no mesmo diretório das medições, por placa.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

VERDICTS = ("open", "supported", "refuted", "inconclusive")


def data_dir() -> Path:
    d = Path(os.environ.get("BOARDVIEW_MCP_DATA", Path.home() / ".boardview_mcp"))
    d.mkdir(parents=True, exist_ok=True)
    return d


class HypothesisStore:
    def __init__(self, board_source: str):
        h = hashlib.sha1(os.path.abspath(board_source).encode()).hexdigest()[:10]
        self.path = data_dir() / f"{Path(board_source).stem[:40]}.{h}.hypotheses.json"
        self.items: list[dict] = []
        if self.path.exists():
            try:
                self.items = json.loads(self.path.read_text())
            except Exception:
                self.items = []

    def _save(self) -> None:
        self.path.write_text(json.dumps(self.items, ensure_ascii=False, indent=1))

    def add(self, claim: str, test: str = "", prediction: str = "",
            measurement_id: int | None = None, note: str = "") -> dict:
        if not claim.strip():
            raise ValueError("a hipótese precisa de um enunciado (claim)")
        item = {
            "id": max((i["id"] for i in self.items), default=0) + 1,
            "claim": claim.strip(),
            "test": test.strip(),
            "prediction": prediction.strip(),
            "measured": "",
            "verdict": "open",
            "measurement_id": measurement_id,
            "note": note,
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "closed_at": None,
        }
        self.items.append(item)
        self._save()
        return item

    def get(self, hid: int) -> dict:
        for it in self.items:
            if it["id"] == hid:
                return it
        raise KeyError(f"hipótese {hid} não existe")

    def resolve(self, hid: int, measured: str, verdict: str, note: str = "") -> dict:
        if verdict not in VERDICTS:
            raise ValueError(f"verdict inválido '{verdict}'. Use: {', '.join(VERDICTS)}")
        it = self.get(hid)
        it["measured"] = str(measured)
        it["verdict"] = verdict
        if note:
            it["note"] = note
        if verdict != "open":
            it["closed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self._save()
        return it

    def remove(self, ids: list[int] | None) -> int:
        before = len(self.items)
        self.items = [] if ids is None else [i for i in self.items if i["id"] not in ids]
        self._save()
        return before - len(self.items)

    def select(self, status: str | None = None) -> list[dict]:
        if status == "open":
            return [i for i in self.items if i["verdict"] == "open"]
        if status == "closed":
            return [i for i in self.items if i["verdict"] != "open"]
        return list(self.items)

    def summary(self) -> str:
        """Resumo compacto para injeção no estado da tarefa (sobrevive à compactação)."""
        if not self.items:
            return ""
        lines = []
        for it in self.items:
            mark = {"open": "?", "supported": "+", "refuted": "-", "inconclusive": "~"}[it["verdict"]]
            line = f"{mark} {it['claim']}"
            if it["test"]:
                line += f" (teste: {it['test']}"
                if it["prediction"]:
                    line += f", previsto: {it['prediction']}"
                if it["measured"]:
                    line += f", medido: {it['measured']}"
                line += ")"
            lines.append(line)
        return " | ".join(lines)
