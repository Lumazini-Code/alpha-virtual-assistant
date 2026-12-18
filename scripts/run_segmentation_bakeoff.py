"""Compara segmentadores de fronteira em um corpus PT-BR anotado.

Uso típico:
  .conda/bin/python scripts/run_segmentation_bakeoff.py \
      --pysbd-path /caminho/para/pysbd

Nada aqui escreve no grafo de memória.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from Modules.segment_memory.benchmark import load_cases, run_bakeoff, run_e5_loo
from Modules.segment_memory.segmenters import (
    HeuristicSegmenter,
    PysbdSegmenter,
    SatSegmenter,
    SegtokSegmenter,
)


def _build_segmenters(args: argparse.Namespace) -> list[object]:
    chosen = {name.strip() for name in args.only.split(",")} if args.only else None
    result: list[object] = []
    if chosen is None or "heuristic" in chosen:
        result.append(HeuristicSegmenter())
    if chosen is None or "segtok" in chosen:
        try:
            result.append(SegtokSegmenter())
        except ImportError:
            print("[skip] segtok não instalado")
    if chosen is None or "pysbd" in chosen:
        try:
            result.append(PysbdSegmenter(args.pysbd_path))
        except ImportError:
            print("[skip] pysbd não instalado (use --pysbd-path)")
        except ValueError as exc:
            print(f"[skip] pysbd sem suporte a português: {exc}")
    for style in args.sat_lora.split(","):
        style = style.strip()
        if not style or (chosen is not None and "sat" not in chosen):
            continue
        try:
            result.append(
                SatSegmenter(
                    args.wtpsplit_path,
                    "sat-3l",
                    args.sat_threshold,
                    style,
                    args.sat_language,
                )
            )
        except ImportError:
            print("[skip] wtpsplit não instalado (use --wtpsplit-path)")
        except Exception as exc:
            print(f"[skip] LoRA {style} indisponível: {type(exc).__name__}: {exc}")
    if args.sat_lora_path and (chosen is None or "sat" in chosen):
        try:
            result.append(
                SatSegmenter(
                    args.wtpsplit_path,
                    "sat-3l",
                    args.sat_threshold,
                    lora_path=args.sat_lora_path,
                )
            )
        except ImportError:
            print("[skip] wtpsplit não instalado (use --wtpsplit-path)")
        except Exception as exc:
            print(f"[skip] LoRA local indisponível: {type(exc).__name__}: {exc}")
    for model_name in args.sat_model.split(","):
        model_name = model_name.strip()
        if not model_name or (chosen is not None and "sat" not in chosen):
            continue
        try:
            result.append(SatSegmenter(args.wtpsplit_path, model_name, args.sat_threshold))
        except ImportError:
            print("[skip] wtpsplit não instalado (use --wtpsplit-path)")
        except Exception as exc:
            print(f"[skip] SaT {model_name} indisponível: {type(exc).__name__}: {exc}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixture",
        default=str(REPO_ROOT / "Modules" / "segment_memory" / "fixtures" / "segmentation_ptbr.json"),
    )
    parser.add_argument("--pysbd-path", default=None)
    parser.add_argument("--wtpsplit-path", default=None)
    parser.add_argument("--sat-model", default="sat-1l-sm,sat-3l-sm")
    parser.add_argument("--sat-threshold", type=float, default=0.5)
    parser.add_argument("--sat-lora", default="")
    parser.add_argument("--sat-lora-path", default=None)
    parser.add_argument("--sat-language", default="pt")
    parser.add_argument("--model-dir", default=str(REPO_ROOT / "Modules" / "Models" / "multilingual-e5-small"))
    parser.add_argument("--tolerance", type=int, default=2)
    parser.add_argument("--only", default="")
    parser.add_argument("--skip-e5", action="store_true")
    parser.add_argument("--e5-threshold", type=float, default=0.5)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--report", default="")
    args = parser.parse_args()

    cases = load_cases(args.fixture)
    if args.max_cases:
        cases = cases[: args.max_cases]

    report: dict[str, dict] = run_bakeoff(cases, _build_segmenters(args), args.tolerance)
    if not args.skip_e5 and (not args.only or "e5_boundary" in args.only):
        try:
            report["e5_boundary_loo"] = run_e5_loo(
                cases, args.model_dir, args.tolerance, args.e5_threshold
            )
        except Exception as exc:
            print(f"[skip] classificador E5 indisponível: {type(exc).__name__}: {exc}")

    def print_table(title: str, style: str | None) -> None:
        print(f"\n{title}")
        header = f"{'segmentador':<20} {'P':>7} {'R':>7} {'F1micro':>9} {'F1macro':>9} {'casos':>6}"
        print(header)
        print("-" * len(header))
        for name, data in report.items():
            s = data["summary"] if style is None else data["by_style"].get(style)
            if not s:
                continue
            print(
                f"{name:<20} {s['micro_precision']:>7.3f} {s['micro_recall']:>7.3f} "
                f"{s['micro_f1']:>9.3f} {s['macro_f1']:>9.3f} {s['cases']:>6}"
            )

    print_table("Todos os casos", None)
    for style in sorted({r.get("style", "punctuated") for d in report.values() for r in d["rows"]}):
        print_table(f"Estilo: {style}", style)

    print("\nPiores casos por F1:")
    for name, data in report.items():
        worst = sorted(data["rows"], key=lambda r: r["f1"])[:3]
        ids = ", ".join(f"{r['id']}({r['f1']:.2f})" for r in worst)
        print(f"  {name:<20} {ids}")

    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nRelatório: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
