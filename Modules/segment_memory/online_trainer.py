"""Treinamento online periódico do modelo de importância (Estágio 3+).

O modelo é re-treinado periodicamente com todas as amostras acumuladas no
buffer de treino, não via SGD puro (que sofre esquecimento catastrófico com
poucas amostras). Cada ciclo:

1. Coleta amostras novas do buffer (feature_json, label, censored, weight)
2. Re-treina LogisticRegression + calibração isotônica sobre TODOS os dados
3. Escolhe limiar por custo assimétrico (COST_FALSE_NEGATIVE=5)
4. Gravam artefato JSON versionado (importance_v{N}.json)
5. A API recarrega o modelo automaticamente no próximo processo_turn()

Gatilhos:
- A cada N novas amostras (AVA_IMPORTANCE_RETRAIN_EVERY_SAMPLES, default 100)
- A cada X horas (AVA_IMPORTANCE_RETRAIN_EVERY_HOURS, default 24)

O estado de retreinamento é persistido em:
- importance_training_samples.artifact_version (qual versão consumiu cada amostra)
- Uma tabela de controle (não necessária; usamos a versão máxima gravada)
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from Modules.memory.memory_db import MemoryDB
from Modules.segment_memory.importance import (
    ImportanceModel,
    calibrator_points,
    load_importance_model,
)


@dataclass
class TrainResult:
    trained: bool
    n_samples: int
    threshold: float
    artifact_path: str
    message: str


class OnlineImportanceTrainer:
    """Coletor de amostras e treinador periódico do modelo de importância."""

    def __init__(
        self,
        db: MemoryDB,
        model_dir: str | Path = "Modules/segment_memory/models",
        every_samples: int = 100,
        every_hours: float = 24.0,
        horizon_days: float = 30.0,
    ):
        self.db = db
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.every_samples = every_samples
        self.every_hours = every_hours
        self.horizon_days = horizon_days
        self._last_train_time = time.time()
        self._last_sample_count = self.db.importance_count_unlabeled()

    # ── Coleta de amostra ──────────────────────────────────────────────────
    def collect_sample(
        self,
        memory_id: int,
        turn_id: str,
        session_id: str,
        scope: str,
        features: list[float],
        label: int,
        censored: int = 0,
        weight: float = 1.0,
    ) -> int:
        """Grava uma amostra de treino no buffer.

        Chamado a cada turno após a recuperação, quando se sabe se um átomo
        foi usado ou não na resposta.
        """
        features_json = json.dumps(features, ensure_ascii=False)
        return self.db.importance_sample_add(
            memory_id=memory_id,
            turn_id=turn_id,
            session_id=session_id,
            scope=scope,
            features_json=features_json,
            label=label,
            censored=censored,
            weight=weight,
            artifact_version="",
        )

    # ── Treino ─────────────────────────────────────────────────────────────
    def should_retrain(self) -> bool:
        """Retorna True se deve disparar um novo ciclo de treino."""
        now = time.time()
        unlabeled = self.db.importance_count_unlabeled()
        samples_since_last = unlabeled - self._last_sample_count
        hours_since_last = (now - self._last_train_time) / 3600.0
        return (
            samples_since_last >= self.every_samples
            or hours_since_last >= self.every_hours
        )

    def _next_version(self, latest: str) -> int:
        """Extrai o número da versão mais recente e retorna o próximo."""
        if not latest:
            return 0
        try:
            return int(latest.split("_v")[1]) + 1
        except (ValueError, IndexError):
            return 1

    def retrain(self, force: bool = False) -> TrainResult:
        """Executa o ciclo de treino se houver novas amostras.

        Se force=True, treina mesmo sem novas amostras (útil para testes).
        """
        if not force and not self.should_retrain():
            return TrainResult(
                trained=False,
                n_samples=0,
                threshold=0.0,
                artifact_path="",
                message="sem novas amostras suficientes",
            )

        rows = self.db.importance_all_samples()
        pending_ids = [r["id"] for r in rows if (r["artifact_version"] or "") == ""]
        if rows and not pending_ids and not force:
            return TrainResult(
                trained=False,
                n_samples=0,
                threshold=0.0,
                artifact_path="",
                message="nenhuma amostra nova",
            )
        if not rows and not force:
            return TrainResult(
                trained=False,
                n_samples=0,
                threshold=0.0,
                artifact_path="",
                message="nenhuma amostra nova",
            )

        X_list, y_list, w_list, groups = [], [], [], []
        for row in rows:
            if int(row["censored"] or 0) == 1:
                continue  # censurado não entra no treino (nem como negativo)
            try:
                features = json.loads(row["features_json"])
            except (json.JSONDecodeError, TypeError):
                continue
            X_list.append(features)
            y_list.append(int(row["label"]))
            w_list.append(float(row["weight"] or 1.0))
            groups.append(str(row["turn_id"] or "unknown"))

        if len(X_list) < 5 and not force:
            return TrainResult(
                trained=False,
                n_samples=len(X_list),
                threshold=0.0,
                artifact_path="",
                message="poucas amostras (mín 5)",
            )
        if len(set(y_list)) < 2:
            return TrainResult(
                trained=False,
                n_samples=len(X_list),
                threshold=0.0,
                artifact_path="",
                message="classe única; aguardando amostras usadas e não usadas",
            )

        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=int)
        w = np.array(w_list, dtype=float)

        # Treina com TODAS as amostras acumuladas (evita esquecimento)
        try:
            model, threshold = self._train(X, y, w, groups)
        except Exception as exc:  # noqa: BLE001
            return TrainResult(
                trained=False,
                n_samples=len(X_list),
                threshold=0.0,
                artifact_path="",
                message=f"falha no treino: {type(exc).__name__}: {exc}",
            )

        # Versão do artefato: próxima sequência
        latest = self.db.importance_latest_version()
        next_version = self._next_version(latest)
        if next_version == 0:
            next_version = 1

        artifact_path = self.model_dir / f"importance_v{next_version}.json"
        cal = model.calibrator
        f_x, f_y = calibrator_points(cal)
        artifact = {
            "model_type": "LogisticRegression",
            "threshold": threshold,
            "coef": model.coef_.tolist(),
            "intercept": model.intercept_.tolist(),
            "calibrator": {
                "type": "IsotonicRegression",
                "X_min": [float(np.atleast_1d(cal.X_min_)[0])],
                "X_max": [float(np.atleast_1d(cal.X_max_)[0])],
                "f_x": f_x,
                "f_y": f_y,
            },
            "authority": "veto",
            "feature_names": [
                "length_chars", "ordinal", "has_deictic", "antecedent_found",
                "novelty_vs_graph", "topic_cluster", "role_user", "session_age_days"
            ],
            "feature_version": "importance_v1",
            "trained_at": time.time(),
            "n_train": len(X_list),
            "cost_false_negative": 5.0,
            "impressions_min": 3,
            "horizon_days": self.horizon_days,
        }
        artifact_path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2))

        # Marca amostras novas como consumidas por esta versão
        self.db.importance_mark_version(next_version, pending_ids)
        self._last_train_time = time.time()
        self._last_sample_count = self.db.importance_count_unlabeled()

        return TrainResult(
            trained=True,
            n_samples=len(X_list),
            threshold=threshold,
            artifact_path=str(artifact_path),
            message="treino concluído",
        )

    def _train(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, groups: list[str]):
        """Treina LogisticRegression + calibração isotônica com limiar por custo.

        Usa GroupKFold por turno para predições fora da amostra (calibração e
        limiar não veem os próprios rótulos). Poucos turnos → fallback in-sample.
        """
        from sklearn.isotonic import IsotonicRegression
        from sklearn.linear_model import LogisticRegression

        y = np.asarray(y, dtype=int)
        if len(np.unique(y)) < 2:
            raise ValueError("classe única no treino")

        unique_groups = len(set(groups))
        k = min(5, unique_groups)
        oof = np.zeros(len(y))
        if k >= 2:
            from sklearn.model_selection import GroupKFold

            gkf = GroupKFold(n_splits=k)
            garr = np.asarray(groups)
            for tr, te in gkf.split(X, y, garr):
                if len(np.unique(y[tr])) < 2:
                    oof[te] = float(y[tr].mean())
                    continue
                clf = LogisticRegression(
                    class_weight="balanced", C=0.1, max_iter=1000, solver="lbfgs"
                )
                clf.fit(X[tr], y[tr], sample_weight=w[tr])
                oof[te] = clf.predict_proba(X[te])[:, 1]
        else:
            base = LogisticRegression(
                class_weight="balanced", C=0.1, max_iter=1000, solver="lbfgs"
            )
            base.fit(X, y, sample_weight=w)
            oof = base.predict_proba(X)[:, 1]

        ir = IsotonicRegression(out_of_bounds="clip")
        calibrated = ir.fit_transform(oof, y)

        thresholds = np.linspace(0.01, 0.99, 99)
        costs = []
        for t in thresholds:
            pred = (calibrated >= t).astype(int)
            fn = int(np.sum((y == 1) & (pred == 0)))
            fp = int(np.sum((y == 0) & (pred == 1)))
            costs.append(5.0 * fn + fp)
        best_threshold = float(thresholds[int(np.argmin(costs))])

        final = LogisticRegression(
            class_weight="balanced", C=0.1, max_iter=1000, solver="lbfgs"
        )
        final.fit(X, y, sample_weight=w)
        final_calibrated = IsotonicRegression(out_of_bounds="clip")
        final_calibrated.fit(final.predict_proba(X)[:, 1], y)
        final.calibrator = final_calibrated  # type: ignore[attr-defined]
        return final, best_threshold

    def load_current_model(self) -> Optional[ImportanceModel]:
        """Carrega o artefato mais recente, se existir."""
        latest = self.db.importance_latest_version()
        if not latest:
            return None
        # Busca o arquivo mais recente por versão numérica
        candidates = sorted(
            self.model_dir.glob("importance_v*.json"),
            key=lambda p: int(p.stem.split("_v")[1]) if "_v" in p.stem else 0,
        )
        if not candidates:
            return None
        latest_path = candidates[-1]
        return load_importance_model(str(latest_path))


def train_once(db: MemoryDB, model_dir: str | Path = "Modules/segment_memory/models") -> TrainResult:
    """Conveniência: treina uma vez agora."""
    trainer = OnlineImportanceTrainer(db, model_dir=model_dir)
    return trainer.retrain(force=True)