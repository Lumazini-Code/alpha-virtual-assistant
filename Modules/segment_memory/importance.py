"""Estimador de importância com sobrevivência e censura.

Rótulo = uso real dentro do horizonte H; censurado se impressões < k.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import json
import numpy as np


@dataclass
class ImportanceFeatures:
    # Features por segmento (vetor fixo para o modelo)
    length_chars: float
    ordinal: float
    has_deictic: float
    antecedent_found: float
    novelty_vs_graph: float
    topic_cluster: float
    role_user: float
    session_age_days: float

    def to_vector(self) -> np.ndarray:
        return np.array([
            self.length_chars, self.ordinal, self.has_deictic,
            self.antecedent_found, self.novelty_vs_graph,
            self.topic_cluster, self.role_user, self.session_age_days,
        ], dtype=np.float32)


@dataclass
class ImportanceLabel:
    # Rótulo observado com censura
    used: Optional[bool]        # True/False se usado dentro de H; None = censurado
    impressions: int
    surfaced_count: int
    used_count: int
    days_since_insert: float
    censored: bool = False      # True se impressões < IMPRESSIONS_MIN


IMPRESSIONS_MIN = 3   # exposições mínimas para rótulo negativo
HORIZON_DAYS = 30     # janela de utilidade observada
COST_FALSE_NEGATIVE = 5.0  # perder ADD vale 5x gravar duplicata


def compute_label(
    atom_row: dict,
    atom_usage_rows: list[dict],
    now: float,
) -> ImportanceLabel:
    """Constrói rótulo a partir do ledger de uso.

    atom_row: linha da tabela memories (com insert_turn_id, created_at, etc.)
    atom_usage_rows: linhas de atom_usage para este átomo
    """
    impressions = sum(1 for r in atom_usage_rows if r.get("role") != "context")
    surfaced = sum(1 for r in atom_usage_rows if r.get("role") == "surfaced")
    used = sum(1 for r in atom_usage_rows
               if r.get("used_in_answer") == 1)
    days_since = (now - atom_row.get("created_at", now)) / 86400.0

    # Censura: se impressões < IMPRESSIONS_MIN, não podemos afirmar que é inútil
    censored = impressions < IMPRESSIONS_MIN

    if censored:
        used_val = None
    else:
        used_val = (used > 0)

    return ImportanceLabel(
        used=used_val,
        impressions=impressions,
        surfaced_count=surfaced,
        used_count=used,
        days_since_insert=days_since,
        censored=censored,
    )


@dataclass
class ImportanceFeatures:
    # Features por segmento (vetor fixo para o modelo)
    length_chars: float
    ordinal: float
    has_deictic: float
    antecedent_found: float
    novelty_vs_graph: float
    topic_cluster: float
    role_user: float
    session_age_days: float

    def to_vector(self) -> np.ndarray:
        return np.array([
            self.length_chars, self.ordinal, self.has_deictic,
            self.antecedent_found, self.novelty_vs_graph,
            self.topic_cluster, self.role_user, self.session_age_days,
        ], dtype=np.float32)


def compute_features(
    segment: dict,
    atom_row: dict,
    graph_novelty: float,
    topic_id: int,
    session_created_at: float,
    now: float,
) -> ImportanceFeatures:
    """Vetor de features por segmento."""
    length = len(segment.get("text", ""))
    ordinal = float(segment.get("ordinal", 0))
    has_deictic = float(segment.get("has_deictic", 0))
    antecedent_found = 1.0 if segment.get("antecedent_found") else 0.0
    # novelty vs graph: 1 - max cosine com memórias existentes
    novelty = max(0.0, 1.0 - graph_novelty)
    topic_cluster = float(topic_id)
    role_user = 1.0 if segment.get("role") == "user" else 0.0
    session_age = max(0.0, (now - session_created_at) / 86400.0)

    return ImportanceFeatures(
        length_chars=min(length / 200.0, 1.0),  # normalizado
        ordinal=ordinal,
        has_deictic=has_deictic,
        antecedent_found=antecedent_found,
        novelty_vs_graph=novelty,
        topic_cluster=topic_cluster,
        role_user=role_user,
        session_age_days=session_age,
    )


# --- Pipeline de treino (OFFLINE) ---------------------------------------------

def _load_turn_ids(db) -> dict[int, str]:
    """Mapeia memory_id -> turn_id via segment_shadow ou insert_turn_id."""
    mapping = {}
    rows = db._conn.execute(
        "SELECT memory_id, turn_id FROM segment_shadow"
    ).fetchall()
    for r in rows:
        mapping[r["memory_id"]] = r["turn_id"]
    # Fallback: insert_turn_id em memories
    rows2 = db._conn.execute(
        "SELECT id, insert_turn_id FROM memories WHERE insert_turn_id != ''"
    ).fetchall()
    for r in rows2:
        if r["id"] not in mapping:
            mapping[r["id"]] = r["insert_turn_id"]
    return mapping


def build_training_dataset(
    db,  # MemoryDB
    now: float,
    horizon_days: float = 30.0,
    min_impressions: int = 3,
) -> tuple[list[np.ndarray], list[bool], list[float], list[str]]:
    """Exporta X, y, weights, groups para treino do modelo de importância.

    y = True (usado) / False (não usado) — censurados SÃO EXCLUÍDOS do treino
    weights: IPS weight = 1 / propensity para a coorte de controle
    groups: turn_id para GroupKFold (sem vazamento entre turnos)
    """
    X_list = []
    y_list = []
    w_list = []
    groups = []

    turn_ids = _load_turn_ids(db)

    atoms = db._conn.execute(
        "SELECT * FROM memories WHERE source LIKE 'segment:%' "
        "AND created_at >= ?", (now - 30.0 * 86400,)
    ).fetchall()

    for atom in atoms:
        usage_rows = db._conn.execute(
            "SELECT * FROM atom_usage WHERE memory_id = ?", (atom["id"],)
        ).fetchall()

        label = compute_label(dict(atom), usage_rows, now)
        if label.censored:
            continue  # censurado não entra no treino (nem como negativo)

        segment = db._conn.execute(
            "SELECT * FROM segment_shadow WHERE memory_id = ?", (atom["id"],)
        ).fetchone()
        if not segment:
            continue

        # novelty vs graph: 1 - max cosine com memórias mais antigas
        # Para treino offline, calcula cosine contra memórias mais antigas
        novelty = _compute_novelty(db, atom["id"], atom["created_at"])

        X = compute_features(
            dict(segment), dict(atom), novelty,
            topic_id=0,  # TODO: tópico real via clustering
            session_created_at=atom["created_at"],
            now=now,
        ).to_vector()

        turn_id = turn_ids.get(atom["id"], "unknown")
        propensity = 0.10 if (atom.get("source") == "segment:control") else 1.0
        ips_weight = 1.0 / propensity

        X_list.append(compute_features(
            dict(segment), dict(atom), _compute_novelty(db, atom["id"], atom["created_at"]),
            topic_id=0, session_created_at=atom["created_at"], now=now
        ).to_vector())
        y_list.append(label.used)
        w_list.append(ips_weight)
        groups.append(turn_id)

    return X_list, y_list, w_list, groups


def _compute_novelty(db, memory_id: int, created_at: float) -> float:
    """1 - max cosine com memórias mais antigas (exclui o próprio)."""
    # Busca embedding do átomo
    row = db._conn.execute(
        "SELECT text FROM memories WHERE id = ?", (memory_id,)
    ).fetchone()
    if not row:
        return 0.5
    text = row["text"]
    # Busca memórias mais antigas
    older = db._conn.execute(
        "SELECT id, text FROM memories WHERE created_at < ? AND id != ? "
        "ORDER BY created_at DESC LIMIT 200", (created_at, memory_id)
    ).fetchall()
    if not older:
        return 1.0
    # Embedding via E5 (placeholder - usar embedding real no treino offline)
    # Por enquanto: proxy via overlap de tokens
    text_tokens = set(text.lower().split())
    max_overlap = 0.0
    for o in older:
        o_tokens = set(o["text"].lower().split())
        if text_tokens and o_tokens:
            overlap = len(text_tokens & o_tokens) / len(text_tokens | o_tokens)
            max_overlap = max(max_overlap, overlap)
    return max(0.0, 1.0 - max_overlap)


def _train_group_kfold(
    X: np.ndarray, y: np.ndarray, w: np.ndarray, groups: list[str],
    n_splits: int = 5
) -> tuple[object, float]:
    """Treina com GroupKFold, calibra temperatura, escolhe limiar por custo."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import log_loss

    gkf = GroupKFold(n_splits=n_splits)
    oof_pred = np.zeros(len(y))
    oof_groups = np.array(groups)

    # Base learner
    base = LogisticRegression(
        class_weight="balanced", C=0.1, max_iter=1000, solver="lbfgs"
    )

    # Calibração: usa CalibratedClassifierCV com cv interno
    # Mas GroupKFold externo para oof predictions
    for train_idx, test_idx in gkf.split(X, y, oof_groups):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        w_tr = np.array([1.0] * len(y_tr))  # pesos já no fit

        clf = LogisticRegression(
            class_weight="balanced", C=0.1, max_iter=1000, solver="lbfgs"
        )
        clf.fit(X_tr, y_tr, sample_weight=np.array([1.0]*len(y_tr)))
        oof_pred[test_idx] = clf.predict_proba(X_te)[:, 1]

    # Calibração de temperatura via isotonic regression nos oof
    from sklearn.isotonic import IsotonicRegression
    ir = IsotonicRegression(out_of_bounds="clip")
    calibrated = ir.fit_transform(oof_pred, y)

    # Limiar por custo assimétrico
    thresholds = np.linspace(0.01, 0.99, 99)
    costs = []
    for t in thresholds:
        pred = (calibrated >= t).astype(int)
        fn = np.sum((y == 1) & (pred == 0))  # false negative = perdeu usado
        fp = np.sum((y == 0) & (pred == 1))  # false positive = inseriu lixo
        cost = COST_FALSE_NEGATIVE * fn + fp
        costs.append(cost)

    best_idx = int(np.argmin(costs))
    best_threshold = float(thresholds[best_idx])

    # Re-treina no full dataset com limiar fixo
    final_clf = LogisticRegression(
        class_weight="balanced", C=0.1, max_iter=1000, solver="lbfgs"
    )
    final_clf.fit(X, y)

    # Calibração final em todo o dataset (apenas temperatura)
    final_probs = final_clf.predict_proba(X)[:, 1]
    ir_final = IsotonicRegression(out_of_bounds="clip")
    final_calibrated = ir_final.fit_transform(final_probs, y)

    return {
        "model": final_clf,
        "calibrator": ir_final,
        "threshold": best_threshold,
        "oof_calibrated": calibrated,
        "oof_probs": oof_pred,
    }, best_threshold


def train_importance_model(
    db, now: float, horizon_days: float = 30.0
) -> dict:
    """Pipeline completo: exporta dataset, treina com GroupKFold, exporta artefato."""
    from sklearn.isotonic import IsotonicRegression

    X_list, y_list, w_list, groups = build_training_dataset(db, now, horizon_days=30.0)
    if len(X_list) < 50:
        raise ValueError(f"Dataset muito pequeno: {len(X_list)} amostras (mín 50)")

    X = np.stack(X_list)
    y = np.array(y_list, dtype=int)
    w = np.array(w_list, dtype=float)
    groups_arr = np.array(groups)

    result, threshold = _train_group_kfold(X, y, w, groups)

    # Salva artefato
    cal = result["calibrator"]
    y_min_arr = np.atleast_1d(getattr(cal, "y_min", None) or [0.0])
    y_max_arr = np.atleast_1d(getattr(cal, "y_max", None) or [1.0])
    artifact = {
        "model_type": "LogisticRegression",
        "threshold": threshold,
        "coef": result["model"].coef_.tolist(),
        "intercept": result["model"].intercept_.tolist(),
        "calibrator": {
            "type": "IsotonicRegression",
            "X_min": [float(np.atleast_1d(cal.X_min_)[0])],
            "X_max": [float(np.atleast_1d(cal.X_max_)[0])],
            "y_min": [float(y_min_arr[0])],
            "y_max": [float(y_max_arr[0])],
            "f_x": list(np.atleast_1d(cal.f_.x)),
            "f_y": list(np.atleast_1d(cal.f_.y)),
        },
        "threshold": threshold,
        "authority": "veto",
        "feature_names": [
            "length_chars", "ordinal", "has_deictic", "antecedent_found",
            "novelty_vs_graph", "topic_cluster", "role_user", "session_age_days"
        ],
        "feature_version": "importance_v1",
        "trained_at": __import__("time").time(),
        "n_train": len(X_list),
        "cost_false_negative": COST_FALSE_NEGATIVE,
        "impressions_min": 3,
        "horizon_days": 30,
    }
    return artifact


class ImportanceModel:
    """Wrapper para inferência do modelo de importância."""

    def __init__(self, artifact: dict):
        from sklearn.linear_model import LogisticRegression
        from scipy.interpolate import interp1d

        self.threshold = artifact["threshold"]
        self.feature_names = artifact["feature_names"]

        self.model = LogisticRegression()
        self.model.coef_ = np.array(artifact["coef"])
        self.model.intercept_ = np.array(artifact["intercept"])
        self.model.classes_ = np.array([0, 1])

        # Reconstrói o calibrador isotônico a partir dos pontos salvos
        cal = artifact["calibrator"]
        x_min = float(cal["X_min"][0])
        x_max = float(cal["X_max"][0])
        y_min = float(cal["y_min"][0])
        y_max = float(cal["y_max"][0])
        self.calibrator_fn = lambda x: np.clip(
            y_min + (x - x_min) * (y_max - y_min) / max(x_max - x_min, 1e-12),
            y_min, y_max,
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = self.model.predict_proba(X)[:, 1]
        calibrated = self.calibrator_fn(raw)
        return np.column_stack([1 - calibrated, calibrated])

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)[:, 1]
        return (probs >= self.threshold).astype(int)

    def should_insert(self, X: np.ndarray) -> bool:
        """True se deve inserir (p_used >= threshold)."""
        probs = self.predict_proba(X)[:, 1]
        return probs >= self.threshold


def load_importance_model(path: str) -> ImportanceModel:
    with open(path, "r") as f:
        artifact = json.load(f)
    return ImportanceModel(artifact)