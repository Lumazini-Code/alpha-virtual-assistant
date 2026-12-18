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
    rows = [r if isinstance(r, dict) else dict(r) for r in atom_usage_rows]
    impressions = sum(1 for r in rows if r.get("role") != "context")
    surfaced = sum(1 for r in rows if r.get("role") == "surfaced")
    used = sum(1 for r in rows
               if r.get("used_in_answer") == 1)
    days_since = (now - (atom_row.get("created_at", now) if isinstance(atom_row, dict) else atom_row["created_at"])) / 86400.0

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

    O segmento (features) é localizado por (insert_turn_id, segment_ordinal)
    do átomo — `segment_shadow` não guarda memory_id.
    """
    X_list = []
    y_list = []
    w_list = []
    groups = []

    atoms = db._conn.execute(
        "SELECT * FROM memories WHERE source LIKE 'segment:%' "
        "AND source != 'segment:turn' AND created_at >= ?",
        (now - horizon_days * 86400,),
    ).fetchall()

    for atom in atoms:
        usage_rows = db._conn.execute(
            "SELECT * FROM atom_usage WHERE memory_id = ?", (atom["id"],)
        ).fetchall()

        label = compute_label(dict(atom), usage_rows, now)
        if label.censored:
            continue  # censurado não entra no treino (nem como negativo)

        turn_id = atom["insert_turn_id"] or ""
        ordinal = atom["segment_ordinal"]
        if not turn_id or ordinal is None:
            continue
        segment = db._conn.execute(
            "SELECT * FROM segment_shadow WHERE turn_id = ? AND ordinal = ?",
            (turn_id, int(ordinal)),
        ).fetchone()
        if segment is None:
            continue

        seg = dict(segment)
        seg["antecedent_found"] = 1 if seg.get("antecedent_id") else 0
        novelty = _compute_novelty(db, atom["id"], atom["created_at"])

        X = compute_features(
            seg, dict(atom), novelty,
            topic_id=0,
            session_created_at=atom["created_at"],
            now=now,
        ).to_vector()

        propensity = 0.10 if ((atom["source"] or "") == "segment:control") else 1.0
        ips_weight = 1.0 / propensity

        X_list.append(X)
        y_list.append(bool(label.used))
        w_list.append(ips_weight)
        groups.append(turn_id or "unknown")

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
) -> tuple[dict, float]:
    """Treina com GroupKFold por turno, calibra isotonicamente fora da amostra
    e escolhe limiar por custo assimétrico."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) < 2:
        raise ValueError("Dataset de treino tem uma única classe; aguarde amostras usadas e não usadas")

    groups_arr = np.asarray(groups)
    unique_groups = len(set(groups))
    k = min(n_splits, unique_groups)
    oof_pred = np.zeros(len(y))
    if k >= 2:
        gkf = GroupKFold(n_splits=k)
        for train_idx, test_idx in gkf.split(X, y, groups_arr):
            if len(np.unique(y[train_idx])) < 2:
                # fold sem as duas classes: usa predição constante da classe majoritária do treino
                oof_pred[test_idx] = float(y[train_idx].mean())
                continue
            clf = LogisticRegression(
                class_weight="balanced", C=0.1, max_iter=1000, solver="lbfgs"
            )
            clf.fit(X[train_idx], y[train_idx], sample_weight=w[train_idx])
            oof_pred[test_idx] = clf.predict_proba(X[test_idx])[:, 1]
    else:
        # poucos turnos: cai para predição in-sample (documentado)
        clf = LogisticRegression(
            class_weight="balanced", C=0.1, max_iter=1000, solver="lbfgs"
        )
        clf.fit(X, y, sample_weight=w)
        oof_pred = clf.predict_proba(X)[:, 1]

    ir = IsotonicRegression(out_of_bounds="clip")
    calibrated = ir.fit_transform(oof_pred, y)

    thresholds = np.linspace(0.01, 0.99, 99)
    costs = []
    for t in thresholds:
        pred = (calibrated >= t).astype(int)
        fn = np.sum((y == 1) & (pred == 0))
        fp = np.sum((y == 0) & (pred == 1))
        costs.append(COST_FALSE_NEGATIVE * fn + fp)
    best_threshold = float(thresholds[int(np.argmin(costs))])

    # Re-treina no dataset completo
    final_clf = LogisticRegression(
        class_weight="balanced", C=0.1, max_iter=1000, solver="lbfgs"
    )
    final_clf.fit(X, y, sample_weight=w)
    final_probs = final_clf.predict_proba(X)[:, 1]
    ir_final = IsotonicRegression(out_of_bounds="clip")
    ir_final.fit(final_probs, y)

    return {
        "model": final_clf,
        "calibrator": ir_final,
        "threshold": best_threshold,
        "oof_calibrated": calibrated,
        "oof_probs": oof_pred,
    }, best_threshold


def calibrator_points(cal) -> tuple[list[float], list[float]]:
    """Extrai (x, y) de um IsotonicRegression de forma robusta entre versões."""
    xs = getattr(cal, "X_thresholds_", None)
    ys = getattr(cal, "y_thresholds_", None)
    if xs is None:
        try:
            xs = np.atleast_1d(cal.f_.x)
        except Exception:
            xs = np.atleast_1d(getattr(cal, "X_min_", [0.0]))
    if ys is None:
        try:
            ys = np.atleast_1d(cal.f_.y)
        except Exception:
            try:
                ys = np.atleast_1d(cal.f_(np.asarray(xs, dtype=float)))
            except Exception:
                ys = np.atleast_1d(getattr(cal, "y_min_", [0.0]))
    return [float(v) for v in np.asarray(xs, dtype=float).ravel()], [
        float(v) for v in np.asarray(ys, dtype=float).ravel()
    ]


def train_importance_model(
    db, now: float, horizon_days: float = 30.0
) -> dict:
    """Pipeline completo: exporta dataset, treina com GroupKFold, exporta artefato."""
    from sklearn.isotonic import IsotonicRegression

    X_list, y_list, w_list, groups = build_training_dataset(db, now, horizon_days=horizon_days)
    if len(X_list) < 50:
        raise ValueError(f"Dataset muito pequeno: {len(X_list)} amostras (mín 50)")

    X = np.stack(X_list)
    y = np.array(y_list, dtype=int)
    w = np.array(w_list, dtype=float)

    result, threshold = _train_group_kfold(X, y, w, groups)

    # Salva artefato
    cal = result["calibrator"]
    f_x, f_y = calibrator_points(cal)
    artifact = {
        "model_type": "LogisticRegression",
        "threshold": threshold,
        "coef": result["model"].coef_.tolist(),
        "intercept": result["model"].intercept_.tolist(),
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

        # Reconstrói o calibrador isotônico (interpolação linear nos pontos salvos)
        cal = artifact["calibrator"]
        f_x = cal.get("f_x")
        f_y = cal.get("f_y")
        if f_x is not None and f_y is not None and len(f_x) == len(f_y) and len(f_x) >= 2:
            _fx = np.asarray(f_x, dtype=np.float64)
            _fy = np.asarray(f_y, dtype=np.float64)
            self.calibrator_fn = lambda x: np.interp(x, _fx, _fy)
        elif f_y is not None and len(f_y) >= 1:
            _const = float(f_y[0])
            self.calibrator_fn = lambda x: np.full_like(np.asarray(x, dtype=np.float64), _const)
        else:
            x_min = float(cal["X_min"][0])
            x_max = float(cal["X_max"][0])
            y_min = float((cal.get("y_min") or [0.0])[0])
            y_max = float((cal.get("y_max") or [1.0])[0])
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