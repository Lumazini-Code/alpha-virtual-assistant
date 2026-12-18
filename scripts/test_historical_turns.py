#!/usr/bin/env python3
"""Roda o pipeline segment_memory em turnos reais do histórico."""

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "Modules" / "memory"))

from Modules.memory.memory_db import MemoryDB
from Modules.segment_memory.api import SegmentMemoryAPI
from Modules.segment_memory.shadow_schema import init_shadow_schema


def main():
    # 1. Carrega turnos reais do session store
    import sqlite3
    conn = sqlite3.connect('file:Modules/session/db/ava_sessions.db?mode=ro', uri=True)
    conn.row_factory = sqlite3.Row
    
    # Pega pares user/assistant de sessões root
    rows = conn.execute('''
        SELECT m.id, m.session_id, m.type, m.data, m.time_created
        FROM session_message m
        JOIN session s ON s.id=m.session_id
        WHERE m.type IN ("user","assistant") AND s.parent_id IS NULL
        ORDER BY m.session_id, m.seq
    ''').fetchall()
    
    # Agrupa por sessão e forma pares user->assistant
    by_session = {}
    for r in rows:
        sid = r["session_id"]
        if sid not in by_session:
            by_session[sid] = []
        by_session[sid].append(dict(r))
    
    turns = []
    for sid, msgs in by_session.items():
        user_msg = None
        for m in msgs:
            data = __import__("json").loads(m["data"])
            if m["type"] == "user":
                user_msg = data.get("content", "")
            elif m["type"] == "assistant" and user_msg:
                assistant_msg = data.get("content", "")
                turns.append({
                    "turn_id": m["id"],
                    "session_id": sid,
                    "user_input": user_msg,
                    "assistant_response": assistant_msg,
                    "created_at": m["time_created"],
                })
                user_msg = None
    
    print(f"Encontrados {len(turns)} pares user/assistant em {len(by_session)} sessões")
    
    # 2. Inicializa segment_memory (Estágio 3 - veto ativo)
    tmp_db = "/tmp/test_segment_memory.db"
    db = MemoryDB(tmp_db)
    init_shadow_schema(db)
    
    # Tenta carregar modelo de importância se existir
    importance_model_path = "Modules/segment_memory/models/importance_v1.json"
    import os
    if not os.path.exists(importance_model_path):
        importance_model_path = None
        print("Modelo de importância não encontrado - rodando sem veto")
    
    api = SegmentMemoryAPI(
        db,
        sat_model="sat-3l-sm",
        sat_threshold=0.1,
        importance_model_path=importance_model_path,
        stage=3,
    )
    
    # 3. Processa primeiros 5 turnos
    processed_hashes = set()
    for i, turn in enumerate(turns[:5]):
        print(f"\n{'='*60}")
        print(f"Turno {i+1} | Sessão {turn['session_id'][:8]} | ID {turn['turn_id']}")
        print(f"User: {turn['user_input'][:100]}")
        print(f"Assistant: {turn['assistant_response'][:100]}")
        
        provenance = {
            "source": "segment:historical",
            "turn_id": str(turn["turn_id"]),
            "session_id": turn["session_id"],
            "extractor_version": "sat-3l-sm-v1",
        }
        
        result = api.process_turn(
            user_input=turn["user_input"],
            assistant_response=turn["assistant_response"],
            turn_id=str(turn["turn_id"]),
            session_id=turn["session_id"],
            provenance=provenance,
        )
        
        print(f"  Segmentos: {len(result.segments)}")
        for seg in result.segments:
            d = seg.get("has_deictic", 0)
            print(f"  [{seg['ordinal']}] {seg['role']:8} d={d} | {seg['text'][:80]}")
        
        print(f"  Pai: {result.parent_atom_id}")
        print(f"  Arestas shadow: {len(result.shadow_edges)}")
        for wd in result.write_decisions:
            print(f"  Decisão: seg={wd.get('segment_id')} act={wd['action']} reason={wd['reason']} cohort={wd.get('control_cohort')} exec={wd.get('executed')}")
        
        # Testa expansão no recall
        if result.segments:
            test_mem_id = result.parent_atom_id
            expanded = api.expand_on_recall(test_mem_id, max_context=2)
            print(f"  Expansão recall: {len(expanded)} itens")
            for e in expanded:
                print(f"    [{e.get('role')}] {e.get('text','')[:60]}")
    
    db.close()
    print("\n✅ Teste histórico concluído")


if __name__ == "__main__":
    main()