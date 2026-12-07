"""Isolamento de subagentes por `git worktree`.

Cada filho que vai ESCREVER código roda num worktree próprio, numa branch
própria. Sem isso, dois subagentes no mesmo repositório sobrescrevem o
trabalho um do outro: o `cwd` é compartilhado e não há lock de arquivo.

**Tudo aqui executa no HOST, não no container.** O orchestrator roda em
Docker e não enxerga o filesystem do usuário: `/home/<user>/...` não existe
lá dentro. Por isso os comandos git vão por `/host/shell` (Manager), que roda
como o usuário do desktop. O `cwd` que chega aqui é sempre um path do host.

O worktree nasce de `HEAD`, não do working tree. Isso é deliberado: é uma
fotografia limpa e reproduzível. A consequência é que alterações não
commitadas do pai NÃO aparecem no filho — quando o pai tem trabalho em
andamento, ele precisa commitar antes de delegar.

O ciclo é: criar → o filho trabalha → o pai inspeciona o diff → merge ou
descarte. Nada é mesclado automaticamente.
"""

from __future__ import annotations

import os
import re
import shlex
from dataclasses import dataclass
from typing import Any, Optional

# Raiz onde os worktrees vivem, no HOST. Fora do repositório para não
# aparecer no `git status` do pai nem ser varrida por buscas.
# Raiz configurada. Quando vazia, é derivada do `$HOME` do HOST: o
# orchestrator roda em container, onde `os.path.expanduser("~")` aponta para
# o home do container, não o do usuário. `shlex.quote` também não expande
# `~`, então o path precisa chegar absoluto ao shell.
WORKTREE_ROOT = os.environ.get("AVA_SUBAGENT_WORKTREE_DIR") or ""
_DEFAULT_SUBDIR = ".cache/alpha-ai/worktrees"

BRANCH_PREFIX = "ava/sub/"


class WorktreeError(RuntimeError):
    """Falha ao criar ou remover um worktree."""


@dataclass
class Worktree:
    path: str
    branch: str
    repo: str
    base: str

    def as_dict(self) -> dict:
        return {
            "path": self.path,
            "branch": self.branch,
            "repo": self.repo,
            "base": self.base,
        }


async def _host_shell(client: Any, command: str, cwd: Optional[str] = None,
                      timeout_s: int = 120) -> tuple[int, str, str]:
    """Roda um comando no host. Devolve (exit_code, stdout, stderr)."""
    if client is None:
        raise WorktreeError("host client unavailable")
    r = await client.post(
        "/host/shell",
        json={"command": command, "cwd": cwd, "timeout_s": timeout_s},
        timeout=float(timeout_s) + 30.0,
    )
    if r.status_code >= 400:
        raise WorktreeError(f"/host/shell {r.status_code}: {r.text[:200]}")
    data = r.json() if r.content else {}
    return (
        int(data.get("exit_code") or 0),
        str(data.get("stdout") or ""),
        str(data.get("stderr") or ""),
    )


async def repo_root(client: Any, cwd: str) -> Optional[str]:
    """Raiz do repositório que contém `cwd`, ou None se não for git."""
    if not cwd:
        return None
    try:
        code, out, _ = await _host_shell(
            client, f"git -C {shlex.quote(cwd)} rev-parse --show-toplevel", timeout_s=30
        )
    except Exception as exc:
        # Não engolir em silêncio: sem isto, um client ausente vira
        # "não é um repositório git" e o diagnóstico fica impossível.
        import logging

        logging.getLogger("ava.worktree").warning(
            "repo_root(%r) falhou: %s: %s", cwd, type(exc).__name__, exc
        )
        return None
    if code != 0:
        return None
    return out.strip() or None


async def is_supported(client: Any, cwd: str) -> bool:
    """True quando dá para isolar `cwd` num worktree."""
    return (await repo_root(client, cwd)) is not None


async def _worktree_root(client: Any) -> str:
    """Raiz absoluta dos worktrees, resolvida no HOST.

    O `$HOME` do container não é o do usuário, então o caminho padrão é
    montado a partir do home que o shell do host reporta.
    """
    if WORKTREE_ROOT:
        return WORKTREE_ROOT
    code, out, _ = await _host_shell(client, 'printf %s "$HOME"', timeout_s=20)
    home = out.strip() if code == 0 else ""
    if not home:
        raise WorktreeError("could not resolve the host home directory")
    return f"{home}/{_DEFAULT_SUBDIR}"


def _slug(text: str, limit: int = 24) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "").strip().lower()).strip("-")
    return (s[:limit] or "job").strip("-")


async def create(client: Any, cwd: str, name: str) -> Worktree:
    """Cria um worktree novo a partir de HEAD e devolve o descritor."""
    root = await repo_root(client, cwd)
    if root is None:
        raise WorktreeError(f"not a git repository: {cwd!r}")

    code, out, err = await _host_shell(
        client, f"git -C {shlex.quote(root)} rev-parse --short HEAD", timeout_s=30
    )
    if code != 0:
        raise WorktreeError(
            "repository has no commits yet; commit once before delegating"
        )
    base = out.strip()

    slug = _slug(name)
    token = os.urandom(4).hex()
    branch = f"{BRANCH_PREFIX}{slug}-{token}"
    root_dir = await _worktree_root(client)
    path = f"{root_dir}/{slug}-{token}"

    cmd = (
        f"mkdir -p {shlex.quote(root_dir)} && "
        f"git -C {shlex.quote(root)} worktree add -b {shlex.quote(branch)} "
        f"{shlex.quote(path)} HEAD"
    )
    code, out, err = await _host_shell(client, cmd, timeout_s=180)
    if code != 0:
        # Limpa diretório parcial: `worktree add` pode deixar lixo ao falhar.
        await _host_shell(
            client,
            f"git -C {shlex.quote(root)} worktree remove --force {shlex.quote(path)} "
            f"2>/dev/null; rm -rf {shlex.quote(path)}",
            timeout_s=60,
        )
        raise WorktreeError((err or out or "git worktree add failed").strip()[:300])

    return Worktree(path=path, branch=branch, repo=root, base=base)


async def diff_stat(client: Any, worktree: Worktree) -> str:
    """Resumo do que o filho mudou em relação ao ponto de partida."""
    code, out, _ = await _host_shell(
        client,
        f"git -C {shlex.quote(worktree.path)} diff --stat {shlex.quote(worktree.base)}",
        timeout_s=60,
    )
    return out.strip() if code == 0 else ""


async def changed_files(client: Any, worktree: Worktree) -> list[str]:
    """Arquivos tocados em relação ao ponto de partida.

    Combina o diff contra a base (pega o que já foi commitado) com o
    `status` (pega o que ainda está solto). Ler só o `status` devolveria
    lista vazia depois do commit automático do fim do job.
    """
    files: list[str] = []
    code, out, _ = await _host_shell(
        client,
        f"git -C {shlex.quote(worktree.path)} diff --name-only "
        f"{shlex.quote(worktree.base)}",
        timeout_s=60,
    )
    if code == 0:
        files.extend(line.strip() for line in out.splitlines() if line.strip())
    code, out, _ = await _host_shell(
        client,
        f"git -C {shlex.quote(worktree.path)} status --porcelain",
        timeout_s=60,
    )
    if code == 0:
        for line in out.splitlines():
            if len(line) >= 4:
                files.append(line[3:].strip())
    seen: set[str] = set()
    unique: list[str] = []
    for name in files:
        if name not in seen:
            seen.add(name)
            unique.append(name)
    return unique


async def commit_all(client: Any, worktree: Worktree, message: str) -> Optional[str]:
    """Commita o trabalho do filho na branch dele. Devolve o sha ou None."""
    msg = shlex.quote(message or "subagent work")
    cmd = (
        f"git -C {shlex.quote(worktree.path)} add -A && "
        f"git -C {shlex.quote(worktree.path)} commit -m {msg}"
    )
    code, _, _ = await _host_shell(client, cmd, timeout_s=120)
    if code != 0:
        return None
    code, out, _ = await _host_shell(
        client,
        f"git -C {shlex.quote(worktree.path)} rev-parse --short HEAD",
        timeout_s=30,
    )
    return out.strip() or None


async def remove(client: Any, worktree: Worktree, delete_branch: bool = False) -> None:
    """Remove o worktree. A branch só sai se `delete_branch` for True."""
    await _host_shell(
        client,
        f"git -C {shlex.quote(worktree.repo)} worktree remove --force "
        f"{shlex.quote(worktree.path)}; rm -rf {shlex.quote(worktree.path)}; "
        f"git -C {shlex.quote(worktree.repo)} worktree prune",
        timeout_s=120,
    )
    if delete_branch:
        await _host_shell(
            client,
            f"git -C {shlex.quote(worktree.repo)} branch -D {shlex.quote(worktree.branch)}",
            timeout_s=60,
        )


def merge_hint(worktree: Worktree) -> str:
    """Comando que o pai roda para trazer o trabalho do filho."""
    return f"git merge --no-ff {worktree.branch}"
