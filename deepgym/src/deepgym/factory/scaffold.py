"""``deepgym new``: render an environment folder from the templates shipped with deepgym."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from string import Template
from typing import Literal, get_args

Kind = Literal['function', 'script', 'repo-patch', 'multi-turn']
KINDS: tuple[Kind, ...] = get_args(Kind)

_TEMPLATES = Path(__file__).with_name('templates')
_NAME = re.compile(r'[a-z][a-z0-9_]*')
_EXAMPLES_OWN = frozenset({'amounts.py', 'controls', 'repo'})
"""The entries of a scaffold that hold the example's code to fix and its controls. No other gym has
a use for them, whatever is written into them: they are named after the example."""
_EXAMPLES_CODE = ('amounts.py',)
"""The file under ``repo/`` that the example has a patch for."""


def render_templates(
    name: str, kind: Kind, repo_files: tuple[str, ...] = _EXAMPLES_CODE
) -> dict[Path, str]:
    """Render the packaged environment files without reading an authored workspace. The verifier of
    a repo patch lists *repo_files*, and imports the first Python file among them."""
    if kind not in KINDS:
        raise ValueError(f'kind {kind!r} must be one of {", ".join(KINDS)}')
    listed = ''.join(f'    {file!r},\n' for file in repo_files)
    values = {
        'name': name,
        'repo_files': f'(\n{listed})' if len(repo_files) > 1 else repr(repo_files),
        'entry': repr(next((f for f in repo_files if f.endswith('.py')), repo_files[0])),
    }
    return {
        path.relative_to(root).with_suffix(''): Template(
            path.read_text(encoding='utf-8')
        ).substitute(values)
        for root in (_TEMPLATES / 'common', _TEMPLATES / kind)
        for path in sorted(root.rglob('*.tmpl'))
    }


def scaffold(
    name: str,
    kind: Kind,
    parent: Path,
    *,
    example: bool = True,
    repo_files: Mapping[str, bytes] | None = None,
) -> Path:
    """Create the environment folder ``parent / name`` for *kind* and return it.

    Every ``*.tmpl`` file under templates/common/ and templates/<kind>/ is rendered
    with :class:`string.Template` (``$name``) to the same relative path without the
    suffix. Everything renders before anything is written, so a failure leaves no
    half-made folder.

    Args:
        name: Folder and environment name, lowercase snake_case.
        kind: function (load_solution), script (run_solution on stdin/stdout),
            repo-patch (a diff applied to fixture files) or multi-turn (an agent
            episode with a final verifier).
        parent: Directory to create the folder in.
        example: Whether to write the example's own code and controls too, with which the
            folder passes every check.
        repo_files: For a repo-patch gym, the files to write under ``repo/`` in place of the
            example's, by their path there. The verifier lists them, and imports the first Python
            file.

    Returns:
        The new folder.

    Raises:
        ValueError: If *name* isn't lowercase snake_case, *kind* is unknown, or the
            folder already exists.
    """
    if not _NAME.fullmatch(name):
        raise ValueError(f'name {name!r} must be lowercase snake_case, e.g. my_gym')
    rendered = render_templates(name, kind, tuple(repo_files or _EXAMPLES_CODE))
    target = parent / name
    try:
        target.mkdir(parents=True)
    except FileExistsError as exc:
        raise ValueError(f'{target} already exists') from exc
    for rel, text in rendered.items():
        if rel.parts[0] in _EXAMPLES_OWN and (repo_files or not example):
            continue
        (target / rel).parent.mkdir(parents=True, exist_ok=True)
        (target / rel).write_text(text, encoding='utf-8')
    write_repo_files(target, repo_files or {})
    return target


def write_repo_files(gym: Path, files: Mapping[str, bytes]) -> list[str]:
    """Write *files* under ``repo/`` of the folder *gym*, each by its path there. Return the ones
    that replaced another text.

    Raises:
        ValueError: If one of them would go through a link to a place outside of it. Nothing is
            written then.
    """
    root = gym.resolve() / 'repo'
    if outside := [name for name in files if not (root / name).resolve().is_relative_to(root)]:
        raise ValueError(f'{gym}/repo/{outside[0]} leads out of the gym through a link')
    replaced = []
    for name, data in files.items():
        path = gym / 'repo' / name
        if path.is_file() and path.read_bytes() != data:
            replaced.append(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return replaced
