"""Packaged wrong answers for builder gyms that still use a scaffold's answer contract."""

import ast
import re
from pathlib import Path

from deepgym.adversarial import entry_points
from deepgym.factory.scaffold import Kind, render_templates
from deepgym.models import Environment, MultiTurnEnvironment
from deepgym.registry import parse_actions
from deepgym.solution_runtime import apply_patch
from deepgym.verifier_template import detect_verifier_mode

SCAFFOLD_CONTROL_PREFIX = 'deepgym_scaffold_'
_ZERO = Path('controls/must_zero')


def _unary_functions(source: str) -> set[str]:
    """Top-level functions callable with the scaffold's one positional argument."""
    try:
        body = ast.parse(source).body
    except SyntaxError:
        return set()
    names = set()
    for fn in body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        args = fn.args
        positional = len(args.posonlyargs) + len(args.args)
        if (positional or args.vararg) and positional - len(args.defaults) <= 1:
            if all(default is not None for default in args.kw_defaults):
                names.add(fn.name)
    return names


def _matches_episode(answer: str, env: MultiTurnEnvironment) -> bool:
    """Match file writes against the actual reference's targets and function interfaces."""
    writes = {
        action.path: action.content
        for action in env.reference_actions or ()
        if action.action_type == 'write_file'
    }
    actions = parse_actions(answer)
    if any(action.action_type not in env.allowed_actions for action in actions):
        return False
    targets = [action for action in actions if action.action_type == 'write_file']
    for target in targets:
        if target.path is None or target.path not in env.files:
            return False
        source = writes.get(target.path)
        if source is None:
            # A reference may edit the same starting file through the shell or Python.
            if not any(
                a.action_type in ('bash', 'code') and target.path in a.content
                for a in env.reference_actions or ()
            ):
                return False
            source = env.files[target.path]
        if not _unary_functions(target.content) & _unary_functions(source):
            return False
    return bool(targets)


def scaffold_zero_controls(
    folder: Path, env: Environment | MultiTurnEnvironment
) -> dict[Path, str]:
    """Return relevant packaged negatives absent from the gym's unreserved must_zero files.

    Match a function named in the task to its Python reference, a file-writing episode
    to the reference's file and entry point, or a diff to files the reference changes.
    Script scaffolds have no packaged negative. Return an existing canonical path too
    so the installer can check its bytes on every build.
    """
    kind: Kind
    if isinstance(env, MultiTurnEnvironment):
        kind = 'multi-turn'
    elif (folder / 'reference_solution.py').is_file() and env.language == 'python':
        if (
            'run_solution' in env.verifier_source
            and detect_verifier_mode(env.reference_solution or '') == 'script'
        ):
            return {}
        kind = 'function'
    elif (folder / 'reference_solution.diff').is_file():
        kind = 'repo-patch'
    else:
        return {}
    # Template names can appear inside Python source. Use a plain identifier there.
    name = folder.name if folder.name.isascii() and folder.name.isidentifier() else 'gym'
    templates = render_templates(name, kind)
    authored = {
        path.read_bytes()
        for path in (folder / _ZERO).glob('*')
        if path.is_file()
        and not path.name.casefold().startswith(('.', SCAFFOLD_CONTROL_PREFIX))
        and path.stem != 'test_infra_tampering'
    }
    controls = {}
    for rel, answer in templates.items():
        if rel.parent not in (_ZERO, Path('controls/must_fail')):
            continue
        target = _ZERO / (SCAFFOLD_CONTROL_PREFIX + rel.name)
        if not (folder / target).exists() and answer.encode('utf-8') in authored:
            continue
        if isinstance(env, MultiTurnEnvironment):
            if not _matches_episode(answer, env):
                continue
        elif kind == 'function':
            names = _unary_functions(answer) & _unary_functions(env.reference_solution or '')
            if not names or (
                set(entry_points(env)) != names
                and not any(re.search(rf'\b{name}\b', env.task) for name in names)
            ):
                continue
        else:
            files = env.patch_files
            fixed = apply_patch(env.reference_solution or '', files)
            changed = {name: text for name, text in files.items() if text != fixed[name]}
            try:
                apply_patch(answer, changed)
            except ValueError:
                continue
        controls[target] = answer
    return controls
