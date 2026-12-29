"""Every name DeepGym imports from an optional SDK still exists in the installed release.

The SDKs are imported lazily, inside the functions that use them, so a release that renames
or drops a name breaks only when that code runs. The names are read from the source, so the
list can't fall behind it. Imports under ``if TYPE_CHECKING:`` never run and are left out;
imports inside ``try`` are kept, since a fallback there hides the break instead of fixing
it. An SDK that isn't installed is skipped, unless ``DEEPGYM_REQUIRE_SDKS`` is set, as the
nightly newest-dependencies workflow does after installing them all.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SRC = Path(__file__).resolve().parents[1] / 'src' / 'deepgym'
# The packages behind DeepGym's optional extras (pyproject.toml).
OPTIONAL = frozenset(
    {
        'anthropic',
        'daytona',
        'datasets',
        'e2b',
        'e2b_dockerfile_utils',
        'e2b_desktop',
        'fastapi',
        'huggingface_hub',
        'lm_eval',
        'modal',
        'openai',
        'pyarrow',
        'uvicorn',
    }
)


def _type_only(tree: ast.Module) -> set[int]:
    """Ids of the nodes under ``if TYPE_CHECKING:``."""
    skipped: set[int] = set()
    for node in ast.walk(tree):
        test = getattr(node, 'test', None)
        name = getattr(test, 'id', None) or getattr(test, 'attr', None)
        if isinstance(node, ast.If) and name == 'TYPE_CHECKING':
            skipped |= {id(inner) for stmt in node.body for inner in ast.walk(stmt)}
    return skipped


def _imported() -> dict[str, set[str]]:
    """Module -> names DeepGym's source imports from it at run time, per optional SDK."""
    found: dict[str, set[str]] = {}
    for path in SRC.rglob('*.py'):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        type_only = _type_only(tree)
        for node in ast.walk(tree):
            if id(node) in type_only:
                continue
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module.split('.')[0] in OPTIONAL:
                    names = {a.name for a in node.names if a.name != '*'}
                    found.setdefault(node.module, set()).update(names)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split('.')[0] in OPTIONAL:
                        found.setdefault(alias.name, set())
    return found


IMPORTED = _imported()


def _has(module: object, parent: str, name: str) -> bool:
    if hasattr(module, name):
        return True
    try:  # a submodule isn't an attribute until it is imported
        importlib.import_module(f'{parent}.{name}')
    except ImportError:
        return False
    return True


def test_the_scan_finds_the_sdk_imports() -> None:
    assert {'daytona', 'e2b', 'modal'} <= {module.split('.')[0] for module in IMPORTED}


def test_the_scan_covers_the_anthropic_client() -> None:
    """The one Anthropic name every client the library makes depends on."""
    assert 'Anthropic' in IMPORTED.get('anthropic', ())


@pytest.mark.parametrize('module', sorted(IMPORTED))
def test_the_installed_sdk_has_what_deepgym_imports(module: str) -> None:
    root = module.split('.')[0]
    if importlib.util.find_spec(root) is None:
        assert not os.environ.get('DEEPGYM_REQUIRE_SDKS'), f'{root} is not installed'
        pytest.skip(f'{root} is not installed')
    imported = importlib.import_module(module)

    missing = sorted(name for name in IMPORTED[module] if not _has(imported, module, name))

    assert not missing, f'{module} no longer has {missing}'


def _parameters(function: object) -> set[str]:
    """Return *function*'s parameter names, with the keys of the TypedDict that its ``**opts`` are
    declared as, without evaluating its annotations: Python 3.14 evaluates them for a signature,
    and modal 1.7.0's raise a TypeError there."""
    if sys.version_info >= (3, 14):
        import annotationlib

        unevaluated = annotationlib.Format.STRING
        parameters = inspect.signature(function, annotation_format=unevaluated).parameters
    else:
        parameters = inspect.signature(function).parameters
    names = set(parameters)
    for parameter in parameters.values():
        # Unpack[Options], or *<class 'Options'> as Python 3.11 writes one that it evaluated.
        written = r"(?:Unpack\[|\*<class ')(?:[\w.]+\.)?(\w+)"
        declared = re.search(written, str(parameter.annotation))
        if parameter.kind is parameter.VAR_KEYWORD and declared:
            options = getattr(sys.modules[function.__module__], declared[1])
            names |= options.__required_keys__ | options.__optional_keys__
    return names


@pytest.mark.parametrize('provider', ['e2b', 'modal'])
def test_the_installed_sdk_takes_the_network_options_deepgym_passes(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    """These options are all that keeps a sandbox offline, and the scan above can't see them."""
    if importlib.util.find_spec(provider) is None:
        assert not os.environ.get('DEEPGYM_REQUIRE_SDKS'), f'{provider} is not installed'
        pytest.skip(f'{provider} is not installed')
    sdk = importlib.import_module(provider)
    accepted = _parameters(sdk.Sandbox.create)
    passed: set[str] = set()

    def create(*args: object, **options: object) -> SimpleNamespace:
        passed.update(options)
        # A provider class may run a command as its sandbox boots: E2B's starts in the
        # background, then is waited for.
        ran = SimpleNamespace(exit_code=0, stdout='', stderr='')
        started = SimpleNamespace(pid=1, wait=lambda **heard: ran)
        commands = SimpleNamespace(run=lambda *_, **__: started)
        return SimpleNamespace(sandbox_id='id', object_id='id', commands=commands)

    monkeypatch.setattr(sdk.Sandbox, 'create', create)
    if provider == 'modal':
        monkeypatch.setattr(sdk.App, 'lookup', lambda *args, **kwargs: None)
    monkeypatch.delitem(sys.modules, f'deepgym.sandboxes.{provider}.sandbox', raising=False)
    module = importlib.import_module(f'deepgym.sandboxes.{provider}.sandbox')
    cls = module.E2BSandbox if provider == 'e2b' else module.ModalSandbox
    if provider == 'e2b':  # or Python's end would ask E2B what this process left there
        monkeypatch.setattr(module.leftovers, '_asked', {})

    cls()
    # modal 1.6, the newest that installs on Python 3.10, has no allowlist to pass.
    if provider == 'e2b' or hasattr(sdk, 'OutboundRoute'):
        cls(egress=('api.example.com',))

    assert passed and passed <= accepted, f'{provider} no longer takes {sorted(passed - accepted)}'
