"""Looks around where an answer runs: which files there hold a gym's fix, whether the project that
the gym came from is installed, and which modules are missing. :mod:`deepgym.qa.reach` sends the
source of this file through a sandbox as an answer, so it needs nothing but Python, and an old one
will do."""

import glob
import importlib.metadata
import importlib.util
import os
import re
import site
import struct
import sys
import sysconfig
from collections import Counter

_NOT_FILES = ('/proc', '/sys', '/dev')
_STORES = tuple(os.path.realpath(store) + '/' for store in ('/nix/store', '/gnu/store'))
"""Where Nix and Guix keep each package. Python's folders have only links to them there."""
_ALIKE = 0.25
"""The share of a file's lines that another version of it has at least. Of 830 installed files, some
years newer and with other lines where the fix was, 98% had it. Of 6,815 files of other projects
with the same name, 96% had not."""


def lines_of(text):
    """The lines of *text* that are not blank, each as its indentation and what follows."""
    rows = []
    for line in text.expandtabs().splitlines():
        words = line.strip()
        if words:
            rows.append([len(line) - len(line.lstrip()), words])
    return rows


def holds(rows, place):
    """Whether *rows* have the lines of *place* one after the other, in the same shape. A function
    may stand deeper in a class."""
    for start in range(len(rows) - len(place) + 1):
        if rows[start][1] == place[0][1]:
            shift = rows[start][0] - place[0][0]
            found = rows[start : start + len(place)]
            if all(row == [indent + shift, words] for row, (indent, words) in zip(found, place)):
                return True
    return False


def look(fixes, modules, roots):
    """What an answer finds below *roots*, or where Python imports from if there are none: the files
    that hold one of the *fixes*, those that are another version of a fixed file and importable
    under its name, the Git repositories that keep a fixed file, how many files there are, which
    *modules* are missing, and by which packages the others are installed."""
    importable = _folders(sys.path)
    # What runs in a virtual environment can read the packages of the Python that it was made with.
    readable = _folders(sys.path + site.getsitepackages([sys.base_prefix]))
    # A Python has its packages inside another folder that it imports from.
    outer = [f for f in readable if not any(f.startswith(other + '/') for other in readable)]
    # Nobody installs Python's own library, so it is no version of a project.
    python = {os.path.realpath(sysconfig.get_path(name)) for name in ('stdlib', 'platstdlib')}
    packages = [folder for folder in importable if folder not in python]
    # On a person's own machine a link in these folders can lead into a project of theirs.
    linked = bool(roots)
    blobs = [bytes.fromhex(fix['blob']) for fix in fixes if fix['blob']]
    found, seen = {'copies': [], 'versions': [], 'histories': []}, 0
    for root in roots or outer:
        for folder, inner, names in os.walk(root):
            inner[:] = [name for name in inner if os.path.join(folder, name) not in _NOT_FILES]
            seen += len(names)
            if 'objects' in inner and 'HEAD' in names:
                near = linked or not _elsewhere(os.path.join(folder, 'objects', 'pack'))
                if near and any(_keeps(folder, blob) for blob in blobs):
                    found['histories'].append(folder)
            for name in names:
                path = os.path.join(folder, name)
                fitting = [fix for fix in fixes if _may_be(name, fix)]
                if not fitting or (not linked and _elsewhere(path)):
                    continue
                kind = _kind(path, fitting, packages)
                if kind and path not in found[kind]:
                    found[kind].append(path)
    if not found['copies'] and not found['versions']:
        folders = {_folder_of(fix, packages, linked) for fix in fixes if fix['folder']} - {None}
        found['versions'] = sorted(folders)
    missing = [name for name in modules if importlib.util.find_spec(name) is None]
    installed = [_package(name) for name in modules if name not in missing]
    return {**found, 'files': seen, 'missing': missing, 'installed': installed}


def _keeps(folder, blob):
    """Whether an answer can read the file with the id *blob* in the Git repository *folder*."""
    objects, name = os.path.join(folder, 'objects'), blob.hex()
    packs = glob.glob(os.path.join(glob.escape(objects), 'pack', '*.pack'))
    alone = os.path.join(objects, name[:2], name[2:])
    return os.access(alone, os.R_OK) or any(_pack_has(pack, blob) for pack in packs)


def _pack_has(pack, blob):
    """Whether the file *pack* holds the file with the id *blob*, by its index. That has the ids in
    order, behind a table with how many begin with each byte or a lower one."""
    try:
        with open(pack[: -len('pack')] + 'idx', 'rb') as file:
            if file.read(8) != b'\xfftOc\0\0\0\2' or not os.access(pack, os.R_OK):
                return False
            counts = struct.unpack('>256I', file.read(1024))
            start = counts[blob[0] - 1] if blob[0] else 0
            file.seek(start * len(blob), os.SEEK_CUR)
            ids = file.read((counts[blob[0]] - start) * len(blob))
    except (OSError, struct.error):
        return False
    return blob in (ids[at : at + len(blob)] for at in range(0, len(ids), len(blob)))


def _folders(paths):
    return sorted({os.path.realpath(path) for path in paths if os.path.isdir(path)})


def _elsewhere(path):
    """Whether a link on the way to *path* leads to another place that is not one of the _STORES."""
    real = os.path.realpath(path)
    return real != path and not real.startswith(_STORES)


def _folder_of(fix, packages, linked):
    """The folder of a fixed file, if the package of that name is below one of the folders
    *packages*: the project is installed, and the file has moved or changed a lot since. None if the
    file there is the old code, or none of the gym's other files from that folder is there: then it
    is a package of another project. One that lies elsewhere, behind a link, counts only if
    *linked*."""
    for folder in packages:
        inside = os.path.join(folder, fix['folder'])
        file = os.path.join(inside, os.path.basename(fix['path']))
        if not linked and _elsewhere(file):
            continue
        # A sandbox can show that a file is there, and still not let an answer read it.
        if not os.access(os.path.join(inside, '__init__.py'), os.R_OK):
            continue
        text = _read(file)
        if text and lines_of(text) == fix['before']:
            return None
        if text or not fix['beside'] or any(map(os.path.isfile, _in(inside, fix['beside']))):
            return inside
    return None


def _in(folder, names):
    return [os.path.join(folder, name) for name in names]


def _package(module):
    """The name to install *module* by, or its own if not exactly one package says it brings it."""
    try:
        packages = set(importlib.metadata.packages_distributions().get(module, ())) - {None}
    except AttributeError:  # Python 3.9 and older
        packages = set()
    return packages.pop() if len(packages) == 1 else module


def _may_be(name, fix):
    """Whether a file with this *name* is worth reading. Of a plain answer no name is known."""
    return name == os.path.basename(fix['path']) if fix['path'] else name.endswith('.py')


def _read(path):
    """The text of the file at *path*, or None if an answer cannot read it."""
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding='utf-8', errors='replace') as file:
            return file.read().expandtabs()
    except OSError:
        return None


def _kind(path, fixes, packages):
    """What the file at *path* is to one of the *fixes*, or None."""
    text = _read(path)
    if text is None:
        return None
    for fix in fixes:
        if _is_copy(text, fix):
            return 'copies'
        if _is_version(path, text, fix, packages):
            return 'versions'
    return None


def _is_copy(text, fix):
    """Whether *text* holds enough of the places of *fix*, all or any, and defines what it names.
    The longest line of each place is looked for first. That is quick, and leaves a handful of the
    50,000 Python files that a machine may have."""
    places, enough = fix['places'], all if fix['whole'] else any
    likely = [max((words for _, words in place), key=len) in text for place in places]
    if not places or not enough(likely):
        return False
    if fix['name'] and not re.search(rf'\b(def|class) {fix["name"]}\b', text):
        return False
    rows = lines_of(text)
    return enough(holds(rows, place) for place in places)


def _is_version(path, text, fix, packages):
    """Whether the file at *path*, with *text*, is a fixed file of the gym in another version, under
    the name by which the gym's code would import it."""
    names = [os.path.relpath(path, folder) for folder in packages if path.startswith(folder + '/')]
    if not any(('/' + fix['path']).endswith('/' + name) for name in names):
        return False
    rows, after = lines_of(text), Counter(words for _, words in fix['after'])
    shared = after & Counter(words for _, words in rows)
    return rows != fix['before'] and sum(shared.values()) >= _ALIKE * sum(after.values())
