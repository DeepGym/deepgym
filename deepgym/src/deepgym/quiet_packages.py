"""Packages whose compiled code can't have printed the verifier's verdict.

A compiled package can print past ``sys.stdout``, where DeepGym doesn't see whose text it is, or
start a program that prints. So a script that imports one, and that isn't seen to print a verdict,
leaves it open who has printed the last line of JSON (:mod:`deepgym.own_print`). These raise no such
doubt: their compiled code starts no program, and prints a text of the verifier's only by way of
Python's ``sys.stdout``.

That was read in the compiled libraries of each release on PyPI since 2022, up to the one named
here: no call in them starts a program, or writes what can be a verdict to a descriptor or a file.
A newer release counts as quiet too, and so does a build from elsewhere, such as a distribution's:
the name decides.
"""

# What a verifier imports: its name on PyPI, and the last release that was read.
QUIET_PACKAGES = {
    'Levenshtein': ('Levenshtein', '0.28.0'),
    'aiohttp': ('aiohttp', '3.14.5'),
    'bottleneck': ('Bottleneck', '1.6.1'),
    'charset_normalizer': ('charset-normalizer', '3.5.3'),
    'coverage': ('coverage', '7.18.1'),
    'frozenlist': ('frozenlist', '1.8.0'),
    'greenlet': ('greenlet', '3.5.6'),
    'hypothesis': ('hypothesis', '6.179.0'),
    'jiter': ('jiter', '0.21.0'),
    'lz4': ('lz4', '4.4.5'),
    'markupsafe': ('MarkupSafe', '3.0.4'),
    'mmh3': ('mmh3', '5.3.2'),
    'msgpack': ('msgpack', '1.2.4'),
    'multidict': ('multidict', '7.3.0'),
    'numpy': ('numpy', '2.6.0'),
    'orjson': ('orjson', '3.13.0'),
    'pandas': ('pandas', '3.1.2'),
    'propcache': ('propcache', '0.5.4'),
    'psutil': ('psutil', '7.2.2'),
    'pydantic_core': ('pydantic_core', '2.50.5'),
    'rapidfuzz': ('RapidFuzz', '4.0.1'),
    'regex': ('regex', '2026.12.32'),
    'rpds': ('rpds-py', '2026.12.2'),
    'simplejson': ('simplejson', '4.3.0'),
    'sqlalchemy': ('SQLAlchemy', '2.1.10'),
    'tornado': ('tornado', '6.6.2'),
    'ujson': ('ujson', '6.1.0'),
    'wrapt': ('wrapt', '2.5.2'),
    'xxhash': ('xxhash', '4.1.0'),
    'yaml': ('PyYAML', '6.0.5'),
    'yarl': ('yarl', '1.25.1'),
    'zstandard': ('zstandard', '0.26.0'),
}
