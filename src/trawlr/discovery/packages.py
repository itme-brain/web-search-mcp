"""Recognize package references (name, version, ecosystem) in a search query."""

from __future__ import annotations

from dataclasses import dataclass
import re

# Cue word -> (OSV ecosystem, deps.dev system). deps.dev has no Packagist.
ECOSYSTEM_CUES: dict[str, tuple[str, str | None]] = {
    **dict.fromkeys(("pypi", "pip", "python"), ("PyPI", "PYPI")),
    **dict.fromkeys(("npm", "node", "nodejs", "javascript", "typescript"), ("npm", "NPM")),
    **dict.fromkeys(("crate", "crates", "cargo", "rust"), ("crates.io", "CARGO")),
    **dict.fromkeys(("golang",), ("Go", "GO")),
    **dict.fromkeys(("maven", "java", "gradle"), ("Maven", "MAVEN")),
    **dict.fromkeys(("nuget", "dotnet", "csharp"), ("NuGet", "NUGET")),
    **dict.fromkeys(("gem", "gems", "rubygems", "ruby"), ("RubyGems", "RUBYGEMS")),
    **dict.fromkeys(("composer", "packagist", "php"), ("Packagist", None)),
}
OSV_ECOSYSTEMS = ("PyPI", "npm", "crates.io", "Go", "Maven", "RubyGems", "NuGet", "Packagist")
DEPS_DEV_SYSTEMS = {osv: deps for osv, deps in ECOSYSTEM_CUES.values()}

_FILLER = frozenset({
    "a", "affect", "affected", "affects", "an", "any", "are", "by", "check", "dependency", "do", "does",
    "find", "for", "has", "have", "how", "in", "is", "it", "known", "latest", "library", "list", "module",
    "my", "newest", "of", "on", "package", "release", "show", "the", "to", "using", "ver", "version",
    "versions", "what", "whats", "which", "with",
})
_TOKEN = re.compile(r"@?[\w][\w.\-/:@+]*")
_VERSION = re.compile(r"v?\d+(?:\.\d+)+(?:[-+][\w.]+)?|v\d+")
_GO_MODULE = re.compile(r"[a-z0-9.-]+\.[a-z]{2,}(?:/[\w.\-~]+)+")
_MAVEN_COORDINATE = re.compile(r"[\w.\-]+\.[\w.\-]+:[\w.\-]+")


@dataclass(frozen=True)
class PackageRef:
    name: str
    version: str | None = None
    ecosystem: str | None = None
    """OSV ecosystem name, e.g. "PyPI", or None when the query does not say."""


def _shape_ecosystem(name: str) -> str | None:
    if _GO_MODULE.fullmatch(name):
        return "Go"
    if _MAVEN_COORDINATE.fullmatch(name):
        return "Maven"
    if name.startswith("@") and "/" in name:
        return "npm"
    return None


def parse_package(query: str, *, ignore: frozenset[str] = frozenset()) -> PackageRef | None:
    """Find one package reference; `ignore` lists topic words such as "vulnerable"."""
    tokens = [token.rstrip(".,;:?!") for token in _TOKEN.findall(query)]
    lowered = [token.lower() for token in tokens]
    ecosystem = next((ECOSYSTEM_CUES[word][0] for word in lowered if word in ECOSYSTEM_CUES), None)
    skip = _FILLER | ignore | ECOSYSTEM_CUES.keys()

    name = version = None
    for token in tokens:
        if "@" in token[1:]:
            candidate, _, tail = token.rpartition("@")
            if candidate and _VERSION.fullmatch(tail):
                name, version = candidate, tail
                break
    if name is None:
        for index, token in enumerate(tokens):
            if not _VERSION.fullmatch(token):
                continue
            before = [t for t in tokens[:index] if t.lower() not in skip and not _VERSION.fullmatch(t)]
            if before:
                name, version = before[-1], token
                break
    if name is None:
        candidates = [t for t, low in zip(tokens, lowered) if low not in skip and not _VERSION.fullmatch(t)]
        if len(candidates) != 1:
            return None
        name = candidates[0]

    ecosystem = ecosystem or _shape_ecosystem(name)
    if version and ecosystem != "Go":
        version = version.removeprefix("v")
    if ecosystem in {"PyPI", "npm", "crates.io"} and not name.startswith("@"):
        name = name.lower()
    return PackageRef(name=name, version=version, ecosystem=ecosystem)
