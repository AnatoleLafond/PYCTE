#!/usr/bin/env bash
# Moves the submodules in extern/ to other versions. The new versions are staged, not committed.
#
#   extern/update.sh                      GEMS3K, xGEMS: newest release tag; optima: newest commit of its branch
#   extern/update.sh GEMS3K               only GEMS3K, to its newest release tag
#   extern/update.sh GEMS3K=v5.4.1 eigen=3.4.0   the given tag, branch or commit
#
# Names: GEMS3K, xGEMS, optima, eigen, spdlog. Without "=", a submodule goes to its newest release tag
# (vX.Y.Z or X.Y.Z), or, if .gitmodules gives it a branch (optima), to the newest commit of that branch.
# Then: build and test, update pycte/gems_src/NOTICE.txt, and commit extern/ with .gitmodules.
set -euo pipefail
cd "$(dirname "$0")/.."

[ $# -gt 0 ] || set -- GEMS3K xGEMS optima

for arg in "$@"; do
    name=${arg%%=*}
    path=extern/$name
    [ "$name" = eigen ] && path=extern/include/eigen3   # the folder name eigen3 is needed by xGEMS
    url=$(git config -f .gitmodules "submodule.$path.url") || { echo "unknown submodule: $name" >&2; exit 1; }
    [ -e "$path/.git" ] || git submodule update --init --depth 1 "$path"

    if [[ $arg == *=* ]]; then
        ref=${arg#*=}
    elif branch=$(git config -f .gitmodules "submodule.$path.branch"); then
        ref=$branch
    else
        # newest release tag: only plain version numbers, no pre-releases
        ref=$(git ls-remote --tags --refs "$url" | sed 's|.*refs/tags/||' | grep -E '^v?[0-9]+(\.[0-9]+)+$' \
              | sort -V | tail -1)
        [ -n "$ref" ] || { echo "$name: no release tag found" >&2; exit 1; }
    fi

    old=$(git -C "$path" rev-parse --short HEAD)
    git -C "$path" fetch -q --depth 1 origin "$ref"
    git -C "$path" checkout -q FETCH_HEAD
    git add "$path"
    echo "$name: $old -> $(git -C "$path" rev-parse --short HEAD) ($ref)"
done
