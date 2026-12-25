#!/usr/bin/env bash
# Build both online pages into <site>/yamc-online and <site>/yani-online, for
# the docs deployment.
#
#   online/build-pages.sh <site>
#
# Each page installs its package from PyPI. A package with no release there yet
# gets a page that says so, and the rest of the site still deploys. Only a 404
# from PyPI counts as "no release": any other failure stops the build, so a
# network fault cannot replace a working page.
set -euo pipefail

site="$(cd "${1:?usage: build-pages.sh <site>}" && pwd)"
pypi="${PYPI_URL:-https://pypi.org/pypi}"
cd "$(dirname "$0")"

for project in yamc yani; do
    out="$site/$project-online"
    status="$(curl -sS -L --retry 3 -o /dev/null -w '%{http_code}' "$pypi/$project/json")"
    if [ "$status" = 404 ]; then
        echo "$project has no release on PyPI: writing a placeholder for $project-online"
        if [ -n "${GITHUB_ACTIONS:-}" ]; then
            echo "::warning::$project has no release on PyPI, so $project-online is a placeholder"
        fi
        mkdir -p "$out"
        sed "s/@PROJECT@/$project/g" unreleased.html > "$out/index.html"
    else
        (cd "$project" && node build.mjs)
        cp -r "$project/dist" "$out"
    fi
done
