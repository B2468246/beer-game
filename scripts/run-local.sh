#!/usr/bin/env bash
# Run the Beer Game on this computer (macOS or Linux).
#
#   scripts/run-local.sh                      human mode; AI modes if ANTHROPIC_API_KEY is set
#   BEERGAME_FAKE_AI=1 scripts/run-local.sh   AI modes with a fake agent, no key, no cost
#   PORT=8001 scripts/run-local.sh            another port (default 8000)
#
# Creates .venv with Python 3.11 or newer if it is missing, installs requirements.txt,
# loads .env if it exists (a variable set on the command line keeps its value), sets
# BEERGAME_LOCAL=1 and starts the server. Stop it with Ctrl+C.

set -euo pipefail

cd "$(dirname "$0")/.."

# True if the Python given as $1 is 3.11 or newer.
recent_python() {
    "$1" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null
}

# Loads .env. A variable that is already set, for example by PORT=8001 in front of the
# command, keeps its value: it is saved before and set again after .env.
load_env_file() {
    local keep="" name
    for name in $(sed -n 's/^[[:space:]]*\(export[[:space:]]\{1,\}\)\{0,1\}\([A-Za-z_][A-Za-z0-9_]*\)=.*/\2/p' .env); do
        if printenv "$name" >/dev/null; then
            keep="$keep$(printf 'export %s=%q;' "$name" "$(printenv "$name")")"
        fi
    done
    set -a
    # shellcheck disable=SC1091
    . ./.env
    set +a
    eval "$keep"
}

if [ -f .env ]; then
    echo "Loading settings from .env (settings on the command line win)"
    load_env_file
fi

if [ ! -x .venv/bin/python ]; then
    python=""
    for candidate in python3.13 python3.12 python3.11 python3; do
        if command -v "$candidate" >/dev/null 2>&1 && recent_python "$candidate"; then
            python="$candidate"
            break
        fi
    done
    if [ -z "$python" ]; then
        echo "The Beer Game needs Python 3.11 or newer (3.12 recommended)." >&2
        echo "The python3 that comes with macOS is older. Install Python from python.org" >&2
        echo "or with Homebrew (brew install python@3.12), then run this script again." >&2
        exit 1
    fi
    echo "Creating .venv with $("$python" --version)"
    "$python" -m venv .venv
elif ! recent_python .venv/bin/python; then
    echo "The .venv folder uses $(.venv/bin/python --version), but 3.11 or newer is needed." >&2
    echo "Delete the .venv folder and run this script again." >&2
    exit 1
fi

echo "Installing the requirements (only the first run takes a while)"
.venv/bin/python -m pip install --disable-pip-version-check --quiet -r requirements.txt

export BEERGAME_LOCAL=1
export PYTHONUNBUFFERED=1

if [ "${BEERGAME_FAKE_AI:-}" = "1" ]; then
    echo "AI agents: fake agent (orders its incoming order, no API calls, no cost)."
elif [ -n "${ANTHROPIC_API_KEY:-}" ]; then
    echo "AI agents: Claude, billed to your ANTHROPIC_API_KEY."
else
    echo "AI agents: off (no ANTHROPIC_API_KEY). The human mode works."
    echo "To try the AI modes without a key: BEERGAME_FAKE_AI=1 scripts/run-local.sh"
fi
if [ -z "${BEERGAME_ACCESS_CODE:-}" ]; then
    echo "No access code: anyone on your network who opens the address can use the"
    echo "instructor screens. Set BEERGAME_ACCESS_CODE when you run a class."
fi

exec .venv/bin/python server.py
