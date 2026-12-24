#!/bin/zsh
set -eu
cd "${0:A:h}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
url=http://127.0.0.1:8765/
if /usr/bin/curl --silent --fail --max-time 5 "${url}api/jobs" | /usr/bin/grep -q '"stages"'; then
    exec /usr/bin/open "$url"
fi
echo "Leave this window open while using ArchVision. Press Control-C to stop."
exec .venv-try4/bin/python scripts/room_ui.py --open
