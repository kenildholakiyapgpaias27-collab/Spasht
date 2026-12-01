#!/bin/zsh
# Make this Mac the Spasht server for the Vercel page, through a free Cloudflare quick tunnel.
#   ./serve-public.sh                 (stop with Ctrl-C)
# The tunnel's https address changes every time this starts: put the new one in Vercel's SPASHT_API_URL.
# The Gradio page at that address asks for the login in ~/.spasht/public-login.env.
cd "${0:A:h}" || exit 1
VERCEL_SITE="${VERCEL_SITE:-https://spasht-3qqq-seven.vercel.app}"
CLOUDFLARED="${CLOUDFLARED:-$HOME/.local/bin/cloudflared}"
LOG="$(mktemp -t spasht-tunnel)"

"$CLOUDFLARED" tunnel --no-autoupdate --url http://localhost:7860 >"$LOG" 2>&1 &
TUNNEL=$!
trap 'kill $TUNNEL 2>/dev/null' EXIT INT TERM

URL=""
for _ in {1..60}; do
  URL="$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$LOG" | head -1)"
  [[ -n "$URL" ]] && break
  sleep 1
done
if [[ -z "$URL" ]]; then
  echo "The tunnel didn't start:"; cat "$LOG"; exit 1
fi
mkdir -p ~/.spasht && echo "$URL" > ~/.spasht/public-url.txt

echo ""
echo "  Public address for Vercel's SPASHT_API_URL:  $URL"
echo "  Keep this window open. Ctrl-C stops Spasht and the tunnel."
echo ""

set -a; source ~/.spasht/public-login.env; set +a
export SPASHT_ALLOWED_HOSTS="${URL#https://}" SPASHT_BEHIND_PROXY=1 \
       SPASHT_CORS_ORIGINS="$VERCEL_SITE,http://localhost:5173"
.venv/bin/python app.py
