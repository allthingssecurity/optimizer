#!/usr/bin/env bash
# Deploy the Weighted-Muon project page to Cloudflare Pages.
#
# One-time auth (interactive, opens a browser):
#     wrangler login
#
# Then deploy (creates the project on first run):
#     ./deploy.sh
#
# The site lives in ./site (index.html + weighted_muon.pdf + assets/).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PROJECT="${1:-weighted-muon}"

wrangler pages deploy "$HERE/site" \
  --project-name "$PROJECT" \
  --commit-dirty=true
