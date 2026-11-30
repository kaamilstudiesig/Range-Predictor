#!/usr/bin/env bash
# Stores a GitHub fine-grained token (Actions: read & write on Range-Predictor) as a sensitive Vercel env var,
# redeploys, and test-fires the schedule. Input is hidden; the token is never written to disk here.
set -u
cd "$(dirname "$0")/../frontend"
read -r -s -p "Paste the GitHub token (github_pat_...), then Enter: " T; echo
[ -z "$T" ] && { echo "Empty - nothing saved."; exit 1; }
code=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $T" -H "Accept: application/vnd.github+json" \
  https://api.github.com/repos/kaamilstudiesig/Range-Predictor/actions/workflows/daily.yml)
[ "$code" = "200" ] || { echo "GitHub rejected the token (HTTP $code). Check repo access + Actions permission."; exit 1; }
echo "Token works with GitHub. Saving to Vercel..."
vercel env rm GITHUB_DISPATCH_TOKEN production --yes >/dev/null 2>&1
printf '%s' "$T" | vercel env add GITHUB_DISPATCH_TOKEN production --sensitive >/dev/null 2>&1 || { echo "vercel env add failed"; exit 1; }
unset T
echo "Saved. Redeploying so the function sees it (about 3-4 min)..."
vercel deploy --prod --yes >/dev/null 2>&1 && echo "Redeployed." || { echo "Redeploy failed - run: vercel deploy --prod"; exit 1; }
echo "Test-firing the schedule now (this starts one real GitHub Actions run)..."
vercel schedules invoke daily-loop-dispatch 2>&1 | tail -3
echo "Done. Check https://github.com/kaamilstudiesig/Range-Predictor/actions"
