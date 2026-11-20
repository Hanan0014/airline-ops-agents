#!/usr/bin/env bash
# Creates the GitHub repo and pushes this project.
# Run from the project root:  bash scripts/setup_github.sh
# Needs: git and the GitHub CLI (https://cli.github.com) logged in with `gh auth login`.
set -euo pipefail

REPO_NAME="${1:-airline-ops-agents}"
VISIBILITY="${2:-private}"   # change to "public" when you're ready to show it

command -v git >/dev/null || { echo "Install git first"; exit 1; }
command -v gh  >/dev/null || { echo "Install GitHub CLI first: https://cli.github.com"; exit 1; }
gh auth status >/dev/null 2>&1 || { echo "Run: gh auth login"; exit 1; }

if [ ! -d .git ]; then
  git init -b main
fi

git add .
git commit -m "T-001: project plan, tickets and starter structure" || echo "Nothing new to commit"

gh repo create "$REPO_NAME" --"$VISIBILITY" --source . --remote origin --push \
  --description "Multi-agent autonomous AI for airline ops: guardrails, human-in-the-loop, multi-turn evals"

echo "Done: $(gh repo view --json url -q .url)"
