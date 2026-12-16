#!/usr/bin/env bash
# Merge pull request <pr> with a merge commit and delete its branch, but only when it has
# at least one check and every check on its head succeeded or was skipped.
set -euo pipefail
pr=${1:?usage: scripts/merge.sh <pr>}
repo=$(gh repo view --json nameWithOwner -q .nameWithOwner)
sha=$(gh pr view "$pr" -R "$repo" --json headRefOid -q .headRefOid)
# gh exits non-zero while checks are pending or failed; the states below decide instead.
# The state, not gh's bucket: the bucket "skipping" also holds NEUTRAL.
checks=$(gh pr checks "$pr" -R "$repo" --json state,name -q '.[] | "\(.state)\t\(.name)"') || true
if [ -z "$checks" ]; then
    echo "refusing to merge #$pr: no checks on $sha" >&2
    exit 1
fi
bad=$(awk -F '\t' '$1 != "SUCCESS" && $1 != "SKIPPED"' <<<"$checks")
if [ -n "$bad" ]; then
    echo "refusing to merge #$pr, checks on $sha not passed:" >&2
    echo "$bad" >&2
    exit 1
fi
# --repo keeps gh from touching local branches and worktrees; --match-head-commit refuses
# if the head moved after the checks were read.
gh pr merge "$pr" -R "$repo" --merge --delete-branch --match-head-commit "$sha"
