#!/bin/bash
# The GPU tests of a commit, on a machine with a GPU: GitHub's runners have none.
#
#   .github/gpu_tests.sh            runs them on the commit checked out
#   .github/gpu_tests.sh --report   also marks the commit on GitHub as passed or failed
#
# With --report, RUTTICE_GITHUB_TOKEN holds a token that may write commit statuses of this
# repository and nothing else. Only the commit and passed or failed are sent, never the log,
# which names the GPU.
set -u -o pipefail
cd "$(git rev-parse --show-toplevel)" || exit 2

report=no
case "${1-}" in
    "") ;;
    --report) report=yes ;;
    *) echo "usage: $0 [--report]" >&2; exit 2 ;;
esac

if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "there are changes not committed: the result would not be that of a commit" >&2
    exit 2
fi
commit=$(git rev-parse HEAD)

if [ $report = yes ]; then
    if [ -z "${RUTTICE_GITHUB_TOKEN-}" ]; then
        echo "--report needs RUTTICE_GITHUB_TOKEN" >&2
        exit 2
    fi
    if [ -z "$(git branch -r --contains "$commit")" ]; then
        echo "push the commit first: GitHub does not know $commit" >&2
        exit 2
    fi
    repository=$(git remote get-url origin | sed -E 's#^.*github\.com[:/]##; s#\.git$##')
fi

log=$(mktemp -t ruttice_gpu_tests.XXXXXX.log)
echo "commit $commit, log $log"
state=failure
if cargo test --locked --release --features cuda-bridge --test cuda_bridge -- \
    --test-threads=1 --nocapture 2>&1 | tee "$log" && ! grep SKIPPED "$log"; then
    state=success
fi
if [ "$(git rev-parse HEAD)" != "$commit" ] \
    || [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "the files changed during the run: no result" >&2
    exit 2
fi
echo "GPU tests of $commit: $state"

if [ $report = yes ]; then
    # The token goes through stdin: an argument would show in the list of processes.
    printf 'header = "Authorization: Bearer %s"\n' "$RUTTICE_GITHUB_TOKEN" \
        | curl -fsS -o /dev/null --config - -X POST -H "Accept: application/vnd.github+json" \
            -d "{\"state\":\"$state\",\"context\":\"GPU tests\",\"description\":\"run by hand\"}" \
            "https://api.github.com/repos/$repository/statuses/$commit" \
        || { echo "GitHub did not take the status" >&2; exit 3; }
fi
[ $state = success ]
