#!/usr/bin/env bash
# Format copies because rattle_format has no check-only mode.
set -euo pipefail
mode=${2-}
if [[ $# -lt 1 || $# -gt 2 || ($mode && $mode != --check && $mode != --write) ]]; then
    echo "usage: $0 RATTLE_CHECKOUT [--check|--write]" >&2
    exit 2
fi
upstream=$(realpath "$1")
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$root"
stage=$(mktemp -d)
trap 'rm -r -- "$stage"' EXIT

# Resolve imported operator precedences against the same prelude as the proofs.
ln -s "$upstream" "$stage/upstream"
mkdir "$stage/tree"
cat > "$stage/tree/antt-project.json" <<'EOF'
{"name":"Serving","src":".","mounts":{
    "RattleGenerated":"../upstream/rattle/logic/generated",
    "std":"../upstream/antt/lib","native":"../upstream/antt/lib/native"
}}
EOF

rt=()
proofs=()
git ls-files -z -- '*.rt' '*.antt' > "$stage/files"
while IFS= read -r -d '' file; do
    # Shared modules are also tracked at their canonical paths.
    [[ ! -L $file ]] || continue
    copy="$stage/tree/$file"
    mkdir -p "$(dirname "$copy")"
    cp "$file" "$copy"
    case $file in
        *.rt) rt+=("$copy") ;;
        *.antt) proofs+=("$copy") ;;
    esac
done < "$stage/files"

"$upstream/rattle/bazel-bin/tools/format/cli/rattle_format" "${rt[@]}"
"$upstream/antt/target/debug/antt" fmt "${proofs[@]}"
status=0
for copy in "${rt[@]}" "${proofs[@]}"; do
    file=${copy#"$stage/tree/"}
    if cmp -s "$file" "$copy"; then continue; fi
    if [[ $mode == --write ]]; then
        cp "$copy" "$file"
    else
        echo "needs formatting: $file" >&2
        status=1
    fi
done
exit "$status"
