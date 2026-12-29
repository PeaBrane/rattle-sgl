#!/usr/bin/env bash
# Shared setup and positive checks for the standalone and mutation builds.
set -euo pipefail
umask 077
unset CDPATH

die() { printf '%s\n' "$*" >&2; exit 1; }

cleanup_build() {
    # Bazel seals output directories. Leave symlink targets and hard-linked files alone.
    find "${scratch:?}" -type d ! -perm -0200 -exec chmod u+w {} +
    rm -rf -- "$scratch"
}

prepare() {
    [[ $# == 2 && $1 != -* && $2 != -* ]] || die "usage: $0 RATTLE_CHECKOUT NEW_OUTPUT_DIRECTORY"
    local upstream revision root bazel_path
    revision=3237c1496bb7566637d2bacf51c67d8c984d4e56
    root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
    upstream=$(git -C "$1" rev-parse --show-toplevel)
    [[ $(git -C "$upstream" rev-parse HEAD) == "$revision" ]] || die "expected Rattle $revision"
    bazel_path=$(type -P bazel) || die "missing native Bazel executable on PATH"

    mkdir -- "$2"
    out=$(realpath -- "$2")
    scratch=$(mktemp -d)
    trap cleanup_build EXIT
    scratch=$(realpath -- "$scratch")
    workspace=$scratch/upstream/rattle
    package=$workspace/pilot/serving
    binary=$workspace/bazel-bin/pilot/serving/sgl

    # Archive the pinned tree so that local edits, previous outputs and other
    # packages in the upstream checkout cannot enter this workspace.
    mkdir "$scratch/upstream"
    git --no-replace-objects -C "$upstream" archive "$revision" | tar -xf - -C "$scratch/upstream"
    install -Dm755 "$upstream/rattle/build/rattle" "$workspace/build/rattle"
    install -m755 "$bazel_path" "$scratch/bazel"
    mkdir -p "$workspace/pilot"
    mkdir "$package"
    (
        cd "$root"
        shopt -s globstar nullglob dotglob
        cp --parents BUILD.bazel src/**/*.rt proofs/**/*.antt specs/**/*.antt "$package"
    )
    [[ -s $package/src/main.rt && -s $package/proofs/Lib.antt ]] || die "missing scheduler inputs"

    # Pin the entire rule. Reject even an indirect change to its proof settings.
    (
        cd "$scratch"
        sha256sum -c <<'PINS'
7f775b54bbec487efaf0f49ccda1d2ed02cd34f582edfdd6aeeec76e39ef585c  bazel
f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0  upstream/rattle/build/rattle
c7d923231f6ebcbd05e41eb196464772c5c2632a322d1b251ad2902dcc665d70  upstream/rattle/pilot/serving/BUILD.bazel
PINS
    )
    (
        cd "$package"
        shopt -s globstar nullglob dotglob
        sha256sum BUILD.bazel src/**/*.rt proofs/**/*.antt specs/**/*.antt
    ) > "$out/inputs.sha256"
    cat > "$out/expected.txt" <<'REPLIES'
1
1 7 1 0 1 2 0 3 4
0
1 7 2 2 2 1 0 1 5
1
3
0 0 0 1 0 3 0
REPLIES
}

run_bazel() {
    local label=$1
    shift
    if (( $# == 0 )); then set -- //pilot/serving:sgl; fi
    local -a caches=()
    if [[ -n ${RATTLE_CACHE_DIR:-} ]]; then
        [[ $RATTLE_CACHE_DIR == /* ]] || die "RATTLE_CACHE_DIR must be absolute"
        caches=(--disk_cache="$RATTLE_CACHE_DIR/actions" --repository_cache="$RATTLE_CACHE_DIR/repos")
    fi
    bazel_exit=0
    (
        cd "$workspace" || exit 2
        "$scratch/bazel" --batch --nosystem_rc --nohome_rc --bazelrc=/dev/null \
            --output_user_root="$scratch/outputs" build --jobs=1 --spawn_strategy=local "${caches[@]}" \
            '--remote_download_regex=.*\.verdict$' --color=no --noshow_progress \
            --nokeep_going "$@"
    ) > "$out/$label.log" 2>&1 || bazel_exit=$?
    printf '%s\n' "$bazel_exit" > "$out/$label.exit"
}

check_rejection() {
    local label=$1 file=$package/src/$2.rt before=$3 after=$4 function_name=$5 goal=$6
    cp -- "$file" "$scratch/$label.orig"
    awk -v before="$before" -v after="$after" '
        $0 == before { $0 = after; changed++ }
        { print }
        END { if (changed != 1) exit 1 }
    ' "$scratch/$label.orig" > "$file" || die "$label needs exactly one matching source line"
    run_bazel "$label" "${9:-//pilot/serving:sgl}"
    if (( bazel_exit != 1 )); then
        tail -n 40 "$out/$label.log" >&2
        die "$label returned $bazel_exit, expected a failed proof"
    fi

    # A different error (including malformed source) is not evidence for this control.
    awk -v fn="$function_name" -v goal="$goal" -v caller="${7-}" -v extra="${8-}" '
        /error executing RattleTheorem command/ { theorem = 1 }
        /^error:/ {
            errors++
            expected = ($2 == "`" fn "`" && $3 == "has" && $4 == "goals")
            propagated = (caller != "" && $2 == "`" caller "`" && $3 == "has" && $4 == "goals")
        }
        expected && $1 == "goal" && $2 == goal "," { found = 1 }
        propagated && $1 == "goal" && $2 == extra "," { also = 1 }
        END { exit !(theorem && found && (caller == "" ? errors == 1 : errors == 2 && also)) }
    ' "$out/$label.log" || {
        # A long caller context can push the primary failure out of the tail.
        awk '/^error:|^ *-->/ { print } $1 == "goal" { print "    goal " $2, $3, $4 }' \
            "$out/$label.log" >&2
        tail -n 20 "$out/$label.log" >&2
        die "$label expected $function_name $goal${7:+ and $7 $8}, see $out/$label.log"
    }
    cp -- "$scratch/$label.orig" "$file"
    printf 'Rejected %s at %s %s%s\n' "$label" "$function_name" "$goal" "${7:+ and $7 $8}"
}

check_positive() {
    local label=$1 run_exit=0
    (cd "$package" && sha256sum --check --quiet "$out/inputs.sha256")
    run_bazel "$label"
    (( bazel_exit == 0 )) || die "build failed, see $out/$label.log"
    [[ -s $binary && -x $binary && -s $binary.verdict ]] || die "missing executable or verdict"
    cmp -- "$binary.verdict" "$binary"
    timeout 10s "$binary" > "$out/$label.stdout" <<'REQUESTS' || run_exit=$?
4 2 2 2
S 7 2 3 4 5
P
D 7 1 9 0
P
C 7
D 7 2 3 0
M
REQUESTS
    printf '%s\n' "$run_exit" > "$out/$label.run-exit"
    (( run_exit == 0 )) || die "smoke run failed with exit $run_exit"
    awk '{$1=$1; print}' "$out/$label.stdout" | diff -u "$out/expected.txt" -
}

publish_checked() {
    cp -- "$binary.verdict" "$out/sgl.verdict"
    install -m755 "$binary" "$out/sgl.tmp"
    (
        cd "$out"
        cmp sgl.verdict sgl.tmp || die "output mismatch"
        mv sgl.tmp sgl
        sha256sum sgl sgl.verdict > outputs.sha256
    )
    printf 'Checked executable %s/sgl\n' "$out"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    prepare "$@"
    check_positive build
    publish_checked
fi
