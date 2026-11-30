#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
mode=${1-build}
if [[ $# -gt 1 || ( $mode != build && $mode != --check ) ]]; then
    printf 'usage: %s [build|--check]\n' "$0" >&2
    exit 2
fi

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

# Resolve a caller-relative TMPDIR before moving to the repository root.
if [[ $mode == --check ]]; then
    scratch=$(realpath -e -- "${TMPDIR:-/tmp}")
fi
CDPATH= cd -- "$(dirname -- "$0")/.."

read_version() {
    local tool=$1
    command -v "$tool" >/dev/null || fail "missing required tool: $tool"
    version=$("$tool" --version) || fail "cannot query version: $tool"
    version=${version%%$'\n'*}
}

read_version glslangValidator
[[ $version =~ ^Glslang\ Version:\ [0-9]+:16\.6\.0$ ]] ||
    fail "glslangValidator: unexpected version: $version (expected glslang 16.6.0)"

# Shallow builds report the full HEAD; tagged checkouts use Git's chosen
# abbreviation length. Keep at least as many hex digits as the original pin.
spirv_revision=ef96ed763b43b59b33b31b362f09a02b729fa1c9
spirv_describe='^SPIRV-Tools v2026\.4 v[^[:space:]]+-[0-9]+-g([0-9a-f]{9,40})$'
for tool in spirv-val spirv-dis; do
    read_version "$tool"
    if [[ $version != "SPIRV-Tools v2026.4 $spirv_revision" ]] &&
        { [[ ! $version =~ $spirv_describe ]] || [[ $spirv_revision != "${BASH_REMATCH[1]}"* ]]; }; then
        fail "$tool: unexpected version: $version (expected SPIRV-Tools 2026.4 at $spirv_revision)"
    fi
done

shopt -s nullglob dotglob
output=shaders/spv
[[ -d $output && ! -L $output ]] || fail "expected shader output directory: $output"

# Lock the directory itself so --check needs no write access to the repository.
# A writer holds the lock until its staging directory has been cleaned up.
command -v flock >/dev/null || fail "missing required tool: flock (util-linux)"
exec {output_lock}<"$output"

# A build stages on the destination filesystem so publishing uses rename, not copy.
# Checks can share the directory, but must see the complete published set.
if [[ $mode == build ]]; then
    flock --exclusive "$output_lock"
    tmp=$(mktemp -d -- "$output/.build.XXXXXXXX")
else
    flock --shared "$output_lock"
    published=$(realpath -e -- "$output")
    if [[ $scratch == "$published" || $scratch == "$published/"* ]]; then
        fail "TMPDIR for --check must be outside $output"
    fi
    tmp=$(mktemp -d -- "$scratch/botpsy-shaders.XXXXXXXX")
fi
trap 'rm -rf -- "$tmp"' EXIT

# Use the runtime's feature gates to check the requirements of each module.
awk '
    /^shaders! \{/ { inventory = 1; next }
    inventory && /^}/ { exit }
    inventory {
        while (match($0, /=> "[a-z0-9_]+"([[:blank:]]*\[[a-z_,[:blank:]]+\])?/)) {
            split(substr($0, RSTART, RLENGTH), entry, "\"")
            printf "%s.spv\t%s\n", entry[2], entry[3]
            $0 = substr($0, RSTART + RLENGTH)
        }
    }
' src/vulkan/pipeline.rs | sort > "$tmp/registry"
declare -A requirements
while IFS=$'\t' read -r artifact features; do
    requirements[${artifact%.spv}]=$features
done < "$tmp/registry"

compile() {
    local source=$1 name=$2
    shift 2
    [[ ! -e $tmp/$name.spv ]] || fail "duplicate shader recipe: $name"
    # glslang emits LocalSizeId for SPIR-V 1.6 even with fixed GLSL sizes.
    # A Vulkan 1.3 consumer can load SPIR-V 1.5 without maintenance4.
    glslangValidator -V --target-env vulkan1.3 --target-env spirv1.5 -S comp -Os -Ishaders \
        "$@" "$source" -o "$tmp/$name.spv"
    spirv-val --target-env vulkan1.3 "$tmp/$name.spv"
    # Vulkan 1.3 validation allows SPIR-V 1.6, but the runtime embeds 1.5
    # only and loads each module as a compute pipeline with entry point main.
    spirv-dis --raw-id --no-indent "$tmp/$name.spv" -o - |
        awk -v shader="$name" -v features="${requirements[$name]-}" '
        BEGIN {
            needs_dot = shader ~ /_packed_dot$/ || shader ~ /^head_packed_/
            count = split(features, names, /[^a-z_]+/)
            for (i = 1; i <= count; ++i) gated[names[i]] = 1
        }
        $0 == "; Version: 1.5" { version_ok = 1 }
        $1 == "OpEntryPoint" {
            ++entries
            if ($2 == "GLCompute" && $4 == "\"main\"") main = 1
        }
        $1 == "OpCapability" {
            if ($2 == "Shader" || $2 == "PhysicalStorageBufferAddresses") next
            if ((gated["projection_subgroup"] || gated["full_subgroups"]) && $2 == "GroupNonUniform") next
            if (gated["projection_subgroup"] && $2 == "GroupNonUniformArithmetic") next
            if (gated["full_subgroups"] && $2 == "GroupNonUniformShuffle") next
            if (gated["packed_dot"] && $2 ~ /^DotProduct(Input4x8BitPacked)?(KHR)?$/) next
            print; invalid = 1
        }
        # Some optional device requirements (such as maximal reconvergence)
        # add an extension and execution mode, but no new capability.
        $1 == "OpExtension" && !(gated["packed_dot"] && $2 == "\"SPV_KHR_integer_dot_product\"") { print; invalid = 1 }
        $1 == "OpExecutionModeId" || ($1 == "OpExecutionMode" && $3 != "LocalSize") { print; invalid = 1 }
        $2 == "=" && $3 ~ /^OpSUDot(KHR)?$/ && $NF ~ /^PackedVectorFormat4x8Bit(KHR)?$/ { packed_dot = 1 }
        END {
            if (!version_ok) { print shader ": expected SPIR-V 1.5"; invalid = 1 }
            if (entries != 1 || !main) { print shader ": expected one GLCompute entry point named main"; invalid = 1 }
            if (needs_dot && !packed_dot) { print shader ": missing packed mixed dot"; invalid = 1 }
            if (invalid) print "unexpected SPIR-V requirements in " shader
            exit invalid
        }
    ' >&2
}

for shader in shaders/*.comp; do
    name=${shader##*/}
    compile "$shader" "${name%.comp}"
done
compile shaders/sample.comp sample_lab -DBOTPSY_LAB=1
compile shaders/gdn_prepare.comp gdn_prepare_log_lab -DBOTPSY_GDN_LOG_DECAY=1
for shader in project project_batch head; do
    compile "shaders/$shader.comp" "${shader}_packed_dot" -DBOTPSY_PACKED_DOT=1
done
compile shaders/norm.comp residual_norm_lab -DBOTPSY_RESIDUAL_NORM=1
compile shaders/activation_pack.comp gated_activation_pack_lab -DBOTPSY_GATED_PACK=1
compile shaders/embed.comp embed_block_lab -DBOTPSY_HEAD_BLOCK_MAJOR=1
compile shaders/head.comp head_f32_block_lab -DBOTPSY_HEAD_BLOCK_MAJOR=1
compile shaders/head.comp head_packed_block_lab -DBOTPSY_PACKED_DOT=1 -DBOTPSY_HEAD_BLOCK_MAJOR=1
compile shaders/head.comp head_packed_shuffle_lab -DBOTPSY_PACKED_DOT=1 -DBOTPSY_HEAD_SUBGROUP=1
compile shaders/head.comp head_packed_block_shuffle_lab -DBOTPSY_PACKED_DOT=1 -DBOTPSY_HEAD_BLOCK_MAJOR=1 -DBOTPSY_HEAD_SUBGROUP=1

cut -f1 "$tmp/registry" > "$tmp/embedded"
artifacts=("$tmp"/*.spv)
printf '%s\n' "${artifacts[@]##*/}" | sort > "$tmp/generated"
diff -u --label embedded --label generated "$tmp/embedded" "$tmp/generated"

abandoned=()
for dest in "$output"/*; do
    [[ $dest != "$tmp" ]] || continue
    # The directory lock rules out other active writers. Only the exact
    # private mktemp namespace is exempt; a symlink is not a staging area.
    if [[ $dest =~ ^$output/\.build\.[[:alnum:]]{8}$ && -d $dest && ! -L $dest && -O $dest ]]; then
        if [[ $mode == build ]]; then
            abandoned+=("$dest")
        fi
        continue
    fi
    [[ ${dest##*/} == *.spv && -f "$tmp/${dest##*/}" ]] || fail "orphaned shader: $dest"
    [[ -f $dest && ! -L $dest ]] || fail "not a regular shader file: $dest"
done

publish=()
for spv in "${artifacts[@]}"; do
    dest=$output/${spv##*/}
    if [[ ! -f $dest ]]; then
        [[ $mode == build ]] || fail "missing shipped shader: $dest"
    elif [[ $mode == --check ]]; then
        cmp -- "$spv" "$dest"
        continue
    elif cmp -s -- "$spv" "$dest"; then
        continue
    elif [[ $? != 1 ]]; then
        fail "cannot compare shader: $dest"
    fi
    publish+=("$spv")
done

# Do not publish until the whole set has compiled, validated, and passed inventory checks.
for spv in "${publish[@]}"; do
    mv -T -- "$spv" "$output/${spv##*/}"
done
if ((${#abandoned[@]})); then
    rm -rf -- "${abandoned[@]}"
fi
