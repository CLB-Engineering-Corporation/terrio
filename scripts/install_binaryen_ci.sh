#!/usr/bin/env bash
# Install the same Binaryen used by wasm-pack, before wasm-pack's direct-download fallback.
# The release API avoids the failing browser-download URL; retries handle transient failures.
# The pinned SHA-256 below is checked whichever way the archive is downloaded.
set -euo pipefail

: "${RUNNER_TEMP:?RUNNER_TEMP must name the runner temporary directory}"
: "${GITHUB_PATH:?GITHUB_PATH must name the runner path file}"

if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
  echo "This CI installer supports Linux x86_64 runners only." >&2
  exit 1
fi

readonly binaryen_version=130
# Published SHA-256 of binaryen-version_130-x86_64-linux.tar.gz.
readonly binaryen_sha256=0a18362361ad05465118cd8eeb72edaeec89de6894bc283576ef4e07aa3babcc
binaryen_dir=$(mktemp -d "$RUNNER_TEMP/terrio-binaryen.XXXXXX")
binaryen_archive="$binaryen_dir/binaryen-version_${binaryen_version}-x86_64-linux.tar.gz"

binaryen_asset="binaryen-version_${binaryen_version}-x86_64-linux.tar.gz"

# With the GitHub CLI when the runner has it; otherwise the same release API with curl and python3
# (the asset's API URL, not its browser-download URL), authenticated with GH_TOKEN when it is set.
download_binaryen() {
  if command -v gh > /dev/null; then
    timeout 180s gh release download "version_$binaryen_version" \
      --repo WebAssembly/binaryen \
      --pattern "$binaryen_asset" \
      --output "$binaryen_archive" --clobber
    return
  fi
  local auth=()
  if [[ -n ${GH_TOKEN:-} ]]; then
    auth=(-H "Authorization: Bearer $GH_TOKEN")
  fi
  local asset_url
  asset_url=$(curl -sSfL --max-time 60 "${auth[@]}" -H "Accept: application/vnd.github+json" \
      "https://api.github.com/repos/WebAssembly/binaryen/releases/tags/version_$binaryen_version" \
    | python3 -c 'import json, sys; print(next(a["url"] for a in json.load(sys.stdin)["assets"] if a["name"] == sys.argv[1]))' "$binaryen_asset") || return 1
  curl -sSfL --max-time 180 "${auth[@]}" -H "Accept: application/octet-stream" \
    -o "$binaryen_archive" "$asset_url"
}

for binaryen_attempt in 1 2 3; do
  if download_binaryen \
      && printf '%s  %s\n' "$binaryen_sha256" "$binaryen_archive" | sha256sum --check; then
    break
  fi
  if [[ $binaryen_attempt == 3 ]]; then
    echo "Could not download and verify Binaryen after three attempts." >&2
    exit 1
  fi
  sleep 5
done

tar -xzf "$binaryen_archive" -C "$binaryen_dir" "binaryen-version_$binaryen_version/bin/wasm-opt"
rm "$binaryen_archive"
binaryen_bin="$binaryen_dir/binaryen-version_$binaryen_version/bin"
"$binaryen_bin/wasm-opt" --version
printf '%s\n' "$binaryen_bin" >> "$GITHUB_PATH"
