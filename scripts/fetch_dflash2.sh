#!/usr/bin/env bash
# Fetch the DFlash2 drafter (incoai/Inkling-2-Mini-DFlash2, Apache-2.0) at its pinned revision into DFLASH2_DIR on
# this node, check its SHA-256, then copy it to the worker and check it there. A copy that already checks out is kept.
# Resumable (curl -C -). HF_TOKEN is sent when set. scripts/prepare.sh runs it.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh
need_pair
sha_ok() { [[ -f "$1/model.safetensors" && "$(sha256sum "$1/model.safetensors" | cut -d' ' -f1)" == "$DFLASH2_SHA256" ]]; }
AUTH=(); [[ -n "${HF_TOKEN:-}" ]] && AUTH=(-H "Authorization: Bearer $HF_TOKEN")
mkdir -p "$DFLASH2_DIR"
if sha_ok "$DFLASH2_DIR" && [[ -f "$DFLASH2_DIR/config.json" ]]; then
  log "the drafter in $DFLASH2_DIR checks out"
else
  for f in config.json README.md model.safetensors; do
    log "fetching $f"
    curl -fL --retry 5 --retry-delay 5 -C - "${AUTH[@]}" -o "$DFLASH2_DIR/$f" \
      "https://huggingface.co/$DFLASH2_REPO/resolve/$DFLASH2_REV/$f" || die "could not fetch $f"
  done
  sha_ok "$DFLASH2_DIR" || die "model.safetensors does not match the pinned SHA-256 $DFLASH2_SHA256"
  log "SHA-256 OK"
fi
ssh "$WORKER" "mkdir -p '$DFLASH2_DIR'" </dev/null
rsync -a "$DFLASH2_DIR/" "$WORKER:$DFLASH2_DIR/"
got=$(ssh "$WORKER" "sha256sum '$DFLASH2_DIR/model.safetensors'" </dev/null | cut -d' ' -f1)
[[ "$got" == "$DFLASH2_SHA256" ]] || die "the worker's model.safetensors is $got, not $DFLASH2_SHA256"
log "$DFLASH2_REPO@${DFLASH2_REV:0:12} is in $DFLASH2_DIR on both nodes"
