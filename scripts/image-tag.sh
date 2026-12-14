_root=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
POUW_TAG=$(git -C "$_root" rev-parse --short=12 HEAD:pouw-node)-$(git -C "$_root" rev-parse --short=12 HEAD:bombyx)
WORKER_TAG=$POUW_TAG-$(git -C "$_root" rev-parse --short=12 HEAD:worker)

require_image() {
  if ! docker image inspect "$1" >/dev/null 2>&1; then
    echo "FATAL: image $1 not found; build it with scripts/build-images.sh (or pass IMG=<image>)" >&2
    exit 1
  fi
  if [ -n "$(git -C "$_root" status --porcelain -- pouw-node worker bombyx)" ]; then
    echo "note: pouw-node/, worker/ or bombyx/ has uncommitted changes; images from build-images.sh contain committed code only" >&2
  fi
}
