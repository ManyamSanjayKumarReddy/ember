#!/bin/sh
# Ember's installer for Linux.   curl -fsSL https://ember.theskilledguru.com/install.sh | sh
#
# It makes a Python environment of its own, installs Ember and the PyTorch that fits this machine into it, and puts the command `ember`
# where every terminal finds it. Nothing else on the machine changes. Again = update.
#
#   EMBER_DIR=/data/ember     where to install (default: ~/.local/share/ember, or a disk with room if that one is too full)
#   EMBER_CPU=1               the CPU version, also if there is an NVIDIA GPU
#   EMBER_PACKAGE=...         another version: ember-llm==0.1.0, or a wheel
#
# Remove it: sh install.sh --remove
set -eu

say() { printf '  %s\n' "$*"; }
die() { printf 'ember: %s\n' "$*" >&2; exit 1; }
gb() { awk "BEGIN { printf \"%.0f GB\", $1 / 1048576 }"; }
free_kb() { d=$1; while [ ! -d "$d" ]; do d=$(dirname "$d"); done; df -Pk "$d" | awk 'NR==2 { print $4 }'; }

main() {
  [ "$(uname -s)" = Linux ] || die "Ember runs on Linux only (on Windows: inside WSL2)"
  [ "$(uname -m)" = x86_64 ] || die "Ember needs an x86-64 CPU, this is $(uname -m)"
  [ -n "${HOME:-}" ] || die "HOME is not set"
  if [ "$(id -u)" = 0 ]; then bin=/usr/local/bin; else bin=$HOME/.local/bin; fi
  usual=$HOME/.local/share/ember
  note=$usual.where                                   # where an earlier run put it, if not in the usual place
  old=""; [ ! -f "$note" ] || old=$(cat "$note")

  if [ "${1:-}" = --remove ]; then
    dir=${EMBER_DIR:-${old:-$usual}}
    [ -f "$dir/.made-by-ember" ] || die "there is no Ember in $dir"
    rm -rf "$dir/env" "$dir/uv" "$dir/python" "$dir/.made-by-ember"; rmdir "$dir" 2>/dev/null || true
    rm -f "$bin/ember" "$note"
    say "Ember is gone. Models are still in ${dir}-models or ~/.cache/huggingface, 4-bit weights in ~/.cache/ember, logs in ~/.local/state/ember."
    return
  fi
  [ -z "${1:-}" ] || die "unknown: $1"

  gpu=""
  if [ -z "${EMBER_CPU:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
    gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1) || gpu=""
  fi
  if [ -n "$gpu" ]; then need=10485760; backend=auto; what="GPU version ($gpu)"; else need=2621440; backend=cpu; what="CPU version"; fi

  dir=${EMBER_DIR:-${old:-$usual}}
  if [ ! -d "$dir/env" ] && [ "$(free_kb "$dir")" -lt "$need" ]; then
    [ -z "${EMBER_DIR:-}" ] || die "$dir has $(gb "$(free_kb "$dir")") free, the $what needs about $(gb $need)"
    # of the disks this user may write to: one with a usual name (another may be shared or slow), then the one with the most room
    best=0; top=0; other=""
    while read -r _ where kind options _; do
      case $kind in ext2|ext3|ext4|xfs|btrfs|zfs|f2fs|nfs|nfs4|virtiofs|fuseblk|9p) ;; *) continue ;; esac
      case $where in /|/boot*|/snap*|/etc*|/usr*|/var/lib/*|/run*|*\\*) continue ;; esac
      case ,$options, in *,ro,*) continue ;; esac
      [ -d "$where" ] && [ -w "$where" ] || continue
      n=$(free_kb "$where"); [ "$n" -ge "$need" ] || continue
      case $where in /data*|/workspace*|/scratch*|/mnt*|/media*|/home*) rank=1 ;; *) rank=0 ;; esac
      if [ $rank -gt $top ] || { [ $rank -eq $top ] && [ "$n" -gt "$best" ]; }; then top=$rank best=$n other=$where; fi
    done < /proc/mounts
    [ "$best" -ge "$need" ] || die "$dir has $(gb "$(free_kb "$dir")") free, the $what needs about $(gb $need). Name a folder on another disk:
    curl -fsSL https://ember.theskilledguru.com/install.sh | EMBER_DIR=/other/disk/ember sh"
    say "$dir has only $(gb "$(free_kb "$dir")") free, so Ember goes to $other ($(gb "$best") free)"
    dir=$other/ember
  fi
  if [ "$dir" != "$usual" ]; then moved=1; else moved=""; fi            # then models go to that disk too
  if [ -e "$dir" ] && [ ! -f "$dir/.made-by-ember" ] && [ -n "$(ls -A "$dir")" ]; then
    die "$dir is there already and is not Ember's; choose another folder with EMBER_DIR"
  fi
  mkdir -p "$dir" "$bin" "${note%/*}"; : > "$dir/.made-by-ember"

  say "Installing Ember, $what, into $dir"
  # uv: an installer that brings its own Python and picks the PyTorch for this GPU's driver. It stays in Ember's folder.
  export UV_CACHE_DIR="$dir/uv/cache" UV_PYTHON_INSTALL_DIR="$dir/python" UV_NO_CONFIG=1
  unset VIRTUAL_ENV PYTHONPATH PYTHONHOME 2>/dev/null || true
  if [ ! -x "$dir/uv/uv" ]; then
    fetch https://astral.sh/uv/install.sh > "$dir/uv-install.sh" || die "cannot download uv; is there a connection?"
    UV_INSTALL_DIR="$dir/uv" UV_NO_MODIFY_PATH=1 INSTALLER_NO_MODIFY_PATH=1 sh "$dir/uv-install.sh" >/dev/null 2>"$dir/uv-install.log" || {
      cat "$dir/uv-install.log" >&2; die "uv could not be installed"; }
    rm -f "$dir/uv-install.sh" "$dir/uv-install.log"
  fi
  uv=$dir/uv/uv
  [ -x "$dir/env/bin/python" ] || "$uv" venv -q --python 3.12 "$dir/env" || die "no environment could be made in $dir/env"
  package=${EMBER_PACKAGE:-ember-llm}
  if [ -n "$gpu" ]; then extra=ziglang; else extra=""; fi          # a C compiler for the GPU kernels
  # shellcheck disable=SC2086
  "$uv" pip install --python "$dir/env/bin/python" --torch-backend "$backend" --upgrade "$package" $extra ||
    die "the installation failed, see above. Run the same command again to go on"
  rm -rf "$UV_CACHE_DIR"                              # the files are in the environment now

  models=""
  if [ -n "$moved" ]; then
    models="export EMBER_MODELS_DIR=\"\${EMBER_MODELS_DIR:-$dir-models}\""
    printf '%s\n' "$dir" > "$note"
  fi
  rm -f "$bin/ember"
  printf '#!/bin/sh\n%s\nexec "%s/env/bin/ember" "$@"\n' "$models" "$dir" > "$bin/ember"
  chmod 755 "$bin/ember"

  "$bin/ember" --version >/dev/null || die "ember does not start, see above"
  echo
  say "$("$bin/ember" --version) is installed ($(du -sh "$dir" | cut -f 1))"
  [ -z "$moved" ] || say "Models will go to $dir-models"
  found=$(command -v ember || true)
  if [ -z "$found" ]; then
    rc=$HOME/.bashrc; case ${SHELL:-} in */zsh) rc=$HOME/.zshrc ;; esac
    line='export PATH="$HOME/.local/bin:$PATH"'
    grep -qsF "$line" "$rc" || printf '\n# Ember\n%s\n' "$line" >> "$rc"
    say "Every new terminal knows the command (a line in $rc). For this one:"
    say "  $line"
  elif [ "$found" != "$bin/ember" ]; then
    say "Note: in this terminal \`ember\` is another one, $found (an environment that is active?)"
  fi
  echo
  say "Start a model:"
  if [ -n "$gpu" ]; then say "  ember serve openai/gpt-oss-20b -d          (24 GB of GPU memory)"; say "  ember serve Qwen/Qwen2.5-1.5B-Instruct -d  (8 GB)"
  else say "  ember serve Qwen/Qwen2.5-0.5B-Instruct -d"; fi
}

fetch() {
  if command -v curl >/dev/null 2>&1; then curl -fsSL "$1"; elif command -v wget >/dev/null 2>&1; then wget -qO- "$1"; else die "curl or wget is needed"; fi
}

main "$@"                                             # at the end: a download that breaks off runs nothing
