#!/usr/bin/env bash
# shellcheck shell=bash
# Variables and helpers are initialized by install.sh.
# shellcheck disable=SC2154

install -d -m 0755 "$release/.model"
cp -a "$2/." "$release/.model/"
chmod -R a+rX,go-w "$release/.model"
shopt -s nullglob
checkpoints=("$release/.model/checkpoints/"*/)
(( ${#checkpoints[@]} == 1 )) || fail 'Expected exactly one bundled checkpoint.'
checkpoint=$(basename "${checkpoints[0]}")
(
    cd "${checkpoints[0]}" || exit
    sha256sum --check "$release/.model/model.sha256"
)
cat > "$release/.deploy.env" <<EOF
CHECKPOINT_NAME=$checkpoint
JEVLET_THREADS=${JEVLET_THREADS:-2}
EOF

if [[ -d $previous ]]; then docker image tag jevlet-lab jevlet-previous-lab; fi
compose "$release" build lab
if ! compose "$release" up --detach --no-build --wait --wait-timeout 240 ||
    ! (wait_http http://127.0.0.1:8080/api/info); then
    if [[ -d $previous ]]; then
        docker image tag jevlet-previous-lab jevlet-lab
        compose "$previous" up --detach --no-build
    fi
    fail 'Jevlet startup failed. Check the Compose logs and checkpoint.'
fi
ln -sfnT "$release" "$app_dir/current"
