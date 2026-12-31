#!/usr/bin/env bash
# Stage wheels on the compute node, never give the sandbox access to package registries.
set -euo pipefail
umask 077
target=${1:?Supply a fresh private job-local directory}
mkdir -m 700 "$target"
mkdir "$target/tessdata"
cd "$target"
cat > requirements.txt <<'PINS'
pypdfium2==5.16.1 --hash=sha256:d0267f03985910f8e43e7b59047a8e89a26c64d842c7f30e3328f560edcb2f98
pillow==13.0.0 --hash=sha256:42d63be3af4f9b951b199b0a9d23365d37ab14687e6d77b74940432c8515c4ca
tesserocr==2.13.0 --hash=sha256:a3e260356d153c080b1af169ea5858a3abfe71c86765b0aea32251295183dceb
PINS
/opt/python/current/bin/python3.12 -m pip --isolated install --disable-pip-version-check --no-cache-dir \
    --only-binary=:all: --no-deps --no-compile --require-hashes --retries 2 --timeout 15 \
    --index-url https://pypi.org/simple --target . -r requirements.txt
curl -qfsS --proto '=https' --retry 2 --max-time 20 --max-filesize 6000000 \
    https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/eng.traineddata -o tessdata/eng.traineddata
echo '7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2  tessdata/eng.traineddata' | sha256sum --check
