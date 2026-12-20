# PaddleOCRFastAPI Agent Guide

Upstream-forked FastAPI OCR service repurposed as an Apple Silicon macOS RapidOCR MPS infrastructure service (lives under `infra/` because production deployment, isolated `requirements-mps.txt` venv, System LaunchDaemon `com.zgqq.rapidocr-mps`, health checks, and rollback are owned by [`../oh-my-mac/macos/ocr-services/`](../oh-my-mac/macos/ocr-services/README.md)).

## Production Identity & Live Trading Blast Radius

- **Production host & endpoint**: `home.machine.claw-gateway-macmini` (Resource Manager `ai.service.rapidocr-mps`, route `http://ocr.prod.ai-infra.home.arpa`; direct port `:18330` per `meta/port-registry.yaml` `brain.model.ocr`), running under `OCR_BACKEND=rapidocr-mps` and `PYTORCH_ENABLE_MPS_FALLBACK=0` (local dev defaults to CPU `paddle` on `:8000`; see `project.manifest.yaml`).
- **Live stock broker GUI trading dependency**: `hb-trader` / `yc-trader` (`../oh-my-windows/virtual-machine/flaskautogui/`) strongly depend on the `/ocr/predict-*` bounding-box JSON contract. Never retire this service, break `/ocr/predict-*` response compatibility, or roll out unverified changes during trading hours.

## Branch & Release Handoff

- **Sole active mainline**: `macos-ppocr-v6` (supersedes legacy `origin/master` and `macos-rapidocr-mps`; `origin/HEAD` remains `origin/master` until pushed/updated with explicit authorization).
- **Immutable `RELEASE_COMMIT` pin**: Production deploys pin an exact Git commit SHA in `../oh-my-mac/macos/ocr-services/install-or-upgrade.sh`. Changes committed here do not reach production until pushed, pinned in `oh-my-mac`, and verified on Mac mini (including reboot without GUI login + `smoke-test.sh`).
- **Offline verify**: `mise run lint` and `mise run test` (`mise run test:fast`).

## Operational Runbooks (Conditional)

Read only the matching runbook when performing that task:

| Runbook | When to read |
| --- | --- |
| [`macos-ocr-mps-acceptance`](docs/runbooks/macos-ocr-mps-acceptance/RUNBOOK.md) | Use when validating Apple Silicon OCR on MPS hardware. |
