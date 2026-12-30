# CLAUDE.md — YOLO Elf

> Single source of truth for agent conventions and project invariants.
> Open backlog lives in `TODO.md`. Product UI copy is zh-TW first.

## What this is

FastAPI + WebSocket + framework-free static frontend for real-time YOLO detection.
The recorder (`/phone` or `/recorder`) pushes JPEG frames to `/ws/camera`; a **single**
GPU worker runs inference and broadcasts frames + detections to `/ws/viewer`. Inference
is local-first; frames never leave the host unless explicitly opted in.

## Module map

- `app/` — `config` (settings), `context` (`AppContext` dependency container),
  `workers` (detection/VLM/event background loops), `main` (FastAPI routes & WS),
  `stream_state` (per-camera channels + single-slot newest-frame queue),
  `detector` & `detector_postprocess` (YOLO multi-head inference, 2nd-stage classifier,
  cached raster encoding), `zones` / `alerts` / `events` (ROI, rules, SQLite sightings),
  `auth`, `metrics`, `recordings`, `remote_storage`, `vlm`, `colab_client`.
- `static/` — `phone` (recorder), `viewer` (display only), `settings`, `history`,
  `login` (`login.js`), shared `app.css`, `ui-polish.css`, `theme.js`, `mode-switch.js`,
  `status-pill.js`.
- `scripts/` — PowerShell run/bench scripts, `export_engine.py`, `build-static.mjs`
  (GitHub Pages demo), `check.mjs` (cross-platform lint + test + syntax checks).
- `tests/` — `test_<feature>.py` unit tests + `test_app.py` over real ASGI lifespan.
- Docs — `README.md` (overview, settings/API tables), `TUNING.md` (tuning & ops),
  `TODO.md` (open backlog only).

## Core invariants

**Architecture & performance**
1. One feature = one `app/<feature>.py`: pure helpers + Engine/Registry that fails loud
   in `__init__(settings)`.
2. Serialize GPU access through a **single** detection worker and a single-slot
   newest-frame queue (drop backlog instead of queueing).
3. Verify performance claims with `scripts/bench_detector.py`; GPU optimizations must
   degrade gracefully on CPU. Adaptive FPS may only throttle down, never exceed the
   user-configured FPS ceiling.

**Configuration, privacy & security**
4. All settings go through `app/config.py` helpers (`_bool_env`, `_bounded_int_env`,
   `_bounded_float_env`, `_list_env`, `_choice_env`) into `Settings`.
5. Local-first default: off-box paths (remote storage, `REMOTE_STORAGE_INCLUDE_FRAME`,
   Colab GPU) are opt-in and default off.
6. Outbound endpoints (webhook, remote storage, Colab GPU URL) are **env-var only**
   (SSRF guard). Never put tokens in URLs, responses, or logs.

**Compatibility & contracts**
7. Add dimensions without breaking defaults (empty `CAMERAS` = single camera; unset
   `DETECT_TASKS` = single-head pipeline). Evolve SQLite via `ALTER TABLE ADD COLUMN`
   and tolerate NULL in legacy rows.
8. Frozen external contracts: WS `payload.type`, JSON-then-binary frame order, routes,
   env var names, and existing DOM ids (never re-add `data-start-camera` or `stopButton`
   to `phone.html`).

**Geometry**
9. Boxes are `xyxy` in **source-image pixels**. `clamp_xyxy` clips in Python; `fitContain`
   mirrors CSS `object-fit: contain` in JS; canvas scales by `devicePixelRatio`; ROI
   zones use `0..1` normalized coordinates.

**Testing**
10. Keep `npm test` green (`scripts/check.mjs`: ruff, pytest, py_compile, JS syntax).
11. `tests/conftest.py` clears every settings env var per test, enforced by
    `test_settings_env_covers_every_setting`. Update `SETTINGS_ENV` whenever adding a
    field to `app/config.py`. Shared payload builders live in `tests/helpers.py`.
12. CI fakes `ultralytics` and never imports torch (`requirements-ci.txt`). Real model
    checks run against the repo-root `.venv`.

**Copy & terminology (zh-TW first)**
13. Product UI copy is Traditional Chinese (`zh-TW`) with concise labels; README is
    bilingual; commit messages are zh-TW.
14. Key terms: bounding box = `偵測框`, confidence = `信心門檻`, ROI zone = `ROI 區域`,
    sighting = `出現紀錄`, frame = `影格`.

## Commands

| Purpose | Command |
| --- | --- |
| All checks | `npm test` |
| Lint only | `npm run lint` |
| Static demo build | `npm run build` |
| Local dev | `npm run dev:local` |
| Benchmark | `.\scripts\bench.ps1 -Frames 20 -Warmup 3 -Device cpu -ImgSize 960 -Quality 0.85` |
