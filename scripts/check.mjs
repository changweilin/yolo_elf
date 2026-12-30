#!/usr/bin/env node
/**
 * The whole check set — lint, tests, syntax — in one cross-platform place.
 *
 * Usage: node scripts/check.mjs [--lint-only | --no-lint]
 */

import { execFile, spawnSync } from "node:child_process";
import { existsSync, readdirSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);
const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const IS_WINDOWS = process.platform === "win32";
const MODE = process.argv[2] ?? "";

function resolvePython() {
  if (process.env.YOLO_ELF_PYTHON) return process.env.YOLO_ELF_PYTHON;

  const relativeExe = IS_WINDOWS ? ["Scripts", "python.exe"] : ["bin", "python"];
  const roots = [ROOT, resolve(ROOT, "..", "..", "..")];
  for (const root of roots) {
    const candidate = join(root, ".venv", ...relativeExe);
    if (existsSync(candidate)) return candidate;
  }
  return IS_WINDOWS ? "python" : "python3";
}

function listFiles(dir, extensions) {
  const base = join(ROOT, dir);
  if (!existsSync(base)) return [];
  return readdirSync(base)
    .filter((name) => extensions.some((ext) => name.endsWith(ext)))
    .map((name) => relative(ROOT, join(base, name)))
    .sort();
}

const failures = [];

function run(label, command, args) {
  process.stdout.write(`\n→ ${label}\n`);
  const result = spawnSync(command, args, { cwd: ROOT, stdio: "inherit" });
  if (result.error) {
    process.stdout.write(`  cannot start: ${result.error.message}\n`);
    failures.push(label);
  } else if (result.status !== 0) {
    failures.push(label);
  }
}

async function checkJavaScriptParallel(files) {
  process.stdout.write(`\n→ node --check (${files.length} files, parallel)\n`);
  await Promise.all(
    files.map(async (file) => {
      try {
        await execFileAsync(process.execPath, ["--check", file], { cwd: ROOT });
      } catch (err) {
        if (err.stderr) process.stderr.write(err.stderr);
        failures.push(`node --check ${file}`);
      }
    }),
  );
}

const python = resolvePython();
process.env.YOLO_CONFIG_DIR ??= join(ROOT, ".ultralytics");

if (MODE !== "--no-lint") {
  if (spawnSync(python, ["-m", "ruff", "--version"], { cwd: ROOT }).status === 0) {
    run("ruff check", python, ["-m", "ruff", "check", "app", "tests", "scripts"]);
  } else {
    process.stdout.write("\n→ ruff check (skipped: ruff is not installed)\n");
  }
}

if (MODE !== "--lint-only") {
  const hasXdist =
    spawnSync(python, ["-c", "import xdist"], { cwd: ROOT, stdio: "ignore" }).status === 0;
  const pytestArgs = hasXdist ? ["-m", "pytest", "-n", "auto", "-q"] : ["-m", "pytest", "-q"];
  run("pytest", python, pytestArgs);

  const scriptPyFiles = listFiles("scripts", [".py"]);
  if (scriptPyFiles.length > 0) {
    run(`py_compile (${scriptPyFiles.length} scripts)`, python, [
      "-m",
      "py_compile",
      ...scriptPyFiles,
    ]);
  }

  const javascript = [...listFiles("static", [".js"]), ...listFiles("scripts", [".mjs"])];
  await checkJavaScriptParallel(javascript);
}

if (failures.length === 0) {
  process.stdout.write("\nAll checks passed.\n");
  process.exit(0);
}
process.stdout.write(`\nFailed: ${failures.join(", ")}\n`);
process.exit(1);
