# 清理已整併進 CLAUDE.md 的過時 Agent / Skill 鏡像檔案
# 用法：在 yolo_elf 根目錄執行 .\scripts\cleanup-obsolete-agent-docs.ps1
$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")

$Targets = @(
    ".codex",
    "docs\ai-agent-matrix.md",
    ".claude\skills",
    ".claude\agents"
)

foreach ($rel in $Targets) {
    $full = Join-Path $Root $rel
    if (Test-Path $full) {
        Remove-Item -LiteralPath $full -Recurse -Force
        Write-Host "Removed: $rel"
    } else {
        Write-Host "Already gone: $rel"
    }
}

Write-Host "Cleanup complete. Core rules live in CLAUDE.md and open items live in TODO.md."
