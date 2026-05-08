# 最小上传包：Linux GPU 上跑 youyi 作物训练仅需这些（不含 model_envs / results / 全量 data）。
# 用法（PowerShell）:
#   .\scripts\pack_minimal_crop_train.ps1
#   .\scripts\pack_minimal_crop_train.ps1 -SourceRoot "D:\智慧农业遥感分析平台_便携版" -OutTgz "D:\agri_crop_train_minimal.tgz"

param(
    [string]$SourceRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$OutTgz = ""
)

$ErrorActionPreference = "Stop"
if (-not $OutTgz) {
    $OutTgz = Join-Path $SourceRoot "agri_crop_train_minimal.tgz"
}

$stage = Join-Path $env:TEMP ("agri_min_pack_" + [guid]::NewGuid().ToString("n"))
New-Item -ItemType Directory -Path "$stage\backend\app\services" -Force | Out-Null
New-Item -ItemType Directory -Path "$stage\backend\data\customer_assets" -Force | Out-Null
New-Item -ItemType Directory -Path "$stage\scripts" -Force | Out-Null

$copyPairs = @(
    @("$SourceRoot\backend\app\__init__.py", "$stage\backend\app\__init__.py"),
    @("$SourceRoot\backend\app\services\__init__.py", "$stage\backend\app\services\__init__.py"),
    @("$SourceRoot\backend\app\services\remote_sensing_tasks.py", "$stage\backend\app\services\remote_sensing_tasks.py"),
    @("$SourceRoot\scripts\youyi_crop_train_high_accuracy.py", "$stage\scripts\youyi_crop_train_high_accuracy.py"),
    @("$SourceRoot\scripts\server_train_all.sh", "$stage\scripts\server_train_all.sh")
)
foreach ($p in $copyPairs) {
    if (-not (Test-Path -LiteralPath $p[0])) {
        throw "Missing: $($p[0])"
    }
    Copy-Item -LiteralPath $p[0] -Destination $p[1] -Force
}

$zhao = Join-Path $SourceRoot "backend\data\customer_assets\zhaoyuan"
if (-not (Test-Path -LiteralPath $zhao)) {
    throw "Missing zhaoyuan folder: $zhao"
}
robocopy $zhao (Join-Path $stage "backend\data\customer_assets\zhaoyuan") /E /R:2 /W:2 /NFL /NDL /NJH /NJS | Out-Null
if ($LASTEXITCODE -ge 8) {
    throw "robocopy failed with exit $LASTEXITCODE"
}

@'
# Linux GPU: 先按 https://pytorch.org 安装 cuda 版 torch，再：
#   pip install -r requirements_crop_train.txt
numpy>=1.24
tifffile
pillow
# torch  # 请用官方命令安装 GPU 版本
'@ | Set-Content -Path (Join-Path $stage "requirements_crop_train.txt") -Encoding UTF8

@'
解压后目录应有 backend/ 与 scripts/，一键训练：
  chmod +x scripts/server_train_all.sh && ./scripts/server_train_all.sh

或手动：
  python3 scripts/youyi_crop_train_high_accuracy.py

服务器上示例：
  python3 -m venv .venv && source .venv/bin/activate
  pip install -U pip
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
  pip install -r requirements_crop_train.txt
  python3 scripts/youyi_crop_train_high_accuracy.py
'@ | Set-Content -Path (Join-Path $stage "README_SERVER.txt") -Encoding UTF8

if (Test-Path -LiteralPath $OutTgz) {
    Remove-Item -LiteralPath $OutTgz -Force
}

$parent = Split-Path -Parent $OutTgz
$leaf = Split-Path -Leaf $OutTgz
Push-Location $parent
try {
    tar -czf $leaf -C $stage .
}
finally {
    Pop-Location
}

Remove-Item -LiteralPath $stage -Recurse -Force

$sz = (Get-Item -LiteralPath $OutTgz).Length
Write-Host "Wrote $OutTgz  ($([math]::Round($sz/1MB, 2)) MB)"
