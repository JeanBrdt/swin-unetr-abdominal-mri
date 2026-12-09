# Pipeline complet : entraînements -> évaluation validation -> tableau et figures.
# Usage (venv activé, depuis la racine du repo) :
#   .\run_all.ps1                                   # U-Net + Swin depuis zéro
#   .\run_all.ps1 -Pretrained model_swinvit.pt      # + Swin pré-entraîné et encodeur gelé
param(
    [int]$Iters = 2000,
    [string]$Pretrained = "",
    [string]$Data = "chaos-data"
)
$ErrorActionPreference = "Stop"

function Run($name, $trainArgs) {
    if (Test-Path "runs/$name/best.pt") { Write-Host ">> $name déjà entraîné, on saute"; return }
    Write-Host ">> entraînement $name"
    python train.py --run "runs/$name" --iters $Iters --data $Data @trainArgs
    python evaluate.py --run "runs/$name" --ids 13 19 --split val --data $Data
}

Run "unet"          @("--model", "unet", "--lr", "1e-3")
Run "swin_scratch"  @("--model", "swin", "--lr", "1e-4")
if ($Pretrained -ne "") {
    Run "swin_pretrained" @("--model", "swin", "--lr", "1e-4", "--pretrained", $Pretrained)
    Run "swin_frozen"     @("--model", "swin", "--lr", "1e-4", "--pretrained", $Pretrained, "--freeze_encoder")
}

python make_report.py --split val
Write-Host ">> terminé : results_val.md et figures/"
