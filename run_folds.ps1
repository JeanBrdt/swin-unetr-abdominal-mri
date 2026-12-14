# Validation croisee 4 folds sur les 8 examens avec masques (le test n'est jamais utilise).
#   .\run_folds.ps1 -Data $D -Quick   # essai : 30 iterations, fold 1, les 3 modeles
#   .\run_folds.ps1 -Data $D          # tout ; relancer la commande reprend ou elle s'est arretee
param(
    [string]$Data = "chaos-data",
    [string]$Pretrained = "model_swinvit.pt",
    [string[]]$Only = @(),     # ex. -Only unet
    [switch]$Quick
)
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONWARNINGS = "ignore"
if (($Only.Count -eq 0 -or $Only -contains "swin_pretrained") -and -not (Test-Path $Pretrained)) { Write-Host "Poids introuvables : $Pretrained" -ForegroundColor Red; exit 1 }

# folds de la validation croisee de Sara (notebooks/notebook_final.ipynb)
$folds = @( @(13, 19), @(1, 2), @(3, 5), @(8, 10) )
$root = "runs_cv"
$iterArgs = @()
if ($Quick) { $root = "runs_cv_quick"; $folds = @(, @(13, 19)); $iterArgs = @("--iters", "30", "--val_every", "30") }

# lr = 1e-4 (defaut de train.py) pour les trois modeles
$models = [ordered]@{
    "unet"             = @("--model", "unet")
    "swin_pretrained"  = @("--model", "swin", "--feature_size", "48", "--pretrained", $Pretrained)
    "swin_scratch_f48" = @("--model", "swin", "--feature_size", "48")
}

for ($k = 0; $k -lt $folds.Count; $k++) {
    $ids = $folds[$k]
    foreach ($name in $models.Keys) {
        if ($Only.Count -gt 0 -and $Only -notcontains $name) { continue }
        $run = "$root/fold$($k + 1)/$name"
        if (Test-Path "$run/metrics_last.json") { Write-Host "$run deja fait, on saute" -ForegroundColor Yellow; continue }
        Write-Host "`n>> $run  (validation $ids)  $(Get-Date -Format 'HH:mm')" -ForegroundColor Cyan
        $modelArgs = $models[$name]
        $t = Get-Date
        python train.py --run $run --protocol sara --data $Data --val_ids @ids @modelArgs @iterArgs
        if ($LASTEXITCODE -ne 0) { Write-Host "ECHEC entrainement $run" -ForegroundColor Red; continue }
        "{0:N0}" -f ((Get-Date) - $t).TotalSeconds | Set-Content "$run/duree_s.txt"
        python evaluate.py --run $run --ids @ids --split val --data $Data
        python evaluate.py --run $run --ids @ids --split last --ckpt last.pt --data $Data
    }
    python cv_report.py --root $root
}
