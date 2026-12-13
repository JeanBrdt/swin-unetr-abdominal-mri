# ==========================================================================
#  Pipeline Swin UNETR vs U-Net : entrainements -> evaluation -> rapport
#
#  .\run_all.ps1 -Quick                                    # essai de 30 iterations
#  .\run_all.ps1 -Data C:\...\chaos-data -Pretrained model_swinvit.pt
#  .\run_all.ps1 -Protocol sara -Only unet -Data C:\...\chaos-data    # U-Net avec le protocole de Sara (8000 it.)
#  .\run_all.ps1 -Only unet,swin_scratch_f48,swin_pretrained -Pretrained model_swinvit.pt
#
#  Protocoles : native (nos reglages, 2000 it.) ou sara (notebook de Sara, 8000 it.)
#  Noms : unet, swin_scratch_f24, swin_scratch_f48, swin_pretrained, swin_frozen
#  Un modele deja entraine (runs*/<nom>/best.pt) est saute.
# ==========================================================================
param(
    [int]$Iters = 2000,
    [string]$Pretrained = "",
    [string]$Data = "chaos-data",
    [string[]]$Only = @(),
    [ValidateSet("native", "sara")][string]$Protocol = "native",
    [switch]$Quick
)
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$OutputEncoding = [Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONWARNINGS = "ignore"

$Runs = if ($Protocol -eq "sara") { "runs_sara" } else { "runs" }
$iterArgs = @()
if ($Quick) { $Runs = "runs_quick_$Protocol"; $iterArgs = @("--iters", "30", "--val_every", "30") }
elseif ($PSBoundParameters.ContainsKey("Iters")) { $iterArgs = @("--iters", "$Iters") }
$tag = if ($Protocol -eq "sara") { "sara" } else { "" }
$summary = @()
$t0 = [Diagnostics.Stopwatch]::StartNew()

function Title($t) { Write-Host ""; Write-Host ("=" * 70) -ForegroundColor DarkCyan; Write-Host "  $t" -ForegroundColor Cyan; Write-Host ("=" * 70) -ForegroundColor DarkCyan }
function Ok($t)    { Write-Host "  [OK] $t" -ForegroundColor Green }
function Warn($t)  { Write-Host "  [!]  $t" -ForegroundColor Yellow }
function Fail($t)  { Write-Host "  [X]  $t" -ForegroundColor Red }

Title "Swin UNETR vs U-Net - segmentation multi-organes IRM  [protocole : $Protocol]"
if ($Quick) { Warn "Mode -Quick : 30 iterations seulement, resultats dans $Runs (a supprimer ensuite)" }

# ---------- 0. verifications ----------
Title "0/4  Verifications"
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>$null
if ($LASTEXITCODE -eq 0) { Ok "GPU CUDA detecte" } else { Warn "Pas de GPU : l'entrainement sera tres lent" }
python -c "import einops, tqdm, scipy" 2>$null
if ($LASTEXITCODE -ne 0) { Warn "installation de einops, tqdm, scipy..."; pip install -q einops tqdm scipy }
if (Test-Path "$Data\01-T2SPIR-src.nii.gz") { Ok "donnees trouvees : $Data" } else { Fail "donnees introuvables dans $Data (option -Data)"; exit 1 }
$usePre = $false
if ($Pretrained -ne "") {
    if (Test-Path $Pretrained) { Ok "poids pre-entraines : $Pretrained"; $usePre = $true }
    else { Warn "poids '$Pretrained' introuvables : les runs pre-entraines seront sautes" }
}

# ---------- 1-3. entrainements ----------
function Run($name, $trainArgs) {
    if ($Only.Count -gt 0 -and ($Only -notcontains $name)) { return }
    $sw = [Diagnostics.Stopwatch]::StartNew()
    if (Test-Path "$Runs/$name/best.pt") {
        Warn "$name deja entraine, on saute"
        $script:summary += [pscustomobject]@{ Modele = $name; Statut = "saute"; Duree = "-" }
        return
    }
    Write-Host ""; Write-Host "  >> $name" -ForegroundColor White
    python train.py --run "$Runs/$name" --protocol $Protocol --data $Data @iterArgs @trainArgs
    if ($LASTEXITCODE -ne 0) {
        Fail "echec de l'entrainement $name"
        $script:summary += [pscustomobject]@{ Modele = $name; Statut = "ECHEC"; Duree = "-" }
        return
    }
    python evaluate.py --run "$Runs/$name" --ids 13 19 --split val --data $Data
    Ok "$name termine"
    $script:summary += [pscustomobject]@{ Modele = $name; Statut = "ok"; Duree = ("{0:N0} min" -f $sw.Elapsed.TotalMinutes) }
}

Title "1/4  U-Net (reference)"
$unetLr = if ($Protocol -eq "sara") { "1e-4" } else { "1e-3" }
Run "unet" @("--model", "unet", "--lr", $unetLr)

Title "2/4  Swin UNETR depuis zero"
Run "swin_scratch_f24" @("--model", "swin", "--lr", "1e-4", "--feature_size", "24")
# les poids de NVIDIA sont en feature_size 48 : on compare donc aussi a un f48 depuis zero
Run "swin_scratch_f48" @("--model", "swin", "--lr", "1e-4", "--feature_size", "48", "--batch", "1")

Title "3/4  Swin UNETR pre-entraine"
if ($usePre) {
    Run "swin_pretrained" @("--model", "swin", "--lr", "1e-4", "--feature_size", "48", "--batch", "1", "--pretrained", $Pretrained)
    Run "swin_frozen"     @("--model", "swin", "--lr", "1e-4", "--feature_size", "48", "--batch", "1", "--pretrained", $Pretrained, "--freeze_encoder")
} else { Warn "sautes (aucun poids fournis : option -Pretrained)" }

# ---------- 4. rapport ----------
Title "4/4  Rapport"
python make_report.py --split val --runs $Runs --tag $tag
Write-Host ""
$summary | Format-Table -AutoSize
$res = if ($tag -ne "") { "results_val_$tag.md" } else { "results_val.md" }
if (Test-Path $res) { Write-Host "Dice de validation (%) :" -ForegroundColor Cyan; Get-Content $res }
Write-Host ""
Ok ("termine en {0:N0} min - tableau : $res" -f $t0.Elapsed.TotalMinutes)
