<#
.SYNOPSIS
    One-command end-to-end automation for Deep Learning NIDS (CIC-IDS2017).
.DESCRIPTION
    Sets up .venv, installs/verifies dependencies, downloads/validates CIC-IDS2017
    cleaned Parquet v3 via Kaggle API, runs EDA and preprocessing, trains Binary CNN,
    Multiclass CNN, Autoencoder, and the withheld Botnet experiment, evaluates all
    models, generates plots/reports/RESULTS.md, verifies artifacts, and optionally
    launches the Streamlit dashboard.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\RUN_PROJECT.ps1
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\RUN_PROJECT.ps1 -SkipCompleted
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\RUN_PROJECT.ps1 -DashboardOnly
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\RUN_PROJECT.ps1 -SampleFraction 0.25 -Epochs 3 -NoDashboard
#>
[CmdletBinding()]
param(
    [switch]$SkipCompleted,
    [switch]$DashboardOnly,
    [switch]$LaunchDashboard,
    [switch]$NoDashboard,
    [switch]$SkipInstall,
    [double]$SampleFraction = 1.0,
    [int]$Epochs = 0,
    [string]$ManualDataDir = "",
    [string]$RunName = "baseline",
    [string]$ModelRun = "cnn",
    [string]$AnomalyModelRun = "ae",
    [string]$HeldRunName = "zero_day_botnet",
    [string]$HeldModelRun = "experiment",
    [string]$ComparisonOutput = "comparison",
    [switch]$Help
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

if ($Help) {
    Get-Help $MyInvocation.MyCommand.Path -Detailed
    exit 0
}

if ($SampleFraction -le 0 -or $SampleFraction -gt 1) {
    Write-Host "[ERROR] -SampleFraction must be in (0, 1]. Got: $SampleFraction" -ForegroundColor Red
    exit 1
}

if ($Epochs -lt 0) {
    Write-Host "[ERROR] -Epochs must be >= 0 (0 uses config.yaml default)." -ForegroundColor Red
    exit 1
}

# Ensure logs directory exists immediately
$LogsDir = Join-Path $ProjectRoot "logs"
if (-not (Test-Path $LogsDir)) {
    New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null
}
$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogFile = Join-Path $LogsDir "run_project_$Timestamp.log"

function Write-Log {
    param(
        [string]$Message,
        [ValidateSet("INFO", "STEP", "SKIP", "WARN", "OK", "ERROR")]
        [string]$Level = "INFO"
    )
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "[$ts] [$Level] $Message"
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
    switch ($Level) {
        "STEP"  { Write-Host "`n==> $Message" -ForegroundColor Cyan }
        "SKIP"  { Write-Host "[SKIP] $Message" -ForegroundColor Yellow }
        "WARN"  { Write-Host "[WARN] $Message" -ForegroundColor Yellow }
        "OK"    { Write-Host "[OK]   $Message" -ForegroundColor Green }
        "ERROR" { Write-Host "[FAIL] $Message" -ForegroundColor Red }
        default { Write-Host "       $Message" }
    }
}

function Fail-Step {
    param(
        [string]$StepName,
        [string]$Reason,
        [string]$Recovery = ""
    )
    Write-Log "Step failed: $StepName" "ERROR"
    Write-Log "Reason: $Reason" "ERROR"
    if ($Recovery) {
        Write-Log "Recovery: $Recovery" "WARN"
    }
    Write-Log "Completed outputs and existing datasets/models were preserved." "INFO"
    Write-Log "Full log saved to: $LogFile" "INFO"
    exit 1
}

function Invoke-LoggedPython {
    param(
        [string]$StepName,
        [string]$PythonExe,
        [string[]]$Arguments,
        [string]$RecoveryHint = ""
    )
    $cmdDisplay = "$PythonExe $($Arguments -join ' ')"
    Write-Log "Running: $cmdDisplay" "INFO"

    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $PythonExe @Arguments 2>&1 | ForEach-Object {
            $text = $_.ToString()
            Add-Content -Path $LogFile -Value $text -Encoding UTF8
            Write-Host $text
        }
        $exitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $prevPref
    }

    if ($exitCode -ne 0) {
        Fail-Step -StepName $StepName -Reason "Command exited with code $exitCode ($cmdDisplay)" -Recovery $RecoveryHint
    }
}

function Find-PythonLauncher {
    $candidates = @(
        @{ Exe = "py"; Args = @("-3.11") },
        @{ Exe = "py"; Args = @("-3.12") },
        @{ Exe = "py"; Args = @("-3.13") },
        @{ Exe = "python"; Args = @() }
    )
    foreach ($cand in $candidates) {
        $cmd = Get-Command $cand.Exe -ErrorAction SilentlyContinue
        if (-not $cmd) { continue }
        $prevPref = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            $probeArgs = $cand.Args + @("-c", "import sys, struct; print(f'{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}|{struct.calcsize(chr(80))*8}|{sys.executable}')")
            $out = & $cand.Exe @probeArgs 2>$null
            if ($LASTEXITCODE -eq 0 -and $out) {
                $parts = ($out | Select-Object -Last 1).ToString().Trim().Split("|")
                if ($parts.Count -eq 3) {
                    $ver = [Version]$parts[0]
                    $bits = [int]$parts[1]
                    $exePath = $parts[2]
                    if ($bits -eq 64 -and $ver.Major -eq 3 -and $ver.Minor -ge 11 -and $ver.Minor -le 13) {
                        return @{ Exe = $cand.Exe; Args = $cand.Args; Version = $parts[0]; Executable = $exePath }
                    }
                }
            }
        }
        finally {
            $ErrorActionPreference = $prevPref
        }
    }
    return $null
}

function Test-FilesExist {
    param([string[]]$Paths)
    foreach ($p in $Paths) {
        if (-not (Test-Path $p -PathType Leaf)) {
            return $false
        }
        if ((Get-Item $p).Length -le 0) {
            return $false
        }
    }
    return $true
}

$env:PYTHONUNBUFFERED = "1"
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:TF_CPP_MIN_LOG_LEVEL = "2"
if (-not $env:KERAS_HOME) {
    $defaultKeras = Join-Path $env:USERPROFILE ".keras"
    try {
        if (-not (Test-Path $defaultKeras)) { New-Item -ItemType Directory -Path $defaultKeras -Force | Out-Null }
        $probeFile = Join-Path $defaultKeras ".write_test"
        [IO.File]::WriteAllText($probeFile, "")
        Remove-Item $probeFile -Force -ErrorAction SilentlyContinue
    } catch {
        $env:KERAS_HOME = Join-Path $env:TEMP "nids_keras_cache"
    }
}

Write-Log "============================================================" "INFO"
Write-Log "Deep Learning Framework for Zero-Day & Anomaly-Based NIDS" "INFO"
Write-Log "Project Root : $ProjectRoot" "INFO"
Write-Log "Log File     : $LogFile" "INFO"
Write-Log "Options      : SkipCompleted=$SkipCompleted DashboardOnly=$DashboardOnly SampleFraction=$SampleFraction Epochs=$Epochs" "INFO"
Write-Log "============================================================" "INFO"

$VenvDir = Join-Path $ProjectRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"

# ------------------------------------------------------------------
# Fast path: DashboardOnly
# ------------------------------------------------------------------
if ($DashboardOnly) {
    Write-Log "Dashboard-only mode requested." "STEP"
    if (-not (Test-Path $VenvPython)) {
        Fail-Step -StepName "DashboardOnly prerequisite check" `
            -Reason "Virtual environment not found at $VenvPython." `
            -Recovery "Run .\RUN_PROJECT.ps1 once first to set up .venv and train models."
    }
    Invoke-LoggedPython -StepName "Verify environment" -PythonExe $VenvPython -Arguments @("-m", "src.verify_environment") `
        -RecoveryHint "Run .\RUN_PROJECT.ps1 without -DashboardOnly to repair dependencies."
    Write-Log "Launching Streamlit dashboard on http://localhost:8501 ..." "STEP"
    & $VenvPython -m streamlit run (Join-Path $ProjectRoot "dashboard\app.py")
    exit $LASTEXITCODE
}

# ------------------------------------------------------------------
# Step 1: Check prerequisites
# ------------------------------------------------------------------
Write-Log "Step 1/15: Checking Windows prerequisites, Python version, disk space, and RAM..." "STEP"
$pyInfo = Find-PythonLauncher
if (-not $pyInfo) {
    Fail-Step -StepName "Step 1 (Prerequisites)" `
        -Reason "No 64-bit Python 3.11, 3.12, or 3.13 installation found." `
        -Recovery "Install 64-bit Python 3.11 from https://www.python.org/downloads/windows/ and ensure 'py' or 'python' is on PATH."
}
Write-Log "Selected Python $($pyInfo.Version) at $($pyInfo.Executable)" "OK"
if (-not $pyInfo.Version.StartsWith("3.11.")) {
    Write-Log "Python 3.11 is preferred; proceeding with compatible Python $($pyInfo.Version)." "WARN"
}

try {
    $driveRoot = [System.IO.Path]::GetPathRoot($ProjectRoot)
    $driveInfo = New-Object System.IO.DriveInfo($driveRoot)
    $freeGB = [math]::Round($driveInfo.AvailableFreeSpace / 1GB, 2)
    Write-Log "Available disk space on ${driveRoot}: $freeGB GB" "INFO"
    if ($freeGB -lt 5.0) {
        Write-Log "Less than 5 GB free disk space. Full CIC-IDS2017 processing may require >= 5 GB." "WARN"
    }
} catch {
    Write-Log "Could not query DriveInfo: $_" "WARN"
}

try {
    $os = Get-CimInstance Win32_OperatingSystem -ErrorAction Stop
    $totalRamGB = [math]::Round($os.TotalVisibleMemorySize / 1MB, 2)
    $freeRamGB = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
    Write-Log "System RAM: $freeRamGB GB free / $totalRamGB GB total" "INFO"
} catch {
    Write-Log "CIM RAM check unavailable in this host shell; Python psutil will verify RAM in Step 4." "INFO"
}

# ------------------------------------------------------------------
# Step 2: Create virtual environment
# ------------------------------------------------------------------
Write-Log "Step 2/15: Checking virtual environment (.venv)..." "STEP"
if (Test-Path $VenvPython) {
    Write-Log "Existing .venv detected at $VenvDir (reusing)." "SKIP"
} else {
    Write-Log "Creating virtual environment in $VenvDir..." "INFO"
    $venvArgs = $pyInfo.Args + @("-m", "venv", $VenvDir)
    & $pyInfo.Exe @venvArgs
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VenvPython)) {
        Fail-Step -StepName "Step 2 (Create .venv)" `
            -Reason "Failed to create virtual environment at $VenvDir." `
            -Recovery "Verify Python venv module works and you have write permission to $ProjectRoot."
    }
    Write-Log "Created .venv successfully." "OK"
}

# ------------------------------------------------------------------
# Step 3: Install dependencies
# ------------------------------------------------------------------
Write-Log "Step 3/15: Installing dependencies and checking compatibility..." "STEP"
if ($SkipInstall) {
    Write-Log "-SkipInstall set; skipping pip install." "SKIP"
} else {
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $VenvPython -m pip --version *> $null
    $pipOk = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = $prevPref
    if (-not $pipOk) {
        Invoke-LoggedPython -StepName "Step 3a (Bootstrap pip)" -PythonExe $VenvPython -Arguments @("-m", "ensurepip", "--upgrade") `
            -RecoveryHint "Recreate .venv and retry."
    }
    Invoke-LoggedPython -StepName "Step 3b (Install requirements.txt)" -PythonExe $VenvPython -Arguments @("-m", "pip", "install", "-r", "requirements.txt") `
        -RecoveryHint "Check network connectivity and Microsoft Visual C++ 2015-2022 x64 Redistributable."
    Invoke-LoggedPython -StepName "Step 3c (Dependency compatibility check)" -PythonExe $VenvPython -Arguments @("-m", "pip", "check") `
        -RecoveryHint "Inspect conflicting packages reported by pip check."
}

# ------------------------------------------------------------------
# Step 4: Verify environment & create project directories
# ------------------------------------------------------------------
Write-Log "Step 4/15: Verifying Python environment, TensorFlow CPU, and directories..." "STEP"
Invoke-LoggedPython -StepName "Step 4 (Verify environment)" -PythonExe $VenvPython -Arguments @("-m", "src.verify_environment") `
    -RecoveryHint "Review logs/nids.log and ensure requirements.txt installed cleanly."

# ------------------------------------------------------------------
# Step 5: Download or validate dataset
# ------------------------------------------------------------------
Write-Log "Step 5/15: Validating or downloading CIC-IDS2017 cleaned Parquet v3 dataset..." "STEP"
$dlArgs = @("-m", "src.data.download")
if ($ManualDataDir -and $ManualDataDir.Trim() -ne "") {
    $dlArgs += @("--manual-dir", $ManualDataDir)
}
Invoke-LoggedPython -StepName "Step 5 (Dataset download/validation)" -PythonExe $VenvPython -Arguments $dlArgs `
    -RecoveryHint "Configure kaggle.json at $env:USERPROFILE\.kaggle\kaggle.json or place the 8 Parquet files in data\raw\ (or pass -ManualDataDir)."

# ------------------------------------------------------------------
# Step 6: Inspect, run EDA, and preprocess dataset
# ------------------------------------------------------------------
Write-Log "Step 6/15: Inspecting dataset, running EDA, and preprocessing..." "STEP"
$loaderArgs = @("-m", "src.data.loader")
$edaArgs = @("-m", "src.data.eda")
$prepArgs = @("-m", "src.data.preprocessing", "--run-name", $RunName)
if ($SampleFraction -lt 1.0) {
    $fracStr = $SampleFraction.ToString([System.Globalization.CultureInfo]::InvariantCulture)
    $loaderArgs += @("--sample-fraction", $fracStr)
    $edaArgs += @("--sample-fraction", $fracStr)
    $prepArgs += @("--sample-fraction", $fracStr)
    Write-Log "Subset mode enabled: sample_fraction=$fracStr (documented in reports and manifest)." "WARN"
}

$SummaryTarget = if ($SampleFraction -lt 1.0) {
    Join-Path $ProjectRoot "reports\dataset_summary_sample.json"
} else {
    Join-Path $ProjectRoot "reports\dataset_summary.json"
}
$EdaTarget = Join-Path $ProjectRoot "reports\eda_report.md"

if ($SkipCompleted -and (Test-FilesExist @($SummaryTarget, $EdaTarget, (Join-Path $ProjectRoot "reports\eda_statistics.json")))) {
    Write-Log "Dataset summary and EDA reports already exist; skipping loader/EDA." "SKIP"
} else {
    Invoke-LoggedPython -StepName "Step 6a (Dataset audit)" -PythonExe $VenvPython -Arguments $loaderArgs `
        -RecoveryHint "Check data\raw\ for incomplete or mismatched Parquet files."
    Invoke-LoggedPython -StepName "Step 6b (Exploratory Data Analysis)" -PythonExe $VenvPython -Arguments $edaArgs `
        -RecoveryHint "Check logs\nids.log for EDA failure details."
}

$PrepSentinel = @(
    (Join-Path $ProjectRoot "artifacts\preprocessing\$RunName\feature_manifest.json"),
    (Join-Path $ProjectRoot "artifacts\preprocessing\$RunName\supervised.joblib"),
    (Join-Path $ProjectRoot "artifacts\preprocessing\$RunName\anomaly.joblib"),
    (Join-Path $ProjectRoot "data\processed\$RunName\binary\train.parquet"),
    (Join-Path $ProjectRoot "data\processed\$RunName\multiclass\train.parquet"),
    (Join-Path $ProjectRoot "data\processed\$RunName\anomaly\train.parquet")
)
$PrepExists = (Test-Path (Join-Path $ProjectRoot "artifacts\preprocessing\$RunName")) -or (Test-Path (Join-Path $ProjectRoot "data\processed\$RunName"))
if (Test-FilesExist $PrepSentinel) {
    if ($SkipCompleted) {
        Write-Log "Preprocessing artifacts for run '$RunName' already exist; skipping." "SKIP"
    } else {
        Fail-Step -StepName "Step 6c (Preprocessing)" `
            -Reason "Preprocessing run '$RunName' already exists. Existing data will not be deleted or overwritten." `
            -Recovery "Re-run with -SkipCompleted to reuse existing artifacts, or specify a different -RunName."
    }
} elseif ($PrepExists) {
    Fail-Step -StepName "Step 6c (Preprocessing)" `
        -Reason "Incomplete preprocessing directory found for '$RunName'." `
        -Recovery "Inspect or pass a fresh -RunName (existing partial directory preserved)."
} else {
    Invoke-LoggedPython -StepName "Step 6c (Train-only preprocessing)" -PythonExe $VenvPython -Arguments $prepArgs `
        -RecoveryHint "Ensure sufficient disk space and check logs\nids.log."
}

# ------------------------------------------------------------------
# Step 7: Train Binary CNN
# ------------------------------------------------------------------
Write-Log "Step 7/15: Training Binary CNN classifier..." "STEP"
$BinSentinel = @(
    (Join-Path $ProjectRoot "artifacts\models\$RunName\$ModelRun\binary\best.keras"),
    (Join-Path $ProjectRoot "artifacts\models\$RunName\$ModelRun\binary\training_metadata.json")
)
if (Test-FilesExist $BinSentinel) {
    if ($SkipCompleted) {
        Write-Log "Binary CNN checkpoint ($RunName/$ModelRun) already exists; skipping." "SKIP"
    } else {
        Fail-Step -StepName "Step 7 (Binary CNN training)" `
            -Reason "Binary CNN artifacts for '$RunName/$ModelRun' already exist. Existing models will not be deleted." `
            -Recovery "Re-run with -SkipCompleted to reuse trained models, or pass -DashboardOnly / a new -ModelRun."
    }
} else {
    $binArgs = @("-m", "src.training.train_binary", "train", "--run-name", $RunName, "--model-run", $ModelRun)
    if ($Epochs -gt 0) { $binArgs += @("--epochs", "$Epochs") }
    Invoke-LoggedPython -StepName "Step 7 (Binary CNN training)" -PythonExe $VenvPython -Arguments $binArgs `
        -RecoveryHint "Check logs\nids.log. Re-run with -SkipCompleted after fixing any issue."
}

# ------------------------------------------------------------------
# Step 8: Train Multiclass CNN
# ------------------------------------------------------------------
Write-Log "Step 8/15: Training Multiclass CNN classifier..." "STEP"
$MultiSentinel = @(
    (Join-Path $ProjectRoot "artifacts\models\$RunName\$ModelRun\multiclass\best.keras"),
    (Join-Path $ProjectRoot "artifacts\models\$RunName\$ModelRun\multiclass\training_metadata.json"),
    (Join-Path $ProjectRoot "artifacts\models\$RunName\$ModelRun\multiclass\class_mapping.json")
)
if (Test-FilesExist $MultiSentinel) {
    if ($SkipCompleted) {
        Write-Log "Multiclass CNN checkpoint ($RunName/$ModelRun) already exists; skipping." "SKIP"
    } else {
        Fail-Step -StepName "Step 8 (Multiclass CNN training)" `
            -Reason "Multiclass CNN artifacts for '$RunName/$ModelRun' already exist. Existing models will not be deleted." `
            -Recovery "Re-run with -SkipCompleted to resume remaining steps without retraining."
    }
} else {
    $multiArgs = @("-m", "src.training.train_multiclass", "train", "--run-name", $RunName, "--model-run", $ModelRun)
    if ($Epochs -gt 0) { $multiArgs += @("--epochs", "$Epochs") }
    Invoke-LoggedPython -StepName "Step 8 (Multiclass CNN training)" -PythonExe $VenvPython -Arguments $multiArgs `
        -RecoveryHint "If a rare class was dropped at low SampleFraction, use -SampleFraction 1.0."
}

# ------------------------------------------------------------------
# Step 9: Train Autoencoder anomaly detector
# ------------------------------------------------------------------
Write-Log "Step 9/15: Training Autoencoder anomaly detector (benign-only + validation calibration)..." "STEP"
$AeSentinel = @(
    (Join-Path $ProjectRoot "artifacts\models\$RunName\$AnomalyModelRun\anomaly\best.keras"),
    (Join-Path $ProjectRoot "artifacts\models\$RunName\$AnomalyModelRun\anomaly\threshold.json"),
    (Join-Path $ProjectRoot "artifacts\models\$RunName\$AnomalyModelRun\anomaly\training_metadata.json")
)
if (Test-FilesExist $AeSentinel) {
    if ($SkipCompleted) {
        Write-Log "Autoencoder checkpoint ($RunName/$AnomalyModelRun) already exists; skipping." "SKIP"
    } else {
        Fail-Step -StepName "Step 9 (Autoencoder training)" `
            -Reason "Autoencoder artifacts for '$RunName/$AnomalyModelRun' already exist. Existing models will not be deleted." `
            -Recovery "Re-run with -SkipCompleted to resume remaining steps."
    }
} else {
    $aeArgs = @("-m", "src.training.train_autoencoder", "train", "--run-name", $RunName, "--model-run", $AnomalyModelRun)
    if ($Epochs -gt 0) { $aeArgs += @("--epochs", "$Epochs") }
    Invoke-LoggedPython -StepName "Step 9 (Autoencoder training)" -PythonExe $VenvPython -Arguments $aeArgs `
        -RecoveryHint "Check logs\nids.log and re-run with -SkipCompleted."
}

# ------------------------------------------------------------------
# Step 10: Run controlled unseen-attack experiment
# ------------------------------------------------------------------
Write-Log "Step 10/15: Running controlled unseen-attack (withheld Botnet) experiment..." "STEP"
$HeldPrepSentinel = @(
    (Join-Path $ProjectRoot "artifacts\preprocessing\$HeldRunName\feature_manifest.json"),
    (Join-Path $ProjectRoot "data\processed\$HeldRunName\multiclass\train.parquet")
)
if (Test-FilesExist $HeldPrepSentinel) {
    if ($SkipCompleted) {
        Write-Log "Unseen-attack preprocessed dataset ($HeldRunName) already exists; skipping prepare." "SKIP"
    } else {
        Fail-Step -StepName "Step 10a (Unseen-attack prepare)" `
            -Reason "Withheld run '$HeldRunName' already exists. Existing outputs will not be deleted." `
            -Recovery "Re-run with -SkipCompleted or specify a different -HeldRunName."
    }
} else {
    $heldPrepArgs = @("-m", "src.training.unseen_attack_experiment", "prepare", "--run-name", $HeldRunName)
    if ($SampleFraction -lt 1.0) {
        $heldPrepArgs += @("--sample-fraction", $SampleFraction.ToString([System.Globalization.CultureInfo]::InvariantCulture))
    }
    Invoke-LoggedPython -StepName "Step 10a (Unseen-attack prepare)" -PythonExe $VenvPython -Arguments $heldPrepArgs `
        -RecoveryHint "Ensure Botnet records exist in raw dataset."
}

$HeldTrainSentinel = @(
    (Join-Path $ProjectRoot "artifacts\models\$HeldRunName\$HeldModelRun\anomaly\best.keras"),
    (Join-Path $ProjectRoot "artifacts\models\$HeldRunName\$HeldModelRun\anomaly\threshold.json"),
    (Join-Path $ProjectRoot "artifacts\models\$HeldRunName\$HeldModelRun\zero_day\best.keras"),
    (Join-Path $ProjectRoot "artifacts\models\$HeldRunName\$HeldModelRun\zero_day\training_metadata.json")
)
if (Test-FilesExist $HeldTrainSentinel) {
    if ($SkipCompleted) {
        Write-Log "Unseen-attack trained models ($HeldRunName/$HeldModelRun) already exist; skipping train." "SKIP"
    } else {
        Fail-Step -StepName "Step 10b (Unseen-attack train)" `
            -Reason "Withheld models '$HeldRunName/$HeldModelRun' already exist. Existing models will not be deleted." `
            -Recovery "Re-run with -SkipCompleted to proceed to evaluation."
    }
} else {
    $heldTrainArgs = @("-m", "src.training.unseen_attack_experiment", "train", "--run-name", $HeldRunName, "--model-run", $HeldModelRun)
    if ($Epochs -gt 0) { $heldTrainArgs += @("--epochs", "$Epochs") }
    Invoke-LoggedPython -StepName "Step 10b (Unseen-attack train)" -PythonExe $VenvPython -Arguments $heldTrainArgs `
        -RecoveryHint "Check logs\nids.log and re-run with -SkipCompleted."
}

# ------------------------------------------------------------------
# Step 11: Evaluate all models
# ------------------------------------------------------------------
Write-Log "Step 11/15: Evaluating Binary CNN, Multiclass CNN, Autoencoder, Integrated Engine, and Unseen-Attack Experiment..." "STEP"
Invoke-LoggedPython -StepName "Step 11a (Evaluate Binary CNN)" -PythonExe $VenvPython `
    -Arguments @("-m", "src.training.train_binary", "evaluate", "--run-name", $RunName, "--model-run", $ModelRun)
Invoke-LoggedPython -StepName "Step 11b (Evaluate Multiclass CNN)" -PythonExe $VenvPython `
    -Arguments @("-m", "src.training.train_multiclass", "evaluate", "--run-name", $RunName, "--model-run", $ModelRun)
Invoke-LoggedPython -StepName "Step 11c (Evaluate Autoencoder)" -PythonExe $VenvPython `
    -Arguments @("-m", "src.training.train_autoencoder", "evaluate", "--run-name", $RunName, "--model-run", $AnomalyModelRun)
Invoke-LoggedPython -StepName "Step 11d (Comprehensive comparison evaluation)" -PythonExe $VenvPython `
    -Arguments @("-m", "src.evaluation.metrics", "--run-name", $RunName, "--binary-run", $ModelRun, "--multiclass-run", $ModelRun, "--anomaly-run", $AnomalyModelRun, "--held-run", $HeldRunName, "--held-model", $HeldModelRun, "--output", $ComparisonOutput)

# ------------------------------------------------------------------
# Step 12: Generate plots and reports (RESULTS.md)
# ------------------------------------------------------------------
Write-Log "Step 12/15: Updating RESULTS.md from actual measured metrics..." "STEP"
Invoke-LoggedPython -StepName "Step 12 (Generate RESULTS.md)" -PythonExe $VenvPython `
    -Arguments @("-m", "src.utils.generate_results", "--run-name", $RunName, "--held-run", $HeldRunName, "--held-model", $HeldModelRun, "--output", $ComparisonOutput)

# ------------------------------------------------------------------
# Step 13: Verify model artifacts exist & mirror into models/
# ------------------------------------------------------------------
Write-Log "Step 13/15: Verifying trained model artifacts and populating models/ directory..." "STEP"
Invoke-LoggedPython -StepName "Step 13 (Verify artifacts)" -PythonExe $VenvPython `
    -Arguments @("-m", "src.utils.verify_artifacts", "--run-name", $RunName, "--model-run", $ModelRun, "--anomaly-run", $AnomalyModelRun, "--held-run", $HeldRunName, "--held-model", $HeldModelRun, "--output", $ComparisonOutput)

# ------------------------------------------------------------------
# Step 14: Final completion summary
# ------------------------------------------------------------------
Write-Log "Step 14/15: Pipeline execution complete!" "STEP"
Write-Log "Summary of generated directories:" "OK"
Write-Log "  Raw dataset         : $ProjectRoot\data\raw" "INFO"
Write-Log "  Processed splits    : $ProjectRoot\data\processed" "INFO"
Write-Log "  Models (primary)    : $ProjectRoot\artifacts\models" "INFO"
Write-Log "  Models (mirrored)   : $ProjectRoot\models" "INFO"
Write-Log "  Preprocessing       : $ProjectRoot\artifacts\preprocessing" "INFO"
Write-Log "  Evaluation reports  : $ProjectRoot\reports\metrics\$ComparisonOutput" "INFO"
Write-Log "  Evaluation figures  : $ProjectRoot\reports\figures\$ComparisonOutput" "INFO"
Write-Log "  Measured RESULTS.md : $ProjectRoot\RESULTS.md" "INFO"
Write-Log "  Execution log       : $LogFile" "INFO"
Write-Log "To launch dashboard only anytime:" "INFO"
Write-Log "  powershell -ExecutionPolicy Bypass -File .\RUN_PROJECT.ps1 -DashboardOnly" "INFO"

# ------------------------------------------------------------------
# Step 15: Optionally launch Streamlit dashboard
# ------------------------------------------------------------------
Write-Log "Step 15/15: Dashboard launch check..." "STEP"
if ($NoDashboard) {
    Write-Log "-NoDashboard specified; skipping automatic dashboard launch." "SKIP"
    exit 0
}

$shouldLaunch = $LaunchDashboard.IsPresent
if (-not $shouldLaunch -and [Environment]::UserInteractive) {
    try {
        $reply = Read-Host "Launch Streamlit dashboard now on http://localhost:8501? [y/N]"
        if ($reply -match "^(y|yes)$") {
            $shouldLaunch = $true
        }
    } catch {
        $shouldLaunch = $false
    }
}

if ($shouldLaunch) {
    Write-Log "Starting Streamlit dashboard at http://localhost:8501 ..." "INFO"
    & $VenvPython -m streamlit run (Join-Path $ProjectRoot "dashboard\app.py")
    exit $LASTEXITCODE
} else {
    Write-Log "Finished without launching dashboard. Run: powershell -ExecutionPolicy Bypass -File .\RUN_PROJECT.ps1 -DashboardOnly" "OK"
    exit 0
}
