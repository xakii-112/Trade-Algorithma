<#
.SYNOPSIS
  Ham 1 dk veri deposunun (~/nihai_hist/sip_1m + kripto_1m) gunluk guncelleme gorevini kaydeder.

.DESCRIPTION
  Gorev `python -m research.veri_deposu guncelle` kosar: her hissenin son kayitli gunu yeniden cekilir,
  yalniz daha yeni barlar eklenir (cift yazmaz; yeni bolunmede sembol bastan indirilir), kripto icin
  yeni aylik/gunluk Binance zip'leri eklenir, sonra ~/nihai_hist/veri_envanteri.json yenilenir.
  Gunluk: ~/nihai_hist/_gunluk/guncelle.log. Geriye donuk doldurma surerken kosarsa o kaynagi ATLAR (kilit).

  Iki tetik (vars. 08:30 + 13:30): StartWhenAvailable uykudan donuste her zaman kosmuyor (forward harness,
  Tur-13/88 gozlemi); iki kosu zararsizdir, komut tekrar kosulunca cift yazmaz.
  pythonw.exe: konsol penceresi acilmaz; cikti yalniz gunluk dosyasina gider.

.EXAMPLE
  .\register-veri-deposu.ps1
  .\register-veri-deposu.ps1 -At "07:00" -NoonAt "14:00"
  .\register-veri-deposu.ps1 -Weekly          # yalniz Cumartesi 10:00
  .\register-veri-deposu.ps1 -Unregister
#>
param(
    [string]$At = "08:30",
    [string]$NoonAt = "13:30",
    [switch]$Weekly,
    [switch]$Unregister
)
$ErrorActionPreference = "Stop"

$proje    = $PSScriptRoot
$pythonw  = Join-Path $proje ".venv\Scripts\pythonw.exe"
$taskName = "NihaiAlgo-VeriDeposu-Daily"

if ($Unregister) {
    # Tur-134 (BULGU-134-Y32, Gemini 7. denetim): SilentlyContinue + kosulsuz "KALDIRILDI" basiliyordu; yetki hatasinda
    # (0x80070005) gorev yerinde kalirken operator "kaldirildi" okuyordu (register-watchdog-system.ps1 BULGU 2026-07-26).
    if (-not (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue)) {
        Write-Host "GOREV ZATEN YOK: $taskName"
        return
    }
    try {
        Unregister-ScheduledTask -TaskName $taskName -Confirm:$false -ErrorAction Stop
        Write-Host "GOREV KALDIRILDI: $taskName"
    } catch {
        Write-Host "GOREV KALDIRILAMADI: $taskName - $($_.Exception.Message)"
        exit 1
    }
    return
}

if (-not (Test-Path $pythonw)) { throw "pythonw bulunamadi: $pythonw" }

$action = New-ScheduledTaskAction -Execute $pythonw -Argument "-m research.veri_deposu guncelle" `
    -WorkingDirectory $proje
if ($Weekly) {
    $triggers = @(New-ScheduledTaskTrigger -Weekly -DaysOfWeek Saturday -At "10:00")
} else {
    $triggers = @((New-ScheduledTaskTrigger -Daily -At $At), (New-ScheduledTaskTrigger -Daily -At $NoonAt))
}
# Mevcut kullanici, yalnizca oturum acikken (Interactive) -> admin/sifre gerekmez.
$principal = New-ScheduledTaskPrincipal -UserId ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name) `
    -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 3) -MultipleInstances IgnoreNew

Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $triggers -Principal $principal `
    -Settings $settings -Description "Ham 1 dk veri deposu: en yeni hisse (Alpaca SIP) + kripto (Binance) barlari, envanter" `
    -Force | Out-Null

Write-Host "GOREV KAYITLI: $taskName"
Write-Host "Elle test:  Start-ScheduledTask -TaskName '$taskName'"
Write-Host "Gunluk:     Get-Content `"$HOME\nihai_hist\_gunluk\guncelle.log`" -Tail 20 -Encoding utf8"
Write-Host "Kaldirma:   .\register-veri-deposu.ps1 -Unregister"
