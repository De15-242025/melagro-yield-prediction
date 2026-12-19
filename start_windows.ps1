$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'

Write-Host ''
Write-Host 'МЕЛАГРО — подготовка приложения' -ForegroundColor Green
Write-Host 'Не закрывайте это окно во время работы приложения.'
Write-Host ''

function Test-PythonCommand {
    param(
        [Parameter(Mandatory = $true)][string]$Executable,
        [string[]]$Prefix = @()
    )

    $previousErrorPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $Executable @Prefix -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" *> $null
        return ($LASTEXITCODE -eq 0)
    }
    catch {
        return $false
    }
    finally {
        $ErrorActionPreference = $previousErrorPreference
    }
}

$venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPython)) {
    $pythonCommand = $null
    $pythonPrefix = @()
    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if ($launcher -and (Test-PythonCommand -Executable $launcher.Source -Prefix @('-3'))) {
        $pythonCommand = $launcher.Source
        $pythonPrefix = @('-3')
    }

    if (-not $pythonCommand) {
        $python = Get-Command python -ErrorAction SilentlyContinue
        if ($python -and (Test-PythonCommand -Executable $python.Source)) {
            $pythonCommand = $python.Source
        }
    }

    if (-not $pythonCommand) {
        Write-Host 'Python 3.11 или новее не найден либо установленная версия Windows Store не запускается.' -ForegroundColor Red
        Write-Host 'Сейчас откроется официальная страница установки Python.' -ForegroundColor Yellow
        Write-Host 'При установке обязательно отметьте пункт «Add python.exe to PATH».' -ForegroundColor Yellow
        if ($env:MELAGRO_SKIP_OPEN_BROWSER -ne '1') {
            Start-Process 'https://www.python.org/downloads/windows/'
        }
        throw 'Установите Python, затем снова запустите start_windows.bat.'
    }

    Write-Host '[1/3] Создаётся рабочее окружение. Это выполняется один раз...'
    & $pythonCommand @pythonPrefix -m venv .venv
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $venvPython)) {
        throw 'Не удалось создать рабочее окружение Python.'
    }
}

Write-Host '[2/3] Проверяются и устанавливаются библиотеки. После обновления первый запуск может занять 5–10 минут...'
& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw 'Не удалось обновить pip. Проверьте подключение к интернету.'
}
& $venvPython -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    throw 'Не удалось установить библиотеки. Проверьте подключение к интернету.'
}

Write-Host '[3/3] Приложение запускается. Браузер откроется автоматически.' -ForegroundColor Green
Write-Host 'Для завершения работы нажмите Ctrl+C в этом окне.'
& $venvPython -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.headless false
if ($LASTEXITCODE -ne 0) {
    throw 'Streamlit завершился с ошибкой.'
}
