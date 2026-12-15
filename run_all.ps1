# run_all.ps1 — запуск всего проекта одним сценарием
# Порядок: активация venv -> пароль -> load_raw.py -> eda.py -> веб-интерфейс

Set-Location "C:\customer_churn_project"

# 1. Активируем виртуальное окружение
if (Test-Path ".\venv\Scripts\Activate.ps1") { . .\venv\Scripts\Activate.ps1 }

# 2. Спрашиваем пароль (не отображается на экране, в код не пишется)
if (-not $env:PGPASSWORD) {
    $env:PGPASSWORD = Read-Host "Пароль PostgreSQL"
}

# 3. Загрузка данных в слой raw (если таблица уже есть — пересоздаёт данные)
python load_raw.py
if ($LASTEXITCODE -ne 0) { Write-Host "Ошибка на этапе загрузки raw. Останов." -ForegroundColor Red; exit 1 }

# 4. EDA: статистика в консоль + графики в reports\figures
python eda.py
if ($LASTEXITCODE -ne 0) { Write-Host "Ошибка на этапе EDA. Останов." -ForegroundColor Red; exit 1 }

# 5. Веб-интерфейс (работает, пока не закроешь окно или Ctrl+C)
streamlit run app_layers.py
