# How to reproduce the LINEAR study

*The original Russian version is [below](#как-воспроизвести-исследование-linear).*

Run everything from the repository root. The study used CPython 3.13.2 x64 on Windows with the package versions pinned in `requirements-science.txt`. The bundled forest pickle is read by `forest.py`, so the original UPSILoN package does not need to be installed.

## Data

The LINEAR files are not included in this repository. Download both and put them in one directory:

- [LINEARattributesFinalApr2013.dat.gz](https://github.com/astroML/astroML-data/raw/main/datasets/LINEARattributesFinalApr2013.dat.gz)
- [allLINEARfinal_dat.tar.gz](https://github.com/astroML/astroML-data/raw/main/datasets/allLINEARfinal_dat.tar.gz)

These are the addresses used by [astroML](https://github.com/astroML/astroML/blob/main/astroML/datasets/LINEAR_sample.py). `run_science.py` checks the SHA-256 hashes and stops if a file differs from the version used in the study.

## Running

Windows PowerShell, with Python 3.13.2 active and the data in `Downloads`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-science.txt
.\.venv\Scripts\python.exe run_science.py "$HOME\Downloads" 6
```

Linux or macOS equivalent (the documented run was made on Windows; a repeat run on Linux gave the same metrics):

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-science.txt
.venv/bin/python run_science.py "$HOME/Downloads" 6
```

The first argument is the data directory. The last argument is the number of LS processes. Reduce it to 2 if memory runs out. Do not use the Python `-O` option, because it disables the diagnostic checks.

To repeat the independent check of 201 stars, put the supplied `classification_comparison.csv` in the data directory. This file is not in the repository. Without it, only this additional check is skipped.

## Figure 1 of the paper

In the same environment, run `python linear_phase.py DATA_DIRECTORY`. The figure is written to `results/figures/` as PDF and PNG.

## Order of the stages

`run_science.py` sets the order. After the unit tests it runs:

1. `extract.py`: features, with one checkpoint per star ID
2. `calibrate.py`: scenarios, coefficients and splits
3. `audit.py`: comparison with the full FFT, only if `classification_comparison.csv` is present
4. `baseline.py`: the forest and its verification
5. `metrics.py`: the first five variants
6. `extension.py`: additional experiments and final metrics
7. `diagnose.py`: analysis of the mechanisms
8. `figures.py`: figures
9. `validate.py`: checks table sizes, IDs, metrics, flags and resolution, and saves the configuration
10. `followup.py`: doubling after classification (`posthoc_baseline.csv`), the boosting rule as a filter on δ Scuti candidates (`dsct_veto.csv`) and the effect of extreme SNR_odd values (`snr_sensitivity.csv`)

Stage 10 was added after the documented Windows run. Its tables come from a full Linux run with CPython 3.13.18 and the same package versions, which reproduced all accuracy, period and error counts of the documented run. The log and configuration files in `results/` describe the Windows run.

On 24 December 2026 the methods were renamed in the scripts and tables to match the paper. No numbers changed. The log keeps the names used during the run: `original` (UPSILoN), `raw_Pfold` (Folding at P), `BIC` (BIC only), `final-fixes` (Linear-fixed), `grouped_CV` (Linear-CV), `weighted_CV` (Boost-full), `hybrid_CV` (Boost-hybrid) and `gated_CV` (Boost-gated). The script hashes in `experiment_config.json` also refer to the versions used in that run. `figures.pdf` was redrawn with the new names from the Linux run.

The description and interpretation in the [report](results/report.md) (in Russian) were written for one specific run and are not regenerated automatically.

## Cache and repeated runs

The `cache` directory is created locally and is not published. To continue an interrupted run, use the same command with the same versions and inputs. For an independent recalculation, or after changing feature extraction, start in a clean directory without an old `cache`. Do not use intermediate pickle files from other people.

If results and `cache` already exist, you can repeat only the analysis by running `python extension.py`, `python diagnose.py`, `python figures.py`, `python validate.py` and `python followup.py` in that order in the same environment.

## What is stored in Git

Git contains the code, summary tables, the log of the verified run and illustrations. Large per-star tables and checkpoints are generated locally. When comparing runs, compare the logical values of the fields. PDF metadata, compressed files and log times may differ.

---

# Как воспроизвести исследование LINEAR

Запуск из корня репозитория. Использован CPython 3.13.2 x64 на Windows с версиями из requirements-science.txt. Встроенный pickle читает forest.py, исходный пакет не нужно устанавливать. Пример для PowerShell при активном Python 3.13.2.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-science.txt
.\.venv\Scripts\python.exe run_science.py "$HOME\Downloads" 6
```

Первый аргумент указывает на каталог с LINEARattributesFinalApr2013.dat.gz и allLINEARfinal_dat.tar.gz. Хеши сверяются до запуска. Положите рядом приложенный classification_comparison.csv для независимой сверки 201 объекта. Без этого файла пропускается только дополнительная проверка. Последний аргумент задаёт число процессов LS. При нехватке памяти уменьшите его до 2. Не включайте опцию Python -O, она отключает диагностические проверки.

Порядок запуска задаёт run_science.py. После тестов идут extract.py (контрольные точки по ID), calibrate.py (сценарии, коэффициенты и разбиения), audit.py (полный FFT), baseline.py (лес и сверка), metrics.py (пять вариантов), extension.py (дополнительные эксперименты и итоговые метрики), diagnose.py (разбор механизмов), figures.py и validate.py. validate.py проверяет размеры таблиц, ID, метрики, флаги, разрешение и сохраняет конфигурацию. Последним идёт followup.py (удвоение после классификации, фильтр кандидатов в δ Щита и проверка выбросов SNR_odd). Он добавлен после описанного запуска на Windows, его таблицы получены при полном повторном запуске на Linux. Описание и интерпретация в [отчёте](results/report.md) подготовлены по конкретному прогону и автоматически не перезаписываются.

Каталог cache создаётся локально и не публикуется. Для продолжения прерванного запуска используйте ту же команду с теми же версиями и входами. Для независимого пересчёта или после изменения извлечения признаков запускайте в чистом каталоге без старого cache. Не используйте чужие промежуточные pickle. При наличии готовых результатов и cache можно повторить только анализ командой `python extension.py`, затем запустить `python diagnose.py`, `python figures.py`, `python validate.py` и `python followup.py` в той же среде.

В Git сохранены код, сводные таблицы, журнал проверенного прогона и иллюстрации. Большие таблицы по ID и контрольные точки генерируются локально. Полный комплект результатов приложен к исследованию отдельно. Для сравнения прогонов используйте логические значения полей. Метаданные PDF, сжатые файлы и время журнала могут различаться.
