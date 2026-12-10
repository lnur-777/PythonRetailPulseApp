"""RetailPulse CLI runner.

BÜTÜN LAYİHƏNİN BAŞDAN-SONA ZƏNCİRİ (`context` lüğəti estafet çubuğu kimidir — hər addım öz nəticəsini ora qoyur, növbəti addım ordan götürür):
  Step 00 -> `data_raw/`-da 8 xam fayl yaradır
     ▼
  Step 01 -> 8 faylı oxuyub `context`-ə qoyur (`sales_q1`, `sales_q2`, `sales_patch`, `customers`, `catalog`, `suppliers`...)
     ▼
  Step 02 -> NumPy massivlərini hesablayıb `data_cache/`-ə `.npy`/`.npz` yazır
  Step 03 -> `context["sales_q1"]`-i götürüb pandas əsaslarını və statistikanı yoxlayır
  Step 04 -> `context["sales_q1"] + sales_q2`-ni təmizləyib `context["cleaned_sales"]` yaradır
     ▼
  Step 05 -> `context`-dəki 6 cədvəli birləşdirib əsas `context["enriched_sales"]` cədvəlini yaradır
     ▼
  Step 06 -> `context["enriched_sales"]`-dən `output/final_report.xlsx` Excel hesabatını yaradır
  Step 07 -> `context["enriched_sales"]`-dən `output/charts/` içində 5 PNG qrafik yaradır
"""

import os  # Aşağıdakı `ensure_project_folders()` içində qovluqları yaratmaq üçün
# Hər addımı ayrı modul kimi daxil edirik -> dərhal aşağıdakı `STAGES` siyahısına düzüləcəklər
import step00_generate_data
import step01_io_loader
import step02_numpy_engine
import step03_pandas_core
import step04_cleaning
import step05_wrangling
import step06_aggregation
import step07_visualize

# Aşağıdakı `run_pipeline()` dövrü məhz bu siyahıdakı ardıcıllıqla bütün modulları işə salacaq
STAGES = [
    ("Step 00: Generate Offline Raw Data", step00_generate_data),
    ("Step 01: File I/O (Chapters 6.1, 6.2)", step01_io_loader),
    ("Step 02: NumPy Engine (Chapters 4.1, 4.5)", step02_numpy_engine),
    ("Step 03: pandas Core (Chapters 5.1-5.3)", step03_pandas_core),
    ("Step 04: Data Cleaning (Chapters 7.1-7.5)", step04_cleaning),
    ("Step 05: Data Wrangling (Chapters 8.1-8.3)", step05_wrangling),
    ("Step 06: Aggregation & Reports (Chapters 10.1-10.5)", step06_aggregation),
    ("Step 07: Visualization (Chapters 9.1, 9.2)", step07_visualize),
]


def ensure_project_folders() -> None:
    """`run_pipeline()` başlamazdan əvvəl bütün addımların fayl yazacağı 4 qovluğu hazır edir."""
    for folder in ["data_raw", "data_cache", "output", "output/charts"]:
        os.makedirs(folder, exist_ok=True)


def run_pipeline() -> None:
    """Bütün addımları `STAGES` sırası ilə işlədib `context` lüğətini bir moduldan o birinə ötürür."""
    # 1. Əvvəlcə qovluqları yaradırıq ki, Step 00, 01, 02, 06, 07 fayl yazanda xəta olmasın.
    ensure_project_folders()
    # 2. Boş `context` (estafet çubuğu) yaradırıq -> hər `module.run(context)` ora öz cədvəlini əlavə edib növbəti addıma ötürəcək!
    context = {}
    completed = 0
    pending = 0

    print("=== RetailPulse Learning Pipeline ===")
    # 3. `STAGES` siyahısını sırayla gəzirik: hər addımın çıxışı (`context`) növbəti addımın girişi olur.
    for label, module in STAGES:
        print(f"\n--- {label} ---")
        try:
            context = module.run(context)
            completed += 1
            print(f"[DONE] {label}")
        except NotImplementedError as exc:
            pending += 1
            print(f"[TODO] {exc}")
        except ValueError as exc:
            pending += 1
            print(f"[WAITING] {exc}")

    # 4. Bütün dövr bitəndə neçə addımın tamamlandığını ekranda göstəririk.
    print(f"\n=== Summary: {completed} done, {pending} remaining ===")


if __name__ == "__main__":
    run_pipeline()
