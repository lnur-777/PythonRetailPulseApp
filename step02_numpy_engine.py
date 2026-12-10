"""Step 02: NumPy ndarray Engine & Array File I/O (Chapters 4.1, 4.5 ONLY).

BU FAYLIN TAM ZƏNCİRİ (Böyük mənzərə):
1. `create_and_cast_arrays()` -> əsas `sales_matrix` və `revenue` massivlərini yaradıb qaytarır.
2. `run()` həmin `sales_matrix`-i götürüb ardıcıl olaraq:
   - `slice_and_index_arrays(sales_matrix)` funksiyasına (kəsmə və filtrləmə üçün),
   - `transpose_and_multiply(sales_matrix)` funksiyasına (transponirə və matris vurması üçün),
   - `save_and_load_arrays(arrays)` funksiyasına (`data_cache/`-ə `.npy`/`.npz` yazmaq üçün) göndərir.
"""

import os  # Aşağıda `save_and_load_arrays()` içində qovluq yaratmaq və fayl yollarını birləşdirmək üçün lazımdır
import numpy as np  # Bu fayldakı bütün massivləri yaratmaq, hesablamaq və diskə yazmaq üçün əsas kitabxanadır

# Aşağıda `save_and_load_arrays()` və `run()` funksiyaları .npy/.npz fayllarını bu qovluğa yazacaq
CACHE_DIR = "data_cache"


# [4.1 Creating ndarrays, Data Types, Arithmetic]
def create_and_cast_arrays() -> dict:
    """YEKUN MƏQSƏD: `sales_matrix` (satış sayı) və `revenue` (gəlir) massivlərini hazırlayıb `run()`-a qaytarmaq.
    `run()` da bunları aşağıdakı 3 funksiyaya (slicing, transpose, diskə yazma) ötürəcək."""

    # 1. Əsas məlumatı yaradırıq: 4 bölgənin 3 aylıq satış sayı.
    #    Bu `sales_matrix` aşağıda həm `sales_int32`-yə çevriləcək, həm də sonda return edilib digər 3 funksiyaya göndəriləcək.
    sales_matrix = np.array(
        [
            [12, 18, 25],  # North bölgəsinin 3 aylıq satışı
            [8, 14, 11],   # South bölgəsinin 3 aylıq satışı
            [20, 22, 30],  # East bölgəsinin 3 aylıq satışı
            [9, 15, 17],   # West bölgəsinin 3 aylıq satışı
        ]
    )

    # 2. Bu 3 köməkçi massiv yalnız 4.1-dəki yaratma metodlarını (zeros/ones/arange) göstərmək üçündür;
    #    digər funksiyalara getmir, yalnız bu funksiyanın sonundakı print() sətrində ölçüləri yoxlanılır.
    zeros_grid = np.zeros((4, 3))
    ones_vec = np.ones(3)
    seq_grid = np.arange(12).reshape((4, 3))

    # 3. Yuxarıdakı `sales_matrix`-i int32-yə çeviririk ki, bir az aşağıda `prices_f32` ilə vurub `revenue` alaq.
    sales_int32 = sales_matrix.astype("int32")

    # 4. Hər bölgə və ayın vahid qiymətini yaradırıq -> dərhal növbəti sətirdə float32-yə çevirmək üçün lazımdır.
    prices_f64 = np.array(
        [
            [45.5, 50.0, 48.0],
            [30.0, 32.5, 35.0],
            [60.0, 58.0, 62.5],
            [25.0, 28.0, 27.5],
        ]
    )
    # 5. Yuxarıdakı `prices_f64`-ü float32-yə çeviririk -> növbəti sətirdə `sales_int32` ilə vurulacaq.
    prices_f32 = prices_f64.astype("float32")

    # 6. ZƏNCİRİN NƏTİCƏSİ: Yuxarıda hazırladığımız `sales_int32` və `prices_f32`-ni vurub `revenue` (gəlir) alırıq.
    #    Bu `revenue` həm aşağıdakı `discounted`/`above_target` hesablamalarına, həm də sonda `save_and_load_arrays()`-ə gedəcək.
    revenue = sales_int32 * prices_f32
    # 7. Yuxarıdakı `revenue`-dan 10% endirimli gəlir alırıq -> yalnız aşağıdakı print()-də göstərmək üçün.
    discounted = revenue * 0.90
    # 8. Yuxarıdakı `revenue`-dan 600-dən böyük xanaları tapırıq -> aşağıdakı print()-də sayını (.sum()) çıxarmaq üçün.
    above_target = revenue > 600.0

    # 9. Yuxarıda yaratdığımız dəyişənlərin ölçüsünü, tipini və nəticələrini ekranda təsdiqləyirik.
    print(
        f"  [4.1] shape={sales_matrix.shape}, ndim={sales_matrix.ndim}, "
        f"dtype={sales_matrix.dtype} -> {sales_int32.dtype}, "
        f"prices={prices_f64.dtype} -> {prices_f32.dtype}"
    )
    print(
        f"  [4.1] zeros={zeros_grid.shape}, ones={ones_vec.shape}, "
        f"arange={seq_grid.shape}, cells > 600: {above_target.sum()}, "
        f"discounted[0, 0]={discounted[0, 0]:.2f}"
    )
    # 10. Hazırladığımız 2 əsas massivi `run()` funksiyasına göndəririk ki, o da bunları sonrakı 3 funksiyaya ötürsün.
    return {"sales_matrix": sales_matrix, "revenue": revenue}


# [4.1 Basic Indexing/Slicing, Boolean Indexing, Fancy Indexing]
def slice_and_index_arrays(sales_matrix: np.ndarray) -> dict:
    """YEKUN MƏQSƏD: `create_and_cast_arrays()`-dən gələn `sales_matrix`-i pozmadan onun üzərində
    view/copy fərqini, şərtlə filtrlənmiş sətirləri və seçilmiş koordinatları alıb `run()`-a qaytarmaq."""

    # 1. Gələn `sales_matrix`-dən `working` adlı kopya alırıq ki, aşağıda 999 yazanda sonrakı funksiyalara gedəcək əsas `sales_matrix` pozulmasın.
    working = sales_matrix.copy()
    # 2. `working`-dən iki cür kəsik alırıq: biri bağlı (`sub_view`), biri müstəqil (`sub_copy`).
    sub_view = working[:2, 1:]
    sub_copy = working[:2, 1:].copy()
    # 3. Hər ikisinin [0, 0] xanasını dəyişirik ki, aşağıdakı print()-də `working[0, 1]`-in 999 olduğunu, orijinalın isə dəyişmədiyini görək.
    sub_view[0, 0] = 999
    sub_copy[0, 0] = -1

    # 4. `sales_matrix`-in 4 sətrinə uyğun 4 bölgə adı yaradırıq -> aşağıdakı 3 maskanı (şərti) qurmaq üçün lazımdır.
    regions = np.array(["North", "South", "East", "West"])
    # 5. `regions`-a əsasən 2 ayrı şərt hazırlayırıq -> növbəti sətirdə ikisini '&' ilə birləşdirəcəyik.
    north_or_east = (regions == "North") | (regions == "East")
    not_west = ~(regions == "West")
    # 6. Yuxarıdakı 2 şərti birləşdirib yekun `selected_mask` (True/False) alırıq -> dərhal növbəti sətirdə `sales_matrix`-i filtrləyəcək.
    selected_mask = north_or_east & not_west
    # 7. ZƏNCİRİN NƏTİCƏSİ: `selected_mask`-ı `sales_matrix`-ə tətbiq edib yalnız uyğun sətirləri ayırırıq (sonda return olunacaq).
    selected_rows = sales_matrix[selected_mask]

    # 8. `sales_matrix`-in yeni kopyasını alıb 20-dən böyük xanaları 20-yə endiririk -> `capped` nəticəsi kimi return olunacaq.
    capped = sales_matrix.copy()
    capped[capped > 20] = 20

    # 9. `sales_matrix`-dən [3, 0, 2] nömrəli sətirləri və (0, 1), (2, 2) xanalarını seçib return üçün hazırlayırıq.
    reordered_rows = sales_matrix[[3, 0, 2]]
    picked_coords = sales_matrix[[0, 2], [1, 2]]

    # 10. Yuxarıda yaranan `working`, `selected_rows` və `picked_coords` nəticələrini ekranda göstəririk.
    print(
        f"  [4.1] View mutated working[0, 1]={working[0, 1]} (copy kept original={sales_matrix[0, 1]}), "
        f"bool rows={selected_rows.shape}, fancy coords={picked_coords}"
    )
    # 11. Filtrlənmiş və seçilmiş 4 massivi `run()` funksiyasına qaytarırıq.
    return {
        "selected_rows": selected_rows,
        "capped": capped,
        "reordered_rows": reordered_rows,
        "picked_coords": picked_coords,
    }


# [4.1 Transposing Arrays and Swapping Axes]
def transpose_and_multiply(sales_matrix: np.ndarray) -> dict:
    """YEKUN MƏQSƏD: `sales_matrix`-i transponirə edib (3x4) özü ilə (4x3) vuraraq (3x3) daxili matris hasilini almaq."""

    # 1. `sales_matrix`-i (4x3) çevirib (3x4) `transposed` alırıq -> çünki aşağıda (3x4) * (4x3) matris vurması üçün bu ölçü lazımdır.
    transposed = sales_matrix.T
    # 2. Eyni çevirməni `swapaxes(0, 1)` ilə edirik -> aşağıda `equal_transpose` yoxlamasında `.T` ilə müqayisə etmək üçün.
    swapped = sales_matrix.swapaxes(0, 1)
    # 3. Yuxarıdakı `transposed` ilə `sales_matrix`-i iki üsulla (`np.dot` və `@`) vurub (3x3) nəticə alırıq.
    dot_product = np.dot(transposed, sales_matrix)
    at_product = transposed @ sales_matrix

    # 4. Yuxarıdakı iki cüt nəticənin tam eyni olduğunu yoxlayıb print()-ə ötürürük.
    equal_transpose = (transposed == swapped).all()
    equal_matmul = (dot_product == at_product).all()
    print(
        f"  [4.1] .T shape={transposed.shape}, .T==swapaxes: {equal_transpose}, "
        f"dot==@: {equal_matmul}, inner product shape={at_product.shape}"
    )
    # 5. Transponirə olunmuş matrisi və matris hasilini `run()`-a qaytarırıq.
    return {"transposed": transposed, "inner_product": at_product}


# [4.5 File Input and Output with Arrays]
def save_and_load_arrays(arrays: dict, cache_dir: str = CACHE_DIR) -> dict:
    """YEKUN MƏQSƏD: 1-ci funksiyanın yaratdığı `arrays` (`sales_matrix` və `revenue`) massivlərini
    `data_cache/` qovluğuna `.npy` və `.npz` faylı kimi yazıb yenidən oxumaqla itkisiz saxlandığını sübut etmək."""

    # 1. Əvvəlcə hədəf qovluğu (`data_cache/`) hazırlayırıq ki, aşağıdakı `np.save` xəta verməsin.
    os.makedirs(cache_dir, exist_ok=True)
    # 2. `.npy` faylının yolunu qururuq -> dərhal növbəti 2 sətirdə həmin yola yazıb ordan geri oxuyacağıq.
    npy_path = os.path.join(cache_dir, "sales_matrix.npy")
    np.save(npy_path, arrays["sales_matrix"])
    loaded_npy = np.load(npy_path)

    # 3. `.npz` arxiv yolunu qururuq -> 1-ci funksiyadan gələn HƏR İKİ massivi (`sales` və `revenue`) bir faylda sıxıb yazırıq.
    npz_path = os.path.join(cache_dir, "retail_arrays.npz")
    np.savez_compressed(npz_path, sales=arrays["sales_matrix"], revenue=arrays["revenue"])
    # 4. Yazdığımız `.npz` faylını geri oxuyub içindən `loaded_sales` və `loaded_revenue` çıxarırıq (aşağıda return olunacaq).
    with np.load(npz_path) as archive:
        loaded_sales = archive["sales"]
        loaded_revenue = archive["revenue"]

    print(
        f"  [4.5] Saved/loaded .npy shape={loaded_npy.shape} and "
        f"compressed .npz keys=['sales', 'revenue'] (rev shape={loaded_revenue.shape})"
    )
    # 5. Diskdən uğurla geri oxunan 3 massivi `run()`-a qaytarırıq.
    return {"loaded_npy": loaded_npy, "loaded_sales": loaded_sales, "loaded_revenue": loaded_revenue}


def run(context: dict | None = None) -> dict:
    """ORCHESTRATOR (Bütün 4 funksiyanı bir-birinə bağlayan əsas funksiya).
    `main.py` məhz bu funksiyanı çağırır və nəticəni `context` lüğətinə əlavə edir."""

    # 1. `main.py`-dan gələn ortaq `context` lüğətini götürürük (fayl tək işlədiləndə boş lüğət yaradır).
    state = {} if context is None else context
    # 2. 1-ci funksiyadan `arrays` (`sales_matrix` + `revenue`) alırıq -> növbəti 3 sətir HAMISI bu `arrays`-dən asılıdır!
    arrays = create_and_cast_arrays()
    # 3. `arrays["sales_matrix"]`-i 2-ci funksiyaya göndərib kəsmə/filtrləmə nəticəsini alırıq.
    indexed = slice_and_index_arrays(arrays["sales_matrix"])
    # 4. Eyni `arrays["sales_matrix"]`-i 3-cü funksiyaya göndərib transponirə/matris hasilini alırıq.
    transposed = transpose_and_multiply(arrays["sales_matrix"])
    # 5. Bütün `arrays` lüğətini 4-cü funksiyaya göndərib `data_cache/`-ə yazır və geri oxuyuruq.
    reloaded = save_and_load_arrays(arrays, CACHE_DIR)

    # 6. Yuxarıdakı 4 funksiyanın bütün nəticələrini `state["numpy_results"]`-ə yığıb `main.py`-a qaytarırıq.
    state["numpy_results"] = {
        "arrays": arrays,
        "indexed": indexed,
        "transposed": transposed,
        "reloaded": reloaded,
    }
    print(f"[Step 02] NumPy engine complete; sales_matrix shape={arrays['sales_matrix'].shape}")
    return state


# Bu fayl tək işlədiləndə (`python step02_numpy_engine.py`) yuxarıdakı `run()` zəncirini işə salır.
if __name__ == "__main__":
    run()
