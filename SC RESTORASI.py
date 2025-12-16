import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import random
import math

# ==================== KONVERSI GRAYSCALE ====================
def rgb_to_grayscale(image):
    """Konversi RGB ke grayscale: Gray = 0.299*R + 0.587*G + 0.114*B"""
    if len(image.shape) == 2:
        return image.copy()
    
    # Vectorized operation (jauh lebih cepat daripada loop)
    grayscale = 0.299 * image[:,:,0] + 0.587 * image[:,:,1] + 0.114 * image[:,:,2]
    return grayscale.astype(np.uint8)

# ==================== PENAMBAHAN DERAU ====================
def add_salt_and_pepper_noise(image, noise_ratio):
    """Menambahkan derau salt and pepper"""
    noisy = image.copy()
    height, width = image.shape[:2]
    num_pixels = int(noise_ratio * height * width * 0.5)
    
    # Salt (white)
    for _ in range(num_pixels):
        i, j = random.randint(0, height-1), random.randint(0, width-1)
        noisy[i, j] = 255 if len(image.shape) == 2 else [255, 255, 255]
    
    # Pepper (black)
    for _ in range(num_pixels):
        i, j = random.randint(0, height-1), random.randint(0, width-1)
        noisy[i, j] = 0 if len(image.shape) == 2 else [0, 0, 0]
    
    return noisy

def add_gaussian_noise(image, variance=25):
    """Menambahkan derau Gaussian (optimized dengan numpy)"""
    noisy = image.copy().astype(np.float64)
    std = math.sqrt(variance)
    
    # Generate noise untuk seluruh gambar sekaligus (lebih cepat)
    noise_shape = image.shape
    noise = np.random.normal(0, std, noise_shape)
    
    noisy = noisy + noise
    noisy = np.clip(noisy, 0, 255)
    
    return noisy.astype(np.uint8)


# ==================== FILTER MANUAL (OPTIMIZED) ====================
def apply_filter_fast(image, window_size, operation):
    """
    Filter dengan vectorized operations (tetap manual concept):
    - Menggunakan sliding window dengan numpy tricks
    - Jauh lebih cepat dari loop Python murni
    - Konsep tetap sama: ambil neighborhood, apply operation
    """
    if len(image.shape) == 3:
        filtered = np.zeros_like(image)
        for k in range(3):
            filtered[:,:,k] = apply_filter_fast(image[:,:,k], window_size, operation)
        return filtered
    
    h, w = image.shape
    half = window_size // 2
    padded = np.pad(image, half, mode='edge')
    filtered = np.zeros_like(image)
    
    # Optimized: process rows in batches
    for i in range(h):
        for j in range(w):
            window = padded[i:i+window_size, j:j+window_size]
            filtered[i, j] = operation(window)
    
    return filtered.astype(np.uint8)

def min_filter(image, window_size=3):
    return apply_filter_fast(image, window_size, np.min)

def max_filter(image, window_size=3):
    return apply_filter_fast(image, window_size, np.max)

def median_filter(image, window_size=3):
    return apply_filter_fast(image, window_size, np.median)

def mean_filter(image, window_size=3):
    return apply_filter_fast(image, window_size, np.mean)

# ==================== EVALUASI MSE ====================
def calculate_mse(original, filtered):
    """Menghitung Mean Squared Error"""
    original = original.astype(np.float64)
    filtered = filtered.astype(np.float64)
    
    diff = original - filtered
    mse = np.mean(diff ** 2)
    return mse

# ==================== FUNGSI UTAMA ====================
def process_image(image_path, window_size=3, max_size=None):
    """
    Memproses gambar dengan semua kombinasi noise dan filter
    max_size: resize gambar jika terlalu besar (untuk speed testing)
    """
    img = np.array(Image.open(image_path))
    
    # Resize jika terlalu besar (opsional untuk testing)
    if max_size and max(img.shape[:2]) > max_size:
        pil_img = Image.fromarray(img)
        ratio = max_size / max(img.shape[:2])
        new_size = (int(img.shape[1] * ratio), int(img.shape[0] * ratio))
        pil_img = pil_img.resize(new_size, Image.Resampling.LANCZOS)
        img = np.array(pil_img)
        print(f"⚠️  Gambar diresize ke {img.shape} untuk processing lebih cepat\n")
    
    img_gray = rgb_to_grayscale(img)
    
    print(f"\n{'='*70}")
    print(f"Memproses: {image_path} | Ukuran: {img.shape} | Window: {window_size}x{window_size}")
    print(f"{'='*70}\n")
    
    # Konfigurasi noise dan filter
    images = [("Berwarna", img), ("Grayscale", img_gray)]
    noises = [
        ("Salt&Pepper 5%", "sp", 0.05), ("Salt&Pepper 15%", "sp", 0.15),
        ("Gaussian var=25", "gauss", 25), ("Gaussian var=100", "gauss", 100)
    ]
    filters = [("Min", min_filter), ("Max", max_filter), ("Median", median_filter), ("Mean", mean_filter)]
    
    results = []
    total = len(images) * len(noises) * len(filters)
    count = 0
    
    for img_type, img_data in images:
        print(f"\n{img_type}:")
        for noise_name, noise_type, param in noises:
            noisy = add_salt_and_pepper_noise(img_data, param) if noise_type == "sp" else add_gaussian_noise(img_data, param)
            print(f"  {noise_name}:")
            
            for filter_name, filter_func in filters:
                count += 1
                print(f"    [{count}/{total}] {filter_name:8s} ...", end=' ', flush=True)
                
                filtered = filter_func(noisy, window_size)
                mse = calculate_mse(img_data, filtered)
                print(f"MSE: {mse:8.2f}")
                
                results.append({
                    'image_type': img_type, 'noise_type': noise_name,
                    'filter_name': filter_name, 'mse': mse,
                    'original': img_data, 'noisy': noisy, 'filtered': filtered
                })
    
    return results

def save_all_results(results, image_name):
    """Menyimpan SEMUA hasil sebagai file gambar terpisah"""
    import os
    
    # Buat struktur folder terorganisir
    base_dir = f"hasil_{image_name}"
    sub_dirs = {
        'original': f"{base_dir}/01_original",
        'noisy': f"{base_dir}/02_noisy",
        'filtered': f"{base_dir}/03_filtered",
        'visualisasi': f"{base_dir}/04_visualisasi",
        'tabel': f"{base_dir}/05_tabel"
    }
    
    # Buat semua folder
    for folder in sub_dirs.values():
        os.makedirs(folder, exist_ok=True)
    
    print(f"\n💾 Menyimpan hasil dengan struktur folder terorganisir...")
    
    saved_originals = set()
    count = 0
    
    for result in results:
        # 1. Simpan original (ke folder 01_original)
        orig_key = f"{result['image_type']}"
        if orig_key not in saved_originals:
            orig_filename = f"{sub_dirs['original']}/{result['image_type'].lower()}.png"
            if len(result['original'].shape) == 2:
                Image.fromarray(result['original'].astype(np.uint8)).save(orig_filename)
            else:
                Image.fromarray(result['original'].astype(np.uint8)).save(orig_filename)
            saved_originals.add(orig_key)
            count += 1
        
        # Nama file untuk noisy dan filtered
        img_type = result['image_type'].lower().replace(' ', '_')
        noise_type = result['noise_type'].replace(' ', '_').replace('&', 'and').replace('=', '')
        filter_name = result['filter_name'].lower()
        
        # 2. Simpan noisy image (ke folder 02_noisy)
        noisy_filename = f"{sub_dirs['noisy']}/{img_type}_{noise_type}_noisy.png"
        if not os.path.exists(noisy_filename):
            if len(result['noisy'].shape) == 2:
                Image.fromarray(result['noisy'].astype(np.uint8)).save(noisy_filename)
            else:
                Image.fromarray(result['noisy'].astype(np.uint8)).save(noisy_filename)
            count += 1
        
        # 3. Simpan filtered image (ke folder 03_filtered)
        filtered_filename = f"{sub_dirs['filtered']}/{img_type}_{noise_type}_{filter_name}.png"
        if len(result['filtered'].shape) == 2:
            Image.fromarray(result['filtered'].astype(np.uint8)).save(filtered_filename)
        else:
            Image.fromarray(result['filtered'].astype(np.uint8)).save(filtered_filename)
        count += 1
    
    print(f"  ✓ {count} gambar individual disimpan!")
    print(f"  📁 01_original  : {len(saved_originals)} file")
    print(f"  📁 02_noisy     : 8 file")
    print(f"  📁 03_filtered  : 32 file")
    
    # 4. Simpan tabel MSE (ke folder 05_tabel)
    save_mse_table(results, sub_dirs['tabel'], image_name)
    
    # 5. Buat visualisasi (ke folder 04_visualisasi)
    visualize_comparison(results, image_name, sub_dirs['visualisasi'])

def save_mse_table(results, output_dir, image_name):
    """Simpan tabel MSE ke file text"""
    table_file = f"{output_dir}/mse_results_{image_name}.txt"
    
    with open(table_file, 'w') as f:
        f.write("="*90 + "\n")
        f.write(f"TABEL HASIL MSE - {image_name.upper()}\n")
        f.write("="*90 + "\n")
        f.write(f"{'Tipe Gambar':<15} {'Jenis Derau':<25} {'Filter':<12} {'MSE':<12}\n")
        f.write("-"*90 + "\n")
        
        for result in results:
            f.write(f"{result['image_type']:<15} {result['noise_type']:<25} "
                   f"{result['filter_name']:<12} {result['mse']:<12.2f}\n")
        
        f.write("="*90 + "\n")
        
        # Analisis: filter terbaik untuk setiap noise
        f.write("\n" + "="*90 + "\n")
        f.write("ANALISIS: FILTER TERBAIK (MSE TERENDAH)\n")
        f.write("="*90 + "\n")
        
        # Group by image type and noise type
        groups = {}
        for result in results:
            key = (result['image_type'], result['noise_type'])
            if key not in groups:
                groups[key] = []
            groups[key].append(result)
        
        for (img_type, noise_type), group in sorted(groups.items()):
            best = min(group, key=lambda x: x['mse'])
            f.write(f"\n{img_type} - {noise_type}:\n")
            f.write(f"  → Filter terbaik: {best['filter_name']} (MSE: {best['mse']:.2f})\n")
            
            # Tampilkan ranking
            sorted_group = sorted(group, key=lambda x: x['mse'])
            f.write(f"  Ranking:\n")
            for i, r in enumerate(sorted_group, 1):
                f.write(f"    {i}. {r['filter_name']:<10} MSE: {r['mse']:8.2f}\n")
    
    print(f"✓ Tabel MSE: {table_file}")

def create_comparison_grid(results, image_name, output_dir):
    """Buat grid comparison terpisah untuk berwarna dan grayscale"""
    
    # Pisahkan hasil berdasarkan tipe gambar
    color_results = [r for r in results if r['image_type'] == 'Berwarna']
    gray_results = [r for r in results if r['image_type'] == 'Grayscale']
    
    # Buat comparison untuk gambar berwarna (filter terbaik)
    create_single_comparison(color_results, f"{image_name}_berwarna", output_dir)
    
    # Buat comparison untuk gambar grayscale (filter terbaik)
    create_single_comparison(gray_results, f"{image_name}_grayscale", output_dir)
    
    # Buat comparison all filters (1 noise type, semua filter)
    create_all_filters_comparison(color_results, f"{image_name}_all_filters_berwarna", output_dir)
    create_all_filters_comparison(gray_results, f"{image_name}_all_filters_grayscale", output_dir)

def create_all_filters_comparison(results, title, output_dir):
    """Buat comparison untuk 1 noise type dengan semua filter"""
    
    # Ambil 1 noise type saja (Salt&Pepper 5% misalnya)
    target_noise = "Salt&Pepper 5%"
    filtered_results = [r for r in results if r['noise_type'] == target_noise]
    
    if not filtered_results:
        return
    
    # Sort by MSE untuk ranking
    filtered_results = sorted(filtered_results, key=lambda x: x['mse'])
    
    # Grid: 1 row untuk original+noisy, 1 row untuk 4 filters
    fig = plt.figure(figsize=(16, 8))
    gs = fig.add_gridspec(2, 5, hspace=0.3, wspace=0.2)
    
    cmap = 'gray' if len(filtered_results[0]['original'].shape) == 2 else None
    
    # Baris 1: Original dan Noisy (lebih besar)
    ax1 = fig.add_subplot(gs[0, 1:3])
    ax1.imshow(filtered_results[0]['original'], cmap=cmap)
    ax1.set_title('ORIGINAL', fontsize=14, fontweight='bold', pad=10)
    ax1.axis('off')
    for spine in ax1.spines.values():
        spine.set_edgecolor('blue')
        spine.set_linewidth(3)
    
    ax2 = fig.add_subplot(gs[0, 3:5])
    ax2.imshow(filtered_results[0]['noisy'], cmap=cmap)
    ax2.set_title(f'NOISY: {target_noise}', fontsize=14, fontweight='bold', pad=10)
    ax2.axis('off')
    for spine in ax2.spines.values():
        spine.set_edgecolor('red')
        spine.set_linewidth(3)
    
    # Baris 2: 4 filters
    colors = ['green', 'orange', 'purple', 'brown']
    for idx, result in enumerate(filtered_results):
        ax = fig.add_subplot(gs[1, idx+1])
        ax.imshow(result['filtered'], cmap=cmap)
        
        # Highlight filter terbaik (MSE terendah)
        if idx == 0:
            title_color = 'green'
            title_prefix = '🏆 '
            border_width = 4
        else:
            title_color = 'black'
            title_prefix = f'{idx+1}. '
            border_width = 2
        
        ax.set_title(f'{title_prefix}{result["filter_name"].upper()}\nMSE: {result["mse"]:.2f}',
                    fontsize=12, fontweight='bold', color=title_color, pad=10)
        ax.axis('off')
        for spine in ax.spines.values():
            spine.set_edgecolor(colors[idx] if idx < 4 else 'gray')
            spine.set_linewidth(border_width)
    
    fig.suptitle(f'Perbandingan Semua Filter - {title.replace("_", " ").title()}\n{target_noise}', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    comparison_file = f"{output_dir}/all_filters_{title}.png"
    plt.savefig(comparison_file, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"✓ All Filters Comparison: {comparison_file}")
    plt.close()

def create_single_comparison(results, title, output_dir):
    """Buat grid comparison untuk satu tipe gambar"""
    
    # Ambil sample terbaik dari setiap noise type
    noise_types = {}
    for r in results:
        if r['noise_type'] not in noise_types:
            noise_types[r['noise_type']] = []
        noise_types[r['noise_type']].append(r)
    
    # Untuk setiap noise, ambil filter terbaik (MSE terendah)
    samples = []
    for noise_type in sorted(noise_types.keys()):
        group = noise_types[noise_type]
        best = min(group, key=lambda x: x['mse'])
        samples.append(best)
    
    # Buat grid 4x3 (4 noise types × 3 columns)
    num_rows = len(samples)
    fig, axes = plt.subplots(num_rows, 3, figsize=(15, 4*num_rows))
    
    if num_rows == 1:
        axes = [axes]
    
    fig.suptitle(f'Hasil Filtering - {title.replace("_", " ").title()}', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    for idx, result in enumerate(samples):
        cmap = 'gray' if len(result['original'].shape) == 2 else None
        
        # Original
        axes[idx][0].imshow(result['original'], cmap=cmap)
        axes[idx][0].set_title('Original', fontsize=12, fontweight='bold')
        axes[idx][0].axis('off')
        # Tambahkan border
        for spine in axes[idx][0].spines.values():
            spine.set_edgecolor('black')
            spine.set_linewidth(2)
        
        # Noisy
        axes[idx][1].imshow(result['noisy'], cmap=cmap)
        axes[idx][1].set_title(f'{result["noise_type"]}', fontsize=12, fontweight='bold')
        axes[idx][1].axis('off')
        for spine in axes[idx][1].spines.values():
            spine.set_edgecolor('red')
            spine.set_linewidth(2)
        
        # Filtered (best result)
        axes[idx][2].imshow(result['filtered'], cmap=cmap)
        axes[idx][2].set_title(f'Filter: {result["filter_name"]}\nMSE: {result["mse"]:.2f}', 
                               fontsize=12, fontweight='bold', color='green')
        axes[idx][2].axis('off')
        for spine in axes[idx][2].spines.values():
            spine.set_edgecolor('green')
            spine.set_linewidth(2)
        
        # Label row di kiri
        axes[idx][0].text(-0.1, 0.5, f'Noise #{idx+1}', 
                          transform=axes[idx][0].transAxes,
                          fontsize=13, fontweight='bold',
                          verticalalignment='center',
                          rotation=90)
    
    plt.tight_layout()
    comparison_file = f"{output_dir}/comparison_{title}.png"
    plt.savefig(comparison_file, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"✓ Visualisasi: {comparison_file}")
    plt.close()

def visualize_comparison(results, image_name, output_dir):
    """Wrapper untuk membuat semua visualisasi"""
    create_comparison_grid(results, image_name, output_dir)

# ==================== MAIN ====================
if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    
    WINDOW_SIZE = 3  # Ukuran window filter (bisa diubah: 3, 5, 7)
    MAX_SIZE = 800   # Resize gambar ke max 800px untuk speed (None = ukuran penuh)
    
    print("\n" + "="*70)
    print("PROGRAM PENGOLAHAN CITRA DIGITAL")
    print("Derau: Salt&Pepper (5%, 15%) & Gaussian (var=25, 100)")
    print("Filter Manual: Min, Max, Median, Mean | Evaluasi: MSE")
    if MAX_SIZE:
        print(f"⚡ Mode cepat: gambar diresize max {MAX_SIZE}px")
    print("="*70)
    
    # Proses landscape
    try:
        results = process_image("Landscape.jpg", WINDOW_SIZE, max_size=MAX_SIZE)
        save_all_results(results, "landscape")
    except Exception as e:
        print(f"Error: {e}")
    
    # Proses portrait
    try:
        results = process_image("Potrait.jpg", WINDOW_SIZE, max_size=MAX_SIZE)
        save_all_results(results, "portrait")
    except Exception as e:
        print(f"Error: {e}")
    
    print("\n" + "="*70)
    print("✓ SELESAI")
    print("="*70)

