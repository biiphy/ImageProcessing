import cv2
import numpy as np

def create_gaussian_lowpass_filter(shape, D0):
    """
    shape: 頻譜的(高, 寬)
    D0: Cutoff Frequency/Standard Deviation
    """
    rows, cols = shape
    center_row, center_col = rows // 2, cols // 2
    
    #距離矩陣 D(u, v)
    u, v = np.meshgrid(np.arange(cols), np.arange(rows))
    D = np.sqrt((u - center_col)**2 + (v - center_row)**2)
    
    #H(u, v) = exp(-D^2 / (2*D0^2)) --> 避免除以零
    mask = np.exp(-(D**2) / (2 * (D0**2) + 1e-6))
    return mask

def apply_freq_filter(img_gray, filter_mask):
    """用於影像並轉換回空間域。"""
    img_float = np.float32(img_gray)
    
    #傅立葉轉換
    dft = cv2.dft(img_float, flags=cv2.DFT_COMPLEX_OUTPUT)
    
    #頻譜中心化
    dft_shift = np.fft.fftshift(dft)
    
    #確保形狀匹配，filter_mask是2D，dft_shift是3D (實部+虛部)
    H, W = dft_shift.shape[:2]
    filter_mask_3d = np.dstack((filter_mask, filter_mask))
    if dft_shift.shape != filter_mask_3d.shape:
        raise ValueError("Filter mask shape does not match DFT result shape.")

    fshift_filtered = dft_shift * filter_mask_3d
    
    #逆中心化
    dft_ishift = np.fft.ifftshift(fshift_filtered)
    
    #反傅立葉轉換
    img_back = cv2.idft(dft_ishift, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
    
    #轉換回8-bit灰階圖
    img_back = np.clip(img_back, 0, 255).astype(np.uint8)
    
    return img_back

# =========================================================
# --- Q1:去雜訊 (Figure 1.jpg) ---
# =========================================================

def filter_average(img_gray, kernel_size=3):
    """1(a)平均濾波器"""
    return cv2.blur(img_gray, (kernel_size, kernel_size))

def filter_median(img_gray, kernel_size=3):
    """1(a)中頻濾波器"""
    #kernel_size要是奇數
    return cv2.medianBlur(img_gray, kernel_size)

def filter_noise_fourier(img_gray, D0=80):
    """1(b)傅立葉去雜訊 (使用高斯低頻濾波器)"""
    glpf = create_gaussian_lowpass_filter(img_gray.shape, D0)
    return apply_freq_filter(img_gray, glpf)

# =========================================================
# --- Q2:銳化 (Figure 2.jpg) ---
# =========================================================

def filter_sobel_sharp(img_gray):
    """2(a)Sobel Unsharp Masking """
    
    #計算Sobel梯度
    sobel_x = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)
    
    #合併梯度(近似梯度model)
    magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    magnitude = np.uint8(np.clip(magnitude, 0, 255))
    
    #銳化影像=原始影像+邊緣/梯度
    img_float = np.float64(img_gray)
    magnitude_float = np.float64(magnitude)
    
    #銳化強度
    alpha = 0.5
    sharpened = img_float + alpha * magnitude_float
    
    #轉換回8-bit
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
    return sharpened

def filter_sharp_fourier(img_gray, D0=80, k=1.0):
    """2(b)傅立葉轉換銳化"""
    
    #高頻濾波器H_HP(u,v) = 1 - H_LP(u,v)
    glpf = create_gaussian_lowpass_filter(img_gray.shape, D0)
    ghpf = 1.0 - glpf
    
    #High-Frequency Emphasis Filter：H_HFE(u,v) = 1 + k * H_HP(u,v)
    #k是強調因子，k=1.0即為一般Unsharp Masking效果
    hfe_filter = 1.0 + k * ghpf
    
    return apply_freq_filter(img_gray, hfe_filter)

# =========================================================
# --- Q3&4:濾波器設計與應用 (Figure 1.jpg) ---
# =========================================================

def filter_custom_gaussian_mask(img_gray):
    """
    3.5x5高斯遮罩
    Sigma選擇為1.0(5x5遮罩常用值)
    """
    #cv2.getGaussianKernel(ksize, sigma)可以輔助生成
    kernel_size = 5
    sigma = 1.0
    
    #生成1D高斯核
    ax = np.linspace(-(kernel_size - 1) / 2., (kernel_size - 1) / 2., kernel_size)
    gauss = np.exp(-0.5 * np.square(ax) / np.square(sigma))
    kernel_1d = gauss / np.sum(gauss)
    
    #2D高斯核=兩個1D核外積
    gaussian_kernel = np.outer(kernel_1d, kernel_1d)
    result = cv2.filter2D(img_gray, -1, gaussian_kernel)
    
    return result

def filter_lowpass_fourier(img_gray, D0=60):
    """
    4.傅立葉轉換低頻濾波器 (基於高斯)
    與1(b)相同，這裡用較大的D0展示平滑效果
    //測試不同大小D0
    """
    glpf = create_gaussian_lowpass_filter(img_gray.shape, D0)
    return apply_freq_filter(img_gray, glpf)

def load_image_gray(filename):
    img = cv2.imread(filename)
    if img is None:
        print(f"Error: Could not load image {filename}")
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def convert_cv_to_qimage(cv_image):
    height, width = cv_image.shape
    bytes_per_line = width
    q_img = QImage(cv_image.data, width, height, bytes_per_line, QImage.Format_Grayscale8)
    return q_img