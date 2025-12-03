import sys
import cv2
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QPushButton, 
                             QLabel, QHBoxLayout, QVBoxLayout, QGridLayout, 
                             QFileDialog, QMessageBox)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt, QSize
import numpy as np
from image_filters import (
    filter_average, filter_median, filter_noise_fourier,
    filter_sobel_sharp, filter_sharp_fourier, 
    filter_custom_gaussian_mask, filter_lowpass_fourier
)

def convert_cv_to_qimage(cv_image):
    height, width = cv_image.shape
    bytes_per_line = width
    q_img = QImage(cv_image.data, width, height, bytes_per_line, QImage.Format_Grayscale8)
    return q_img

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ImageProcessing_HW1_P76131335")
        self.setGeometry(200, 50, 800, 500)
        
        self.original_image = None
        self.current_filename = None

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        
        self.main_layout = QHBoxLayout(self.central_widget)
        self.init_ui()

    def init_ui(self):
        # ---左側按鈕區---
        control_panel = QWidget()
        control_layout = QVBoxLayout(control_panel)
        control_layout.setAlignment(Qt.AlignTop)
        button_width = 300
	
        self.btn_load = QPushButton("Load Image")
        self.btn_load.clicked.connect(self.load_image)	
        self.btn_load.setMinimumHeight(60)
        self.btn_load.setFixedWidth(button_width)

        self.btn_smooth = QPushButton("Smooth Filter")
        self.btn_smooth.clicked.connect(self.smooth_filter_group)
        self.btn_smooth.setMinimumHeight(60)
        self.btn_smooth.setFixedWidth(button_width)

        self.btn_sharp = QPushButton("Sharp")
        self.btn_sharp.clicked.connect(self.sharp_filter_group)
        self.btn_sharp.setMinimumHeight(60)
        self.btn_sharp.setFixedWidth(button_width)

        #Q3:Gaussian
        self.btn_gaussian = QPushButton("Gaussian")
        self.btn_gaussian.clicked.connect(self.run_gaussian)
        self.btn_gaussian.setMinimumHeight(60)
        self.btn_gaussian.setFixedWidth(button_width)
        
        #Q4: Lower-pass
        self.btn_lower_pass = QPushButton("Lower-pass")
        self.btn_lower_pass.clicked.connect(self.run_lower_pass)
        self.btn_lower_pass.setMinimumHeight(60)
        self.btn_lower_pass.setFixedWidth(button_width)

        #將按鈕加到左側
        control_layout.addWidget(self.btn_load)
        control_layout.addWidget(self.btn_smooth)
        control_layout.addWidget(self.btn_sharp)
        control_layout.addWidget(self.btn_gaussian) #Q3
        control_layout.addWidget(self.btn_lower_pass) #Q4
        
        #將控制面板加到主介面
        self.main_layout.addWidget(control_panel)

        # ---右側影像區---
        image_panel = QWidget()
        self.image_layout = QGridLayout(image_panel)
        self.image_layout.setSpacing(10)
        
        #影像顯示標籤(2x2)
        self.image_labels = [QLabel() for _ in range(4)]
        self.title_labels = [QLabel() for _ in range(4)]
        for i in range(4):
            label = self.image_labels[i]
            label.setAlignment(Qt.AlignCenter)
            label.setFixedSize(QSize(250, 250))
            label.setStyleSheet("border: 1px solid black;")
            
            #顯示濾波器名稱
            title = self.title_labels[i]
            title.setAlignment(Qt.AlignCenter)
            
            #將標題和影像加到介面
            row = (i // 2)
            col = (i % 2)
            self.image_layout.addWidget(title, row * 2, col)
            self.image_layout.addWidget(label, row * 2 + 1, col)
            
        self.title_labels[0].setText("Original Image")
        self.title_labels[1].setText("Image 1")
        self.title_labels[2].setText("Image 2")
        self.title_labels[3].setText("Image 3")
        
        self.main_layout.addWidget(image_panel)
    
    def display_image(self, cv_image, label_index):
        if cv_image is None:
            return
        
        q_img = convert_cv_to_qimage(cv_image)
        
        pixmap = QPixmap.fromImage(q_img).scaled(
            self.image_labels[label_index].size(), 
            Qt.KeepAspectRatio, 
            Qt.SmoothTransformation
        )
        self.image_labels[label_index].setPixmap(pixmap)
        
    def load_image(self):
        options = QFileDialog.Options()
        filename, _ = QFileDialog.getOpenFileName(
            self, "Load Image", "", 
            "Image Files (*.png *.jpg *.jpeg *.bmp)", options=options
        )
        
        if filename:
            self.current_filename = filename
            img_gray = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)
            
            if img_gray is None:
                QMessageBox.critical(self, "Error", f"Could not load image: {filename}")
                return

            self.original_image = img_gray
            self.display_image(self.original_image, 0)
            
            for i in range(1, 4):
                self.image_labels[i].clear()
                self.title_labels[i].setText(f"Image {i}")
            
            QMessageBox.information(self, "Success", f"Loaded: {self.current_filename}")

    def smooth_filter_group(self):
        """
        Q1: 去除Figure 1.jpg雜訊
        """
        if self.original_image is None:
            QMessageBox.warning(self, "Warning", "Please load Figure1.jpg first.")
            return

        #1(a) Average filter
        result_avg = filter_average(self.original_image, kernel_size=3)
        self.display_image(result_avg, 1)
        self.title_labels[1].setText("1(a) Average Filter (3x3)")

        #1(a) Median filter
        result_med = filter_median(self.original_image, kernel_size=3)
        self.display_image(result_med, 2)
        self.title_labels[2].setText("1(a) Median Filter (3x3)") 

        #1(b) Fourier transform (Low-pass)
        result_fourier = filter_noise_fourier(self.original_image, D0=80)
        self.display_image(result_fourier, 3)
        self.title_labels[3].setText("1(b) Fourier Transform (GLPF, D0=80)") 

    def sharp_filter_group(self):
        """
        Q2: 銳化 Figure 2.jpg
        """
        if self.original_image is None:
            QMessageBox.warning(self, "Warning", "Please load Figure2.jpg first.")
            return

        #2(a) Sobel mask
        result_sobel = filter_sobel_sharp(self.original_image)
        self.display_image(result_sobel, 1)
        self.title_labels[1].setText("2(a) Sobel Mask Sharpening(alpha = 0.5)") 

        #2(b) Fourier transform (High-pass)
        result_fourier = filter_sharp_fourier(self.original_image, D0=80, k=1.5)
        self.display_image(result_fourier, 2)
        self.title_labels[2].setText("2(b) Fourier Transform (HFE, D0=80)") 

        self.image_labels[3].clear()
        self.title_labels[3].setText("No use") 
        
    def run_gaussian(self):
        """
        Q3: 設計5x5高斯濾波器
        """
        if self.original_image is None:
            QMessageBox.warning(self, "Warning", "Please load Figure1.jpg first.")
            return

        #Custom 5x5 Gaussian mask
        result = filter_custom_gaussian_mask(self.original_image)
        self.display_image(result, 1)
        self.title_labels[1].setText("3. Custom 5x5 Gaussian Result(sigma=1.0)") 

        self.image_labels[2].clear()
        self.title_labels[2].setText("No use")
        self.image_labels[3].clear()
        self.title_labels[3].setText("No use") 

    def run_lower_pass(self):
        """
        Q4: 設計傅立葉低通濾波器
        """
        if self.original_image is None:
            QMessageBox.warning(self, "Warning", "Please load Figure1.jpg first.")
            return

        #4.Fourier Low-pass filter (Gaussian concept)
        result = filter_lowpass_fourier(self.original_image, D0=60)
        self.display_image(result, 1)
        self.title_labels[1].setText("4. Fourier Low-Pass Result (GLPF, D0=60)") 

        self.image_labels[2].clear()
        self.title_labels[2].setText("No use") 
        self.image_labels[3].clear()
        self.title_labels[3].setText("No use") 

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())