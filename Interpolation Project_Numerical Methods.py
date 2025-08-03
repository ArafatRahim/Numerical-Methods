import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import lagrange
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                             QLabel, QPushButton, QFileDialog, QTabWidget, QTextEdit, 
                             QSpinBox, QFormLayout, QGroupBox, QMessageBox, QSizePolicy,
                             QSplitter, QFrame, QStatusBar, QComboBox)
from PyQt5.QtCore import Qt, QSize
from PyQt5.QtGui import QFont, QPalette, QColor, QIcon
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import io
import os
from matplotlib import rcParams

# Configure matplotlib for better aesthetics
rcParams['font.size'] = 9
rcParams['axes.titlesize'] = 11
rcParams['axes.labelsize'] = 10
rcParams['xtick.labelsize'] = 9
rcParams['ytick.labelsize'] = 9
rcParams['legend.fontsize'] = 9
rcParams['figure.titlesize'] = 12
rcParams['figure.dpi'] = 100
rcParams['grid.color'] = '#e0e0e0'
rcParams['grid.linestyle'] = '--'
rcParams['grid.alpha'] = 0.7

class InterpolationAnalysisTool(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Advanced Interpolation Analysis Tool")
        self.setGeometry(100, 100, 1400, 900)
        self.setMinimumSize(QSize(1200, 700))
        
        # Customize application palette
        palette = QPalette()
        palette.setColor(QPalette.Window, QColor(240, 245, 250))
        palette.setColor(QPalette.WindowText, QColor(50, 50, 50))
        palette.setColor(QPalette.Base, QColor(255, 255, 255))
        palette.setColor(QPalette.AlternateBase, QColor(245, 250, 255))
        palette.setColor(QPalette.ToolTipBase, QColor(255, 255, 255))
        palette.setColor(QPalette.ToolTipText, QColor(50, 50, 50))
        palette.setColor(QPalette.Text, QColor(30, 30, 30))
        palette.setColor(QPalette.Button, QColor(80, 130, 200))
        palette.setColor(QPalette.ButtonText, QColor(255, 255, 255))
        palette.setColor(QPalette.Highlight, QColor(100, 160, 230))
        palette.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
        self.setPalette(palette)
        
        # Initialize variables
        self.data = None
        self.predictions = {}
        self.abs_errors = {}
        self.rel_errors = {}
        self.percent_errors = {}
        self.modeling_errors = {}
        self.equal_spacing = False
        self.method_colors = {
            'Lagrange': '#e41a1c',
            'Newton Divided Diff': '#377eb8',
            'Newton Forward': '#4daf4a',
            'Newton Backward': '#984ea3'
        }
        
        # Create main widget and layout
        self.main_widget = QWidget()
        self.setCentralWidget(self.main_widget)
        self.main_layout = QVBoxLayout(self.main_widget)
        self.main_layout.setContentsMargins(15, 15, 15, 15)
        self.main_layout.setSpacing(15)
        
        # Create UI components
        self.create_header()
        self.create_controls()
        self.create_main_content()
        
        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_label = QLabel("Ready. Please load a dataset.")
        self.status_bar.addWidget(self.status_label)
    
    def create_header(self):
        """Create application header"""
        header = QFrame()
        header.setFrameShape(QFrame.StyledPanel)
        header.setStyleSheet("background-color: #2c3e50; border-radius: 8px;")
        header_layout = QHBoxLayout(header)
        
        title = QLabel("Interpolation Analysis Tool")
        title_font = QFont()
        title_font.setPointSize(18)
        title_font.setBold(True)
        title.setFont(title_font)
        title.setStyleSheet("color: white; padding: 10px;")
        
        subtitle = QLabel("Visualize and Compare Interpolation Methods")
        subtitle_font = QFont()
        subtitle_font.setPointSize(11)
        subtitle.setFont(subtitle_font)
        subtitle.setStyleSheet("color: #bdc3c7; padding: 10px;")
        
        header_layout.addWidget(title)
        header_layout.addStretch()
        header_layout.addWidget(subtitle)
        
        self.main_layout.addWidget(header)
    
    def create_controls(self):
        """Create control panel for loading data and setting parameters"""
        control_group = QGroupBox("Analysis Controls")
        control_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 1px solid #c0c0c0;
                border-radius: 8px;
                margin-top: 1.5ex;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
        """)
        control_layout = QHBoxLayout()
        control_layout.setSpacing(20)
        
        # Load data section
        data_group = QFrame()
        data_layout = QVBoxLayout(data_group)
        data_layout.setSpacing(10)
        
        self.load_btn = QPushButton("📁 Load CSV File")
        self.load_btn.setIconSize(QSize(24, 24))
        self.load_btn.setStyleSheet("""
            QPushButton {
                background-color: #3498db;
                color: white;
                border-radius: 5px;
                padding: 8px 15px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
        """)
        self.load_btn.clicked.connect(self.load_data)
        data_layout.addWidget(self.load_btn)
        
        self.dataset_info = QLabel("No dataset loaded")
        self.dataset_info.setStyleSheet("font-style: italic; color: #7f8c8d;")
        data_layout.addWidget(self.dataset_info)
        
        # Settings section
        settings_group = QFrame()
        settings_layout = QFormLayout(settings_group)
        settings_layout.setSpacing(12)
        
        self.points_spin = QSpinBox()
        self.points_spin.setRange(3, 20)
        self.points_spin.setValue(5)
        self.points_spin.setToolTip("Number of nearest points to use for interpolation")
        self.points_spin.setStyleSheet("padding: 5px;")
        
        self.method_combo = QComboBox()
        self.method_combo.addItems(["All Methods", "Lagrange", "Newton Divided Diff", "Newton Forward", "Newton Backward"])
        self.method_combo.setCurrentIndex(0)
        self.method_combo.setToolTip("Select specific methods to display")
        self.method_combo.setStyleSheet("padding: 5px;")
        
        settings_layout.addRow("Nearest Points:", self.points_spin)
        settings_layout.addRow("Display Methods:", self.method_combo)
        
        # Action buttons
        action_group = QFrame()
        action_layout = QVBoxLayout(action_group)
        action_layout.setSpacing(10)
        
        self.run_btn = QPushButton("▶ Run Analysis")
        self.run_btn.setEnabled(False)
        self.run_btn.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                color: white;
                border-radius: 5px;
                padding: 8px 15px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #219653;
            }
            QPushButton:disabled {
                background-color: #95a5a6;
            }
        """)
        self.run_btn.clicked.connect(self.run_analysis)
        
        self.save_btn = QPushButton("💾 Save Results")
        self.save_btn.setEnabled(False)
        self.save_btn.setStyleSheet("""
            QPushButton {
                background-color: #9b59b6;
                color: white;
                border-radius: 5px;
                padding: 8px 15px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #8e44ad;
            }
            QPushButton:disabled {
                background-color: #95a5a6;
            }
        """)
        self.save_btn.clicked.connect(self.save_results)
        
        action_layout.addWidget(self.run_btn)
        action_layout.addWidget(self.save_btn)
        
        # Add sections to control layout
        control_layout.addWidget(data_group)
        control_layout.addWidget(settings_group)
        control_layout.addStretch()
        control_layout.addWidget(action_group)
        
        control_group.setLayout(control_layout)
        self.main_layout.addWidget(control_group)
    
    def create_main_content(self):
        """Create main content area with splitter"""
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(10)
        splitter.setStyleSheet("""
            QSplitter::handle {
                background-color: #d0d0d0;
                border: 1px solid #a0a0a0;
                border-radius: 3px;
            }
        """)
        
        # Create plot area
        self.plot_widget = QWidget()
        plot_layout = QVBoxLayout(self.plot_widget)
        plot_layout.setContentsMargins(5, 5, 5, 5)
        
        # Create matplotlib figure and canvas
        self.figure = Figure(figsize=(10, 8), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        plot_layout.addWidget(self.canvas)
        
        # Create placeholder for plots
        self.clear_plots()
        
        # Create error summary area
        self.error_widget = QWidget()
        error_layout = QVBoxLayout(self.error_widget)
        error_layout.setContentsMargins(10, 10, 10, 10)
        
        error_title = QLabel("Error Metrics Summary")
        error_title_font = QFont()
        error_title_font.setPointSize(12)
        error_title_font.setBold(True)
        error_title.setFont(error_title_font)
        error_title.setStyleSheet("color: #2c3e50; margin-bottom: 10px;")
        error_layout.addWidget(error_title)
        
        self.error_text = QTextEdit()
        self.error_text.setReadOnly(True)
        self.error_text.setFontFamily("Consolas")
        self.error_text.setFontPointSize(10)
        self.error_text.setText("Run analysis to see error metrics summary")
        self.error_text.setStyleSheet("""
            QTextEdit {
                background-color: white;
                border: 1px solid #d0d0d0;
                border-radius: 5px;
                padding: 10px;
            }
        """)
        error_layout.addWidget(self.error_text)
        
        # Add widgets to splitter
        splitter.addWidget(self.plot_widget)
        splitter.addWidget(self.error_widget)
        splitter.setSizes([700, 300])
        
        self.main_layout.addWidget(splitter)
    
    def load_data(self):
        """Load data from CSV file"""
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Open CSV File", "", "CSV Files (*.csv);;All Files (*)", options=options
        )
        
        if file_name:
            try:
                self.data = pd.read_csv(file_name)
                # Clean and process data
                self.data.columns = self.data.columns.str.strip().str.lower()
                if 'x' not in self.data.columns or 'y' not in self.data.columns:
                    self.data.rename(columns={self.data.columns[0]: 'x', self.data.columns[1]: 'y'}, inplace=True)
                
                self.data = self.data.groupby('x', as_index=False)['y'].mean()
                self.data = self.data.sort_values('x').reset_index(drop=True)
                
                # Update UI
                file_base = os.path.basename(file_name)
                points_count = len(self.data)
                self.dataset_info.setText(f"Loaded: {file_base} | Points: {points_count}")
                self.run_btn.setEnabled(True)
                self.status_label.setText(f"Dataset loaded successfully with {points_count} points")
                
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load file:\n{str(e)}")
                self.status_label.setText("Error loading file")
    
    def run_analysis(self):
        """Perform interpolation analysis"""
        if self.data is None:
            self.status_label.setText("No dataset loaded")
            return
        
        # Disable buttons during processing
        self.run_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.status_label.setText("Processing data...")
        QApplication.processEvents()  # Update UI
        
        n_points = self.points_spin.value()
        x = self.data['x'].values
        y = self.data['y'].values
        n = len(x)
        
        # Detect spacing type
        h = np.diff(x)
        self.equal_spacing = np.allclose(h, h[0], atol=1e-5)
        
        # Initialize methods
        methods = ['Lagrange', 'Newton Divided Diff']
        if self.equal_spacing:
            methods.extend(['Newton Forward', 'Newton Backward'])
        
        # Reset results
        self.predictions = {method: np.full(n, np.nan) for method in methods}
        self.abs_errors = {method: np.full(n, np.nan) for method in methods}
        self.rel_errors = {method: np.full(n, np.nan) for method in methods}
        self.percent_errors = {method: np.full(n, np.nan) for method in methods}
        self.modeling_errors = {}
        
        # Get nearest points function
        def get_nearest_points(i, x, n_points=5):
            distances = np.abs(x - x[i]).astype(float)
            distances[i] = np.inf
            indices = np.argsort(distances)[:n_points]
            return np.sort(indices)
        
        # Perform interpolation
        for i in range(n):
            window_indices = get_nearest_points(i, x, n_points)
            x_window = x[window_indices]
            y_window = y[window_indices]
            
            for method in methods:
                try:
                    if method == 'Lagrange':
                        poly = lagrange(x_window, y_window)
                        self.predictions[method][i] = poly(x[i])
                    elif method == 'Newton Divided Diff':
                        self.predictions[method][i] = self.newton_divided_difference(x_window, y_window, x[i])
                    elif method == 'Newton Forward' and self.equal_spacing:
                        sorted_idx = np.argsort(x_window)
                        self.predictions[method][i] = self.newton_forward(x_window[sorted_idx], y_window[sorted_idx], x[i])
                    elif method == 'Newton Backward' and self.equal_spacing:
                        sorted_idx = np.argsort(x_window)
                        self.predictions[method][i] = self.newton_backward(x_window[sorted_idx], y_window[sorted_idx], x[i])
                except Exception as e:
                    # Silently skip errors for now
                    continue
        
        # Calculate errors
        for method in methods:
            valid_mask = ~np.isnan(self.predictions[method])
            self.abs_errors[method][valid_mask] = np.abs(y[valid_mask] - self.predictions[method][valid_mask])
            self.rel_errors[method][valid_mask] = self.abs_errors[method][valid_mask] / np.abs(y[valid_mask])
            self.percent_errors[method][valid_mask] = self.rel_errors[method][valid_mask] * 100
            self.modeling_errors[method] = np.nanmean(self.abs_errors[method])
        
        # Update UI
        self.plot_results()
        self.update_error_summary()
        self.save_btn.setEnabled(True)
        self.run_btn.setEnabled(True)
        
        spacing_msg = "equal spacing" if self.equal_spacing else "unequal spacing"
        self.status_label.setText(f"Analysis complete. {spacing_msg}. Points: {n}")
    
    def newton_divided_difference(self, x_points, y_points, x_target):
        """Newton divided difference interpolation"""
        n_points = len(x_points)
        diff_table = np.zeros((n_points, n_points))
        diff_table[:,0] = y_points
        
        for j in range(1, n_points):
            for i in range(n_points - j):
                diff_table[i,j] = (diff_table[i+1,j-1] - diff_table[i,j-1]) / (x_points[i+j] - x_points[i])
        
        result = diff_table[0,0]
        term = 1
        for j in range(1, n_points):
            term *= (x_target - x_points[j-1])
            result += term * diff_table[0,j]
        return result
    
    def newton_forward(self, x_points, y_points, x_target):
        """Newton forward interpolation for equal spacing"""
        n_points = len(x_points)
        h = x_points[1] - x_points[0]
        u = (x_target - x_points[0]) / h
        
        diff_table = np.zeros((n_points, n_points))
        diff_table[:,0] = y_points
        
        for j in range(1, n_points):
            for i in range(n_points - j):
                diff_table[i,j] = diff_table[i+1,j-1] - diff_table[i,j-1]
        
        result = 0
        term = 1
        for j in range(n_points):
            result += term * diff_table[0,j]
            term *= (u - j) / (j + 1)
        return result
    
    def newton_backward(self, x_points, y_points, x_target):
        """Newton backward interpolation for equal spacing"""
        n_points = len(x_points)
        h = x_points[1] - x_points[0]
        u = (x_target - x_points[-1]) / h
        
        diff_table = np.zeros((n_points, n_points))
        diff_table[:,0] = y_points
        
        for j in range(1, n_points):
            for i in range(n_points-1, j-1, -1):
                diff_table[i,j] = diff_table[i,j-1] - diff_table[i-1,j-1]
        
        result = 0
        term = 1
        for j in range(n_points):
            result += term * diff_table[-1,j]
            term *= (u + j) / (j + 1)
        return result
    
    def plot_results(self):
        """Plot the analysis results with 2x2 grid layout"""
        self.figure.clear()
        
        if not self.predictions:
            return
        
        x = self.data['x'].values
        y = self.data['y'].values
        
        # Create 2x2 grid of subplots
        ax1 = self.figure.add_subplot(221)
        ax2 = self.figure.add_subplot(222)
        ax3 = self.figure.add_subplot(223)
        ax4 = self.figure.add_subplot(224)
        
        # Get selected methods
        selected_method = self.method_combo.currentText()
        methods_to_plot = list(self.predictions.keys()) if selected_method == "All Methods" else [selected_method]
        
        # Plot 1: Original Data vs Predictions
        ax1.plot(x, y, 'ko-', linewidth=1.5, markersize=4, label='Original Data')
        for method in methods_to_plot:
            if method in self.predictions:
                color = self.method_colors.get(method, '#000000')
                ax1.plot(x, self.predictions[method], '--', linewidth=1.8, 
                         alpha=0.9, label=method, color=color)
        ax1.set_title('Original Data vs Interpolation Predictions', fontweight='bold')
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.legend(loc='best', framealpha=0.9)
        ax1.grid(True, linestyle='--', alpha=0.7)
        
        # Plot 2: Absolute Errors
        for method in methods_to_plot:
            if method in self.abs_errors:
                valid_mask = ~np.isnan(self.abs_errors[method])
                if np.any(valid_mask):
                    color = self.method_colors.get(method, '#000000')
                    ax2.plot(x[valid_mask], self.abs_errors[method][valid_mask], 
                             'o-', linewidth=1.2, markersize=3, label=method, color=color)
        ax2.set_title('Absolute Errors', fontweight='bold')
        ax2.set_xlabel('X')
        ax2.set_ylabel('Absolute Error')
        ax2.set_yscale('log')
        ax2.legend(loc='best')
        ax2.grid(True, linestyle='--', alpha=0.7)
        
        # Plot 3: Relative Errors
        for method in methods_to_plot:
            if method in self.rel_errors:
                valid_mask = ~np.isnan(self.rel_errors[method])
                if np.any(valid_mask):
                    color = self.method_colors.get(method, '#000000')
                    ax3.plot(x[valid_mask], self.rel_errors[method][valid_mask], 
                             'o-', linewidth=1.2, markersize=3, label=method, color=color)
        ax3.set_title('Relative Errors', fontweight='bold')
        ax3.set_xlabel('X')
        ax3.set_ylabel('Relative Error')
        ax3.set_yscale('log')
        ax3.legend(loc='best')
        ax3.grid(True, linestyle='--', alpha=0.7)
        
        # Plot 4: Percent Relative Errors
        for method in methods_to_plot:
            if method in self.percent_errors:
                valid_mask = ~np.isnan(self.percent_errors[method])
                if np.any(valid_mask):
                    color = self.method_colors.get(method, '#000000')
                    ax4.plot(x[valid_mask], self.percent_errors[method][valid_mask], 
                             'o-', linewidth=1.2, markersize=3, label=method, color=color)
        ax4.set_title('Percent Relative Errors', fontweight='bold')
        ax4.set_xlabel('X')
        ax4.set_ylabel('Percent Relative Error (%)')
        ax4.set_yscale('log')
        ax4.legend(loc='best')
        ax4.grid(True, linestyle='--', alpha=0.7)
        
        # Add overall title
        self.figure.suptitle('Interpolation Analysis Results', fontsize=14, fontweight='bold')
        
        # Adjust layout
        self.figure.tight_layout(rect=[0, 0, 1, 0.96])
        self.canvas.draw()
    
    def update_error_summary(self):
        """Update the error summary tab"""
        if not self.modeling_errors:
            return
        
        # Create a string buffer to capture the summary
        output = io.StringIO()
        
        # Print dataset info
        print(f"{'Dataset Information':^60}", file=output)
        print("=" * 60, file=output)
        print(f"{'Points count:':<25}{len(self.data):>35}", file=output)
        spacing = "Equal" if self.equal_spacing else "Unequal"
        print(f"{'Spacing type:':<25}{spacing:>35}", file=output)
        print(f"{'Nearest points:':<25}{self.points_spin.value():>35}", file=output)
        print("\n", file=output)
        
        # Print error metrics
        print(f"{'Error Metrics Summary':^60}", file=output)
        print("=" * 60, file=output)
        print(f"{'Method':<20} | {'MAE':<10} | {'Max AE':<10} | {'Mean RE (%)':<12} | {'Max RE (%)':<12}", file=output)
        print("-" * 60, file=output)
        for method in self.predictions.keys():
            mae = np.nanmean(self.abs_errors[method])
            max_ae = np.nanmax(self.abs_errors[method])
            mean_re = np.nanmean(self.percent_errors[method])
            max_re = np.nanmax(self.percent_errors[method])
            print(f"{method:<20} | {mae:<10.6f} | {max_ae:<10.6f} | {mean_re:<12.6f} | {max_re:<12.6f}", file=output)
        
        # Print modeling errors
        print("\n" + f"{'Modeling Errors (Mean Absolute Error)':^60}", file=output)
        print("=" * 60, file=output)
        for method, error in self.modeling_errors.items():
            print(f"{method:<25} {error:.6e}", file=output)
        
        # Print theoretical rounding error
        rounding_error = 1e-15
        print(f"\n{'Theoretical Rounding Error:':<30} {rounding_error:.2e}", file=output)
        
        # Set the text in the QTextEdit
        self.error_text.setText(output.getvalue())
    
    def save_results(self):
        """Save analysis results to files"""
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Results", "", "PNG Files (*.png);;Text Files (*.txt)", options=options
        )
        
        if file_path:
            try:
                # Save plot
                plot_path = file_path
                if not plot_path.endswith('.png'):
                    plot_path += '.png'
                self.figure.savefig(plot_path, dpi=150, bbox_inches='tight')
                
                # Save error summary
                txt_path = plot_path.replace('.png', '_summary.txt')
                if txt_path == plot_path:
                    txt_path = plot_path.replace('.png', '.txt')
                
                with open(txt_path, 'w') as f:
                    f.write(self.error_text.toPlainText())
                
                self.status_label.setText(f"Results saved: {os.path.basename(plot_path)} and {os.path.basename(txt_path)}")
                
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save results:\n{str(e)}")
                self.status_label.setText("Error saving results")
    
    def clear_plots(self):
        """Clear and initialize plots with a placeholder"""
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.text(0.5, 0.5, "Run analysis to display results", 
                horizontalalignment='center', verticalalignment='center',
                transform=ax.transAxes, fontsize=14, color='#7f8c8d')
        ax.text(0.5, 0.4, "Load a CSV file and click 'Run Analysis'", 
                horizontalalignment='center', verticalalignment='center',
                transform=ax.transAxes, fontsize=12, color='#95a5a6')
        ax.axis('off')
        self.canvas.draw()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle('Fusion')  # Use Fusion style for modern look
    
    # Set application font
    font = QFont()
    font.setFamily("Segoe UI")
    font.setPointSize(10)
    app.setFont(font)
    
    window = InterpolationAnalysisTool()
    window.show()
    sys.exit(app.exec_())