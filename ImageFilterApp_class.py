import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
from PIL import Image, ImageTk
from ImageProcessor_class import ImageProcessor
import os

class ImageFilterApp:
    """Main application class for image processing GUI"""

    def __init__(self, root):
        self.root = root
        self.root.title("Image Processing Tool")
        self.root.geometry("1200x700")
        # Base background color (will be overridden by palette in setup_ui)
        self.root.configure(bg="#020617")

        # Create the processor
        self.processor = ImageProcessor()

        # Initialize variables
        self.original_image = None
        self.current_image = None
        self.processed_image = None
        self.filter_history = []

        # Filter parameter controls (for a more professional, configurable UI)
        self.kernel_size = tk.IntVar(value=5)
        self.noise_intensity = tk.DoubleVar(value=0.05)
        self.gaussian_sigma = tk.DoubleVar(value=25.0)
        self.morph_iterations = tk.IntVar(value=1)
        self.binary_threshold = tk.IntVar(value=127)
        self.fast_mode = tk.BooleanVar(value=True)  # Fast mode for remove_noise

        self.setup_ui()

    def setup_ui(self):
        """Set up the user interface"""
        # Color palette (futuristic blue / cyber style)
        primary_color = "#38BDF8"   # bright cyan for primary actions
        primary_light = "#0EA5E9"   # cyan on hover/active
        bg_color = "#020617"        # near-black blue background
        panel_bg = "#020617"        # panels blend with background
        canvas_bg = "#020617"       # dark canvas to highlight images
        text_main = "#E5E7EB"       # light gray text on dark bg
        text_muted = "#9CA3AF"      # muted gray text

        style = ttk.Style()
        # Use a modern-looking theme if available
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        # General style configuration
        style.configure(
            "TFrame",
            background=bg_color,
        )
        style.configure(
            "Card.TFrame",
            background=panel_bg,
            relief="flat",
        )
        style.configure(
            "TLabel",
            font=("Segoe UI", 11),
            background=bg_color,
            foreground=text_main,
        )
        style.configure(
            "Muted.TLabel",
            font=("Segoe UI", 9),
            background=bg_color,
            foreground=text_muted,
        )
        style.configure(
            "Header.TLabel",
            font=("Segoe UI", 16, "bold"),
            background=bg_color,
            foreground=primary_color,
        )

        # Base button style
        style.configure(
            "TButton",
            font=("Segoe UI", 10),
            padding=6,
            background=primary_color,
            foreground="#FFFFFF",
        )
        style.map(
            "TButton",
            background=[("active", primary_light)],
        )

        # Specific button styles
        style.configure(
            "Primary.TButton",  # e.g., Browse
            background=primary_color,
            foreground="#FFFFFF",
        )
        style.map(
            "Primary.TButton",
            background=[("active", primary_light)],
        )

        style.configure(
            "Success.TButton",  # Save
            background="#28A745",
            foreground="#FFFFFF",
        )
        style.map(
            "Success.TButton",
            background=[("active", "#218838")],
        )

        style.configure(
            "Secondary.TButton",  # Reset / Undo
            background="#6C757D",
            foreground="#FFFFFF",
        )
        style.map(
            "Secondary.TButton",
            background=[("active", "#5A6268")],
        )
        style.configure(
            "TLabelframe",
            background=bg_color,
            foreground=text_main,
        )
        style.configure(
            "TLabelframe.Label",
            background=bg_color,
            foreground=text_muted,
            font=("Segoe UI", 10, "bold"),
        )

        # Main frame
        main_frame = ttk.Frame(self.root, style="TFrame")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Header
        header_frame = ttk.Frame(main_frame, style="TFrame")
        header_frame.pack(side=tk.TOP, fill=tk.X, pady=(0, 10))

        title_label = ttk.Label(header_frame, text="Image Processing Tool", style="Header.TLabel")
        title_label.pack(side=tk.TOP, anchor="w")

        subtitle_label = ttk.Label(
            header_frame,
            text="Load an image, apply filters, and compare original vs processed output.",
            style="Muted.TLabel",
        )
        subtitle_label.pack(side=tk.TOP, anchor="w", pady=(2, 0))

        # Thin separator line
        separator = ttk.Separator(main_frame, orient=tk.HORIZONTAL)
        separator.pack(fill=tk.X, pady=(0, 10))

        # Left frame for controls
        self.left_frame = ttk.Frame(main_frame, width=230, style="Card.TFrame")
        self.left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10), pady=5)

        # Right frame for images (original and processed side-by-side)
        self.right_frame = ttk.Frame(main_frame, style="TFrame")
        self.right_frame.pack(
            side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(0, 0), pady=5
        )

        # Original image on the left
        self.original_frame = ttk.LabelFrame(self.right_frame, text="Original Image")
        self.original_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5), pady=0)

        self.original_canvas = tk.Canvas(
            self.original_frame, bg=canvas_bg, highlightthickness=0, bd=0
        )
        self.original_canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Processed image on the right
        self.processed_frame = ttk.LabelFrame(self.right_frame, text="Processed Image")
        self.processed_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0), pady=0)

        self.processed_canvas = tk.Canvas(
            self.processed_frame, bg=canvas_bg, highlightthickness=0, bd=0
        )
        self.processed_canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # --- Control section (top of left panel) ---
        controls_frame = ttk.LabelFrame(self.left_frame, text="Image Controls")
        controls_frame.pack(fill=tk.X, pady=(0, 10))

        browse_btn = ttk.Button(
            controls_frame,
            text="Browse Image",
            command=self.browse_image,
            style="Primary.TButton",
        )
        browse_btn.pack(fill=tk.X, pady=(5, 3), padx=5)

        save_btn = ttk.Button(
            controls_frame,
            text="Save Processed Image",
            command=self.save_image,
            style="Success.TButton",
        )
        save_btn.pack(fill=tk.X, pady=3, padx=5)

        reset_btn = ttk.Button(
            controls_frame,
            text="Reset to Original",
            command=self.reset_image,
            style="Secondary.TButton",
        )
        reset_btn.pack(fill=tk.X, pady=3, padx=5)

        undo_btn = ttk.Button(
            controls_frame,
            text="Undo Last Filter",
            command=self.undo_filter,
            style="Secondary.TButton",
        )
        undo_btn.pack(fill=tk.X, pady=(3, 8), padx=5)

        # --- Filter parameter settings ---
        settings_frame = ttk.LabelFrame(self.left_frame, text="Filter Settings")
        settings_frame.pack(fill=tk.X, pady=(0, 10))

        # Layout for settings
        for col in range(2):
            settings_frame.columnconfigure(col, weight=1)

        ttk.Label(settings_frame, text="Kernel size", style="Muted.TLabel").grid(
            row=0, column=0, sticky="w", padx=5, pady=(5, 2)
        )
        kernel_spin = tk.Spinbox(
            settings_frame,
            from_=3,
            to=15,
            increment=2,
            textvariable=self.kernel_size,
            width=5,
        )
        kernel_spin.grid(row=0, column=1, sticky="e", padx=5, pady=(5, 2))

        ttk.Label(settings_frame, text="Noise intensity", style="Muted.TLabel").grid(
            row=1, column=0, sticky="w", padx=5, pady=2
        )
        intensity_spin = tk.Spinbox(
            settings_frame,
            from_=0.0,
            to=0.5,
            increment=0.01,
            textvariable=self.noise_intensity,
            width=5,
        )
        intensity_spin.grid(row=1, column=1, sticky="e", padx=5, pady=2)

        ttk.Label(settings_frame, text="Gaussian σ", style="Muted.TLabel").grid(
            row=2, column=0, sticky="w", padx=5, pady=2
        )
        sigma_spin = tk.Spinbox(
            settings_frame,
            from_=1.0,
            to=50.0,
            increment=1.0,
            textvariable=self.gaussian_sigma,
            width=5,
        )
        sigma_spin.grid(row=2, column=1, sticky="e", padx=5, pady=2)

        ttk.Label(settings_frame, text="Morph iters", style="Muted.TLabel").grid(
            row=3, column=0, sticky="w", padx=5, pady=2
        )
        iters_spin = tk.Spinbox(
            settings_frame,
            from_=1,
            to=5,
            increment=1,
            textvariable=self.morph_iterations,
            width=5,
        )
        iters_spin.grid(row=3, column=1, sticky="e", padx=5, pady=2)

        ttk.Label(settings_frame, text="Binary thresh", style="Muted.TLabel").grid(
            row=4, column=0, sticky="w", padx=5, pady=2
        )
        thresh_spin = tk.Spinbox(
            settings_frame,
            from_=0,
            to=255,
            increment=5,
            textvariable=self.binary_threshold,
            width=5,
        )
        thresh_spin.grid(row=4, column=1, sticky="e", padx=5, pady=2)
        
        # Fast mode checkbox for remove_noise
        fast_check = ttk.Checkbutton(
            settings_frame,
            text="Fast Mode (Remove Noise)",
            variable=self.fast_mode,
        )
        fast_check.grid(row=5, column=0, columnspan=2, sticky="w", padx=5, pady=(2, 5))

        # --- Filter section (scrollable) ---
        filters_group = ttk.LabelFrame(self.left_frame, text="Filters")
        filters_group.pack(fill=tk.BOTH, expand=True)

        # Canvas + scrollbar to allow scrolling when there are many filters
        filter_canvas = tk.Canvas(
            filters_group,
            borderwidth=0,
            highlightthickness=0,
            bg=panel_bg,
        )
        scrollbar = ttk.Scrollbar(filters_group, orient="vertical", command=filter_canvas.yview)
        self.filters_inner = ttk.Frame(filter_canvas, style="Card.TFrame")

        self.filters_inner.bind(
            "<Configure>",
            lambda e: filter_canvas.configure(
                scrollregion=filter_canvas.bbox("all")
            ),
        )

        filter_canvas.create_window((0, 0), window=self.filters_inner, anchor="nw")
        filter_canvas.configure(yscrollcommand=scrollbar.set)

        filter_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Filter buttons (label, callable(image) -> image) using current settings
        filters = [
            # Noise & smoothing
            (
                "Add Noise",
                lambda img: self.processor.add_noise(
                    img, intensity=float(self.noise_intensity.get())
                ),
            ),
            ("Remove Noise", lambda img: self.processor.remove_noise(img)),
            (
                "Mean Filter",
                lambda img: self.processor.mean_filter(
                    img, ksize=int(self.kernel_size.get())
                ),
            ),
            (
                "Median Filter",
                lambda img: self.processor.median_filter(
                    img, ksize=int(self.kernel_size.get())
                ),
            ),
            (
                "Gaussian Filter",
                lambda img: self.processor.gaussian_filter(
                    img, ksize=int(self.kernel_size.get())
                ),
            ),
            (
                "Gaussian Noise",
                lambda img: self.processor.gaussian_noise(
                    img,
                    mean=0.0,
                    sigma=float(self.gaussian_sigma.get()),
                ),
            ),
            # Morphology
            (
                "Erosion",
                lambda img: self.processor.erosion(
                    img,
                    ksize=int(self.kernel_size.get()),
                    iterations=int(self.morph_iterations.get()),
                    thresh=int(self.binary_threshold.get()),
                ),
            ),
            (
                "Dilation",
                lambda img: self.processor.dilation(
                    img,
                    ksize=int(self.kernel_size.get()),
                    iterations=int(self.morph_iterations.get()),
                    thresh=int(self.binary_threshold.get()),
                ),
            ),
            (
                "Opening",
                lambda img: self.processor.opening(
                    img,
                    ksize=int(self.kernel_size.get()),
                    thresh=int(self.binary_threshold.get()),
                ),
            ),
            (
                "Closing",
                lambda img: self.processor.closing(
                    img,
                    ksize=int(self.kernel_size.get()),
                    thresh=int(self.binary_threshold.get()),
                ),
            ),
            (
                "Boundary Extraction",
                lambda img: self.processor.boundary_extraction(
                    img,
                    ksize=int(self.kernel_size.get()),
                    thresh=int(self.binary_threshold.get()),
                ),
            ),
            (
                "Region Filling",
                lambda img: self.processor.region_filling(
                    img,
                    ksize=int(self.kernel_size.get()),
                    thresh=int(self.binary_threshold.get()),
                ),
            ),
        ]

        for text, func in filters:
            # Dedicated style for each filter button (high contrast on dark background)
            style_name = f"{text.replace(' ', '')}.TButton"
            style.configure(
                style_name,
                background=panel_bg,
                foreground=primary_color,
                borderwidth=1,
                focusthickness=1,
            )
            style.map(
                style_name,
                background=[("active", primary_light)],
                foreground=[("active", "#FFFFFF")],
            )

            btn = ttk.Button(
                self.filters_inner,
                text=text,
                command=lambda f=func, name=text: self.apply_filter(f, name),
                style=style_name,
            )
            btn.pack(fill=tk.X, pady=2, padx=5)

        # Status bar at the bottom
        self.status_var = tk.StringVar(value="Ready")
        status_bar = ttk.Label(
            self.root,
            textvariable=self.status_var,
            anchor="w",
            relief=tk.SUNKEN,
            padding=(8, 3),
            background=panel_bg,
            foreground=text_muted,
        )
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def browse_image(self):
        """Open a file dialog to browse for an image"""
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff")]
        )

        if file_path:
            try:
                # Read the image with OpenCV
                self.original_image = cv2.imread(file_path)
                if self.original_image is None:
                    messagebox.showerror("Error", "Failed to load the image!")
                    return

                # Convert BGR to RGB for display
                rgb_image = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB)
                self.current_image = self.original_image.copy()
                self.processed_image = None
                self.filter_history = []

                # Display the image
                self.display_image(rgb_image, self.original_canvas)
                self.processed_canvas.delete("all")  # Clear processed image canvas

                # Update status
                file_name = os.path.basename(file_path)
                self.status_var.set(f"Loaded image: {file_name}")

            except Exception as e:
                messagebox.showerror("Error", f"An error occurred: {str(e)}")

    def display_image(self, image, canvas):
        """Display an image on a canvas"""
        canvas.delete("all")  # Clear canvas

        # Convert to PIL Image
        pil_image = Image.fromarray(image.astype("uint8"))

        # Resize to fit canvas while maintaining aspect ratio
        canvas_width = canvas.winfo_width()
        canvas_height = canvas.winfo_height()

        # Default size if canvas size is not yet determined
        if canvas_width <= 1 or canvas_height <= 1:
            canvas_width = 500
            canvas_height = 300

        # Calculate new dimensions
        img_width, img_height = pil_image.size
        ratio = min(canvas_width / img_width, canvas_height / img_height)
        new_width = int(img_width * ratio)
        new_height = int(img_height * ratio)

        # Resize image
        resized_image = pil_image.resize((new_width, new_height), Image.LANCZOS)

        # Convert to PhotoImage
        photo = ImageTk.PhotoImage(resized_image)

        # Keep a reference to prevent garbage collection
        canvas.image = photo

        # Add image to canvas
        canvas.create_image(
            canvas_width // 2, canvas_height // 2, image=photo, anchor=tk.CENTER
        )

    def apply_filter(self, filter_func, filter_name="Filter"):
        """Apply a filter to the current image"""
        if self.current_image is None:
            messagebox.showinfo("Info", "Please load an image first.")
            return

        try:
            # Save current image in history
            self.filter_history.append(self.current_image.copy())

            # Apply filter
            self.current_image = filter_func(self.current_image)

            # Convert BGR to RGB for display
            rgb_image = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)

            # Display processed image
            self.display_image(rgb_image, self.processed_canvas)

            # Update status
            self.status_var.set(f"Applied: {filter_name}")

        except Exception as e:
            messagebox.showerror(
                "Error", f"An error occurred applying the filter: {str(e)}"
            )

    def undo_filter(self):
        """Undo the last applied filter"""
        if not self.filter_history:
            messagebox.showinfo("Info", "No filters to undo.")
            return

        self.current_image = self.filter_history.pop()
        rgb_image = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)
        self.display_image(rgb_image, self.processed_canvas)

        # Update status
        self.status_var.set("Undid last filter")

    def reset_image(self):
        """Reset to the original image"""
        if self.original_image is None:
            messagebox.showinfo("Info", "No image loaded.")
            return

        self.current_image = self.original_image.copy()
        self.filter_history = []

        # Clear processed image
        self.processed_canvas.delete("all")

        # Update status
        self.status_var.set("Reset to original image")

    def save_image(self):
        """Save the processed image"""
        if self.current_image is None:
            messagebox.showinfo("Info", "No image to save.")
            return

        file_path = filedialog.asksaveasfilename(
            defaultextension=".jpg",
            filetypes=[
                ("JPEG files", "*.jpg"),
                ("PNG files", "*.png"),
                ("All files", "*.*"),
            ],
        )

        if file_path:
            try:
                cv2.imwrite(file_path, self.current_image)
                messagebox.showinfo("Success", "Image saved successfully!")
                self.status_var.set(f"Saved image to: {os.path.basename(file_path)}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save image: {str(e)}")