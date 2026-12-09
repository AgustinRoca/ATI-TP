import math
import os
from collections import namedtuple
from functools import wraps

import matplotlib.pyplot as plt

from src.utils.mask_utils import *
from src.utils.noise_utils import *
from src.utils.filter_utils import *
from src.utils.threshold_utils import *
from src.utils.borders_utils import *
from src.utils.sift_utils import *
from src.interface.image_window import ImageWindow
from tkinter import *
from src.utils.image_utils import *
from numpy import copy
from tkinter import filedialog, messagebox
from src.utils.random_generator import (GaussianGenerator,
                                        RayleighGenerator,
                                        ExponentialGenerator)
import numpy as np
# Imported after `from tkinter import *`, which brings tkinter's own Image class.
from PIL import Image

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.pgm', '.ppm')

# Numeric field of a parameter dialog (see ask_values). `kind` is int or float. The optional
# bounds are inclusive, or exclusive if `exclusive` is set.
Field = namedtuple('Field', ['label', 'kind', 'default', 'minimum', 'maximum', 'exclusive'],
                   defaults=[None, None, None, False])


def requires_image(method):
    """Shows a message instead of running `method` when there is no image open."""
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        if len(self.windows) == 0:
            self.show_message("No Image, please load one")
            return None
        return method(self, *args, **kwargs)
    return wrapper


def _parse_field(field, text):
    """Returns the value typed in `field`, or raises ValueError with a message for the user."""
    # Error messages name the field after its label: "Enter mask side:" -> "Mask side".
    name = field.label.rstrip(': ')
    if name.startswith('Enter '):
        name = name[len('Enter '):]
    name = name[:1].upper() + name[1:]

    try:
        value = field.kind(text)
    except ValueError:
        value = None
    if value is None or (field.kind is float and not math.isfinite(value)):
        raise ValueError(f"{name} must be {'an integer' if field.kind is int else 'a number'}.")

    low, high = field.minimum, field.maximum
    if field.exclusive:
        out_of_range = (low is not None and value <= low) or (high is not None and value >= high)
    else:
        out_of_range = (low is not None and value < low) or (high is not None and value > high)
    if out_of_range:
        if low is not None and high is not None:
            bounds = f"between {low} and {high}" + (" (exclusive)" if field.exclusive else "")
        elif low is not None:
            bounds = f"{'greater than' if field.exclusive else 'at least'} {low}"
        else:
            bounds = f"{'less than' if field.exclusive else 'at most'} {high}"
        raise ValueError(f"{name} must be {bounds}.")
    return value


def _read_fields(window, fields, entries, validate=None):
    """Reads every entry; on a bad value shows an error and returns None."""
    values = []
    for field, entry in zip(fields, entries):
        try:
            values.append(_parse_field(field, entry.get()))
        except ValueError as error:
            messagebox.showerror(title="Error", message=str(error), parent=window)
            entry.focus_set()
            return None
    error = validate(values) if validate is not None else None
    if error is not None:
        messagebox.showerror(title="Error", message=error, parent=window)
        return None
    return values


def _add_dialog_buttons(window, frame, row, text, command):
    """Adds the confirm button and Cancel. Return confirms; Escape or closing the window cancels."""
    buttons = Frame(frame)
    buttons.grid(row=row, column=0, columnspan=2)
    Button(buttons, text=text, command=command, padx=20).pack(side=LEFT)
    Button(buttons, text="Cancel", command=window.destroy, padx=20).pack(side=LEFT)
    window.bind('<Return>', lambda event: command())
    window.bind('<Escape>', lambda event: window.destroy())
    window.protocol("WM_DELETE_WINDOW", window.destroy)


def ask_values(fields, message=None, validate=None):
    """
    Asks for the numeric `fields` (list of Field). They are all read when Enter is pressed; a bad
    value shows an error and keeps the dialog open. `validate`, if given, gets the list of values
    and returns an error message, or None if they are fine.
    Returns the list of values, or None if the dialog is cancelled or closed.
    """
    window = Toplevel()
    frame = Frame(window)
    frame.pack()

    row = 0
    if message is not None:
        Label(frame, text=message).grid(row=row, column=0, columnspan=2)
        row += 1

    entries = []
    for field in fields:
        Label(frame, text=field.label).grid(row=row, column=0, sticky=W)
        entry = Entry(frame, width=10)
        if field.default is not None:
            entry.insert(0, str(field.default))
        entry.grid(row=row, column=1)
        entries.append(entry)
        row += 1
    entries[0].focus_set()

    result = []

    def enter():
        values = _read_fields(window, fields, entries, validate)
        if values is not None:
            result.append(values)
            window.destroy()

    _add_dialog_buttons(window, frame, row, "Enter", enter)
    window.wait_window()
    return result[0] if result else None


def ask_value(field, message=None, validate=None):
    """ask_values for a single field: returns its value, or None if cancelled."""
    values = ask_values([field], message, validate)
    return None if values is None else values[0]


def ask_options(menus):
    """
    Shows one dropdown per (label, options) pair in `menus`; a label may be None.
    Returns the option chosen in each dropdown, or None if the dialog is cancelled or closed.
    """
    window = Toplevel()
    frame = Frame(window)
    frame.pack()

    row = 0
    variables = []
    for label, options in menus:
        if label is not None:
            Label(frame, text=label).grid(row=row, column=0, columnspan=2)
            row += 1
        variable = StringVar(window, options[0])
        OptionMenu(frame, variable, *options).grid(row=row, column=0, columnspan=2)
        variables.append(variable)
        row += 1

    result = []

    def select():
        result.append([variable.get() for variable in variables])
        window.destroy()

    _add_dialog_buttons(window, frame, row, "Select", select)
    window.wait_window()
    return result[0] if result else None


class MainWindow:

    def __init__(self):
        self.root = Tk()
        self.root.title("ATI")

        # Menu
        self.menubar = Menu(self.root)
        # Format of option list:
        #   (Label, function on click)
        #   None = separator
        image_menu_options = [('Load', self.open_file_window),
                              ('Save', self.save_image_window),
                              None,
                              ('Create Circle Image', self.create_circle),
                              ('Create Square Image', self.create_square),
                              ('Open Test Image', self.open_test),
                              None,
                              ('Exit', self.ask_quit)]
        edit_menu_options = [('Select', self.select),
                             None,
                             ('Get Pixel', self.get_pixel_value),
                             ('Modify Pixel', self.modify_pixel),
                             None,
                             ('Add', self.sum_images),
                             ('Subtract', self.subtract_images),
                             ('Multiply', self.multiply_images),
                             None,
                             ('Negative', self.image_negative),
                             ("Thresholding", self.image_thresholding),
                             ('Power function', self.power_gamma),
                             ('Equalize', self.equalize)]
        advanced_menu_options = [('Show histogram', self.show_hist),
                                 ('Show HSV histogram', self.show_hsv_hist)]
        noise_menu_options = [('Show Generator Histograms', self.show_gen_hist),
                              None,
                              ("Add Gaussian Noise", self.add_gaussian_noise),
                              ("Add Rayleigh Noise", self.add_rayleigh_noise),
                              ("Add Exponential Noise", self.add_exponential_noise),
                              ("Add Salt and Pepper Noise", self.add_salt_peppper_noise)]

        filter_menu_options = [('Mean filter', self.mean_filter),
                               ('Median filter', self.median_filter),
                               ('Gaussian mean filter', self.gaussian_filter),
                               ('Weighted median filter', self.weighted_median_filter),
                               ('Border filter', self.border_filter),
                               None,
                               ('Isotropic difussion', self.isotropic_difussion),
                               ('Anisotropic difussion', self.anisotropic_difussion),
                               ('Bilateral filter', self.bilateral)]

        border_detectors_menu_options = [('Prewitt', self.prewitt_detector),
                                         ('Sobel', self.sobel_detector),
                                         ('Directional', self.directional_detector),
                                         ('Laplacian', self.laplacian_detector),
                                         ('Laplacian with threshold', self.laplacian_detector_with_threshold),
                                         ('LoG', self.laplacian_o_gauss_detector),
                                         None,
                                         ('Prewitt (vertical)', self.prewitt_vertical_filter),
                                         ('Prewitt (horizontal)', self.prewitt_horizontal_filter),
                                         None,
                                         ('Sobel (vertical)', self.sobel_vertical_filter),
                                         ('Sobel (horizontal)', self.sobel_horizontal_filter),
                                         None,
                                         ('Canny', self.canny_border),
                                         ('S.U.S.A.N.', self.susan_border),
                                         ('Hough Transformation', self.hough_transformation),
                                         ('Active Contours', self.active_contours),
                                         ('Active Contours video', self.active_contours_video),
                                         None,
                                         ('Harris', self.harris_corners)]

        threshold_menu_option = [('Global', self.global_thresholding),
                                 ("Otsu", self.otsu_thresholding)]

        object_detectors_options = [('S.I.F.T Key Points', self.key_points),
                                    ('S.I.F.T', self.sift),
                                    ('S.I.F.T Video', self.sift_video)]

        menu_options = {'Image': image_menu_options,
                        'Edit': edit_menu_options,
                        'Advanced': advanced_menu_options,
                        "Noise": noise_menu_options,
                        "Filter": filter_menu_options,
                        "Border Detector": border_detectors_menu_options,
                        'Object Detector': object_detectors_options,
                        'Threshold': threshold_menu_option}

        for option in menu_options.keys():
            self._add_to_menu(option, menu_options[option])

        self.frame = Frame(
            self.root,
            height=self.root.winfo_screenheight() / 8,
            width=self.root.winfo_screenwidth(),
        )
        self.frame.pack()
        Label(self.frame, text="Welcome to ATI Program").pack()
        self.root.config(menu=self.menubar)

        self.root.pack_propagate(0)

        self.windows = []

        self.root.mainloop()

    # Open file window
    def open_file_window(self):
        filename = filedialog.askopenfilename(initialdir="./photos", title="Select an Image",
                                              filetypes=(("raw", "*.RAW"),
                                                         ("pgm", "*.pgm"),
                                                         ("ppm", "*.ppm"),
                                                         ("jpg", "*.jpg"),
                                                         ("png", "*.png"),
                                                         ("jpeg", "*.jpeg")))
        if not filename:
            return

        w, h = None, None
        if filename.lower().endswith('.raw'):
            size = self.ask_width_and_height(os.path.getsize(filename))
            if size is None:
                return
            w, h = size
        ImageWindow(self, self.load_image(filename, w, h), filename)

    # Save Image
    def save_image_window(self):
        if len(self.windows) == 0:
            self.show_message("No photo to save")
            return
        window = self.select_window()
        if window is None:
            return
        filename = filedialog.asksaveasfilename(initialdir="./photos", title="Save As",
                                                defaultextension=".png",
                                                filetypes=(("png", "*.png"),
                                                           ("jpg", "*.jpg"),
                                                           ("jpeg", "*.jpeg"),
                                                           ("bmp", "*.bmp"),
                                                           ("pgm", "*.pgm"),
                                                           ("ppm", "*.ppm"),
                                                           ("raw", "*.raw")))
        if not filename:
            return
        save(window.img, filename)
        self.show_message("Photo saved successfully")

    # Create Image with white Circle in the middle
    def create_circle(self):
        ImageWindow(self, np.asarray(bin_circle()))

    # Create Image with white Square in the middle
    def create_square(self):
        ImageWindow(self, np.asarray(bin_rectangle()))

    def open_test(self):
        filename = './photos/test_images/pgm/TEST.PGM'
        ImageWindow(self, self.load_image(filename), filename)

    # Get pixel value
    @requires_image
    def get_pixel_value(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        coordinates = self.ask_xy('Enter (x,y) coordinates of pixel', img)
        if coordinates is None:
            return
        x, y = coordinates
        # x is the column and y the row; get_pixel takes the row first.
        value = get_pixel(img, y, x)
        self.show_message("Pixel's value on (" + str(x) + ", " + str(y) + "): " + str(value))

    # Modify pixel TODO: Support RGB values in colored images
    @requires_image
    def modify_pixel(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        values = self.ask_xy_new('Enter (x,y) coordinates of pixel', img)
        if values is None:
            return
        x, y, new_value = values
        img = copy(img)
        put_pixel(img, y, x, new_value)
        ImageWindow(self, img)
        self.show_message("Pixel's value on (" + str(x) + ", " + str(y) + "): " + str(new_value))

    # Add two images
    @requires_image
    def sum_images(self):
        images = self.select_operands()
        if images is None:
            return
        new_img = add(images[0], images[1])
        ImageWindow(self, new_img)

    # Subtract two images
    @requires_image
    def subtract_images(self):
        images = self.select_operands()
        if images is None:
            return
        new_img = subtract(images[0], images[1])
        ImageWindow(self, new_img)

    # Multiply two images
    @requires_image
    def multiply_images(self):
        images = self.select_operands()
        if images is None:
            return
        new_img = multiply(images[0], images[1])
        ImageWindow(self, new_img)

    # Get image's negaive
    @requires_image
    def image_negative(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        new_img = negative(img)
        ImageWindow(self, new_img)

    @requires_image
    def image_thresholding(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        threshold = self.ask_for_threshold()
        if threshold is None:
            return
        new_img = thresholding(threshold, img)
        ImageWindow(self, new_img)

    @requires_image
    def power_gamma(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        gamma = self.ask_for_gamma()
        if gamma is None:
            return
        new_img = power(img, gamma)
        ImageWindow(self, new_img)

    @requires_image
    def equalize(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        new_img = equalize(img)
        ImageWindow(self, new_img)

    # Exit
    def ask_quit(self):
        if messagebox.askokcancel("Quit", "Are you sure you want to quit?"):
            self.root.destroy()

    # Show RGB and gray histograms
    @requires_image
    def show_hist(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        plot_hist_rgb(img)

    # Show HSV histograms
    @requires_image
    def show_hsv_hist(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        converted = rgb_to_hsv(img)
        plot_hist_hsv(converted)

    # Shows histogram for a random number generator
    def show_gen_hist(self):
        dist = self.ask_distribution()
        if dist == "Gaussian":
            args = self.ask_gaussian_args()
            if args is not None:
                mean, std = args
                plot_gen_hist(GaussianGenerator(mean, std, 1000), dist)
        elif dist == "Rayleigh":
            phi = self.ask_rayleigh_args()
            if phi is not None:
                plot_gen_hist(RayleighGenerator(phi, 1000), dist)
        elif dist == "Exponential":
            lam = self.ask_exponential_args()
            if lam is not None:
                plot_gen_hist(ExponentialGenerator(lam, 1000), dist)

    # Add Gaussian Noise to image
    @requires_image
    def add_gaussian_noise(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        threshold = self.ask_for_threshold(0, 1)
        if threshold is None:
            return
        args = self.ask_gaussian_args()
        if args is None:
            return
        mean, std = args

        size = img.size

        new_img = apply_noise(img, GaussianGenerator(mean, std, size), threshold, True)
        ImageWindow(self, new_img)

    # Add Rayleigh Noise to image
    @requires_image
    def add_rayleigh_noise(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        threshold = self.ask_for_threshold(0, 1)
        if threshold is None:
            return
        phi = self.ask_rayleigh_args()
        if phi is None:
            return

        size = img.size

        new_img = apply_noise(img, RayleighGenerator(phi, size), threshold, False)
        ImageWindow(self, new_img)

    # Add Exponential Noise to image
    @requires_image
    def add_exponential_noise(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        threshold = self.ask_for_threshold(0, 1)
        if threshold is None:
            return
        lam = self.ask_exponential_args()
        if lam is None:
            return

        size = img.size

        new_img = apply_noise(img, ExponentialGenerator(lam, size), threshold, False)
        ImageWindow(self, new_img)

    # Add Salt and Pepper Noise to image
    @requires_image
    def add_salt_peppper_noise(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        threshold = self.ask_for_threshold(0, 1)
        if threshold is None:
            return
        new_img = apply_salt_pepper_noise(img, threshold)
        ImageWindow(self, new_img)

    @requires_image
    def mean_filter(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        mask_size = self.ask_for_mask_size()
        if mask_size is None:
            return
        new_img = mean_filter(img, mask_size)
        ImageWindow(self, new_img)

    @requires_image
    def median_filter(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        mask_size = self.ask_for_mask_size()
        if mask_size is None:
            return
        new_img = median_filter(img, mask_size)
        ImageWindow(self, new_img)

    @requires_image
    def gaussian_filter(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        deviation = self.ask_for_deviation()
        if deviation is None:
            return
        new_img = gaussian_filter(img, deviation)
        ImageWindow(self, new_img)

    @requires_image
    def weighted_median_filter(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        new_img = weighted_median_filter(img)
        ImageWindow(self, new_img)

    @requires_image
    def border_filter(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        mask_size = self.ask_for_mask_size()
        if mask_size is None:
            return
        new_img = border_filter(img, mask_size)
        ImageWindow(self, new_img)

    @requires_image
    def prewitt_vertical_filter(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        new_img = prewitt_vertical_mask(img)
        ImageWindow(self, new_img)

    @requires_image
    def prewitt_horizontal_filter(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        new_img = prewitt_horizontal_mask(img)
        ImageWindow(self, new_img)

    @requires_image
    def prewitt_detector(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        new_img = prewitt_detector(img)
        ImageWindow(self, new_img)

    @requires_image
    def sobel_vertical_filter(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        new_img = sobel_vertical_mask(img)
        ImageWindow(self, new_img)

    @requires_image
    def sobel_horizontal_filter(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        new_img = sobel_horizontal_mask(img)
        ImageWindow(self, new_img)

    @requires_image
    def sobel_detector(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        new_img = sobel_detector(img)
        ImageWindow(self, new_img)

    @requires_image
    def directional_detector(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        direction = self.select_direction()
        if direction is None:
            return
        new_img = directional_detector(img, direction)
        ImageWindow(self, new_img)

    @requires_image
    def laplacian_detector(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        new_img = laplacian_detector(img)
        ImageWindow(self, new_img)

    @requires_image
    def laplacian_detector_with_threshold(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        threshold = self.ask_for_threshold()
        if threshold is None:
            return
        new_img = laplacian_detector(img, threshold)
        ImageWindow(self, new_img)

    @requires_image
    def laplacian_o_gauss_detector(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        args = self.ask_for_deviation_and_threshold()
        if args is None:
            return
        deviation, threshold = args
        new_img = laplacian_o_gauss_detector(img, deviation, threshold)
        ImageWindow(self, new_img)

    @requires_image
    def isotropic_difussion(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        t = self.ask_isotropic_args()
        if t is None:
            return
        new_img = isotropic_dif(img, t)
        ImageWindow(self, new_img)

    @requires_image
    def anisotropic_difussion(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        args = self.ask_anisotropic_args()
        if args is None:
            return
        t, sigma = args
        new_img = anisotropic_diff(img, sigma, t)
        ImageWindow(self, new_img)

    @requires_image
    def bilateral(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        sigmas = self.ask_sigmas_args()
        if sigmas is None:
            return
        s, r = sigmas
        size = self.ask_for_mask_size()
        if size is None:
            return
        new_img = bilateral_filter(img, r, s, size)
        ImageWindow(self, new_img)

    @requires_image
    def global_thresholding(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        t = self.ask_for_threshold(0, 255, exclusive=True)
        if t is None:
            return
        if len(img.shape) > 2:
            real_t = np.zeros(len(img[0][0]))
            for k in range(0, len(img[0][0])):
                real_t[k] = global_threshold(img[:, :, k], t)
            new_img = thresholding_color(real_t, img)
        else:
            real_t = global_threshold(img, t)
            new_img = thresholding(real_t, img)

        ImageWindow(self, new_img)
        self.show_message("Threshold: " + str(real_t))

    @requires_image
    def otsu_thresholding(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        if len(img.shape) > 2:
            real_t = np.zeros(len(img[0][0]))
            for k in range(0, len(img[0][0])):
                real_t[k] = otsu_threshold(img[:, :, k])
            new_img = thresholding_color(real_t, img)
        else:
            real_t = otsu_threshold(img)
            new_img = thresholding(real_t, img)

        ImageWindow(self, new_img)
        self.show_message("Threshold: " + str(real_t))

    @requires_image
    def susan_border(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        args = self.ask_susan_args()
        if args is None:
            return
        t, together = args
        if together:
            new_img = susan_filter_together(img, t)
            ImageWindow(self, new_img)
        else:
            border_img, corner_img = susan_filter_apart(img, t)
            ImageWindow(self, border_img)
            ImageWindow(self, corner_img)

    @requires_image
    def canny_border(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        args = self.ask_canny_args()
        if args is None:
            return
        t1, t2 = args
        new_img = canny(img, t1, t2)
        ImageWindow(self, new_img)

    @requires_image
    def active_contours(self):
        img_window = self.select_window()
        if img_window is None:
            return
        img = img_window.img
        copy_window = ImageWindow(self, copy(img))
        selection = self.get_selection(copy_window)
        if selection is None:
            return
        left, up, right, down = selection
        args = self.ask_active_contours_args()
        if args is None:
            return
        epsilon, max_iterations = args
        _, mean = pixels_info(img[up:down + 1, left:right + 1])
        new_img = active_contours(img, left, up, right, down, mean, epsilon, max_iterations)
        ImageWindow(self, new_img)

    def active_contours_video(self):
        imgs = self.select_video()
        if imgs is None:
            return
        if len(imgs) == 0:
            messagebox.showerror(title="Error", message="There are no images in that folder.")
            return
        first_img = imgs[0]
        selection = self.get_selection(ImageWindow(self, first_img))
        if selection is None:
            return
        left, up, right, down = selection
        args = self.ask_active_contours_args()
        if args is None:
            return
        epsilon, max_iterations = args
        _, mean = pixels_info(first_img[up:down + 1, left:right + 1])
        prev_curve, lin, lout = initialize_marks(first_img, left, up, right, down)
        showing_img_window = ImageWindow(self, first_img)
        self.root.after(10, self.update_active_contours_video, imgs, 0, prev_curve, lin, lout, mean, epsilon,
                        max_iterations,
                        showing_img_window)

    def update_active_contours_video(self, imgs, current_i, prev_curve, lin, lout, mean, epsilon, max_iterations,
                                     window):
        # Stop when the user closes the output window.
        if window.closed:
            return
        img = imgs[current_i]
        new_img, prev_curve, lin, lout = active_contours_vid(img, prev_curve, lin, lout, mean, epsilon, max_iterations)
        window.change_image(new_img)
        if current_i < len(imgs) - 1:
            self.root.after(10, self.update_active_contours_video, imgs, current_i + 1, prev_curve, lin, lout, mean,
                            epsilon, max_iterations, window)

    def sift_video(self):
        filenames = self.select_folder()
        if filenames is None:
            return
        if len(filenames) < 2:
            messagebox.showerror(title="Error", message="The folder needs the video frames and the template image.")
            return
        frame_filenames, template_filename = filenames[:-1], filenames[-1]
        args = self.ask_for_sift_arg()
        if args is None:
            return
        n, threshold, show = args
        template = self.load_image(template_filename)
        showing_img_window = ImageWindow(self, self.load_image(frame_filenames[0]))
        matches_list = []
        self.root.after(100, self.update_sift_video, template, frame_filenames, 0, threshold, n, show,
                        showing_img_window, matches_list)

    def update_sift_video(self, template, filenames, current_i, threshold, n, show, window, matches_list, kp1=None,
                          d1=None):
        # Stop when the user closes the output window.
        if window.closed:
            return
        frame = self.load_image(filenames[current_i])
        new_img, matches, kp1, d1 = sift_detector(template, frame, threshold, n, show, kp1, d1)
        matches_list.append(matches)
        window.change_image(new_img)
        if current_i < len(filenames) - 1:
            self.root.after(100, self.update_sift_video, template, filenames, current_i + 1, threshold, n, show,
                            window, matches_list, kp1, d1)
        else:
            plt.plot(matches_list)
            plt.show()

    @requires_image
    def hough_transformation(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        canny_args = self.ask_canny_args()
        if canny_args is None:
            return
        t1, t2 = canny_args
        hough_args = self.ask_hough_args()
        if hough_args is None:
            return
        epsilon, theta, rho = hough_args

        new_img = hough_linear(img, epsilon, t1, t2, theta, rho)
        ImageWindow(self, new_img)

    @requires_image
    def harris_corners(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        threshold = self.ask_for_threshold()
        if threshold is None:
            return
        new_img = harris(img, threshold)
        ImageWindow(self, new_img)

    @requires_image
    def key_points(self):
        img = self.select_img_from_windows()
        if img is None:
            return
        new_img = key_points(img)
        ImageWindow(self, new_img)

    def sift(self):
        if len(self.windows) < 2:
            self.show_message("Not enough images, please load at least 2")
            return
        windows = self.select_2_windows()
        if windows is None:
            return
        args = self.ask_for_sift_arg(n_maximum=1)
        if args is None:
            return
        n, threshold, show = args
        new_img, matches, _, _ = sift(windows[0].img, windows[1].img, threshold, show)
        if matches >= n:
            self.show_message("They are the same image with " + str(matches * 100) + "% matches.")
        else:
            self.show_message("They are not the same image. (Matches: " + str(matches * 100) + "%)")

        ImageWindow(self, new_img)

    # Selection mode
    @requires_image
    def select(self):
        image_window = self.select_window()
        if image_window is None:
            return
        image_window.selection_mode()

    # AUXILIARY FUNCTIONS
    def _add_to_menu(self, label, image_menu_options):
        menu = Menu(self.menubar, tearoff=0)
        for option in image_menu_options:
            if option is None:
                menu.add_separator()
            else:
                menu.add_command(label=option[0], command=option[1])
        self.menubar.add_cascade(label=label, menu=menu)

    @staticmethod
    def show_message(text):
        window = Toplevel()
        Label(window, text=text).grid(row=0, column=0, columnspan=3)
        Button(window, text="Done", command=window.destroy, padx=20).grid(row=2, column=1)

    @staticmethod
    def load_image(filename, w=None, h=None):
        img = load(filename, w, h)
        # The app works with gray (L) or RGB images: RGBA, palette and other modes become RGB.
        if not filename.lower().endswith('.raw'):
            with Image.open(filename) as pil_img:
                if pil_img.mode not in ('L', 'RGB'):
                    img = np.asarray(pil_img.convert('RGB'))
        return img

    def select_img_from_windows(self):
        window = self.select_window()
        if window is None:
            return None
        return window.img

    def select_window(self):
        if len(self.windows) == 0:
            return None
        if len(self.windows) == 1:
            return self.windows[0]
        windows = self._ask_for_windows(["Select image"])
        if windows is None:
            return None
        return windows[0]

    def select_2_windows(self):
        if len(self.windows) == 2:
            return self.windows[0], self.windows[1]
        windows = self._ask_for_windows(["Select 2 images", None])
        if windows is None:
            return None
        return windows[0], windows[1]

    def select_from_to_windows(self):
        if len(self.windows) == 1:
            return self.windows[0], self.windows[0]
        windows = self._ask_for_windows(["Select image 1", "Select image 2"])
        if windows is None:
            return None
        return windows[0], windows[1]

    def _ask_for_windows(self, labels):
        """Shows one image dropdown per label; returns the chosen windows, or None if cancelled."""
        windows = list(self.windows)
        titles = self.get_windows_titles()
        choices = ask_options([(label, titles) for label in labels])
        if choices is None:
            return None
        chosen = [windows[titles.index(choice)] for choice in choices]
        # A window may have been closed while the dialog was open.
        if any(window.closed for window in chosen):
            return None
        return chosen

    # Returns the two images to add, subtract or multiply, or None.
    def select_operands(self):
        windows = self.select_from_to_windows()
        if windows is None:
            return None
        img_1, img_2 = windows[0].img, windows[1].img
        # A gray image combined with a color one is used as RGB.
        if img_1.ndim != img_2.ndim:
            img_1, img_2 = self._as_rgb(img_1), self._as_rgb(img_2)
        if img_1.shape != img_2.shape:
            messagebox.showerror(title="Error", message="Both images must have the same size.")
            return None
        return img_1, img_2

    @staticmethod
    def _as_rgb(img):
        if img.ndim == 2:
            return np.stack((img, img, img), axis=-1)
        return img

    def get_windows_titles(self):
        titles = []
        for window in self.windows:
            titles.append(window.title)
        return titles

    # User input windows. Each returns None if the user cancels it.
    @staticmethod
    def ask_xy(window_title, img):
        # x is the column and y the row, as in the selection tools.
        height, width = img.shape[0], img.shape[1]
        return ask_values([Field("Enter x:", int, minimum=0, maximum=width - 1),
                           Field("Enter y:", int, minimum=0, maximum=height - 1)],
                          message=window_title)

    @staticmethod
    def ask_xy_new(window_title, img):
        height, width = img.shape[0], img.shape[1]
        return ask_values([Field("Enter x:", int, minimum=0, maximum=width - 1),
                           Field("Enter y:", int, minimum=0, maximum=height - 1),
                           Field("Enter new value:", int, minimum=0, maximum=255)],
                          message=window_title)

    @staticmethod
    def ask_width_and_height(file_size):
        def check_size(values):
            width, height = values
            if width * height != file_size:
                return (f"Width x height ({width * height}) doesn't match the file size "
                        f"({file_size} bytes).")
            return None

        return ask_values([Field("Enter image width:", int, minimum=1),
                           Field("Enter image height:", int, minimum=1)],
                          validate=check_size)

    @staticmethod
    def ask_for_threshold(minimum=None, maximum=None, exclusive=False):
        return ask_value(Field("Enter threshold:", float, minimum=minimum, maximum=maximum, exclusive=exclusive))

    @staticmethod
    def ask_for_gamma():
        def check_gamma(values):
            gamma = values[0]
            if 0 < gamma < 2 and gamma != 1:
                return None
            return "Gamma should be between 0 and 2, and different from 1."

        return ask_value(Field("Enter gamma:", float), validate=check_gamma)

    @staticmethod
    def ask_gaussian_args():
        return ask_values([Field("Enter mean:", float),
                           Field("Enter standard deviation:", float, minimum=0)])

    @staticmethod
    def ask_rayleigh_args():
        return ask_value(Field("Enter phi:", float, minimum=0))

    @staticmethod
    def ask_exponential_args():
        return ask_value(Field("Enter lambda:", float, minimum=0, exclusive=True))

    @staticmethod
    def ask_distribution():
        choices = ask_options([("Select Distribution", ["Gaussian", "Rayleigh", "Exponential"])])
        if choices is None:
            return None
        return choices[0]

    @staticmethod
    def ask_for_mask_size():
        return ask_value(Field("Enter mask side:", int, 3, minimum=1))

    @staticmethod
    def ask_for_deviation():
        return ask_value(Field("Enter standard deviation:", float, minimum=0, exclusive=True))

    # n is a ratio (0 to 1) for still images and a number of matches for videos.
    @staticmethod
    def ask_for_sift_arg(n_maximum=None):
        values = ask_values([Field("Enter threshold for distance:", float, minimum=0),
                             Field("Enter threshold of matches:", float, minimum=0, maximum=n_maximum),
                             Field("Enter number of matches to show:", int, 10, minimum=0)])
        if values is None:
            return None
        threshold, n, show = values
        return n, threshold, show

    @staticmethod
    def ask_isotropic_args():
        return ask_value(Field("Enter time:", int, minimum=1))

    @staticmethod
    def ask_anisotropic_args():
        return ask_values([Field("Enter time:", int, minimum=1),
                           Field("Enter sigma:", float, minimum=0, exclusive=True)])

    @staticmethod
    def ask_sigmas_args():
        return ask_values([Field("Enter sigma s:", float, minimum=0, exclusive=True),
                           Field("Enter sigma r:", float, minimum=0, exclusive=True)])

    @staticmethod
    def select_direction():
        directions = {"Horizontal": 0, "45º": 45, "Vertical": 90, "135º": 135}
        choices = ask_options([("Select Direction", list(directions))])
        if choices is None:
            return None
        return directions[choices[0]]

    @staticmethod
    def ask_for_deviation_and_threshold():
        return ask_values([Field("Enter deviation:", float, minimum=0, exclusive=True),
                           Field("Enter threshold:", float)])

    # Has its own buttons, so it doesn't use ask_values; returns (t, together) or None.
    @staticmethod
    def ask_susan_args():
        window = Toplevel()
        frame = Frame(window)
        frame.pack()

        t_field = Field("Enter t:", float)
        Label(frame, text=t_field.label).grid(row=0, column=1)
        t_entry = Entry(frame, width=10)
        t_entry.grid(row=1, column=1)
        t_entry.focus_set()

        result = []

        def choose(together):
            values = _read_fields(window, [t_field], [t_entry])
            if values is not None:
                result.append((values[0], together))
                window.destroy()

        Label(frame, text="Borders and corners on").grid(row=0, column=2)
        button_together = Button(frame, text="Same Image", command=(lambda: choose(True)), padx=20)
        button_together.grid(row=1, column=2)

        button_separate = Button(frame, text="Separate Images", command=(lambda: choose(False)), padx=20)
        button_separate.grid(row=2, column=2)

        Button(frame, text="Cancel", command=window.destroy, padx=20).grid(row=3, column=2)
        window.bind('<Escape>', lambda event: window.destroy())
        window.protocol("WM_DELETE_WINDOW", window.destroy)

        window.wait_window()
        return result[0] if result else None

    @staticmethod
    def ask_canny_args():
        return ask_values([Field("Enter t1:", float),
                           Field("Enter t2:", float)])

    @staticmethod
    def ask_hough_args():
        return ask_values([Field("Enter epsilon:", float, minimum=0, exclusive=True),
                           Field("Enter theta step:", float, 7, minimum=0, exclusive=True),
                           Field("Enter rho step:", float, 5, minimum=0, exclusive=True)])

    @staticmethod
    def ask_active_contours_args():
        return ask_values([Field("Enter epsilon:", int, minimum=1),
                           Field("Enter max iterations:", int, minimum=1)])

    @staticmethod
    def get_selection(img):
        return img.selection_mode(select_only=True)

    def select_video(self):
        filenames = self.select_folder()
        if filenames is None:
            return None
        return [self.load_image(filename) for filename in filenames]

    def select_folder(self):
        d = filedialog.askdirectory(initialdir="./videos")
        if not d:
            return None
        files = [os.path.join(d, file) for file in os.listdir(d)
                 if os.path.splitext(file)[1].lower() in IMAGE_EXTENSIONS]
        # Frames are named Frame1..FrameN or 001..NNN, so sorting by (length, name) keeps them in order.
        # For SIFT video the template image is the last file after sorting.
        files.sort(key=self.sort_files)
        return files

    @staticmethod
    def sort_files(s):
        return len(s), s
