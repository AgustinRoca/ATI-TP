from src.utils.image_utils import paste_section, pixels_info
from tkinter import *
from tkinter import messagebox

from PIL import ImageTk, Image
from numpy import copy

from src.interface.mouse_selector import Application


class ImageWindow:
    def __init__(self, main_window, img, filename=None):
        # Internal variables
        self.img = img
        self.tk_img = ImageTk.PhotoImage(image=Image.fromarray(self.img))
        new_id = len(main_window.windows)
        self.title = "Image " + str(new_id + 1)
        self.main_window = main_window
        self.id = new_id
        self.filename = filename
        self.closed = False

        # Window layout
        self.top = Toplevel(main_window.root)
        self.top.title(self.title)
        self.frame = Frame(self.top)
        self.frame.pack()
        self.panel = Label(self.frame, image=self.tk_img)
        self.panel.pack()
        self.buttons_frame = Frame(self.top)
        self.buttons_frame.pack()
        self.top.protocol("WM_DELETE_WINDOW", self.destroy_window)

        # In selector mode variables
        self.selector = None
        self.in_select_buttons = [('Get info', self.get_info),
                                  ('Copy into other', self.copy_img_into_other),
                                  ('Crop', self.crop),
                                  ('Done', self.exit_selection_mode)]

        self.main_window.windows.append(self)

    def change_image(self, new_image):
        self.img = new_image
        self.tk_img = ImageTk.PhotoImage(image=Image.fromarray(self.img))
        self.panel.configure(image=self.tk_img)
        self.panel.image = self.tk_img

    # Exit selection
    def exit_selection_mode(self):
        for widget in self.frame.winfo_children():
            widget.destroy()
        self.selector = None
        self.panel = Label(self.frame, image=self.tk_img)
        self.panel.pack()

        for widget in self.buttons_frame.winfo_children():
            widget.destroy()

    # Pixel quantity and mean
    def get_info(self):
        image = self._get_selection_image()
        if image is None:
            self._show_no_selection()
            return

        new_window = Toplevel()
        frame = Frame(new_window)
        frame.pack()
        pixels, mean = pixels_info(image)
        Label(frame, text=f"Pixels: {pixels}, Mean: {mean}").grid(row=0, column=0, columnspan=3)
        Button(frame, text="Done", command=new_window.destroy, padx=20).grid(row=2, column=1)

    # Crop image
    def crop(self):
        image = self._get_selection_image()
        if image is None:
            self._show_no_selection()
            return
        ImageWindow(self.main_window, copy(image))

    # Go to selection mode
    def selection_mode(self, select_only=False):
        for widget in self.frame.winfo_children():
            widget.destroy()
        self.selector = Application(self.tk_img, self.frame)
        self.selector.pack()
        for widget in self.buttons_frame.winfo_children():
            widget.destroy()
        if select_only:
            # Returns (left, up, right, down) when Done is pressed, or None if the window is
            # cancelled or closed first.
            selection = []

            def done():
                if self._get_selection() is None:
                    self._show_no_selection()
                    return
                selection.append(self._get_selection())
                self.destroy_window()

            Button(self.buttons_frame, text="Done", command=done, padx=20).grid(row=0, column=0)
            Button(self.buttons_frame, text="Cancel", command=self.destroy_window, padx=20).grid(row=0, column=1)

            self.top.wait_window()
            return selection[0] if selection else None
        else:
            max_buttons_per_row = 5
            for i, button in enumerate(self.in_select_buttons):
                new_button = Button(self.buttons_frame, text=button[0], command=button[1])
                new_button.grid(row=(i // max_buttons_per_row), column=i % max_buttons_per_row)

    # Copy image section into other image
    def copy_img_into_other(self):
        selection = self._get_selection()
        if selection is None:
            self._show_no_selection()
            return
        img = self.main_window.select_img_from_windows()
        if img is None:
            return
        position = self.main_window.ask_xy('Enter upper left position to start copying', img)
        if position is None:
            return
        x, y = position
        x_start, y_start, x_end, y_end = selection
        # The selection includes its end pixels; paste_section's end bounds are exclusive.
        new_img = paste_section(self.img, x_start, y_start, x_end + 1, y_end + 1, img, x, y)
        ImageWindow(self.main_window, new_img)

    # This executes when closing window
    def destroy_window(self):
        if self.closed:
            return
        self.closed = True
        self.main_window.windows.remove(self)
        for i in range(0, len(self.main_window.windows)):
            window = self.main_window.windows[i]
            window.modify_id(i)
        self.top.destroy()

    # AUXILIARY FUNCTIONS

    def modify_id(self, new_id):
        self.id = new_id
        self.title = "Image " + str(new_id + 1)

        self.top.title(self.title)

    def _show_no_selection(self):
        messagebox.showwarning(title="No selection", message="Please select a region first.", parent=self.top)

    # Returns (x_start, y_start, x_end, y_end), ends included, or None if there is no selection.
    def _get_selection(self):
        if self.selector is None:
            return None
        selection = self.selector.position_tracker.selection()
        if selection is None:
            return None
        (x_start, y_start), (x_end, y_end) = selection
        return x_start, y_start, x_end, y_end

    def _get_selection_image(self):
        selection = self._get_selection()
        if selection is None:
            return None
        x_start, y_start, x_end, y_end = selection
        image = self.img[y_start:y_end + 1, x_start:x_end + 1]
        return image
