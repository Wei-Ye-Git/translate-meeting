import tkinter as tk
from tkinter import ttk
import math
import shutil

from i18n import t


class Overlay:
    def __init__(self, alpha=0.92, font_size=18, max_history_records=5000):
        self.root = tk.Tk()
        self.root.title(t("app.title"))
        self.root.overrideredirect(True)
        self.root.attributes("-alpha", alpha)
        self.root.configure(bg="#20242b")
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        screen_width = self.root.winfo_screenwidth()
        self.window_width = max(560, min(1300, int(screen_width * 0.78)))
        self.padding = 14
        self.wrap = self.window_width - self.padding * 2
        self.history = []
        self.history_metadata = []
        self.history_offset = 0
        self.max_history_records = max_history_records
        self.english_records = []
        self.all_english = []
        self.current_english = ""
        self.current_translation = ""
        self.live_buffer = ""
        self.history_widgets = []
        self.closed = False
        self.history_at_bottom = True
        self.font_size = font_size
        self.topmost = False

        self._drag_offset = (0, 0)
        self.background_color = "#20242b"
        self.en_font_color = "#abb4bf"
        self.cn_font_color = "#f1f3f5"
        self.preview_enabled = False
        self.ai_enabled = True
        self.ai_terms = []
        self.ai_settings = {"cli": "pi", "model": "github-copilot/gpt-6-luna", "level": "low",
                            "interval": 180, "range_minutes": 5}
        self.settings_window = None
        self.on_ai_settings = None
        self.on_ai_toggle = None
        self.full_history_text = None
        self._build_ui(font_size)
        self.root.geometry(f"{self.window_width}x560+{(screen_width - self.window_width) // 2}+80")

    def _build_ui(self, font_size):
        header = tk.Frame(self.root, bg="#1b1e24")
        self.status = tk.Label(
            header, text=t("ui.waiting_audio"), fg="#99a2ad", bg="#1b1e24",
            font=("Microsoft YaHei UI", 10), anchor="w",
        )
        self.status.pack(side="left", padx=self.padding, pady=7)
        self.copy_bilingual_btn = tk.Button(
            header, text=t("ui.copy_bilingual"), command=self.copy_bilingual,
            fg="#d7dde5", bg="#303640", activeforeground="#ffffff",
            activebackground="#48515e", relief="flat", borderwidth=0,
            font=("Microsoft YaHei UI", 9), padx=8, pady=3,
        )
        self.copy_bilingual_btn.pack(side="right", padx=(4, self.padding), pady=4)
        self.copy_btn = tk.Button(
            header, text=t("ui.copy_english"), command=self.copy_english,
            fg="#d7dde5", bg="#303640", activeforeground="#ffffff",
            activebackground="#48515e", relief="flat", borderwidth=0,
            font=("Microsoft YaHei UI", 9), padx=8, pady=3,
        )
        self.copy_btn.pack(side="right", padx=4, pady=4)
        self.top_toggle = tk.Button(
            header, text=t("ui.pin"), command=self.toggle_topmost,
            fg="#d7dde5", bg="#2c3340", activeforeground="#ffffff",
            activebackground="#414d60", relief="flat", borderwidth=0,
            font=("Microsoft YaHei UI", 9), padx=8, pady=3,
        )
        self.top_toggle.pack(side="right", padx=4, pady=4)
        tk.Label(
            header, text=t("ui.drag_window"), fg="#68717d", bg="#1b1e24",
            font=("Microsoft YaHei UI", 9),
        ).pack(side="right", padx=4)
        for widget in (header, self.status):
            widget.bind("<ButtonPress-1>", self._start_move)
            widget.bind("<B1-Motion>", self._on_move)

        history_frame = tk.Frame(self.root, bg="#20242b", highlightthickness=1,
                                 highlightbackground="#353b45")
        self.history_frame = history_frame
        history_frame.pack(fill="both", expand=True, padx=self.padding, pady=(8, 10))
        history_frame.pack_propagate(False)
        history_frame.configure(height=230)
        # History is the default view; omit the explanatory heading.

        scrollbar = ttk.Scrollbar(history_frame, orient="vertical")
        self.history_text = tk.Text(
            history_frame,
            bg="#20242b",
            fg="#f1f3f5",
            wrap="word",
            highlightthickness=0,
            borderwidth=0,
            padx=12,
            pady=6,
            font=("Microsoft YaHei UI", 11),
            cursor="arrow",
            yscrollcommand=self._on_scroll,
        )
        scrollbar.config(command=self.history_text.yview)
        scrollbar.pack(side="right", fill="y")
        self.history_text.pack(side="left", fill="both", expand=True)

        self.history_text.tag_configure("en", foreground=self.en_font_color, font=("Segoe UI", 10), spacing1=0, spacing3=1)
        self.history_text.tag_configure("zh", foreground=self.cn_font_color, font=("Microsoft YaHei UI", 12), spacing1=0, spacing3=2)
        self.history_scrollbar = scrollbar
        self.history_text.bind("<Key>", self._on_text_key)

        current = tk.Frame(self.root, bg="#20242b", highlightthickness=1,
                           highlightbackground="#303640")
        self.current_frame = current
        current.pack_forget()
        self.current_label = tk.Label(
            current, text="", fg="#8994a1", bg="#101216",
            font=("Microsoft YaHei UI", 9), anchor="w",
        )
        # No preview heading.
        self.original = tk.Label(
            current, text="", fg=self.en_font_color, bg="#20242b",
            font=("Segoe UI", max(12, font_size - 2)), wraplength=self.wrap - 20,
            justify="left", anchor="w",
        )
        self.original.pack(fill="x", padx=10, pady=(2, 0))
        self.translation = tk.Label(
            current, text="", fg=self.cn_font_color, bg="#20242b",
            font=("Microsoft YaHei UI", max(10, font_size - 4)), wraplength=self.wrap - 20,
            justify="left", anchor="w",
        )
        self.translation.pack(fill="x", padx=10, pady=(1, 7))
        self.notice_label = tk.Label(self.root, text="", fg="#ffb347", bg="#20242b", font=("Microsoft YaHei UI", 9))
        self.notice_after_id = None
        self.cost_label = tk.Label(self.root, text="$0", fg="#f1f3f5", bg="#20242b", font=("Segoe UI", 9))
        self.ai_cost = 0.0
        self.ai_credits = 0.0
        self.ai_cost_incomplete = False
        self.ai_credits_incomplete = False
        self.ai_usage_units = set()
        self.cost_label.place(relx=1.0, rely=1.0, anchor="se", x=-8, y=-4)
        self.resize_grip = tk.Label(self.root, text="◢", bg=self.background_color,
                                    fg="#8994a1", cursor="size_nw_se")
        self.resize_grip.place(relx=1.0, rely=1.0, anchor="se", x=-2, y=-1)
        self.resize_grip.bind("<ButtonPress-1>", self._start_resize)
        self.resize_grip.bind("<B1-Motion>", self._on_resize)
        self.menu = tk.Menu(self.root, tearoff=False)
        self.ai_var = tk.BooleanVar(value=True)
        self.top_var = tk.BooleanVar(value=False)
        self.preview_var = tk.BooleanVar(value=False)
        self.menu.add_command(label="模型设置", command=self.open_model_settings)
        self.menu.add_checkbutton(label="使用 AI", variable=self.ai_var, command=self._toggle_ai)
        self.menu.add_command(label="复制全文", command=self.copy_bilingual)
        self.menu.add_command(label="术语建议", command=self.show_ai_terms)
        self.menu.add_checkbutton(label="总在最前", variable=self.top_var, command=self._toggle_topmost)
        for title, options, callback in (
            ("背景色", (("白色", "#ffffff"), ("灰色", "#70757d"), ("浅粉", "#f6dce5"), ("浅绿", "#dcefe1")), self._set_background),
            ("英文颜色", (("橙", "#ff9800"), ("黑", "#000000"), ("白", "#ffffff"), ("绿", "#008000"), ("红", "#d00000"), ("蓝", "#0066cc")), self._set_en_font_color),
            ("中文颜色", (("橙", "#ff9800"), ("黑", "#000000"), ("白", "#ffffff"), ("绿", "#008000"), ("红", "#d00000"), ("蓝", "#0066cc")), self._set_cn_font_color),
        ):
            submenu = tk.Menu(self.menu, tearoff=False)
            for name, value in options:
                submenu.add_command(label=name, command=lambda v=value, cb=callback: cb(v))
            self.menu.add_cascade(label=title, menu=submenu)
        alpha_menu = tk.Menu(self.menu, tearoff=False)
        for name, value in (("不透明", 1.0), ("无背景", None), ("浅", 0.85), ("中", 0.65), ("浓", 0.45)):
            alpha_menu.add_command(label=name, command=lambda v=value: self._set_transparency(v))
        self.menu.add_cascade(label="透明度", menu=alpha_menu)
        size_menu = tk.Menu(self.menu, tearoff=False)
        for name, value in (("大", 16), ("标准", 13), ("小", 10)):
            size_menu.add_command(label=name, command=lambda v=value: self._set_font_size(v))
        self.menu.add_cascade(label="字体大小", menu=size_menu)
        self.menu.add_checkbutton(label="实时预览", variable=self.preview_var, command=self._toggle_preview)
        self.menu.add_command(label="退出", command=self.close)
        self.root.bind("<ButtonPress-1>", self._start_move, add="+")
        self.root.bind("<B1-Motion>", self._on_move, add="+")
        self.root.bind("<Button-3>", self._show_menu)
        self.root.bind("<Configure>", self._resize_wrap)
        self.root.bind("<Motion>", self._resize_cursor, add="+")
        self.transparent_background = False

    def _show_menu(self, event):
        self.menu.tk_popup(event.x_root, event.y_root)

    def _start_resize(self, event, edge="se"):
        self._resize_edge = edge
        self._resize_start = (event.x_root, event.y_root, self.root.winfo_x(), self.root.winfo_y(),
                              self.root.winfo_width(), self.root.winfo_height())
        return "break"

    @staticmethod
    def _resized_geometry(start, edge, current_x, current_y):
        start_x, start_y, x, y, width, height = start
        dx, dy = current_x - start_x, current_y - start_y
        if "w" in edge:
            dx = min(dx, width - 180)
            x, width = x + dx, width - dx
        elif "e" in edge:
            width = max(180, width + dx)
        if "n" in edge:
            dy = min(dy, height - 120)
            y, height = y + dy, height - dy
        elif "s" in edge:
            height = max(120, height + dy)
        return width, height, x, y

    def _on_resize(self, event):
        width, height, x, y = self._resized_geometry(
            self._resize_start, self._resize_edge, event.x_root, event.y_root)
        self.root.geometry(f"{width}x{height}{x:+d}{y:+d}")
        return "break"

    def _edge_at(self, event):
        x = event.x_root - self.root.winfo_x()
        y = event.y_root - self.root.winfo_y()
        horizontal = "w" if x < 10 else "e" if x >= self.root.winfo_width() - 10 else ""
        vertical = "n" if y < 10 else "s" if y >= self.root.winfo_height() - 10 else ""
        return vertical + horizontal

    def _resize_cursor(self, event):
        edge = self._edge_at(event)
        cursors = {"n": "size_ns", "s": "size_ns", "e": "size_we", "w": "size_we",
                   "nw": "size_nw_se", "se": "size_nw_se", "ne": "size_ne_sw", "sw": "size_ne_sw"}
        try:
            event.widget.configure(cursor=cursors.get(edge, "arrow"))
        except tk.TclError:
            pass

    def _toggle_topmost(self):
        self.topmost = self.top_var.get()
        self.root.attributes("-topmost", self.topmost)

    def _toggle_ai(self):
        requested = self.ai_var.get()
        if self.on_ai_toggle and not self.on_ai_toggle(requested):
            self.ai_var.set(False)
            requested = False
            self.show_ai_notice("请先在模型设置中选择可用的 CLI 或自定义接口。")
        self.ai_enabled = requested

    def _toggle_preview(self):
        self.preview_enabled = self.preview_var.get()
        if self.preview_enabled:
            self.current_frame.pack(fill="x", padx=self.padding, pady=(0, self.padding))
        else:
            self.current_frame.pack_forget()

    def set_ai_terms(self, terms):
        self.ai_terms = list(terms)

    def ai_terms_text(self):
        return "\n".join(f"{item['term']} — {item['translation']}" for item in self.ai_terms)

    def show_ai_terms(self):
        panel = self._new_inline_panel()
        tk.Label(panel, text="术语建议", font=("Microsoft YaHei UI", 12)).pack(pady=5)
        content = tk.Text(panel, wrap="word", height=8)
        content.pack(fill="both", expand=True, padx=8)
        content.insert("1.0", self.ai_terms_text() or "暂无术语建议")
        content.config(state="disabled")
        ttk.Button(panel, text="返回", command=panel.destroy).pack(pady=5)

    def show_ai_notice(self, text):
        self.set_status(text)
        self.notice_label.config(text=text)
        self.notice_label.place(relx=0, rely=1, anchor="sw", x=8, y=-4)
        if self.notice_after_id:
            self.root.after_cancel(self.notice_after_id)
        self.notice_after_id = self.root.after(8000, self.notice_label.place_forget)

    def add_ai_usage(self, usage):
        unit = usage.get("unit", "usd")
        self.ai_usage_units.add(unit)
        key = "credits" if unit == "credits" else "cost"
        values = [event.get(key) for event in usage.get("events", []) if isinstance(event, dict)]
        amounts = [value for value in values if isinstance(value, (int, float))
                   and not isinstance(value, bool) and math.isfinite(value) and value >= 0]
        if unit == "credits":
            self.ai_credits += sum(amounts)
            self.ai_credits_incomplete |= not bool(amounts)
        else:
            self.ai_cost += sum(amounts)
            self.ai_cost_incomplete |= not bool(amounts)
        parts = []
        if "usd" in self.ai_usage_units:
            parts.append("$?" if self.ai_cost_incomplete else (f"${self.ai_cost:.3f}" if self.ai_cost else "$0"))
        if "credits" in self.ai_usage_units:
            parts.append("? credits" if self.ai_credits_incomplete else f"{self.ai_credits:.3f} credits")
        self.cost_label.configure(text=" / ".join(parts))

    def _set_transparency(self, alpha):
        try:
            self.root.attributes("-transparentcolor", self.background_color if alpha is None else "")
        except tk.TclError:
            if alpha is None:
                self.set_status("此平台不支持无背景模式。")
                return
        self.transparent_background = alpha is None
        self.root.attributes("-alpha", 1.0 if alpha is None else alpha)

    def _set_background(self, color):
        self.background_color = color
        self.root.configure(bg=color)
        self.history_frame.configure(bg=color)
        self.current_frame.configure(bg=color)
        self.original.configure(bg=color)
        self.translation.configure(bg=color)
        self.history_text.configure(bg=color)
        self.notice_label.configure(bg=color)
        self.cost_label.configure(bg=color)
        self.resize_grip.configure(bg=color)
        if self.transparent_background:
            self.root.attributes("-transparentcolor", color)

    def _set_en_font_color(self, color):
        self.en_font_color = color
        self.history_text.tag_configure("en", foreground=color)
        self.original.configure(fg=color)

    def _set_cn_font_color(self, color):
        self.cn_font_color = color
        self.history_text.tag_configure("zh", foreground=color)
        self.translation.configure(fg=color)

    def _set_font_size(self, size):
        self.font_size = size
        self.history_text.configure(font=("Microsoft YaHei UI", size))
        self.history_text.tag_configure("en", foreground=self.en_font_color,
                                        font=("Segoe UI", max(8, size - 1)))
        self.history_text.tag_configure("zh", foreground=self.cn_font_color,
                                        font=("Microsoft YaHei UI", size))
        self.original.configure(font=("Segoe UI", size))
        self.translation.configure(font=("Microsoft YaHei UI", size))

    def _new_inline_panel(self):
        previous = getattr(self, "inline_panel", None)
        if previous is not None and previous.winfo_exists():
            previous.destroy()
        panel = tk.Frame(self.root, bg="#f0f0f0")
        panel.place(relx=0, rely=0, relwidth=1, relheight=1)
        self.inline_panel = panel
        return panel

    def open_model_settings(self):
        if self.settings_window is not None and self.settings_window.winfo_exists():
            self.settings_window.lift()
            self.settings_window.focus_force()
            return

        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        settings_width = min(680, max(520, screen_width - 40))
        settings_height = 380
        x = max(0, (screen_width - settings_width) // 2)
        y = max(0, (screen_height - settings_height) // 2)
        settings = tk.Toplevel(self.root)
        self.settings_window = settings
        settings.title("模型设置")
        settings.geometry(f"{settings_width}x{settings_height}+{x}+{y}")
        settings.minsize(520, 340)
        settings.configure(bg="#f0f0f0")
        settings.transient(self.root)
        settings.attributes("-topmost", self.topmost)

        def close_settings():
            if settings.winfo_exists():
                settings.destroy()
            self.settings_window = None

        settings.protocol("WM_DELETE_WINDOW", close_settings)
        canvas = tk.Canvas(settings, highlightthickness=0, bg="#f0f0f0")
        vertical = ttk.Scrollbar(settings, orient="vertical", command=canvas.yview)
        horizontal = ttk.Scrollbar(settings, orient="horizontal", command=canvas.xview)
        canvas.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        vertical.pack(side="right", fill="y")
        horizontal.pack(side="bottom", fill="x")
        canvas.pack(fill="both", expand=True)
        dialog = tk.Frame(canvas, bg="#f0f0f0")
        canvas.create_window((0, 0), window=dialog, anchor="nw")
        dialog.bind("<Configure>", lambda event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<MouseWheel>", lambda event: canvas.yview_scroll(-int(event.delta / 120), "units"))
        available = [name for name in ("pi", "opencode", "copilot", "auggie") if shutil.which(name)]
        available.append("自定义接口")
        variables = {name: tk.StringVar(value=str(self.ai_settings.get(name, default)))
                     for name, default in (("cli", "pi"), ("model", "github-copilot/gpt-6-luna"),
                         ("level", "low"), ("interval", 180), ("range_minutes", 5),
                         ("api_url", ""), ("api_key", ""))}
        fields = (("CLI", "cli", available),
                  ("模型", "model", ["github-copilot/gpt-6-luna", "github-copilot/gpt-6.1-terra", "github-copilot/gemini-4-hydrogen"]),
                  ("level（pi/OpenCode/Copilot）", "level", ["off", "minimal", "low", "medium", "high", "xhigh"]),
                  ("接口地址（OpenAI 兼容）", "api_url", []),
                  ("API Key（仅本次运行）", "api_key", []),
                  ("请求间隔（秒）", "interval", []),
                  ("内容范围（分钟；0 为全文）", "range_minutes", ["0", "1", "3", "5", "10"]))
        dialog.columnconfigure(1, weight=1)
        error_label = tk.Label(dialog, text="", fg="#b00020", bg="#f0f0f0", anchor="w")
        for row, (label, key, values) in enumerate(fields):
            tk.Label(dialog, text=label).grid(row=row, column=0, sticky="w", padx=8, pady=4)
            if values:
                ttk.Combobox(dialog, textvariable=variables[key], values=values,
                             state="normal" if key == "model" else "readonly", width=25).grid(row=row, column=1, sticky="ew", padx=8, pady=2)
            else:
                ttk.Entry(dialog, textvariable=variables[key], width=25,
                          show="*" if key == "api_key" else "").grid(row=row, column=1, sticky="ew", padx=8, pady=2)
        def save():
            try:
                settings = {key: value.get().strip() for key, value in variables.items()}
                settings["interval"] = float(settings["interval"])
                settings["range_minutes"] = int(settings["range_minutes"])
                if not math.isfinite(settings["interval"]) or settings["interval"] < 1 or settings["range_minutes"] not in (0, 1, 3, 5, 10):
                    raise ValueError("间隔至少为 1 秒，内容范围无效")
                if settings["cli"] not in available or not settings["model"]:
                    raise ValueError("请选择已安装 CLI 并填写模型")
                if settings["cli"] == "自定义接口" and not settings["api_url"].startswith("https://"):
                    raise ValueError("自定义接口地址必须使用 HTTPS")
                if self.on_ai_settings:
                    self.on_ai_settings(settings)
            except (ValueError, OSError) as error:
                error_label.config(text=str(error))
                return
            self.ai_settings = settings
            close_settings()
        error_label.grid(row=len(fields), column=0, columnspan=2, sticky="ew", padx=8)
        buttons = tk.Frame(dialog, bg="#f0f0f0")
        buttons.grid(row=len(fields) + 1, column=0, columnspan=2, pady=4)
        ttk.Button(buttons, text="保存", command=save).pack(side="left", padx=4)
        ttk.Button(buttons, text="返回", command=close_settings).pack(side="left", padx=4)

    def _resize_wrap(self, event):
        if event.widget is self.root and event.width > 100:
            width = max(80, event.width - 2 * self.padding - 32)
            self.original.configure(wraplength=width)
            self.translation.configure(wraplength=width)

    def _on_text_key(self, event):
        if event.keysym in ("Up", "Down", "Prior", "Next", "Home", "End", "Left", "Right"):
            return None
        if (event.state & 4) and event.keysym.lower() in ("c", "a"):
            return None
        return "break"

    def _on_scroll(self, first, last):
        self.history_scrollbar.set(first, last)
        self.history_at_bottom = float(last) >= 0.98

    def _start_move(self, event):
        edge = self._edge_at(event)
        if edge:
            return self._start_resize(event, edge)
        self._resize_edge = ""
        if isinstance(event.widget, (ttk.Scrollbar, ttk.Entry, ttk.Combobox, ttk.Button)):
            return None
        self._drag_offset = (event.x_root - self.root.winfo_x(), event.y_root - self.root.winfo_y())
        return "break"

    def _on_move(self, event):
        if self._resize_edge:
            return self._on_resize(event)
        if isinstance(event.widget, (ttk.Scrollbar, ttk.Entry, ttk.Combobox, ttk.Button)):
            return None
        x = event.x_root - self._drag_offset[0]
        y = event.y_root - self._drag_offset[1]
        self.root.geometry(f"{x:+d}{y:+d}")
        return "break"

    def set_status(self, text):
        self.status.config(text=text)

    def update_current(self, original, translated=""):
        self.current_english = original or ""
        self.current_translation = translated or ""
        self.original.config(text=self.current_english)
        self.translation.config(text=self.current_translation)

    def append_english(self, text):
        if text and text.strip():
            cleaned = text.strip()
            if self.live_buffer == cleaned:
                return
            self.live_buffer = cleaned
            if not self.all_english or self.all_english[-1] != cleaned:
                self.all_english.append(cleaned)
            self.update_current(cleaned, "")

    def replace_history(self, items):
        metadata = list(self.history_metadata)
        old_offset = self.history_offset
        self.history = []
        self.history_metadata = []
        self.history_offset = old_offset
        self.history_text.delete("1.0", "end")
        for idx, (orig, trans) in enumerate(items):
            entry_metadata = metadata[idx] if idx < len(metadata) else None
            self._append_history_entry(idx, orig, trans, metadata=entry_metadata)

    def append_history(self, index, original, translated, metadata=None):
        self._append_history_entry(index, original, translated, metadata)

    def _append_history_entry(self, index, original, translated, metadata=None):
        self.history.append((original, translated))
        index = len(self.history) - 1
        metadata = metadata or {}
        self.history_metadata.append(metadata)
        if len(self.history) > self.max_history_records:
            self.history.pop(0)
            self.history_metadata.pop(0)
            self.history_offset += 1
            self.replace_history(list(self.history))
            return
        en_tag = f"en_{index}"
        zh_tag = f"zh_{index}"
        zh_display = translated if translated else t("ui.translating")
        start = metadata.get("start")
        end = metadata.get("end")
        prefix = (
            f"[{self._format_timestamp(start)}-{self._format_timestamp(end)}] "
            if start is not None and end is not None else ""
        )
        corrected = t("ui.corrected_marker") if metadata.get("corrected") else ""
        review = t("ui.review_marker") if metadata.get("review") else ""
        self.history_text.insert(
            "end", f"{prefix}{review}{corrected}{original}\n", ("en", en_tag)
        )
        self.history_text.insert("end", f"{zh_display}\n", ("zh", zh_tag))
        if self.history_at_bottom:
            self.history_text.see("end")

    def update_history(self, index, translated, version=None):
        if index >= len(self.history):
            return False
        metadata = self.history_metadata[index]
        if version is not None and version < metadata.get("version", 1):
            return False
        if version is not None:
            metadata["version"] = max(metadata.get("version", 1), version)
        if index < len(self.history):
            original, _ = self.history[index]
            self.history[index] = (original, translated)
        zh_tag = f"zh_{index}"
        ranges = self.history_text.tag_ranges(zh_tag)
        if ranges:
            self.history_text.delete(ranges[0], ranges[1])
            self.history_text.insert(ranges[0], f"{translated}\n", ("zh", zh_tag))
        return True

    def update_history_original(self, index, original, metadata=None, version=None):
        if index >= len(self.history):
            return False
        if metadata:
            current_version = self.history_metadata[index].get("version", 1)
            new_version = metadata.get("version", current_version)
        else:
            current_version = self.history_metadata[index].get("version", 1)
            new_version = version if version is not None else current_version
        if version is not None and version < current_version:
            return False
        if new_version < current_version:
            return False
        if index < len(self.history):
            old_translation = self.history[index][1]
            self.history[index] = (original, "")
            if metadata:
                previous_original = self.history_metadata[index].get("previous_original")
                previous_translation = self.history_metadata[index].get("previous_translation")
                self.history_metadata[index] = dict(metadata)
                if old_translation and old_translation != t("ui.translating"):
                    self.history_metadata[index].setdefault(
                        "previous_translation", old_translation
                    )
                if previous_original:
                    self.history_metadata[index].setdefault("previous_original", previous_original)
                if previous_translation:
                    self.history_metadata[index].setdefault("previous_translation", previous_translation)
        en_tag = f"en_{index}"
        ranges = self.history_text.tag_ranges(en_tag)
        if ranges:
            current_metadata = self.history_metadata[index]
            start = current_metadata.get("start")
            end = current_metadata.get("end")
            prefix = (
                f"[{self._format_timestamp(start)}-{self._format_timestamp(end)}] "
                if start is not None and end is not None else ""
            )
            self.history_text.delete(ranges[0], ranges[1])
            corrected = t("ui.corrected_marker") if current_metadata.get("corrected") else ""
            review = t("ui.review_marker") if current_metadata.get("review") else ""
            self.history_text.insert(
                ranges[0], f"{prefix}{review}{corrected}{original}\n", ("en", en_tag)
            )
        self.history_metadata[index]["version"] = new_version
        self.update_history(index, t("ui.translating"), version=new_version)
        return True

    def update_history_window(self, updates):
        """Apply a validated batch using one redraw to avoid row-by-row flashing."""
        if not updates:
            return False
        current_view = self.history_text.yview()
        was_at_bottom = self.history_at_bottom
        changed = False
        for item in updates:
            index = item["record_id"] - self.history_offset
            if not 0 <= index < len(self.history):
                continue
            current_metadata = self.history_metadata[index]
            version = item["version"]
            if version < current_metadata.get("version", 1):
                continue
            self.history[index] = (item["english"], item["chinese"])
            metadata = dict(current_metadata)
            metadata.update(item["metadata"])
            self.history_metadata[index] = metadata
            changed = True
        if changed:
            self.replace_history(list(self.history))
            if was_at_bottom:
                self.history_text.see("end")
            elif current_view:
                self.history_text.yview_moveto(current_view[0])
                self.history_at_bottom = False
        return changed

    def hold_history_translation(self, record_id):
        index = record_id - self.history_offset
        if not 0 <= index < len(self.history):
            return False
        self.history[index] = (self.history[index][0], "")
        zh_tag = f"zh_{index}"
        ranges = self.history_text.tag_ranges(zh_tag)
        if ranges:
            self.history_text.delete(ranges[0], ranges[1])
            self.history_text.insert(ranges[0], f"{t('ui.translating')}\n", ("zh", zh_tag))
        return True

    def mark_history_for_review(self, index):
        if index >= len(self.history):
            return False
        self.history_metadata[index]["review"] = True
        en_tag = f"en_{index}"
        ranges = self.history_text.tag_ranges(en_tag)
        if ranges:
            metadata = self.history_metadata[index]
            start = metadata.get("start")
            end = metadata.get("end")
            prefix = (
                f"[{self._format_timestamp(start)}-{self._format_timestamp(end)}] "
                if start is not None and end is not None else ""
            )
            original = self.history[index][0]
            corrected = t("ui.corrected_marker") if metadata.get("corrected") else ""
            self.history_text.delete(ranges[0], ranges[1])
            self.history_text.insert(
                ranges[0], f"{prefix}{t('ui.review_marker')}{corrected}{original}\n", ("en", en_tag)
            )
        return True

    @staticmethod
    def _format_timestamp(seconds):
        minutes, seconds = divmod(max(0.0, seconds), 60.0)
        hours, minutes = divmod(int(minutes), 60)
        if hours:
            return f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"
        return f"{minutes:02d}:{seconds:06.3f}"

    def toggle_topmost(self):
        self.topmost = not self.topmost
        self.root.attributes("-topmost", self.topmost)
        self.top_toggle.config(text=t("ui.unpin") if self.topmost else t("ui.pin"))
        self.set_status(t("ui.window_pinned") if self.topmost else t("ui.window_unpinned"))

    def copy_bilingual(self):
        text = self.full_history_text() if self.full_history_text else self.bilingual_text()
        if not text:
            self.set_status(t("ui.no_bilingual_history"))
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.root.update()
        self.set_status(t("ui.copied_bilingual", count=len(self.history)))

    def bilingual_text(self):
        lines = []
        for index, (original, translated) in enumerate(self.history):
            if not original.strip():
                continue
            metadata = self.history_metadata[index] if index < len(self.history_metadata) else {}
            start = metadata.get("start")
            end = metadata.get("end")
            prefix = (
                f"[{self._format_timestamp(start)}-{self._format_timestamp(end)}] "
                if start is not None and end is not None else ""
            )
            review = t("ui.review_marker") if metadata.get("review") else ""
            corrected = t("ui.corrected_marker") if metadata.get("corrected") else ""
            lines.append(f"{prefix}{review}{corrected}{t('ui.english_label')}{original.strip()}")
            previous_original = metadata.get("previous_original")
            previous_translation = metadata.get("previous_translation")
            if previous_original:
                lines.append(t("export.revision_english") + previous_original.strip())
            if previous_translation:
                lines.append(t("export.revision_chinese") + previous_translation.strip())
            if translated and translated.strip():
                lines.append(t("ui.chinese_label") + translated.strip())
            lines.append("")
        return "\n".join(lines).strip()

    def copy_english(self):
        lines = []
        for index, (original, _) in enumerate(self.history):
            if not original.strip():
                continue
            metadata = self.history_metadata[index] if index < len(self.history_metadata) else {}
            start = metadata.get("start")
            end = metadata.get("end")
            prefix = (
                f"[{self._format_timestamp(start)}-{self._format_timestamp(end)}] "
                if start is not None and end is not None else ""
            )
            review = t("ui.review_marker") if metadata.get("review") else ""
            corrected = t("ui.corrected_marker") if metadata.get("corrected") else ""
            lines.append(f"{prefix}{review}{corrected}{original.strip()}")
        records = lines
        text = "\n".join(records)
        if not text:
            self.set_status(t("ui.no_english_history"))
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.root.update()
        self.set_status(t("ui.copied_english", count=len(records)))

    def close(self):
        self.closed = True
        self.root.destroy()

    def run(self):
        self.root.mainloop()
