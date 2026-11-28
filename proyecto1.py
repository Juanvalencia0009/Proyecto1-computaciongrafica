"""Aplicacion de escritorio Visor de Imagenes desarrollada con Tkinter."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from procesamiento_imagenes import (
    AjustesImagen,
    cargar_imagen,
    generar_histogramas,
    guardar_imagen,
    procesar_imagen,
)


class VisorImagenes:
    """Gestiona la interfaz, el estado de edicion y la vista de imagen."""

    MAXIMO_HISTORIAL = 30

    def __init__(self, ventana: tk.Tk) -> None:
        """Inicializa el estado de la aplicación y construye la ventana."""
        self.ventana = ventana
        self.ventana.title("Visor de Imágenes")
        self.ventana.geometry("1320x820")
        self.ventana.minsize(1000, 680)
        self.ventana.configure(background="#eef2f6")

        self.original: np.ndarray | None = None
        self.segunda_imagen: np.ndarray | None = None
        self.resultado: np.ndarray | None = None
        self.formato_original = ""
        self.ruta_original: Path | None = None
        self.ajustes = AjustesImagen()
        self.historial: list[
            tuple[AjustesImagen, np.ndarray | None, str]
        ] = []
        self._after_id: str | None = None
        self._syncing = False
        self._selecting_region = False
        self._selection_start: tuple[int, int] | None = None
        self._selection_rectangle: int | None = None
        self._photo: ImageTk.PhotoImage | None = None
        self._display_box = (0, 0, 0, 0)
        self._side_window: int | None = None

        self.ruta_var = tk.StringVar()
        self.estado_var = tk.StringVar(value="Listo. Cargue una imagen para comenzar.")
        self.info_var = tk.StringVar(value="Sin imagen")
        self.segunda_ruta_var = tk.StringVar(value="No hay segunda imagen")

        self._crear_estilo()
        self._crear_variables()
        self._crear_interfaz()
        self._conectar_atajos()

    def _crear_estilo(self) -> None:
        """Define la paleta, tipografía y apariencia de los controles."""
        estilo = ttk.Style(self.ventana)
        try:
            estilo.theme_use("clam")
        except tk.TclError:
            pass
        estilo.configure("TFrame", background="#eef2f6")
        estilo.configure("Panel.TFrame", background="#ffffff")
        estilo.configure("Header.TFrame", background="#17324d")
        estilo.configure(
            "HeaderTitle.TLabel",
            background="#17324d",
            foreground="#ffffff",
            font=("Segoe UI", 18, "bold"),
        )
        estilo.configure(
            "HeaderSubtitle.TLabel",
            background="#17324d",
            foreground="#d6e5f2",
            font=("Segoe UI", 9),
        )
        estilo.configure(
            "TLabel",
            background="#eef2f6",
            foreground="#213547",
            font=("Segoe UI", 9),
        )
        estilo.configure(
            "Panel.TLabel",
            background="#ffffff",
            foreground="#213547",
            font=("Segoe UI", 9),
        )
        estilo.configure("TLabelframe", background="#ffffff")
        estilo.configure(
            "TLabelframe.Label",
            background="#ffffff",
            foreground="#17324d",
            font=("Segoe UI", 10, "bold"),
        )
        estilo.configure("TButton", font=("Segoe UI", 9), padding=(8, 5))
        estilo.configure("Accent.TButton", font=("Segoe UI", 9, "bold"))
        estilo.configure("TCheckbutton", background="#ffffff")
        estilo.configure("TEntry", padding=5)

    def _crear_variables(self) -> None:
        """Crea las variables Tkinter vinculadas a controles y estado."""
        self.brillo_var = tk.DoubleVar(value=1.0)
        self.contraste_var = tk.DoubleVar(value=1.0)
        self.rotacion_var = tk.DoubleVar(value=0.0)
        self.zoom_var = tk.DoubleVar(value=1.0)
        self.umbral_var = tk.IntVar(value=128)
        self.opacidad_var = tk.DoubleVar(value=50.0)
        self.zonas_claras_var = tk.BooleanVar(value=False)
        self.zonas_oscuras_var = tk.BooleanVar(value=False)
        self.binarizar_var = tk.BooleanVar(value=False)
        self.negativo_var = tk.BooleanVar(value=False)
        self.rgb_vars = [tk.BooleanVar(value=True) for _ in range(3)]
        self.cmy_vars = [tk.BooleanVar(value=True) for _ in range(3)]
        self.x_var = tk.StringVar(value="0")
        self.y_var = tk.StringVar(value="0")
        self.ancho_var = tk.StringVar(value="")
        self.alto_var = tk.StringVar(value="")

    def _crear_interfaz(self) -> None:
        """Distribuye el encabezado, visor, herramientas y barra de estado."""
        self.ventana.grid_rowconfigure(1, weight=1)
        self.ventana.grid_columnconfigure(0, weight=1)

        encabezado = ttk.Frame(self.ventana, style="Header.TFrame", padding=(18, 12))
        encabezado.grid(row=0, column=0, sticky="ew")
        ttk.Label(
            encabezado, text="Visor de Imágenes", style="HeaderTitle.TLabel"
        ).pack(anchor="w")
        ttk.Label(
            encabezado,
            text="Carga, transforma, analiza y fusiona imágenes",
            style="HeaderSubtitle.TLabel",
        ).pack(anchor="w", pady=(2, 0))

        cuerpo = ttk.Frame(self.ventana, padding=(12, 10, 12, 4))
        cuerpo.grid(row=1, column=0, sticky="nsew")
        cuerpo.grid_rowconfigure(1, weight=1)
        cuerpo.grid_columnconfigure(0, weight=1)

        barra_archivos = ttk.Frame(cuerpo, style="Panel.TFrame", padding=9)
        barra_archivos.grid(row=0, column=0, sticky="ew", pady=(0, 9))
        barra_archivos.grid_columnconfigure(1, weight=1)
        ttk.Label(barra_archivos, text="Imagen:", style="Panel.TLabel").grid(
            row=0, column=0, padx=(0, 8)
        )
        ttk.Entry(barra_archivos, textvariable=self.ruta_var).grid(
            row=0, column=1, sticky="ew", padx=(0, 8)
        )
        ttk.Button(barra_archivos, text="Explorar...", command=self.explorar_imagen).grid(
            row=0, column=2, padx=(0, 6)
        )
        ttk.Button(
            barra_archivos,
            text="Cargar imagen",
            style="Accent.TButton",
            command=self.cargar_imagen_seleccionada,
        ).grid(row=0, column=3)

        paneles = ttk.Panedwindow(cuerpo, orient=tk.HORIZONTAL)
        paneles.grid(row=1, column=0, sticky="nsew")

        visor = ttk.Frame(paneles, style="Panel.TFrame", padding=8)
        visor.grid_rowconfigure(0, weight=1)
        visor.grid_columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(
            visor,
            background="#111820",
            highlightthickness=0,
            cursor="crosshair",
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self._al_redimensionar_canvas)
        self.canvas.bind("<ButtonPress-1>", self._iniciar_arrastre)
        self.canvas.bind("<B1-Motion>", self._arrastrar_region)
        self.canvas.bind("<ButtonRelease-1>", self._finalizar_arrastre)

        lateral = ttk.Frame(paneles, style="Panel.TFrame", width=360)
        lateral.grid_rowconfigure(0, weight=1)
        lateral.grid_columnconfigure(0, weight=1)
        self.paneles_lateral = tk.Canvas(
            lateral, background="#ffffff", highlightthickness=0, width=350
        )
        barra = ttk.Scrollbar(
            lateral, orient=tk.VERTICAL, command=self.paneles_lateral.yview
        )
        self.paneles_lateral.configure(yscrollcommand=barra.set)
        self.paneles_lateral.grid(row=0, column=0, sticky="nsew")
        barra.grid(row=0, column=1, sticky="ns")
        self.panel_lateral = ttk.Frame(self.paneles_lateral, padding=10)
        self._side_window = self.paneles_lateral.create_window(
            (0, 0), window=self.panel_lateral, anchor="nw"
        )
        self.panel_lateral.bind("<Configure>", self._actualizar_scrollregion)
        self.paneles_lateral.bind("<Configure>", self._ajustar_ancho_panel)
        self.paneles_lateral.bind("<MouseWheel>", self._rueda_panel_lateral)
        self.panel_lateral.bind("<MouseWheel>", self._rueda_panel_lateral)
        self._crear_controles()
        paneles.add(visor, weight=4)
        paneles.add(lateral, weight=0)

        estado = ttk.Frame(self.ventana, padding=(12, 5, 12, 9))
        estado.grid(row=2, column=0, sticky="ew")
        estado.grid_columnconfigure(0, weight=1)
        ttk.Label(estado, textvariable=self.estado_var).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(estado, textvariable=self.info_var).grid(
            row=0, column=1, sticky="e"
        )

    def _crear_controles(self) -> None:
        """Construye las secciones del panel lateral de herramientas."""
        self._crear_seccion_ajustes()
        self._crear_seccion_zoom()
        self._crear_seccion_filtros()
        self._crear_seccion_fusion()
        self._crear_seccion_acciones()

    def _crear_seccion_ajustes(self) -> None:
        """Agrega controles para brillo, contraste y ángulo de rotación."""
        marco = ttk.LabelFrame(self.panel_lateral, text="Ajustes", padding=(10, 7))
        marco.pack(fill="x", pady=(0, 8))
        self._agregar_escala(
            marco, "Brillo", self.brillo_var, 0.2, 2.5, 0.05, self._actualizar_ajustes
        )
        self._agregar_escala(
            marco,
            "Contraste",
            self.contraste_var,
            0.2,
            3.0,
            0.05,
            self._actualizar_ajustes,
        )
        self._agregar_escala(
            marco,
            "Rotación (grados)",
            self.rotacion_var,
            0,
            360,
            1,
            self._actualizar_ajustes,
        )

    def _crear_seccion_zoom(self) -> None:
        """Agrega el zoom y los controles para definir una región de interés."""
        marco = ttk.LabelFrame(
            self.panel_lateral, text="Zoom y región", padding=(10, 7)
        )
        marco.pack(fill="x", pady=(0, 8))
        self._agregar_escala(
            marco, "Zoom", self.zoom_var, 1.0, 4.0, 0.1, self._actualizar_ajustes
        )

        ttk.Label(
            marco,
            text="Inicio X/Y y tamaño de la región (en píxeles):",
            style="Panel.TLabel",
        ).pack(anchor="w", pady=(2, 4))
        entradas = ttk.Frame(marco, style="Panel.TFrame")
        entradas.pack(fill="x")
        campos = (
            ("X", self.x_var),
            ("Y", self.y_var),
            ("Ancho", self.ancho_var),
            ("Alto", self.alto_var),
        )
        for columna, (nombre, variable) in enumerate(campos):
            celda = ttk.Frame(entradas, style="Panel.TFrame")
            celda.grid(row=0, column=columna, sticky="ew", padx=(0, 4))
            ttk.Label(celda, text=nombre, style="Panel.TLabel").pack(anchor="w")
            ttk.Entry(celda, textvariable=variable, width=7).pack(fill="x")
            entradas.grid_columnconfigure(columna, weight=1)

        botones = ttk.Frame(marco, style="Panel.TFrame")
        botones.pack(fill="x", pady=(7, 0))
        ttk.Button(botones, text="Aplicar región", command=self.aplicar_region).pack(
            side="left", fill="x", expand=True, padx=(0, 4)
        )
        ttk.Button(
            botones, text="Seleccionar con mouse", command=self.iniciar_seleccion
        ).pack(side="left", fill="x", expand=True)
        ttk.Button(marco, text="Quitar región", command=self.quitar_region).pack(
            fill="x", pady=(5, 0)
        )

    def _crear_seccion_filtros(self) -> None:
        """Agrega filtros binarios, resaltado y selección de canales de color."""
        marco = ttk.LabelFrame(
            self.panel_lateral, text="Filtros y canales", padding=(10, 7)
        )
        marco.pack(fill="x", pady=(0, 8))

        ttk.Checkbutton(
            marco,
            text="Resaltar zonas claras",
            variable=self.zonas_claras_var,
            command=self._actualizar_ajustes,
        ).pack(anchor="w")
        ttk.Checkbutton(
            marco,
            text="Resaltar zonas oscuras",
            variable=self.zonas_oscuras_var,
            command=self._actualizar_ajustes,
        ).pack(anchor="w")
        ttk.Checkbutton(
            marco,
            text="Binarizar",
            variable=self.binarizar_var,
            command=self._actualizar_ajustes,
        ).pack(anchor="w")
        self._agregar_escala(
            marco,
            "Umbral de binarización",
            self.umbral_var,
            0,
            255,
            1,
            self._actualizar_ajustes,
        )
        ttk.Checkbutton(
            marco,
            text="Negativo",
            variable=self.negativo_var,
            command=self._actualizar_ajustes,
        ).pack(anchor="w", pady=(2, 4))

        ttk.Label(marco, text="Canales RGB", style="Panel.TLabel").pack(anchor="w")
        self._agregar_checkboxes_canales(
            marco, ("Rojo", "Verde", "Azul"), self.rgb_vars
        )
        ttk.Label(marco, text="Canales CMY", style="Panel.TLabel").pack(
            anchor="w", pady=(5, 0)
        )
        self._agregar_checkboxes_canales(
            marco, ("Cian", "Magenta", "Amarillo"), self.cmy_vars
        )

    def _agregar_checkboxes_canales(
        self,
        padre: ttk.Widget,
        nombres: tuple[str, str, str],
        variables: list[tk.BooleanVar],
    ) -> None:
        """Crea una fila de casillas asociadas a los canales indicados."""
        fila = ttk.Frame(padre, style="Panel.TFrame")
        fila.pack(fill="x")
        for nombre, variable in zip(nombres, variables):
            ttk.Checkbutton(
                fila,
                text=nombre,
                variable=variable,
                command=self._actualizar_ajustes,
            ).pack(side="left", padx=(0, 6))

    def _crear_seccion_fusion(self) -> None:
        """Agrega la selección de una segunda imagen y su control de opacidad."""
        marco = ttk.LabelFrame(
            self.panel_lateral, text="Fusión de imágenes", padding=(10, 7)
        )
        marco.pack(fill="x", pady=(0, 8))
        ttk.Button(
            marco, text="Elegir segunda imagen", command=self.elegir_segunda_imagen
        ).pack(fill="x")
        ttk.Label(
            marco,
            textvariable=self.segunda_ruta_var,
            style="Panel.TLabel",
            wraplength=290,
        ).pack(anchor="w", pady=(4, 2))
        self._agregar_escala(
            marco,
            "Opacidad de la segunda imagen (%)",
            self.opacidad_var,
            0,
            100,
            1,
            self._actualizar_ajustes,
        )
        ttk.Button(
            marco, text="Quitar segunda imagen", command=self.quitar_segunda_imagen
        ).pack(fill="x", pady=(2, 0))

    def _crear_seccion_acciones(self) -> None:
        """Agrega botones para histogramas, historial, restauración y guardado."""
        marco = ttk.LabelFrame(self.panel_lateral, text="Acciones", padding=(10, 7))
        marco.pack(fill="x", pady=(0, 8))
        ttk.Button(
            marco, text="Ver histogramas RGB y gris", command=self.mostrar_histogramas
        ).pack(fill="x", pady=2)
        ttk.Button(
            marco, text="Deshacer último cambio", command=self.deshacer
        ).pack(fill="x", pady=2)
        ttk.Button(
            marco, text="Restaurar original", command=self.restaurar
        ).pack(fill="x", pady=2)
        ttk.Button(
            marco,
            text="Guardar imagen modificada",
            style="Accent.TButton",
            command=self.guardar_resultado,
        ).pack(fill="x", pady=(4, 2))

    def _agregar_escala(
        self,
        padre: ttk.Widget,
        titulo: str,
        variable: tk.Variable,
        minimo: float,
        maximo: float,
        resolucion: float,
        comando: Callable[[str], None],
    ) -> None:
        """Crea un deslizador Tkinter y lo enlaza con su variable y callback."""
        ttk.Label(padre, text=titulo, style="Panel.TLabel").pack(
            anchor="w", pady=(3, 0)
        )
        tk.Scale(
            padre,
            variable=variable,
            from_=minimo,
            to=maximo,
            resolution=resolucion,
            orient=tk.HORIZONTAL,
            showvalue=True,
            length=260,
            command=comando,
            background="#ffffff",
            highlightthickness=0,
            troughcolor="#d9e3ed",
            activebackground="#3478a8",
        ).pack(fill="x")

    def _conectar_atajos(self) -> None:
        """Asocia atajos de teclado con las acciones principales."""
        self.ventana.bind("<Control-o>", lambda _evento: self.explorar_y_cargar())
        self.ventana.bind("<Control-s>", lambda _evento: self.guardar_resultado())
        self.ventana.bind("<Control-z>", lambda _evento: self.deshacer())
        self.ventana.bind("<Control-r>", lambda _evento: self.restaurar())

    def explorar_imagen(self) -> None:
        """Abre el selector de archivos y deja la ruta elegida en el campo."""
        ruta = filedialog.askopenfilename(
            title="Seleccione una imagen",
            filetypes=[
                ("Imágenes", "*.jpg *.jpeg *.png *.bmp"),
                ("Todos los archivos", "*.*"),
            ],
        )
        if ruta:
            self.ruta_var.set(ruta)
            self.estado_var.set("Imagen seleccionada. Pulse Cargar imagen.")

    def explorar_y_cargar(self) -> None:
        """Abre el selector de archivos y carga de inmediato la imagen elegida."""
        ruta = filedialog.askopenfilename(
            title="Seleccione una imagen",
            filetypes=[
                ("Imágenes", "*.jpg *.jpeg *.png *.bmp"),
                ("Todos los archivos", "*.*"),
            ],
        )
        if ruta:
            self.ruta_var.set(ruta)
            self.cargar_imagen_seleccionada()

    def cargar_imagen_seleccionada(self) -> None:
        """Carga la ruta escrita, reinicia los ajustes y muestra la imagen."""
        nombre = self.ruta_var.get().strip().strip('"')
        if not nombre:
            messagebox.showwarning(
                "Seleccione una imagen",
                "Escriba una ruta o use el botón Explorar.",
                parent=self.ventana,
            )
            return
        try:
            pixeles, formato = cargar_imagen(nombre)
        except (FileNotFoundError, OSError, ValueError) as error:
            messagebox.showerror(
                "No se pudo cargar la imagen", str(error), parent=self.ventana
            )
            self.estado_var.set("Error al cargar la imagen.")
            return

        if self._after_id is not None:
            self.ventana.after_cancel(self._after_id)
            self._after_id = None
        self.original = pixeles
        self.formato_original = formato
        self.ruta_original = Path(nombre).expanduser()
        self.segunda_imagen = None
        self.segunda_ruta_var.set("No hay segunda imagen")
        self.historial.clear()
        self.ajustes = AjustesImagen()
        self._sincronizar_controles()
        self._actualizar_resultado()
        self.estado_var.set(f"Imagen cargada: {self.ruta_original.name}")

    def elegir_segunda_imagen(self) -> None:
        """Carga la segunda imagen y registra el estado previo para deshacer."""
        ruta = filedialog.askopenfilename(
            title="Seleccione la segunda imagen",
            filetypes=[
                ("Imágenes", "*.jpg *.jpeg *.png *.bmp"),
                ("Todos los archivos", "*.*"),
            ],
        )
        if not ruta:
            return
        try:
            pixeles, _formato = cargar_imagen(ruta)
        except (FileNotFoundError, OSError, ValueError) as error:
            messagebox.showerror(
                "No se pudo cargar la segunda imagen",
                str(error),
                parent=self.ventana,
            )
            return

        self._guardar_estado_actual()
        self.segunda_imagen = pixeles
        self.segunda_ruta_var.set(Path(ruta).name)
        self._actualizar_resultado()
        self.estado_var.set("Segunda imagen cargada para la fusión.")

    def quitar_segunda_imagen(self) -> None:
        """Retira la imagen secundaria y actualiza la fusión mostrada."""
        if self.segunda_imagen is None:
            return
        self._guardar_estado_actual()
        self.segunda_imagen = None
        self.segunda_ruta_var.set("No hay segunda imagen")
        self._actualizar_resultado()
        self.estado_var.set("Se quitó la segunda imagen.")

    def _leer_ajustes(self) -> AjustesImagen:
        """Copia los valores actuales de la interfaz a un objeto de ajustes."""
        return AjustesImagen(
            brillo=float(self.brillo_var.get()),
            contraste=float(self.contraste_var.get()),
            rotacion=float(self.rotacion_var.get()),
            zoom=float(self.zoom_var.get()),
            region=self.ajustes.region,
            zonas_claras=bool(self.zonas_claras_var.get()),
            zonas_oscuras=bool(self.zonas_oscuras_var.get()),
            canales_rgb=tuple(bool(variable.get()) for variable in self.rgb_vars),
            canales_cmy=tuple(bool(variable.get()) for variable in self.cmy_vars),
            binarizar=bool(self.binarizar_var.get()),
            umbral=int(self.umbral_var.get()),
            negativo=bool(self.negativo_var.get()),
            opacidad_fusion=float(self.opacidad_var.get()) / 100.0,
        )

    def _actualizar_ajustes(self, _valor: str | None = None) -> None:
        """Registra los controles modificados y programa el reprocesamiento."""
        if self._syncing:
            return
        self._guardar_ajustes(self._leer_ajustes())

    def _guardar_estado_actual(self) -> None:
        """Añade los ajustes e imagen secundaria al historial limitado."""
        estado = (
            self.ajustes,
            self.segunda_imagen,
            self.segunda_ruta_var.get(),
        )
        self.historial.append(estado)
        if len(self.historial) > self.MAXIMO_HISTORIAL:
            del self.historial[0]

    def _guardar_ajustes(self, nuevos: AjustesImagen) -> None:
        """Guarda el estado anterior y aplica los nuevos ajustes si cambiaron."""
        if nuevos == self.ajustes:
            return
        self._guardar_estado_actual()
        self.ajustes = nuevos
        self._programar_actualizacion()

    def _programar_actualizacion(self) -> None:
        """Agrupa cambios rápidos para evitar procesar por cada evento del control."""
        if self.original is None:
            return
        if self._after_id is not None:
            self.ventana.after_cancel(self._after_id)
        self._after_id = self.ventana.after(35, self._actualizar_resultado)

    def _actualizar_resultado(self) -> None:
        """Procesa desde la imagen original y actualiza la vista y su información."""
        self._after_id = None
        if self.original is None:
            return
        try:
            self.resultado = procesar_imagen(
                self.original, self.ajustes, self.segunda_imagen
            )
        except (ValueError, cv2.error) as error:
            self.estado_var.set(f"No se pudo procesar la imagen: {error}")
            return
        self._dibujar_imagen()
        alto, ancho = self.original.shape[:2]
        self.info_var.set(
            f"{ancho} × {alto} px  |  {self.formato_original}  |  RGB"
        )
        self.estado_var.set("Vista actualizada.")

    def _dibujar_imagen(self) -> None:
        """Ajusta la vista previa al Canvas conservando la proporción original."""
        self.canvas.delete("all")
        if self.resultado is None:
            self._photo = None
            self._display_box = (0, 0, 0, 0)
            self.canvas.create_text(
                max(1, self.canvas.winfo_width() // 2),
                max(1, self.canvas.winfo_height() // 2),
                text="Cargue una imagen para visualizarla",
                fill="#d2dde7",
                font=("Segoe UI", 15),
            )
            return

        alto_canvas = max(1, self.canvas.winfo_height())
        ancho_canvas = max(1, self.canvas.winfo_width())
        alto_imagen, ancho_imagen = self.resultado.shape[:2]
        escala = min(
            (ancho_canvas - 20) / ancho_imagen,
            (alto_canvas - 20) / alto_imagen,
        )
        escala = max(0.01, escala)
        ancho_vista = max(1, round(ancho_imagen * escala))
        alto_vista = max(1, round(alto_imagen * escala))
        vista = Image.fromarray(self.resultado).resize(
            (ancho_vista, alto_vista), Image.Resampling.LANCZOS
        )
        self._photo = ImageTk.PhotoImage(vista)
        x = (ancho_canvas - ancho_vista) // 2
        y = (alto_canvas - alto_vista) // 2
        self._display_box = (x, y, ancho_vista, alto_vista)
        self.canvas.create_image(x, y, image=self._photo, anchor=tk.NW, tags="imagen")

    def _al_redimensionar_canvas(self, _evento: tk.Event) -> None:
        """Vuelve a dibujar la vista previa cuando cambia el tamaño del Canvas."""
        self._dibujar_imagen()

    def aplicar_region(self) -> None:
        """Valida X/Y/ancho/alto y aplica la región expresada en píxeles."""
        if self.original is None:
            self._pedir_imagen()
            return
        try:
            x = int(self.x_var.get())
            y = int(self.y_var.get())
            ancho = int(self.ancho_var.get())
            alto = int(self.alto_var.get())
        except ValueError:
            messagebox.showwarning(
                "Coordenadas inválidas",
                "X, Y, ancho y alto deben ser números enteros.",
                parent=self.ventana,
            )
            return

        alto_imagen, ancho_imagen = self.original.shape[:2]
        if (
            x < 0
            or y < 0
            or ancho < 1
            or alto < 1
            or x + ancho > ancho_imagen
            or y + alto > alto_imagen
        ):
            messagebox.showwarning(
                "Región fuera de la imagen",
                f"Use X entre 0 y {ancho_imagen - 1}, Y entre 0 y "
                f"{alto_imagen - 1}, y un ancho/alto que no exceda la imagen.",
                parent=self.ventana,
            )
            return

        region = (x, y, x + ancho, y + alto)
        self._guardar_ajustes(replace(self.ajustes, region=region))
        self.estado_var.set(f"Región aplicada: X={x}, Y={y}, {ancho} × {alto} px.")

    def iniciar_seleccion(self) -> None:
        """Activa el modo de selección con mouse sobre la imagen del Canvas."""
        if self.original is None:
            self._pedir_imagen()
            return
        self._selection_start = None
        self._selection_rectangle = None
        self._selecting_region = True
        self.canvas.configure(cursor="crosshair")
        self._guardar_ajustes(replace(self.ajustes, region=None, zoom=1.0))
        self._set_entry_values(0, 0, self.original.shape[1], self.original.shape[0])
        self.zoom_var.set(1.0)
        self.estado_var.set(
            "Arrastre sobre la imagen para seleccionar una región; Esc cancela."
        )
        self.ventana.bind("<Escape>", self._cancelar_seleccion)

    def _iniciar_arrastre(self, evento: tk.Event) -> None:
        """Marca el inicio del arrastre y crea el rectángulo de selección."""
        if not self._selecting_region:
            return
        self._selection_start = (evento.x, evento.y)
        if self._selection_rectangle is not None:
            self.canvas.delete(self._selection_rectangle)
        self._selection_rectangle = self.canvas.create_rectangle(
            evento.x,
            evento.y,
            evento.x,
            evento.y,
            outline="#00e5ff",
            width=2,
            dash=(5, 3),
        )

    def _arrastrar_region(self, evento: tk.Event) -> None:
        """Actualiza el rectángulo mientras el usuario arrastra el mouse."""
        if not self._selecting_region or self._selection_rectangle is None:
            return
        self.canvas.coords(
            self._selection_rectangle,
            self._selection_start[0],
            self._selection_start[1],
            evento.x,
            evento.y,
        )

    def _finalizar_arrastre(self, evento: tk.Event) -> None:
        """Convierte el rectángulo seleccionado en coordenadas de la imagen."""
        if not self._selecting_region or self._selection_start is None:
            return
        inicio = self._punto_canvas_a_imagen(*self._selection_start)
        final = self._punto_canvas_a_imagen(evento.x, evento.y)
        self._selecting_region = False
        self._selection_start = None
        self.canvas.configure(cursor="crosshair")
        self.ventana.unbind("<Escape>")
        if self._selection_rectangle is not None:
            self.canvas.delete(self._selection_rectangle)
            self._selection_rectangle = None

        x0, x1 = sorted((inicio[0], final[0]))
        y0, y1 = sorted((inicio[1], final[1]))
        if x1 <= x0 or y1 <= y0:
            self.estado_var.set("La región seleccionada es demasiado pequeña.")
            return
        alto, ancho = self.original.shape[:2]
        x1 = min(ancho, x1 + 1)
        y1 = min(alto, y1 + 1)
        self._set_entry_values(x0, y0, x1 - x0, y1 - y0)
        self._guardar_ajustes(replace(self.ajustes, region=(x0, y0, x1, y1)))
        self.estado_var.set("Región seleccionada y ampliada.")

    def _punto_canvas_a_imagen(self, x: int, y: int) -> tuple[int, int]:
        """Mapea un punto visible a píxeles de imagen y limita sus coordenadas."""
        if self.resultado is None:
            return 0, 0
        izquierda, arriba, ancho_vista, alto_vista = self._display_box
        alto, ancho = self.resultado.shape[:2]
        if ancho_vista <= 0 or alto_vista <= 0:
            return 0, 0
        x_imagen = round((x - izquierda) * ancho / ancho_vista)
        y_imagen = round((y - arriba) * alto / alto_vista)
        return (
            min(max(x_imagen, 0), ancho - 1),
            min(max(y_imagen, 0), alto - 1),
        )

    def _cancelar_seleccion(self, _evento: tk.Event | None = None) -> None:
        """Cancela el modo de selección y elimina el rectángulo temporal."""
        self._selecting_region = False
        self._selection_start = None
        if self._selection_rectangle is not None:
            self.canvas.delete(self._selection_rectangle)
            self._selection_rectangle = None
        self.ventana.unbind("<Escape>")
        self.estado_var.set("Selección de región cancelada.")

    def quitar_region(self) -> None:
        """Elimina el recorte activo, restablece el zoom y actualiza las entradas."""
        self._guardar_ajustes(replace(self.ajustes, region=None, zoom=1.0))
        if self.original is not None:
            self._set_entry_values(0, 0, self.original.shape[1], self.original.shape[0])
        self.zoom_var.set(1.0)

    def _set_entry_values(self, x: int, y: int, ancho: int, alto: int) -> None:
        """Sincroniza las coordenadas y dimensiones con los campos de texto."""
        self.x_var.set(str(x))
        self.y_var.set(str(y))
        self.ancho_var.set(str(ancho))
        self.alto_var.set(str(alto))

    def deshacer(self) -> None:
        """Recupera el ajuste y la imagen secundaria del último estado guardado."""
        if not self.historial:
            self.estado_var.set("No hay cambios para deshacer.")
            return
        self.ajustes, self.segunda_imagen, ruta_segunda = self.historial.pop()
        self.segunda_ruta_var.set(ruta_segunda)
        self._sincronizar_controles()
        self._actualizar_resultado()
        self.estado_var.set("Se deshizo el último cambio.")

    def restaurar(self) -> None:
        """Restaura la imagen original y reinicia filtros, zoom y fusión."""
        if self.original is None:
            self._pedir_imagen()
            return
        self._guardar_estado_actual()
        self.ajustes = AjustesImagen()
        self.segunda_imagen = None
        self.segunda_ruta_var.set("No hay segunda imagen")
        self._sincronizar_controles()
        self._actualizar_resultado()
        self.estado_var.set("Imagen restaurada a su estado original.")

    def _sincronizar_controles(self) -> None:
        """Actualiza los widgets para reflejar el objeto de ajustes vigente."""
        self._syncing = True
        try:
            self.brillo_var.set(self.ajustes.brillo)
            self.contraste_var.set(self.ajustes.contraste)
            self.rotacion_var.set(self.ajustes.rotacion)
            self.zoom_var.set(self.ajustes.zoom)
            self.umbral_var.set(self.ajustes.umbral)
            self.opacidad_var.set(self.ajustes.opacidad_fusion * 100)
            self.zonas_claras_var.set(self.ajustes.zonas_claras)
            self.zonas_oscuras_var.set(self.ajustes.zonas_oscuras)
            self.binarizar_var.set(self.ajustes.binarizar)
            self.negativo_var.set(self.ajustes.negativo)
            for variable, activo in zip(self.rgb_vars, self.ajustes.canales_rgb):
                variable.set(activo)
            for variable, activo in zip(self.cmy_vars, self.ajustes.canales_cmy):
                variable.set(activo)
            if self.ajustes.region is None:
                if self.original is not None:
                    self._set_entry_values(
                        0, 0, self.original.shape[1], self.original.shape[0]
                    )
            else:
                x0, y0, x1, y1 = self.ajustes.region
                self._set_entry_values(x0, y0, x1 - x0, y1 - y0)
        finally:
            self._syncing = False

    def guardar_resultado(self) -> None:
        """Pide una ruta y exporta el resultado procesado en el formato elegido."""
        if self.original is None:
            self._pedir_imagen()
            return
        if self._after_id is not None:
            self.ventana.after_cancel(self._after_id)
            self._after_id = None
        self._actualizar_resultado()
        if self.resultado is None:
            return

        ruta = filedialog.asksaveasfilename(
            title="Guardar imagen modificada",
            defaultextension=".png",
            filetypes=[
                ("PNG", "*.png"),
                ("JPEG", "*.jpg *.jpeg"),
                ("BMP", "*.bmp"),
            ],
        )
        if not ruta:
            return
        try:
            guardar_imagen(self.resultado, ruta)
        except (OSError, ValueError) as error:
            messagebox.showerror(
                "No se pudo guardar la imagen", str(error), parent=self.ventana
            )
            return
        messagebox.showinfo(
            "Imagen guardada",
            f"La imagen se guardó correctamente en:\n{ruta}",
            parent=self.ventana,
        )
        self.estado_var.set(f"Imagen guardada: {Path(ruta).name}")

    def mostrar_histogramas(self) -> None:
        """Calcula y presenta histogramas RGB e intensidad en una ventana aparte."""
        if self.original is None:
            self._pedir_imagen()
            return
        if self._after_id is not None:
            self.ventana.after_cancel(self._after_id)
            self._after_id = None
        self._actualizar_resultado()
        if self.resultado is None:
            return

        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        datos = generar_histogramas(self.resultado)
        ventana_hist = tk.Toplevel(self.ventana)
        ventana_hist.title("Histogramas RGB e intensidad")
        ventana_hist.geometry("920x680")
        figura = Figure(figsize=(9, 6.4), dpi=100, facecolor="white")
        ejes = figura.subplots(2, 2)
        niveles = np.arange(256)
        estilos = (
            ("Rojo", "#e53935"),
            ("Verde", "#43a047"),
            ("Azul", "#1e88e5"),
            ("Intensidad", "#455a64"),
        )
        for eje, (nombre, color) in zip(ejes.flat, estilos):
            eje.plot(niveles, datos[nombre], color=color, linewidth=1.2)
            eje.set_title(f"Canal {nombre}")
            eje.set_xlim(0, 255)
            eje.set_xlabel("Nivel de intensidad")
            eje.set_ylabel("Número de píxeles")
            eje.grid(alpha=0.2)
        figura.tight_layout(pad=2)
        lienzo = FigureCanvasTkAgg(figura, master=ventana_hist)
        lienzo.draw()
        lienzo.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _pedir_imagen(self) -> None:
        """Informa al usuario que debe cargar una imagen antes de continuar."""
        messagebox.showinfo(
            "Cargue una imagen",
            "Primero seleccione y cargue una imagen.",
            parent=self.ventana,
        )

    def _actualizar_scrollregion(self, _evento: tk.Event) -> None:
        """Ajusta el área desplazable al tamaño real del panel de controles."""
        self.paneles_lateral.configure(scrollregion=self.paneles_lateral.bbox("all"))

    def _ajustar_ancho_panel(self, evento: tk.Event) -> None:
        """Adapta el ancho del contenido al ancho visible del Canvas lateral."""
        if self._side_window is not None:
            self.paneles_lateral.itemconfigure(self._side_window, width=evento.width)

    def _rueda_panel_lateral(self, evento: tk.Event) -> None:
        """Desplaza verticalmente el panel lateral según la rueda del mouse."""
        self.paneles_lateral.yview_scroll(int(-evento.delta / 120), "units")


def main() -> None:
    """Crea la ventana raíz, instancia la aplicación e inicia el bucle Tkinter."""
    ventana = tk.Tk()
    VisorImagenes(ventana)
    ventana.mainloop()


if __name__ == "__main__":
    main()