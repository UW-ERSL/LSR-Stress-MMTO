"""
main_window.py
==============
The LSR MMTO window. It is PyTO-AD's MainWindow (viewer, sidebar, message panel) holding a
Project: File > New, Open, Save and Save As work on .mmto files through Project.load and
Project.save, so a project opened and saved with no edits is written back unchanged (once its
first save has copied into its folder what it uses).

A project lives in a folder of its own (project_folder.py): File > New makes the folder and
copies the STL into it, Save As copies everything into a new folder, and a database or an STL
chosen from elsewhere is copied in. Every save also writes the project's project script,
<name>_setup.py, again, so it always matches the project. The example projects in projects/ open as templates: Save
asks for a folder of your own, so the examples never change.

While no project is open, the 3D view holds the start page (StartPage): New, Open and the examples; the
side buttons, Run, Analyse, Export STL and Part / Design wait for a project.

The 3D view shows either the part (the Setup view: supports, loads, previews) or a design (the
Design view: a run's result, drawn by draw_design.py). Anything about the setup switches to the
Setup view; the design is kept until the next run, so Design in the top row always brings it back.
The top row also holds Run (Stop while a run goes), Analyse (the solid part analysed once in one
material), Export STL, the light / dark switch of the 3D view and View (PyTO-AD's Display Options:
the part's triangles, see-through, cuts); Snap, Measure and Ruler are in the status bar.

    python run_gui.py [project.mmto]        (from the repository folder)

The sidebar keeps PyTO-AD's Units, and adds Materials,
Formulation and Settings (materials_panel.py, formulation_panel.py, settings_panel.py) and
Supports and loads (supports_and_loads_panel.py). Picking with the
mouse is PyTO-AD's Structural Loads window; each Apply in it is adopted into the project.
"""
import json
import os
import re
import sys
from html import escape as html_escape

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtGui import QKeySequence

from . import dark_and_light_3d_view as view_mode

from .formulation_panel import FormulationPanel
from .materials_panel import MaterialsPanel
from .panel_widgets import GREY, Info, NumberEdit, ok_cancel, set_style, with_info, with_off_look
from .settings_panel import SettingsPanel
from .supports_and_loads_panel import (KEEP_COLOUR, LOAD_COLOUR, OTHER_COLOUR, SUPPORT_COLOUR, RegionDialog, SupportsPanel,
                                       bc_name, bc_value)
from .pyto_ad_imports import (FILE_DIALOG_OPTIONS, MATERIAL_COLOR, UNIT_SYSTEMS, DisplayOptionsWindow,
                              MainWindow, ProjectsWindow, STLGeom, StructuralLoadsWindow, ThermalLoadsWindow,
                              UnitsWindow)
from .user_guide_window import open_researcher_guide, open_user_guide

APP = "LSR MMTO"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(REPO, "projects")   # the example projects: opened as templates, never changed
OUTLINE_COLOUR = "#c400c4"                  # selection shapes: magenta, unlike the part, supports, loads
MESH_EDGE_COLOUR = "#3d6b3d"                # the run's mesh in a preview: the edges of its elements
MAX_ARROWS = 24                             # a load's arrows: on at most this many of its nodes, spread over it
ARROW_SHARE = 0.08                          # an arrow's length, as a share of the part's diagonal
MEASURE_COLOURS = ("#222222", "#ffffff")    # Measure's line and points: in the light view, in the dark view
PROJECT_FILTER = "LSR MMTO project (*.mmto)"
SCRIPT_FILTER = "Python script (*.py)"
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
ICON = os.path.join(ASSETS, "lsr_mmto.ico")
STYLE = os.path.join(ASSETS, "app_style.qss")           # the window's colours and shapes
ICONS = os.path.join(ASSETS, "icons")                    # the buttons' pictures
SIDEBAR_WORDS = {"Run": "Current run"}                   # a sidebar button's text, where not its name
SIDEBAR_STEPS = {"Geometry": "part", "Units": "units", "Materials": "materials",
                 "Supports and loads": "supports and loads",
                 "Formulation": "formulation"}           # the buttons marked by their step's check (Project.GUI_STEPS)
SIDEBAR_ICONS = {"Geometry": "geometry_step", "Units": "units", "Materials": "materials",
                 "Supports and loads": "supports", "Formulation": "formulation", "Settings": "settings",
                 "Run": "run", "Results": "results"}
MESSAGE_LINES = 3                                        # the message panel starts three lines high
SIDEBAR = ("Geometry", "Units", "Materials", "Supports and loads", "Formulation", "Settings", "Run",
           "Results")                                    # the steps, in order; View is in the top row
FOLDER_HELP = ("A project keeps everything it uses in its own folder: the project file, the part (in part), "
               "the material database and its trained network (in materials), and the results of every run "
               "(in results).\n\nZip the folder to send the whole project.")
PANELS = {"Materials": MaterialsPanel, "Formulation": FormulationPanel, "Settings": SettingsPanel}
NO_PROJECT = "Open or start a project first"            # the tip of what waits for a project
NO_PART = "Add a part first: Geometry"                   # the tip of what waits for the project's part
START_EXAMPLES = (("L-bracket", "L-bracket.mmto"), ("U-bracket", "U-bracket.mmto"), ("Beam", "beam.mmto"),
                  ("Airplane bracket", "Airplane bracket.mmto"))        # the start page's examples, in projects/


def icon(name):
    """One of the window's pictures (gui/assets/icons/<name>.svg)."""
    return QtGui.QIcon(os.path.join(ICONS, name + ".svg"))


def apply_style(app):
    """The window's style sheet on the whole app, its pictures found in gui/assets/icons; and no window with
    Windows' "?" help button, which has no help to show."""
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_DisableWindowContextHelpButton)
    with open(STYLE, encoding="utf-8") as f:
        app.setStyleSheet(with_off_look(f.read().replace("ICONS/", ICONS.replace("\\", "/") + "/")))


def without_minus_zero(text):
    """'-0' and '-0.0' in a text written as '0': a coordinate a hair below zero is zero to the reader."""
    return re.sub(r"(?<![\d.])-(0(?:\.0+)?)(?![\d.])", r"\1", text)


class MessageLog(QtWidgets.QTextEdit):
    """The message panel: read-only, scrolled to the last line (also when the panel's height changes), and a
    line repeated at once shown once with how many times, Selected 5 triangles (x3)."""

    def __init__(self):
        super().__init__()
        self.setReadOnly(True)
        self._last, self._count = None, 0
        bar = self.verticalScrollBar()                              # at the last line, it stays there when
        self._at_end = True                                         # the panel is made taller or shorter
        bar.valueChanged.connect(lambda v: setattr(self, "_at_end", v >= bar.maximum()))
        bar.rangeChanged.connect(lambda _, most: bar.setValue(most) if self._at_end else None)

    def append(self, text):
        text = str(text)
        if "\n" not in text and text == self._last:
            self._count += 1
            cursor = self.textCursor()
            cursor.movePosition(QtGui.QTextCursor.End)
            cursor.select(QtGui.QTextCursor.BlockUnderCursor)
            cursor.removeSelectedText()
            super().append(f"{text}  (\u00d7{self._count})")
        else:
            self._last, self._count = text, 1
            super().append(text)
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())

    def setText(self, text):
        self._last, self._count = None, 0
        super().setText(text)

    def clear(self):
        self._last, self._count = None, 0
        super().clear()


class ProblemList(QtWidgets.QTextEdit):
    """The top of the message panel: the project's errors (red) and warnings (amber) as they are now, as high
    as they need up to half of the panel (scrolled past that); hidden when there are none."""
    COLOURS = {"Error": "#b00000", "Warning": "#9a5b00"}

    def __init__(self, panel):
        super().__init__()
        self.setReadOnly(True)
        self.document().setDocumentMargin(2)
        self.panel = panel                                          # the panel it takes at most half of
        panel.installEventFilter(self)
        self.lines = []

    def show_lines(self, lines):
        """lines: [(kind, text)], kind Error or Warning."""
        if lines == self.lines:
            return
        self.lines = list(lines)
        self.setHtml("".join(f"<div style='color:{self.COLOURS[kind]}'>{kind}: {html_escape(str(text))}</div>"
                             for kind, text in lines))
        self.setVisible(bool(lines))
        self.fit()

    def fit(self):
        """As high as its lines, at most half of the panel in whole lines (one at least), so no line shows cut."""
        if not self.isVisible():                                    # hidden, or not laid out yet: nothing to fit
            return
        doc = self.document()
        doc.setTextWidth(self.viewport().width())
        edge = self.height() - self.viewport().height() + 2 * doc.documentMargin()     # frame, padding, margin
        first = doc.firstBlock().layout()
        line = first.lineAt(0).height() if first.lineCount() else self.fontMetrics().lineSpacing()
        most = max(1, int((self.panel.height() // 2 - edge) // line)) * line + edge
        self.setFixedHeight(max(0, int(np.ceil(min(doc.size().height() - 2 * doc.documentMargin() + edge, most)))))

    def showEvent(self, event):
        super().showEvent(event)
        self.fit()                                                  # its heights are only right once it is shown

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self.fit()

    def eventFilter(self, obj, event):
        if obj is self.panel and event.type() == QtCore.QEvent.Resize:
            self.fit()
        return False


class EllipsisLabel(QtWidgets.QLabel):
    """A one-line label that, given less room than its text needs, shows its start and an ellipsis instead of
    making the window wider (the progress beside Run)."""

    def minimumSizeHint(self):
        return QtCore.QSize(0, super().minimumSizeHint().height())

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setPen(self.palette().color(QtGui.QPalette.WindowText))
        room = self.contentsRect()
        painter.drawText(room, int(self.alignment()),
                         self.fontMetrics().elidedText(self.text(), QtCore.Qt.ElideRight, room.width()))


class Banner(QtWidgets.QLabel):
    """A short note at the top of the 3D view that fades by itself: an export under way, then its result
    with a link to the folder."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("banner")
        self.setTextFormat(QtCore.Qt.RichText)
        self.setTextInteractionFlags(QtCore.Qt.LinksAccessibleByMouse)
        self.setOpenExternalLinks(False)
        self.effect = QtWidgets.QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self.effect)
        self.fade = QtCore.QPropertyAnimation(self.effect, b"opacity", self)
        self.fade.setDuration(700)
        self.fade.finished.connect(lambda: self.hide() if self.effect.opacity() < 0.05 else None)
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._fade_out)
        self.hide()

    def say(self, html, error=False, seconds=None):
        self.setProperty("error", error)
        self.style().unpolish(self)
        self.style().polish(self)
        self.setText(html)
        self.adjustSize()
        self.place()
        self.fade.stop()
        self.effect.setOpacity(1.0)
        self.show()
        self.raise_()
        self.timer.stop()
        if seconds:
            self.timer.start(int(seconds * 1000))

    def place(self):
        p = self.parentWidget()
        self.move(max((p.width() - self.width()) // 2, 8), 14)

    def _fade_out(self):
        self.fade.setStartValue(1.0)
        self.fade.setEndValue(0.0)
        self.fade.start()


def view_settings():
    """What the window keeps between sessions (a settings file of the user's): the message panel's height."""
    return QtCore.QSettings(QtCore.QSettings.IniFormat, QtCore.QSettings.UserScope, APP, APP)


class StartPage(QtWidgets.QFrame):
    """Over the empty 3D view while no project is open: New project, Open and the examples. It covers the
    view whatever its size."""

    WIDTH = 600                                              # one column, every edge on it

    def __init__(self, window):
        super().__init__(window.pv_frame)
        self.setObjectName("startPage")
        outer = QtWidgets.QVBoxLayout(self)
        outer.addStretch(2)
        row = QtWidgets.QHBoxLayout()
        outer.addLayout(row)
        outer.addStretch(3)
        row.addStretch(1)
        body = QtWidgets.QWidget()
        body.setFixedWidth(self.WIDTH)
        row.addWidget(body)
        row.addStretch(1)
        col = QtWidgets.QVBoxLayout(body)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        col.addWidget(self._label("Start a project", "h1"))
        col.addSpacing(6)
        sub = self._label("A project keeps the part, its materials, supports, loads and runs in one folder.", "sub")
        sub.setWordWrap(True)
        col.addWidget(sub)
        col.addSpacing(24)
        self.new_button = self._button("New project...", "primary", window.new_project)
        self.open_button = self._button("Open a project...", "secondary", window.open_project)
        col.addWidget(self.new_button)
        col.addSpacing(10)
        col.addWidget(self.open_button)
        col.addSpacing(36)
        col.addWidget(self._label("Try an example", "h2"))
        col.addSpacing(10)
        grid = QtWidgets.QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        self.examples = {}
        shown = [(name, os.path.join(EXAMPLES, f)) for name, f in START_EXAMPLES]
        for k, (name, path) in enumerate([(n, f) for n, f in shown if os.path.isfile(f)]):
            self.examples[name] = self._button(name, "example", lambda p=path: window.open_project(p))
            grid.addWidget(self.examples[name], k // 2, k % 2)
        col.addLayout(grid)
        window.pv_frame.installEventFilter(self)
        self.hide()

    @staticmethod
    def _label(text, name):
        label = QtWidgets.QLabel(text)
        label.setObjectName(name)
        return label

    @staticmethod
    def _button(text, name, slot):
        b = QtWidgets.QPushButton(text)
        b.setObjectName(name)
        b.setCursor(QtCore.Qt.PointingHandCursor)
        b.clicked.connect(lambda _=False: slot())
        return b

    def cover(self):
        """Shown over the whole 3D view."""
        self.setGeometry(self.parentWidget().rect().adjusted(1, 1, -1, -1))
        self.show()
        self.raise_()

    def eventFilter(self, obj, event):
        if obj is self.parentWidget() and event.type() == QtCore.QEvent.Resize:
            self.setGeometry(obj.rect().adjusted(1, 1, -1, -1))
        return False


def round_step(value):
    """The round number (1, 2 or 5 times a power of ten) nearest to value at or below it: 0.029 gives 0.02."""
    k = int(np.floor(np.log10(value)))
    lead = value / 10.0 ** k * (1 + 1e-9)                       # 1 <= lead < 10, a hair over for 0.3 / 0.1
    return float(f"{max(d for d in (1, 2, 5) if d <= lead)}e{k}")


def snap_steps(size):
    """The Snap steps for a part of this size (its largest extent): a round number at or below a thousandth,
    a hundredth and a tenth of it; none with no size."""
    return [round_step(size / n) for n in (1000, 100, 10)] if size > 0 else []


def point_text(p):
    """A point as a field takes it: 120, 80, 1."""
    return ", ".join(format(float(v), ".6g") for v in p)


def outer_elements(centres, h):
    """For each element of a voxel mesh (its centre, the element size h), True when one of its six faces is on
    the outside: the neighbour across that face is missing."""
    ijk = np.rint((centres - centres.min(axis=0)) / h).astype(np.int64) + 1     # grid positions, 1 from the edge
    n = ijk.max(axis=0) + 2

    def key(a):
        return (a[:, 0] * n[1] + a[:, 1]) * n[2] + a[:, 2]
    present, outside = key(ijk), np.zeros(len(ijk), dtype=bool)
    for axis in range(3):
        for step in (-1, 1):
            neighbour = ijk.copy()
            neighbour[:, axis] += step
            outside |= ~np.isin(key(neighbour), present)
    return outside


def spread_out(points, k):
    """Indices of at most k of points (n, 3), spread over them: first the one nearest their middle, then each
    time the one farthest from those taken."""
    if len(points) <= k:
        return np.arange(len(points))
    taken = [int(np.argmin(np.linalg.norm(points - points.mean(axis=0), axis=1)))]
    distance = np.linalg.norm(points - points[taken[0]], axis=1)
    while len(taken) < k:
        taken.append(int(np.argmax(distance)))
        distance = np.minimum(distance, np.linalg.norm(points - points[taken[-1]], axis=1))
    return np.array(taken)


def load_direction(bc):
    """The arrow of a load: its kind's first vector value (a force's total, a pressure's direction), or None
    for a support or a load with no vector."""
    from lsr_mmto.problem.boundary_conditions import BC_KINDS
    kind = BC_KINDS.get(bc.get("kind"))
    if kind is None or kind.role != "load":
        return None
    v = next((bc.get(value.name) for value in kind.values if value.kind == "vector"), None)
    return None if v is None else np.asarray(v, dtype=float)


class Strip(QtWidgets.QDockWidget):
    """A non-modal dialog docked on the right edge of the window, so it does not cover the 3D view.
    Its own Close, or the strip's x, closes both; dragging the strip's title bar floats it."""

    def __init__(self, dialog, window, attr):
        super().__init__(dialog.windowTitle(), window)
        self.is_open = True                                         # also while behind another strip's tab
        self.window_, self.attr = window, attr                      # window.<attr> is the dialog while open
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        dialog.setWindowFlags(QtCore.Qt.Widget)
        self.setWidget(dialog)
        dialog.finished.connect(self.close)
        window.addDockWidget(QtCore.Qt.RightDockWidgetArea, self)
        dialog.show()
        self.show()

    def closeEvent(self, event):
        dialog = self.widget()
        if getattr(dialog, "optimization_running", False):        # a run going: its strip stays (Stop first)
            QtWidgets.QMessageBox.information(self, "Run", "A run is going. Stop it first: the Stop button "
                                                           "keeps the design reached so far.")
            event.ignore()
            return
        self.is_open = False
        if getattr(self.window_, self.attr, None) is dialog:       # closed is gone: nothing may call it after
            delattr(self.window_, self.attr)                        # (Units' Apply updates an open Pick window)
        if dialog is not None and dialog.isVisible():
            dialog.close()                                          # its own clean-up (Pick: the node dots)
        super().closeEvent(event)


def in_open_strip(widget):
    """True when widget is docked in a strip that is open, in front or behind a tab."""
    try:
        strip = widget.parentWidget() if widget is not None else None    # (the Pick window's .parent is
        return isinstance(strip, Strip) and strip.is_open                # the main window, not a method)
    except RuntimeError:                                            # already deleted
        return False


def place_outline(selection, mesh, base_dir=None):
    """A solid showing a selection's shape (drawn as its edges), or None for one with no shape of its own (picked
    faces, rows, a node, a list of numbers). selection has every selection(name) in it resolved; base_dir is
    where the files a selection names (an STL) are found."""
    import pyvista as pv
    from lsr_mmto.problem import selections as S
    xyz = np.asarray(mesh.node_xyz, dtype=float)
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    h = 0.5 * np.asarray(mesh.elem_size, dtype=float)
    kind = selection.TYPE
    if kind in ("union", "intersect", "difference"):
        parts = [o for o in (place_outline(s, mesh, base_dir) for s in selection.parts) if o is not None]
        return parts[0].merge(parts[1:]) if len(parts) > 1 else (parts[0] if parts else None)
    if kind == "inside_stl":                                        # the surface, moved as the selection moves it
        return selection.surface(base_dir)
    if kind == "sphere":
        return pv.Sphere(radius=S._length(mesh, selection.radius), center=selection.center,
                         theta_resolution=12, phi_resolution=8)              # a light wire ball
    if kind == "cylinder":
        axis = S._axis_vector(selection.axis)
        c = np.asarray(selection.center, dtype=float)
        if selection.along is not None:
            t0, t1 = (S._length(mesh, v) for v in selection.along)
        else:                                                       # through the whole part
            corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            t = (corners - c) @ axis
            t0, t1 = t.min(), t.max()
        out = None
        for r in (S._length(mesh, selection.radius), S._length(mesh, selection.inner_radius)):
            if r > 0:
                tube = pv.Cylinder(center=c + axis * (t0 + t1) / 2, direction=axis, radius=r, height=t1 - t0,
                                   resolution=48, capping=False)
                out = tube if out is None else out.merge(tube)
        return out
    a, b = lo - h, hi + h                                           # slabs and boxes, a little proud of the part
    if kind == "box":
        a, b = np.asarray(selection.lo, dtype=float), np.asarray(selection.hi, dtype=float)
        thin = b - a < 2 * h
        a, b = np.where(thin, a - h, a), np.where(thin, b + h, b)
    elif kind == "plane":
        k = S._AXES[selection.axis]
        a[k], b[k] = selection.value - h[k], selection.value + h[k]
        for axis, (l, u) in (selection.limits or {}).items():
            j = S._AXES[axis]
            a[j], b[j] = l - h[j], u + h[j]
    elif kind in ("face", "near_face"):
        k, end = S._side(selection.side)
        edge = lo[k] if end == "min" else hi[k]
        depth = S._length(mesh, selection.distance) if kind == "near_face" else h[k]
        a[k], b[k] = (edge - h[k], edge + depth) if end == "min" else (edge - depth, edge + h[k])
    else:
        return None
    return pv.Box(bounds=(a[0], b[0], a[1], b[1], a[2], b[2]))


def picked_types(project):
    """The types of pick (a picking window's entry "type") that a kind of support or load of the project's
    physics takes (BCKind.picks): what "Click on the part..." can add to this project."""
    from lsr_mmto.physics.available_physics import PHYSICS
    from lsr_mmto.problem.boundary_conditions import BC_KINDS
    if project is None or project.physics not in PHYSICS:
        return set()
    fields = PHYSICS[project.physics].FIELDS
    return {t for k in BC_KINDS.values() if k.field in fields for t in k.picks if t is not None}


class PickWindow(StructuralLoadsWindow):
    """Picking supports and loads with the mouse: Selection, Type, the force, Apply, Clear picks. Each Apply
    goes straight into the project (MMTOWindow.adopt_picks), so there is no list of applied loads here, no
    load set (one load case) and no torque (not one of LSR MMTO's loads). Nodes are picked one click at a
    time (no box select); picks not applied are cleared when the window closes. Type offers only what a kind
    of the project's physics takes (picked_types)."""

    ATTR = "structural_loads_window"                                # where the main window keeps it
    LABEL = "Supports and forces"                                   # its line under Click on the part

    @classmethod
    def makes(cls, name=None):
        """The type of pick each Type of the window makes ({type}), or that of one Type (name)."""
        made = {n: c.get("constraint_type") or ("force_xyz" if n == "Force" else n.lower())
                for n, c in cls.LOAD_TYPES.items()}
        return made[name] if name is not None else set(made.values())

    def init_window(self):
        super().init_window()
        self.setWindowTitle("Pick")

    def create_selection_control(self, parent_layout):
        layout = QtWidgets.QHBoxLayout()                            # Facet, Triangle, Node: no Box select nodes
        layout.addWidget(QtWidgets.QLabel("Selection"))
        self.selection_combo = QtWidgets.QComboBox()
        self.selection_combo.addItems(list(self.SELECTION_MODES))
        layout.addWidget(self.selection_combo)
        parent_layout.addLayout(layout)

    def _take_selected_points(self):
        points = list(getattr(self.parent, "selected_points", []) or [])
        regions = list(getattr(self.parent, "selected_regions", []) or [])
        if not points and not regions:
            QtWidgets.QMessageBox.warning(self, "No Selection", "No nodes selected. In Node mode, click the part "
                                                                "near a node.")
            return None
        return points, regions

    def closeEvent(self, event):
        self.parent.clear_picks()                                   # picks not applied go with the window
        super().closeEvent(event)

    def create_load_set_control(self, parent_layout):
        self.load_set_spin = QtWidgets.QSpinBox(self)               # read when a load is applied: always 0
        self.load_set_spin.setVisible(False)

    def create_load_type_control(self, parent_layout):
        layout = QtWidgets.QHBoxLayout()
        layout.addWidget(QtWidgets.QLabel("Type"))
        self.load_type = QtWidgets.QComboBox()
        wanted = picked_types(self.parent.project)
        self.load_type.addItems([k for k in self.LOAD_TYPES if self.makes(k) in wanted])
        layout.addWidget(self.load_type)
        parent_layout.addLayout(layout)

    def create_buttons(self, parent_layout):
        row = QtWidgets.QHBoxLayout()
        self.apply_button = QtWidgets.QPushButton("Apply")
        row.addWidget(self.apply_button)
        self.clear_button = QtWidgets.QPushButton("Clear picks")
        self.clear_button.setToolTip("Remove every face and node picked and not applied yet. A right click on "
                                     "the part does the same.")
        self.clear_button.clicked.connect(lambda: self.parent.clear_picks())
        row.addWidget(self.clear_button)
        parent_layout.addLayout(row)

    def init_ui(self):
        super().init_ui()
        self.applied_list.parent().setVisible(False)                # always empty: Apply adds to the project
        hint = QtWidgets.QLabel("Click faces on the part, choose the type and value, then Apply.")
        hint.setWordWrap(True)
        self.layout().insertWidget(0, hint)
        self.layout().addStretch()


class ThermalPickWindow(ThermalLoadsWindow):
    """Picking temperatures and heat with the mouse, as PickWindow picks supports and forces: Selection, Type,
    the value, Apply, Clear picks. Each Apply goes straight into the project (MMTOWindow.adopt_picks, through
    picked_entries and forget_picks), so there is no list of applied loads here; picks not applied are cleared
    when the window closes. Type offers only what a kind of the project's physics takes (picked_types); the
    values are in the project's units."""

    ATTR = "thermal_loads_window"
    LABEL = "Temperatures and heat"

    @classmethod
    def makes(cls, name=None):
        made = {n: c["type_name"] for n, c in cls.THERMAL_TYPES.items()}
        return made[name] if name is not None else set(made.values())

    def init_window(self):
        super().init_window()
        self.setWindowTitle("Pick")

    def create_thermal_type_control(self, parent_layout):
        layout = QtWidgets.QHBoxLayout()
        layout.addWidget(QtWidgets.QLabel("Type"))
        self.thermal_type = QtWidgets.QComboBox()
        wanted = picked_types(self.parent.project)
        self.thermal_type.addItems([k for k in self.THERMAL_TYPES if self.makes(k) in wanted])
        layout.addWidget(self.thermal_type)
        parent_layout.addLayout(layout)

    def _unit(self, measures):
        """The unit of what measures is in, in the project's units ("" for none)."""
        from .supports_and_loads_panel import field_unit
        return field_unit(measures, self.parent.project.units if self.parent.project is not None else None)

    def _group(self, name, measures):
        """A value's group, labelled with its unit in the project's units. A temperature starts at room
        temperature in that unit (300 K, 540 °R); a heat takes 4 decimals, so that a small one in a large unit
        (BTU/s) can be written."""
        unit = self._unit(measures)
        group = QtWidgets.QGroupBox(name)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel(f"{name} ({unit})" if unit else name))
        spin = self.create_spinbox(self.THERMAL_TYPES[name])
        if measures == "temperature" and unit == "°R":
            spin.setRange(0, 3600)
            spin.setValue(540)
        elif measures == "heat":
            spin.setDecimals(4)
        row.addWidget(spin)
        QtWidgets.QVBoxLayout(group).addLayout(row)
        return group, spin

    def format_thermal_text(self, value, config):
        """The label beside a picked load's arrows: its value in the project's units."""
        unit = self._unit("temperature" if config["label"] == "Temp" else "heat")
        return f"{value:.4g} {unit}".strip()

    def show_success_message(self, thermal_type, value, triangle_count):
        pass                                                        # the main window says what was added

    def update_units(self):
        pass                                                        # the window closes when the units change

    def get_selected_triangles(self):
        selected = self.parent.stl_geom.store_selected_triangles()
        if not selected:
            QtWidgets.QMessageBox.warning(self, "No Selection", "Nothing is selected. Click faces on the part "
                                                                "first.")
            return None
        return selected

    def create_temperature_group(self):
        group, self.temp_value_spin = self._group("Temperature", "temperature")
        return group

    def create_total_heat_group(self):
        group, self.total_heat_value_spin = self._group("Total Heat", "heat")
        return group

    def create_buttons(self, parent_layout):
        row = QtWidgets.QHBoxLayout()
        apply_button = QtWidgets.QPushButton("Apply")
        apply_button.clicked.connect(self.on_apply_clicked)
        row.addWidget(apply_button)
        clear_button = QtWidgets.QPushButton("Clear picks")
        clear_button.setToolTip("Remove every face picked and not applied yet. A right click on the part does the "
                                "same.")
        clear_button.clicked.connect(lambda: self.parent.clear_picks())
        row.addWidget(clear_button)
        parent_layout.addLayout(row)

    def init_ui(self):
        super().init_ui()
        self.update_group_visibility(self.thermal_type.currentText())   # the first type offered
        self.applied_list.parent().setVisible(False)                # always empty: Apply adds to the project
        hint = QtWidgets.QLabel("Click faces on the part, choose the type and value, then Apply.")
        hint.setWordWrap(True)
        self.layout().insertWidget(0, hint)
        self.layout().addStretch()

    def refresh_applied_list(self):
        pass                                                        # no list: the project is the only list

    def picked_entries(self):
        """The picks applied and not yet taken by the project, as entries of PickWindow's lists: each with its
        type, its value and its triangles."""
        return [{k: v for k, v in entry.items() if k != "triangle_data"}
                for entries in self.thermal_loads.values() for entry in entries]

    def forget_picks(self):
        """The picks taken by the project leave the window, and their arrows the part."""
        for entries in self.thermal_loads.values():
            entries.clear()
        self.redraw_thermal_loads()

    def closeEvent(self, event):
        self.parent.clear_picks()                                   # picks not applied go with the window
        super().closeEvent(event)


PICK_WINDOWS = (PickWindow, ThermalPickWindow)                     # the windows Click on the part may open


class DisplayOptions(DisplayOptionsWindow):
    """PyTO-AD's Display Options, opened by View in the top row, with the words of LSR MMTO, and without the
    controls that have nothing to act on here: the geometry, field and display choices and the eigen number
    (for PyTO-AD's own analyses), the thermal, optimization-option and structural load drawings (LSR MMTO
    draws supports and loads in the Supports and loads panel), the text over the 3D view and the bounding box
    (the part's facts and size are behind the (i) in the status bar), the animation, and Hide Selected Part,
    which took the red of picked faces off the view while they stayed picked, so Apply still used faces the
    view no longer showed.

    The bounding box is left out for a second reason: drawn through pyvista's add_bounding_box and taken
    away by name, it left pyvista's own box behind, which pyvista drew again around an empty scene, from -1
    to 1 on every axis, for good."""

    WORDS = {"XCuttingPercent": "Cut along x (%)", "YCuttingPercent": "Cut along y (%)",
             "ZCuttingPercent": "Cut along z (%)", "Show triangles": "Show the part's triangles",
             "Show transparent geometry": "See-through part"}

    def setup_ui(self):
        super().setup_ui()
        self.setWindowTitle("View")
        for label in self.findChildren(QtWidgets.QLabel):
            label.setText(self.WORDS.get(label.text(), label.text()))
        for box in self.findChildren(QtWidgets.QCheckBox):
            box.setText(self.WORDS.get(box.text(), box.text()))
        self.show_text.setChecked(False)
        self.show_bounding_box_checkbox.setChecked(False)
        hidden = [self.geometry_combo, self.field_combo, self.display_combo, self.eigen_spin, self.show_text,
                  self.show_bounding_box_checkbox,
                  self.show_structural_loads_checkbox, self.show_thermal_loads_checkbox,
                  self.show_topopt_options_checkbox]
        hidden += [b for b in self.findChildren(QtWidgets.QPushButton) if b.text().startswith("Animate")]
        for widget in hidden:
            self._hide_row(widget)
        for b in self.findChildren(QtWidgets.QPushButton):          # in the column of Save Image and Close
            if b.text() == "Hide Selected Part":
                b.setVisible(False)

    def _hide_row(self, widget):
        """widget hidden, with the label on its row."""
        widget.setVisible(False)
        top = self.layout()
        for i in range(top.count()):
            row = top.itemAt(i).layout()
            if row is not None and row.indexOf(widget) >= 0:
                for k in range(row.count()):
                    if row.itemAt(k).widget() is not None:
                        row.itemAt(k).widget().setVisible(False)

    def update_checkbox_states(self):
        super().update_checkbox_states()
        for box in (self.show_structural_loads_checkbox, self.show_thermal_loads_checkbox,
                    self.show_topopt_options_checkbox):
            box.setChecked(False)

    def showEvent(self, event):
        super().showEvent(event)
        self.setFixedSize(300, self.sizeHint().height())

    def apply_cutting_planes(self, x_percent, y_percent, z_percent):
        """The part (or the design) drawn cut: the first x_percent of it along x taken away, and so on
        for y and z. Each drawing of it is clipped in place of PyTO-AD's clip widgets, which were handed
        drawings instead of meshes and stopped with an error."""
        import pyvista as pv
        import vtk
        self.remove_cutting_planes()
        b = self.parent.part_bounds()
        if b is None:
            return
        lo, hi = b
        cuts = [(k, lo[k] + (hi[k] - lo[k]) * f) for k, f in enumerate((x_percent, y_percent, z_percent)) if f > 0]
        plotter = self.parent.plotter
        self._cut = []
        for name, actor in list(plotter.actors.items()):
            mapper = actor.GetMapper() if isinstance(actor, vtk.vtkActor) else None
            data = mapper.GetInput() if mapper is not None else None
            if data is None or data.GetNumberOfCells() == 0 or not actor.GetVisibility():
                continue
            clipped = pv.wrap(data)
            for k, at in cuts:
                normal, origin = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
                normal[k], origin[k] = -1.0, at
                clipped = clipped.clip(normal=normal, origin=origin)
            m = vtk.vtkDataSetMapper()
            m.ShallowCopy(mapper)
            m.SetInputData(clipped)
            shown = vtk.vtkActor()
            shown.SetMapper(m)
            shown.SetProperty(actor.GetProperty())
            shown.SetPickable(False)
            plotter.add_actor(shown, name=f"cut_{name}", reset_camera=False)
            actor.VisibilityOff()
            self._cut.append((name, actor))
        plotter.render()

    def remove_cutting_planes(self):
        plotter = self.parent.plotter
        for name, actor in getattr(self, "_cut", []):
            plotter.remove_actor(f"cut_{name}", reset_camera=False)
            actor.VisibilityOn()
        self._cut = []
        plotter.render()


def part_mass_properties(stl_geom):
    """The part's surface area, volume, centre of mass and inertia tensor, as STLGeom.compute_mass_properties
    gives them, with the same Gauss points, for all triangles at once: on a part of 100 000 triangles a
    fraction of a second instead of 20 s. Computed once per part and kept on it."""
    kept = getattr(stl_geom, "_mass_properties", None)
    if kept is not None:
        return kept
    v = stl_geom.mesh.vectors
    n = np.asarray(stl_geom.tri_normals, dtype=float)
    area = np.asarray(stl_geom.tri_areas, dtype=float)
    d1, d2 = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]

    def at(points, weights):                                    # the Gauss points mapped onto every triangle
        g = np.asarray(points)
        x = v[:, None, 0, :] + g[None, :, 0, None] * d1[:, None, :] + g[None, :, 1, None] * d2[:, None, :]
        return x, np.asarray(weights)

    def integral(x, w, a, b, c):                                # x^a y^b z^c over each triangle
        return np.sum(w * x[..., 0] ** a * x[..., 1] ** b * x[..., 2] ** c, axis=1) * area

    x1, w1 = at([[0.333333333333333, 0.333333333333333]], [1.0])
    x3, w3 = at([[0.166666666666667, 0.166666666666667], [0.166666666666667, 0.666666666666667],
                 [0.666666666666667, 0.166666666666667]], [0.333333333333333] * 3)
    volume = float(np.sum(n[:, 0] * integral(x1, w1, 1, 0, 0)))
    centre = np.array([np.sum(0.5 * n[:, 0] * integral(x1, w1, 2, 0, 0)),
                       np.sum(0.5 * n[:, 1] * integral(x1, w1, 0, 2, 0)),
                       np.sum(0.5 * n[:, 2] * integral(x1, w1, 0, 0, 2))]) / volume
    xyz = integral(x3, w3, 1, 1, 1)
    c = np.zeros((3, 3))
    for k, e in enumerate([(3, 0, 0), (0, 3, 0), (0, 0, 3)]):
        c[k, k] = np.sum(n[:, k] * integral(x3, w3, *e)) / 3.0
    c[0, 1], c[0, 2], c[1, 2] = np.sum(n[:, 2] * xyz), np.sum(n[:, 1] * xyz), np.sum(n[:, 0] * xyz)
    inertia = np.array([[c[1, 1] + c[2, 2], -c[0, 1], -c[0, 2]],
                        [-c[0, 1], c[0, 0] + c[2, 2], -c[1, 2]],
                        [-c[0, 2], -c[1, 2], c[0, 0] + c[1, 1]]])
    stl_geom._mass_properties = (float(np.sum(area)), volume, centre, inertia)
    return stl_geom._mass_properties


class PartLoader(ProjectsWindow):
    """PyTO-AD's load_geometry for a project's part, less what LSR MMTO shows elsewhere: the text over
    the 3D view (the part's facts are behind the (i) in the status bar), and with it the slow volume
    sum it needed."""

    def load_geometry(self, file_path):
        window = self.parent
        window.plotter.clear_actors()
        window.plotter.reset_camera()
        stl_geom = STLGeom(file_path)
        stl_geom.plotGeometry(show_edges=False, show_axes=True, show_bounding_box=False, plotter=window.plotter,
                              color=MATERIAL_COLOR)
        window.stl_geom = stl_geom
        window.plotter.disable_picking()
        window.plotter.enable_point_picking(callback=window.on_left_button_press, use_picker=True, picker="cell",
                                            show_message=False, left_clicking=True, show_point=False)
        window.plotter.iren.add_observer("RightButtonPressEvent", window.on_right_button_press)
        window.update_LivVar("geometry_loaded", True)


def mmto_file_error(path):
    """Why the file at path cannot be opened in the GUI, or None. Only .mmto projects open here."""
    if not path.lower().endswith(".mmto"):
        return f"{os.path.basename(path)} is not an LSR MMTO project (.mmto)."
    try:
        with open(path) as fh:
            data = json.load(fh)
    except (OSError, ValueError) as e:
        return f"{os.path.basename(path)} could not be read: {e}"
    if not isinstance(data, dict) or "mmto" not in data:
        return f"{os.path.basename(path)} has no mmto section, so it is not an LSR MMTO project."
    return None


def triangle_selections(project):
    """Names of the selections made of STL triangle numbers (stl_faces, also inside a union, ...).
    On another STL the same numbers are other triangles."""
    def has(d):
        if isinstance(d, dict):
            return d.get("type") == "stl_faces" or any(has(v) for v in d.values())
        if isinstance(d, list):
            return any(has(v) for v in d)
        return False
    return [name for name, s in project.selections.items() if has(s.to_dict())]


def is_example(path):
    """True for one of the example projects that come with LSR MMTO (projects/)."""
    return path is not None and os.path.normcase(os.path.dirname(os.path.abspath(path))) == \
        os.path.normcase(os.path.abspath(EXAMPLES))


class ProjectFolderDialog(QtWidgets.QDialog):
    """Name and location of a new project folder, and for a new project (new=True) its physics. The part
    comes later, in the Geometry step."""

    def __init__(self, parent, title, location, name="", new=False):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(560, 0)
        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()
        self.name = QtWidgets.QLineEdit(name)
        self.location = QtWidgets.QLineEdit(location)
        form.addRow("Name", self.name)
        form.addRow("Location", self._with_browse(self.location, self._browse_location))
        self.physics = None
        if new:
            self.physics = physics_choice()
            form.addRow("Physics", self.physics)
        layout.addLayout(form)
        row = QtWidgets.QHBoxLayout()
        self.where = QtWidgets.QLabel("")
        set_style(self.where, GREY)
        self.where.setWordWrap(True)
        row.addWidget(self.where, stretch=1)
        row.addWidget(Info(FOLDER_HELP))
        layout.addLayout(row)
        for edit in (self.name, self.location):
            edit.textChanged.connect(self._show_where)
        self._show_where()
        ok_cancel(self, layout)

    @staticmethod
    def _with_browse(edit, slot):
        box = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(edit, stretch=1)
        button = QtWidgets.QPushButton("Browse...")
        button.clicked.connect(slot)
        row.addWidget(button)
        return box

    def _browse_location(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Location", self.location.text(),
                                                            options=FILE_DIALOG_OPTIONS)
        if folder:
            self.location.setText(folder)

    def folder(self):
        return os.path.join(self.location.text().strip(), self.name.text().strip())

    def physics_name(self):
        """The physics chosen for a new project (its name in the project file), or None."""
        return self.physics.currentData() if self.physics is not None else None

    def _show_where(self):
        self.where.setText(f"The project folder: {self.folder()}" if self.name.text().strip() else "")

    def problems(self):
        from lsr_mmto.problem.project_folder import folder_problem, name_problem
        out = []
        bad_name = name_problem(self.name.text())                   # before joining: on Windows "a:b" joined
        if bad_name:                                                # to a folder is a path on drive A:
            out.append(f"Name: {bad_name}")
        if not os.path.isdir(self.location.text().strip()):
            out.append("Location: no such folder")
        elif not bad_name:
            problem = folder_problem(self.folder())
            if problem:
                out.append(f"Name: {problem}")
        return out

    def accept(self):
        problems = self.problems()
        if problems:
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), "\n".join(problems))
            return
        super().accept()


SCALE_HELP = ("Every coordinate of the part is multiplied by this number: 1/1000 for a part drawn in millimetres "
              "that should be in metres, 25.4 from inches to millimetres.\n\nThe project's own copy of the part "
              "is changed; the units, loads, limits and materials stay as they are.")


class ScalePartDialog(QtWidgets.QDialog):
    """Geometry, Scale...: the number every coordinate of the part is multiplied by, and the size the part
    will then have. size: the part's size along x, y and z now; unit: the length unit."""

    def __init__(self, parent, size, unit):
        super().__init__(parent)
        self.setWindowTitle("Scale part")
        self.resize(420, 0)
        self.size, self.unit = np.asarray(size, dtype=float), unit
        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()
        self.by = NumberEdit(1.0, arithmetic=True)
        form.addRow("Scale by", with_info(self.by, SCALE_HELP))
        layout.addLayout(form)
        self.will_be = QtWidgets.QLabel("")
        set_style(self.will_be, GREY)
        layout.addWidget(self.will_be)
        self.buttons = ok_cancel(self, layout)
        self.by.textChanged.connect(self._show_size)
        self._show_size()

    def factor(self):
        """The number typed, or None when it is not a number above 0."""
        try:
            value = self.by.value()
        except ValueError:
            return None
        return value if np.isfinite(value) and value > 0 else None

    def _show_size(self):
        factor = self.factor()
        self.buttons.button(QtWidgets.QDialogButtonBox.Ok).setEnabled(factor is not None)
        if factor is None:
            self.will_be.setText("Write a number above 0, for example 1/1000 or 25.4.")
            return
        size = " \u00d7 ".join(f"{float(f'{v * factor:.3g}'):g}" for v in self.size)
        self.will_be.setText(f"The part will be {size} {self.unit}".rstrip())


def physics_choice():
    """A list of the physics a new project can have, each shown by its name with what it is beside it
    ("Structural: linear elasticity, small strain"); the first is chosen."""
    from lsr_mmto.physics.available_physics import PHYSICS
    box = QtWidgets.QComboBox()
    for name, module in PHYSICS.items():
        box.addItem(f"{name.capitalize()}: {module.DOC}", name)
    return box


class MMTOWindow(MainWindow):
    """PyTO-AD's MainWindow with a Project, a File menu, and the sidebar of SIDEBAR: PyTO-AD's
    buttons where it has them, ours (PANELS) for the rest."""

    BUTTON_CONFIG = [next((c for c in MainWindow.BUTTON_CONFIG if c["name"] == name),
                          {"name": name, "icon": "arrow", "always_enabled": True,
                           "handler": f"open_{name.lower().replace(' ', '_')}_panel"}) for name in SIDEBAR]
    stl_done = QtCore.pyqtSignal(object, object, str)       # Export STL: folder, report or None, error
    template = False                        # an example project: Save asks for a folder of one's own
    part_waiting = False                    # the part's shapes changed in Geometry, not built yet (Update part)
    view = "setup"                          # what the 3D view shows: "setup" (the part) or "design"
    _design = None                          # draws the design kept for the Design view, or None

    def __init__(self, parent=None):
        super().__init__(parent)
        self.project, self.path, self._saved = None, None, None
        self._mesh, self._mesh_key, self.preview_on = None, None, False
        self.design_bars = set()                                    # colour scales of the design
        self.design_legend = []                                     # its materials: a column per design drawn
        self.message_text.setText(f"{APP}. File > New starts a project from an STL; File > Open opens a "
                                  f".mmto project.")
        self.dark_view = False                                      # the 3D view: light unless switched
        self._shown_run, self.exporting, self.exported_last = None, False, None
        view_mode.install(self.plotter, lambda: self.dark_view)
        self._build_menu()
        self._build_top_row()
        self.set_dark_view(False)
        self.start_page = StartPage(self)
        self._project_or_not()
        self._refresh_title()

    def create_button(self, config, style):
        """A sidebar button with its picture, in the style sheet's look rather than PyTO-AD's own."""
        btn = super().create_button(config, "")
        btn.setText(SIDEBAR_WORDS.get(config["name"], config["name"]))
        btn.setIcon(icon(SIDEBAR_ICONS.get(config["name"], "units")))
        btn.setIconSize(QtCore.QSize(20, 20))
        return btn

    def set_sidebar_icon(self, button_text, icon_type):
        """PyTO-AD's own marks (its Units dialog ticks Units) give way to update_side_marks."""
        self.update_side_marks()

    def update_side_marks(self, errors=None):
        """The buttons of SIDEBAR_STEPS marked by the run's own check (Project.validate, as Run uses it; errors
        when already found): a tick once the step is set up and the check finds nothing wrong in it, a red
        mark when it finds an error in it, and the button's own picture while the step is not set up yet.
        Warnings mark nothing. While a project is being shown (_show), the marks wait until it is drawn: the check
        reads the material database, and PyTO-AD asks for the marks several times while the part loads."""
        if errors is None and (getattr(self, "_marks_later", False) or self.part_waiting):
            return
        p = getattr(self, "project", None)                          # (PyTO-AD may ask before there is one)
        wrong = {e.gui_step for e in (p.validate() if errors is None else errors)} if p is not None else set()
        for name, step in SIDEBAR_STEPS.items():
            btn = getattr(self, "sidebar_buttons", {}).get(name)
            if btn is None:
                continue
            mark = "plain" if p is None or not p.gui_step_started(step) else "error" if step in wrong else "check"
            btn.setIcon(icon(SIDEBAR_ICONS[name] if mark == "plain" else mark))
            btn.setProperty("mark", mark)
        self._supports_need_a_part()

    def _supports_need_a_part(self):
        """Supports and loads greyed while the project has no part: there is nothing to pick on yet."""
        supports = getattr(self, "sidebar_buttons", {}).get("Supports and loads")
        p = getattr(self, "project", None)
        if supports is not None and p is not None:
            supports.setEnabled(p.has_part())
            supports.setToolTip("" if p.has_part() else NO_PART)

    def _project_or_not(self):
        """With no project open, the start page over the 3D view, and the side buttons, Run, Export STL and
        Part / Design greyed; with one, the page hidden and they work."""
        none = self.project is None
        if none:
            self.start_page.cover()
        else:
            self.start_page.hide()
        for b in self.sidebar_buttons.values():
            b.setEnabled(not none)
            b.setToolTip(NO_PROJECT if none else "")
        self._supports_need_a_part()
        self.update_top_row()
        self._view_changed()

    def create_message_frame(self):
        """PyTO-AD's message panel under the 3D view, the divider between them dragged to make it taller or
        shorter (its height kept for the next session; three lines at first): at the top the project's errors
        and warnings as they are now (ProblemList, at most half of the panel) and a thin line under them, when
        there are any; then what happened, with a repeated line shown once (MessageLog), in the rest; a Clear
        button at the top right empties what happened."""
        super().create_message_frame()
        old, log = self.message_text, MessageLog()
        line = QtGui.QFontMetrics(log.font()).lineSpacing()
        body = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(body)
        row.setContentsMargins(0, 0, 0, 0)
        column = QtWidgets.QVBoxLayout()
        column.setSpacing(3)
        self.problems = ProblemList(body)
        self.problems.setObjectName("problems")
        self.problems.hide()
        self.problems_line = QtWidgets.QFrame()
        self.problems_line.setObjectName("problemsLine")
        self.problems_line.setFixedHeight(1)
        self.problems_line.hide()
        for widget in (self.problems, self.problems_line, log):
            column.addWidget(widget)
        row.addLayout(column, stretch=1)
        self.clear_log = QtWidgets.QToolButton()
        self.clear_log.setObjectName("clearLog")
        self.clear_log.setIcon(icon("clear"))
        self.clear_log.setToolTip("Clear the messages (the errors and warnings stay)")
        self.clear_log.clicked.connect(log.clear)
        row.addWidget(self.clear_log, alignment=QtCore.Qt.AlignTop)
        layout = self.message_frame.layout()
        layout.replaceWidget(old, body)
        old.hide()
        old.setParent(None)
        old.deleteLater()
        self.message_text = log
        log.setObjectName("log")
        log.setMinimumHeight(line + 8)
        self.message_frame.setObjectName("logFrame")
        self.message_frame.setFrameStyle(QtWidgets.QFrame.NoFrame)
        self.sidebar.setObjectName("sidebar")                       # named before they move: a widget takes
        self.pv_frame.setObjectName("viewFrame")                    # its style from its name as it moves
        top = QtWidgets.QWidget()                                   # the 3D view and the sidebar beside it
        self.main_layout.removeItem(self.h_layout)
        self.main_layout.removeWidget(self.message_frame)
        self.h_layout.setParent(None)
        top.setLayout(self.h_layout)
        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.splitter.setObjectName("viewSplitter")
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(max(self.main_layout.spacing(), 6))
        self.splitter.addWidget(top)
        self.splitter.addWidget(self.message_frame)
        self.splitter.setStretchFactor(0, 1)                        # a taller window makes the 3D view taller
        self.splitter.setStretchFactor(1, 0)
        self.main_layout.addWidget(self.splitter)
        height = view_settings().value("message panel height", MESSAGE_LINES * line + 48, type=int)
        self.splitter.setSizes([10000, height])
        self.splitter.splitterMoved.connect(
            lambda *_: view_settings().setValue("message panel height", self.splitter.sizes()[1]))

    def show_problems(self, errors=None):
        """The project's errors (Project.validate, as Run uses it; errors when already found) and warnings
        at the top of the message panel, as they are now: a problem fixed goes, one back shows again."""
        p = getattr(self, "project", None)
        if p is None:
            lines = []
        else:
            lines = [("Error", e) for e in (p.validate() if errors is None else errors)] + \
                    [("Warning", w) for w in p.warnings()]
        self.problems.show_lines(lines)
        self.problems_line.setVisible(bool(lines))

    def _build_top_row(self):
        """One row along the top: LSR MMTO, the File and Help menus, the Part / Design switch, the light /
        dark switch of the 3D view, Export STL, Run (Stop while a run goes) and Analyse (not shown while a
        run or an analysis goes), with the progress beside them. It is a tool bar: a tool bar lays itself out again when its contents change size, so a longer
        progress text never squeezes the rest; one longer than the room left ends in an ellipsis. The menu
        bar itself is hidden; its shortcuts stay."""
        row_box = QtWidgets.QWidget()
        row_box.setObjectName("topButtons")
        row = QtWidgets.QHBoxLayout(row_box)
        row.setContentsMargins(0, 2, 10, 2)
        row.setSpacing(8)
        title = QtWidgets.QLabel(APP)
        title.setObjectName("appTitle")
        row.addWidget(title)
        bar = self.menuBar()
        for menu_action in list(bar.actions()):
            menu = menu_action.menu()
            if menu is None:
                continue
            self.addActions(menu.actions())                         # Ctrl+N, Ctrl+O, Ctrl+S with the bar hidden
            b = QtWidgets.QToolButton()
            b.setText(menu_action.text())
            b.setMenu(menu)
            b.setPopupMode(QtWidgets.QToolButton.InstantPopup)
            b.setObjectName("menuButton")
            row.addWidget(b)
        bar.hide()

        def divider():
            line = QtWidgets.QFrame()
            line.setObjectName("topDivider")
            line.setFixedSize(1, 24)
            return line

        def button(text, picture, name=""):
            b = QtWidgets.QToolButton()
            b.setText(text)
            if picture:
                b.setIcon(icon(picture))
            b.setIconSize(QtCore.QSize(18, 18))
            b.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon if text else QtCore.Qt.ToolButtonIconOnly)
            if name:
                b.setObjectName(name)
            return b

        row.addSpacing(6)
        row.addWidget(divider())
        row.addSpacing(6)
        switch = QtWidgets.QWidget()
        two = QtWidgets.QHBoxLayout(switch)
        two.setContentsMargins(0, 0, 0, 0)
        two.setSpacing(0)
        self.part_button = button("Part", "geometry", "segLeft")
        self.design_button = button("Design", "materials", "segRight")
        group = QtWidgets.QButtonGroup(switch)
        for b in (self.part_button, self.design_button):
            b.setCheckable(True)
            group.addButton(b)
            two.addWidget(b)
        self.part_button.clicked.connect(lambda: self.show_setup_view())
        self.design_button.clicked.connect(lambda: self.show_design_view())
        row.addWidget(switch)
        self.theme_button = button("", "moon", "themeButton")
        self.theme_button.clicked.connect(lambda: self.set_dark_view(not self.dark_view))
        row.addWidget(self.theme_button)
        self.view_button = button("View", "display")
        self.view_button.clicked.connect(lambda: self.open_display_options_window())
        row.addWidget(self.view_button)
        self.export_button = button("Export STL", "export")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export_stl)
        row.addWidget(self.export_button)
        self.legend = QtWidgets.QLabel(self.pv_frame)              # the design's materials, top left
        self.legend.setObjectName("legend")
        self.legend.setTextFormat(QtCore.Qt.RichText)
        self.legend.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.legend.hide()
        self.banner = Banner(self.pv_frame)
        self.banner.linkActivated.connect(lambda _: self._open_exported_folder())
        self.stl_done.connect(self._stl_done, QtCore.Qt.QueuedConnection)
        row.addSpacing(6)
        row.addWidget(divider())
        row.addSpacing(6)
        self.run_button = button("Run", "run_white", "runButton")
        self.run_button.clicked.connect(self.run_or_stop)
        row.addWidget(self.run_button)
        self.analyse_button = button("Analyse", "check_white", "analyseButton")
        self.analyse_button.clicked.connect(self.analyse)
        row.addWidget(self.analyse_button)
        self.progress_text = EllipsisLabel("")
        self.progress_text.setObjectName("progressText")
        row.addWidget(self.progress_text)
        self.top_row = QtWidgets.QToolBar()
        self.top_row.setObjectName("topBar")
        self.top_row.setMovable(False)
        self.top_row.setFloatable(False)
        self.top_row.toggleViewAction().setVisible(False)          # no "hide the tool bar" on a right click
        self.top_row.addWidget(row_box)
        self.addToolBar(QtCore.Qt.TopToolBarArea, self.top_row)
        self._running = False
        self._top_timer = QtCore.QTimer(self)                      # the row follows the run and the view
        self._top_timer.timeout.connect(self.update_top_row)
        self._top_timer.start(300)
        self._view_changed()

    def run_going_now(self):
        rw = getattr(self, "run_window", None)
        try:
            return rw is not None and bool(getattr(rw, "optimization_running", False))
        except RuntimeError:                                        # its strip was closed
            return False

    def run_or_stop(self):
        """Run starts the project's run in the Current run panel; while it goes, the same button stops it."""
        if self.run_going_now():
            self.run_window.stop_optimization()
            return
        self.part_up_to_date()
        rw = self.open_run_panel()
        if rw is not None:
            rw.start_optimization()

    def analyse(self):
        """Analyse: the solid part analysed once in one material, in the Current run panel (run_panel.py)."""
        if self.run_going_now():
            return False
        self.part_up_to_date()
        rw = self.open_run_panel()
        return rw is not None and rw.analyse()

    def update_top_row(self):
        running = self.run_going_now()
        if running != self._running:
            self._running = running
            self.run_layout(running)
            self.run_button.setText("Stop" if running else "Run")
            self.run_button.setIcon(icon("stop" if running else "run_white"))
            self.run_button.setObjectName("stopButton" if running else "runButton")
            self.run_button.style().unpolish(self.run_button)
            self.run_button.style().polish(self.run_button)
            self.analyse_button.setVisible(not running)            # steps aside for the progress: the row
            self.view_button.setVisible(not running)               # (View too)
        rw = getattr(self, "run_window", None)
        if running:
            self.run_button.setEnabled(not getattr(rw, "stop_requested", False))
            shown = rw.status.isVisible()                          # on screen in Current run: not said twice
            self.progress_text.setText("" if shown else re.sub(r"<[^>]+>", " ", rw.status.text()))
        else:
            self.run_button.setEnabled(self.project is not None)
            self.progress_text.setText("")
        self.run_button.setToolTip("" if self.project is not None else NO_PROJECT)
        self.analyse_button.setEnabled(self.project is not None)    # still fits a window 1225 px wide
        self.view_button.setEnabled(self.project is not None)
        self.view_button.setToolTip("How the part is drawn: its triangles, see-through, cuts" if self.project
                                    is not None else NO_PROJECT)
        self.analyse_button.setToolTip("" if self.project is not None else NO_PROJECT)
        shown = self.shown_run()
        self.export_button.setEnabled(shown is not None and not self.exporting)
        self.export_button.setToolTip(
            NO_PROJECT if self.project is None else "Exporting..." if self.exporting else
            "Write the design shown into its run's folder: smooth STL files of the whole part and of each "
            "material, and design_points.csv, a point cloud of the elements" if shown is not None else "Show a finished run's design to export it")
        if self.banner.isVisible():
            self.banner.place()

    # ------------------------------------------------------------------ Export STL
    def shown_run(self):
        """(folder, run, mesh) of the finished run whose design the 3D view shows, or None (the part, a run
        still going, two runs compared, another project's run)."""
        return self._shown_run if self.view == "design" and self._design is not None else None

    def export_stl(self):
        """The design shown, as smooth STL files in its run's folder (lsr_mmto/results/stl_export.py), made
        in the background; the banner on the 3D view says when it is done and links to the folder."""
        import threading
        shown = self.shown_run()
        if shown is None or self.exporting:
            return False
        folder, run, mesh = shown
        self.exporting = True
        self.update_top_row()
        self.banner.say(f"Exporting STL for the run of {html_escape(os.path.basename(os.path.normpath(folder)))}...")

        def work():
            from lsr_mmto.results import stl_export
            try:
                self.stl_done.emit(folder, stl_export.export(run, mesh, folder), "")
            except Exception as e:                                  # noqa: BLE001
                self.stl_done.emit(folder, None, str(e))
        self.export_thread = threading.Thread(target=work, daemon=True)
        self.export_thread.start()
        return True

    @QtCore.pyqtSlot(object, object, str)
    def _stl_done(self, folder, report, error):
        self.exporting = False
        self.update_top_row()
        if report is None:
            self.banner.say(f"The STL export failed: {html_escape(error)}", error=True, seconds=12)
            return
        self.exported_last = (folder, report)
        shown = self._shown_run
        unit = ((shown[1].config or {}).get("units") or {}).get("length", "") if shown and shown[0] == folder else ""
        for line in [f"STL exported to {folder}:"] + report.lines(unit):
            self.message_text.append(line)
        good = report.whole_closed and all(p.closed for p in report.pieces)
        files = 1 + len(report.pieces)
        note = "" if good else " (with problems: see the messages)"
        self.banner.say(f"{files} STL files saved{note} \u00b7 <a href='open'>Open folder</a>", error=not good,
                        seconds=8)
        results = getattr(self, "results_window", None)
        if results is not None:
            try:
                results.exported(folder)
            except RuntimeError:                                    # its strip was closed
                pass

    def _open_exported_folder(self):
        from .run_panel import open_folder
        if self.exported_last is not None:
            open_folder(self.exported_last[0])

    def run_layout(self, running):
        """While a run goes, the sidebar steps aside and the Current run panel takes half the window, beside
        the design growing in the 3D view (the divider between them can still be dragged); when it ends, the
        sidebar is back and the panel has the width it had before."""
        rw = getattr(self, "run_window", None)
        try:
            dock = rw.parentWidget() if rw is not None else None
        except RuntimeError:
            dock = None
        if not isinstance(dock, QtWidgets.QDockWidget):
            dock = None
        if running:
            self.sidebar.hide()
            if dock is not None:
                self._panel_width = dock.width()
                dock.show()
                dock.raise_()
                QtCore.QTimer.singleShot(0, lambda: self.resizeDocks([dock], [self.width() // 2], QtCore.Qt.Horizontal))
        else:
            self.sidebar.show()
            width = getattr(self, "_panel_width", None)
            if dock is not None and width:
                QtCore.QTimer.singleShot(0, lambda: self.resizeDocks([dock], [width], QtCore.Qt.Horizontal))

    def set_dark_view(self, dark):
        """The 3D view dark or light (the default), its drawings recoloured to suit; material colours stay."""
        self.dark_view = bool(dark)
        view_mode.set_background(self.plotter, self.dark_view)
        for widget in (self.pv_frame, self.legend):
            widget.setProperty("dark", self.dark_view)
            widget.style().unpolish(widget)
            widget.style().polish(widget)
        self.theme_button.setIcon(icon("sun" if self.dark_view else "moon"))
        self.theme_button.setToolTip("Light 3D view" if self.dark_view else "Dark 3D view")
        try:
            self.plotter.add_axes(color="white" if self.dark_view else "black")
        except Exception:                                           # noqa: BLE001  (no 3D view off-screen)
            pass
        view_mode.apply(self.plotter, self.dark_view)
        self.plotter.render()

    def view_colour(self, colour, text=False, dark_colour=None):
        """The colour to draw one of the window's own drawings with, in the current 3D view (dark_colour: its
        own colour in the dark view, if it has one)."""
        return view_mode.colour_for(colour, self.dark_view, text, dark_colour)

    def mark_drawing(self, prop, colour, text=False, dark_colour=None):
        """A drawing of the window's own, drawn with view_colour(colour, text, dark_colour): kept in step with
        the view."""
        view_mode.mark(prop, colour, self.dark_view, text, dark_colour)

    def open_display_options_window(self):
        if self._raise_if_open("_display_options_dialog"):
            return
        self._display_options_dialog = DisplayOptions(self)
        self._display_options_dialog.show()

    # ------------------------------------------------------------------ the window
    def create_status_bar(self):
        """The part's extent on the left, with its facts behind an (i); on the right, the point under the
        mouse, then Snap, Measure and Ruler as buttons with their pictures."""
        self.extent = QtWidgets.QLabel(APP)                        # the part's extent, once there is one
        self.statusBar().addWidget(self.extent)
        self.facts = Info("")                                       # the part, its volume and size, the database
        self.facts.setVisible(False)
        self.statusBar().addWidget(self.facts)
        self.coords = QtWidgets.QLabel("")
        set_style(self.coords, "color: #666666;")
        self.coords.setMinimumWidth(240)
        self.snap = QtWidgets.QComboBox()
        self.snap.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)   # its steps follow the part
        self.update_snaps()
        self.snap.setToolTip("Round the point under the mouse, a copied point and Measure to this step, in the "
                             "project's length unit")
        self.measure = QtWidgets.QToolButton()
        self.measure.setText("Measure")
        self.measure.setIcon(icon("measure"))
        self.measure.setCheckable(True)
        self.measure.setToolTip("Click two points on the part to see the distance between them; Esc to stop")
        self.measure.toggled.connect(self._measure_toggled)
        self.ruler_box = QtWidgets.QToolButton()
        self.ruler_box.setText("Ruler")
        self.ruler_box.setIcon(icon("ruler"))
        self.ruler_box.setCheckable(True)
        self.ruler_box.setToolTip("Show scales along the part, in the project's length unit")
        self.ruler_box.toggled.connect(lambda on: self.draw_ruler())
        tools = QtWidgets.QWidget()
        tools.setObjectName("viewTools")
        row = QtWidgets.QHBoxLayout(tools)
        row.setContentsMargins(0, 3, 8, 3)
        row.setSpacing(6)
        for b in (self.snap, self.measure, self.ruler_box):
            if isinstance(b, QtWidgets.QToolButton):
                b.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
                b.setIconSize(QtCore.QSize(16, 16))
            row.addWidget(b)
        self.measured = QtWidgets.QLabel("")
        self._measure_points = []
        self._measure_esc = QtWidgets.QShortcut(QKeySequence(QtCore.Qt.Key_Escape), self,
                                                activated=lambda: self.measure.setChecked(False))
        self._measure_esc.setEnabled(False)                         # Esc stops measuring, and only that
        self.statusBar().addPermanentWidget(self.measured)
        self.statusBar().addPermanentWidget(self.coords)
        self.statusBar().addPermanentWidget(tools)
        self._rulers = []
        self._picker = None
        QtCore.QTimer.singleShot(0, self._track_mouse)              # once the 3D view exists

    # ------------------------------------------------------------------ scale: the ruler and the mouse
    def length_unit(self):
        from .supports_and_loads_panel import field_unit
        return field_unit("length", self.project.units) if self.project is not None else ""

    def part_bounds(self):
        """(lowest, highest) corner of the part's STL, or None with no part."""
        if not getattr(self, "stl_geom", None):
            return None
        p = np.asarray(self.stl_geom.mesh.vectors, dtype=float).reshape(-1, 3)
        return p.min(axis=0), p.max(axis=0)

    @staticmethod
    def length_format(size):
        """printf format for lengths on a part of this size, with the size to 3 significant digits: on a
        200 mm part 200 and 16, on a 0.029 m part 0.0290 and 0.0160."""
        if size <= 0:
            return "%g"
        return f"%.{max(0, 2 - int(np.floor(np.log10(size * (1 + 1e-9)))))}f"

    def update_snaps(self):
        """The Snap steps for the part shown (snap_steps), with the length unit: Snap: 0.2 mm. The step
        chosen stays the same in the list (the finest stays the finest)."""
        b = self.part_bounds() if hasattr(self, "project") else None
        steps = snap_steps(float(np.max(b[1] - b[0]))) if b is not None else []
        unit = self.length_unit() if hasattr(self, "project") else ""
        chosen = self.snap.currentIndex()
        self.snap.clear()
        self.snap.addItem(icon("magnet"), "Snap: off", 0.0)
        for step in steps:
            self.snap.addItem(icon("magnet"), f"Snap: {np.format_float_positional(step, trim='-')} {unit}".rstrip(),
                              step)
        self.snap.setCurrentIndex(min(max(chosen, 0), self.snap.count() - 1))

    def part_extent_text(self):
        """The part's extent in words, for the region form: x 0 to 200, y 0 to 200, z 0 to 1 mm; a zero is 0
        whatever the part's size (on a 0.029 m part: x 0 to 0.0290)."""
        b = self.part_bounds()
        if b is None:
            return ""
        lo, hi = b
        f = self.length_format(float(np.max(hi - lo)))
        text = lambda v: "0" if float(f % v) == 0 else f % v
        parts = ", ".join(f"{a} {text(lo[k])} to {text(hi[k])}" for k, a in enumerate("xyz"))
        return without_minus_zero(f"The part spans {parts} {self.length_unit()}".rstrip() + ".")

    def part_facts(self):
        """The part's facts, shown behind the (i) beside its extent."""
        b = self.part_bounds()
        if b is None or self.project is None:
            return ""
        unit = self.length_unit()
        size = b[1] - b[0]
        f = self.length_format(float(np.max(size)))
        shapes = self.project.part_shapes
        lines = [f"Part: made of shapes ({len(shapes)} step{'s' if len(shapes) != 1 else ''})" if shapes is not None
                 else f"Part: {os.path.basename(self.project.stl_path())}"]
        try:
            volume = part_mass_properties(self.stl_geom)[1]
            lines.append(f"Volume: {volume:.4g} {unit}³".rstrip())
        except Exception:                                           # noqa: BLE001
            pass
        lines.append("Size: " + " × ".join(f % v for v in size) + f" {unit}".rstrip())
        lines.append(f"Material database: {self.project.database or 'none chosen yet'}")
        return without_minus_zero("\n".join(lines))

    def update_part_facts(self):
        text = self.part_facts()
        self.facts.setToolTip(text)
        self.facts.setVisible(bool(text))

    def update_geometry_info_text(self):
        """In place of PyTO-AD's text over the 3D view (model, volume, length, material): the part's facts
        go behind the (i) in the status bar, clear of the view."""
        self.plotter.remove_actor("geometry_info", reset_camera=False)
        self.update_part_facts()

    def draw_ruler(self):
        """Scales along the part's lowest x and y edges (and z, when the part has thickness), on or off
        with the Ruler tick."""
        for actor in self._rulers:
            self.plotter.remove_actor(actor, reset_camera=False)
        for name in [n for n in self.plotter.actors if str(n).startswith("ruler_origin")]:  # its dot too
            self.plotter.remove_actor(name, reset_camera=False)
        self._rulers = []
        b = self.part_bounds()
        self.coords.setText("")                                     # a new part: no old reading
        self._index_part()
        self.extent.setText(APP if b is None else
                            "Part: " + self.part_extent_text()[len("The part spans "):-1].replace(", ", " \u00b7 "))
        self.update_part_facts()
        self.update_snaps()
        for form in self.findChildren(RegionDialog):                # an open Selection form says it too
            form.show_extent()
        if b is not None and self.ruler_box.isChecked():
            lo, hi = b
            size = float(np.max(hi - lo))
            off = 0.06 * size
            style = dict(number_labels=3, font_size_factor=0.6, label_size_factor=1.3, tick_length=3,
                         tick_label_offset=6, label_color=self.view_colour("#8a8a8a", text=True),
                         tick_color=self.view_colour("#b5b5b5"), label_format=self.length_format(size))
            x0, y0, z1 = lo[0] - off, lo[1] - off, hi[2]
            lines = [([lo[0], y0, z1], [hi[0], y0, z1], False, self.length_unit()),
                     ([x0, hi[1], z1], [x0, lo[1], z1], True, "")]
            if hi[2] - lo[2] > 0.05 * size:                         # a plate shows no z scale; at the far
                x1, y1 = hi[0] + off, hi[1] + off                   # corner, clear of x and y when seen head on
                lines.append(([x1, y1, lo[2]], [x1, y1, hi[2]], False, ""))
            for a, b_, flip, title in lines:
                actor = self.plotter.add_ruler(a, b_, flip_range=flip, title=title, **style)
                for prop in (actor.GetLabelTextProperty(), actor.GetTitleTextProperty()):
                    prop.ItalicOff()
                    prop.BoldOff()
                    prop.ShadowOff()
                    self.mark_drawing(prop, "#8a8a8a", text=True)
                self.mark_drawing(actor.GetProperty(), "#b5b5b5")
                actor.SetPickable(False)
                self._rulers.append(actor)
            self._rulers.append(self.plotter.add_point_labels(          # the origin, where 0, 0, 0 is
                [[0.0, 0.0, 0.0]], ["0"], point_size=9, font_size=11, text_color="#666666",
                point_color="#666666", shape=None, render_points_as_spheres=True, always_visible=True,
                pickable=False, name="ruler_origin", reset_camera=False))
        self.plotter.render()

    def _track_mouse(self):
        """The point of the part under the mouse, in the status bar. A mouse move only notes where the
        mouse is; the lookup runs at most every 50 ms, never while a button is held (rotating, zooming)
        and never on top of a lookup still running, so a large part cannot pile them up."""
        import vtk
        try:
            self._picker = vtk.vtkCellPicker()
            self._picker.SetTolerance(0.0005)
            self._mouse_at, self._looking = None, False
            self._mouse_timer = QtCore.QTimer(self)
            self._mouse_timer.setSingleShot(True)
            self._mouse_timer.timeout.connect(self._look_up_mouse)
            self.plotter.iren.add_observer("MouseMoveEvent", self._mouse_moved)
        except Exception:                                           # noqa: BLE001  (no 3D view: no readout)
            self._picker = None

    def _mouse_moved(self, *_):
        self._mouse_at = self.plotter.iren.get_event_position()
        if not self._mouse_timer.isActive():
            self._mouse_timer.start(50)

    def _look_up_mouse(self):
        if self._looking or QtWidgets.QApplication.mouseButtons() != QtCore.Qt.NoButton:
            return                                                  # rotating: read it when the button is up
        self._looking = True
        try:
            self.show_point_under_mouse(self._mouse_at)
        finally:
            self._looking = False

    def part_actor(self):
        """The part's own actor in the 3D view (its STL), or None. A preview's or a design's drawing is never it,
        even with as many cells."""
        n = len(self.stl_geom.mesh.vectors) if getattr(self, "stl_geom", None) else -1
        drawn = [a for name, a in self.plotter.actors.items() if str(name).startswith(("mmto_", "result_"))]
        for actor in self.plotter.renderer.GetActors():
            data = actor.GetMapper().GetInput() if actor.GetMapper() else None
            if data is not None and data.GetNumberOfCells() == n and not any(actor is a for a in drawn):
                return actor
        return None

    def _index_part(self):
        """The lookup searches only the part, through an index of its triangles built once per part."""
        import vtk
        if self._picker is None:
            return
        self._picker.InitializePickList()
        self._picker.RemoveAllLocators()
        actor = self.part_actor()
        if actor is not None:
            locator = vtk.vtkStaticCellLocator()
            locator.SetDataSet(actor.GetMapper().GetInput())
            locator.BuildLocator()
            self._picker.AddLocator(locator)
            self._picker.AddPickList(actor)
        self._picker.SetPickFromList(True)

    def show_point_under_mouse(self, position=None):
        if self._picker is None or self.part_bounds() is None or position is None and self._mouse_at is None:
            self.coords.setText("")
            return
        x, y = position or self._mouse_at
        if self._picker.Pick(x, y, 0, self.plotter.renderer) and self._picker.GetCellId() >= 0:
            p = np.asarray(self._picker.GetPickPosition())
            self.coords.setText(f"x {p[0]:.4g}   y {p[1]:.4g}   z {p[2]:.4g}" + (
                f"  \u2192  {point_text(self.snapped(p))}" if self.snap.currentData() else "") +
                f" {self.length_unit()}")
        else:
            self.coords.setText("")
        panel = getattr(self, "supports_panel", None)
        if in_open_strip(panel):                                    # also on the form in front, if any
            panel.show_mouse(self.coords.text())

    def snapped(self, p):
        """p rounded to the Snap step (unchanged with Snap off)."""
        step = self.snap.currentData() or 0.0
        p = np.asarray(p, dtype=float)
        return np.round(p / step) * step if step else p

    # ------------------------------------------------------------------ measuring
    def _measure_toggled(self, on):
        if on:
            self.show_part()                                        # Measure reads the mouse on the part
        self._measure_esc.setEnabled(on)
        self._measure_points = []
        self._draw_measure()
        self.measured.setText("Measure: click the first point" if on else "")

    def on_left_button_press(self, picked_point, picker=None):
        """A click on the part, by what is in front: Measure on, a point to measure; the Pick strip open,
        picking; a form open under Supports and loads, the (snapped) point copied to paste. Otherwise a
        click selects nothing: it is the start of turning the view."""
        panel = getattr(self, "supports_panel", None)
        if not self.measure.isChecked():
            form_open = in_open_strip(panel) and panel.stack.currentIndex() > 0
            if form_open and self.picking_window() is None:
                actor = picker.GetActor() if hasattr(picker, "GetActor") else None
                if picker is not None and picker.GetCellId() >= 0 and actor in (None, self.part_actor()) and \
                        panel.take_click(picker.GetCellId()):                # a form waiting for a click: its
                    return None                                             # Click a hole
                if picker is not None and picker.GetCellId() >= 0:
                    text = point_text(self.snapped(picked_point))
                    QtWidgets.QApplication.clipboard().setText(text)
                    panel.show_copied(text)
                return None
            if self.picking_window() is not None:
                self.pick_faces(picked_point, picker)
            return None
        if picker is None or picker.GetCellId() < 0:
            return
        if len(self._measure_points) == 2:                          # a third click starts again
            self._measure_points = []
        self._measure_points.append(self.snapped(picked_point))
        self._draw_measure()
        if len(self._measure_points) == 1:
            self.measured.setText("Measure: click the second point")
        else:
            a, b = self._measure_points
            d, unit, f = b - a, self.length_unit(), "%.4g"
            self.measured.setText(f"Distance {f % np.linalg.norm(d)} {unit}  (dx {f % d[0]}, dy {f % d[1]}, "
                                  f"dz {f % d[2]})")

    def wall_triangles(self, cell):
        """(normals, corners) of the triangles joined to triangle cell with no sharp edge between, grown as
        a click in the Pick window's Facet mode grows (select_triangles). What is picked there stays as it was."""
        geom = self.stl_geom
        kept, mode = list(geom.tri_highlight), getattr(self, "highlight_mode", "coarse")
        geom.tri_highlight = [False] * len(kept)
        self.highlight_mode = "coarse"
        try:
            self.select_triangles(cell)
            wall = np.flatnonzero(geom.tri_highlight)
        finally:
            geom.tri_highlight, self.highlight_mode = kept, mode
        return np.asarray(geom.tri_normals, dtype=float)[wall], np.asarray(geom.mesh.vectors, dtype=float)[wall]

    def picked_count(self):
        """How many triangles are selected in the Pick strip."""
        geom = getattr(self, "stl_geom", None)
        return int(np.count_nonzero(geom.tri_highlight)) if geom else 0

    def show_picked_count(self):
        n = self.picked_count()
        self.measured.setText(f"{n} triangle{'s' if n != 1 else ''} selected" if n else "")

    def pick_faces(self, picked_point, picker):
        """A click with the Pick strip open: the face under the mouse is selected (or, in node mode, the
        nearest node), with the count in the status bar rather than a line in the messages per click."""
        if getattr(self, "highlight_mode", "coarse") == "node":
            return super().on_left_button_press(picked_point, picker)
        if picker is None or not self.stl_geom or picker.GetCellId() < 0:
            return None
        actor = picker.GetActor() if hasattr(picker, "GetActor") else None
        if actor is not None and actor is not self.part_actor():
            return None                                             # a drawing over the part, not the part
        cell = picker.GetCellId()
        if cell in self.constrained_triangles:
            return None
        if self.select_triangles(cell)[0] > 0:
            self.update_highlights()
        self.show_picked_count()
        return None

    def on_right_button_press(self, obj, event):
        """A right click with the Pick strip open clears what is selected in it (as its Clear picks does);
        otherwise it does nothing."""
        if self.picking_window() is not None and self.stl_geom:
            self.clear_picks()

    def _draw_measure(self):
        import pyvista as pv
        for name in [n for n in self.plotter.actors if str(n).startswith("measure_")]:
            self.plotter.remove_actor(name, reset_camera=False)
        pts = self._measure_points
        light, dark = MEASURE_COLOURS
        colour = self.view_colour(light, dark_colour=dark)
        drawn = []
        if pts:
            drawn.append(self.plotter.add_mesh(pv.PolyData(np.vstack(pts)), color=colour, point_size=12,
                                               render_points_as_spheres=True, pickable=False, name="measure_points"))
        if len(pts) == 2:
            drawn.append(self.plotter.add_mesh(pv.Line(pts[0], pts[1]), color=colour, line_width=3, pickable=False,
                                               name="measure_line"))
        for actor in drawn:
            self.mark_drawing(actor.GetProperty(), light, dark_colour=dark)
        self.plotter.render()

    def _build_menu(self):
        file_menu = self.menuBar().addMenu("&File")
        for text, key, slot in (("&New...", QKeySequence.New, self.new_project),
                                ("&Open...", QKeySequence.Open, self.open_project),
                                ("&Save", QKeySequence.Save, self.save_project),
                                ("Save &As...", QKeySequence.SaveAs, self.save_project_as)):
            action = file_menu.addAction(text)
            action.setShortcut(key)
            action.triggered.connect(lambda _=False, s=slot: s())
        file_menu.addSeparator()
        file_menu.addAction("&Export as script").triggered.connect(lambda: self.export_script())
        file_menu.addAction("&Run script...").triggered.connect(lambda: self.run_script())
        file_menu.addSeparator()
        file_menu.addAction("E&xit").triggered.connect(self.close)
        help_menu = self.menuBar().addMenu("&Help")
        guide = help_menu.addAction("&User guide")
        guide.setShortcut(QKeySequence.HelpContents)                # F1
        guide.triggered.connect(lambda: open_user_guide(self))
        help_menu.addAction("&Researcher guide").triggered.connect(lambda: open_researcher_guide(self))
        help_menu.addAction(f"About {APP}").triggered.connect(self._about)

    def _about(self):
        QtWidgets.QMessageBox.information(
            self, f"About {APP}", f"{APP}: multi-material topology optimization with a latent material "
                                  f"space.")

    # ------------------------------------------------------------------ unsaved changes
    def _state(self):
        p = self.project
        stl = os.path.abspath(p.stl_path()) if p.stl is not None else None     # shapes are in to_dict: none built
        return json.dumps([p.to_dict(), p.units, stl], sort_keys=True, default=str)

    def is_dirty(self):
        """True when the project has changes not in its file (always, for a project never saved)."""
        return self.project is not None and (self.path is None or self._state() != self._saved)

    def _refresh_title(self):
        """The title, the side buttons' marks and the errors and warnings in the message panel, after any
        change of the project."""
        if not self.part_waiting:                                   # (the checks build a part made of shapes)
            errors = self.project.validate() if self.project is not None else []
            self.update_side_marks(errors)
            self.show_problems(errors)
        if self.project is None:
            self.setWindowTitle(APP)
            return
        name = os.path.splitext(os.path.basename(self.path))[0] if self.path else self.project.name
        example = " (example)" if self.template else ""
        self.setWindowTitle(f"{name}{example}{'*' if self.is_dirty() else ''} - {APP}")

    def _ask_to_save(self):
        """False when the user cancels. Asks only when there are unsaved changes."""
        if not self.is_dirty():
            return True
        answer = QtWidgets.QMessageBox.question(
            self, APP, f"Save the changes to {self.windowTitle().split('*')[0]}?",
            QtWidgets.QMessageBox.Save | QtWidgets.QMessageBox.Discard | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Save)
        if answer == QtWidgets.QMessageBox.Save:
            return self.save_project()
        return answer == QtWidgets.QMessageBox.Discard

    def closeEvent(self, event):
        if not self.run_going() and self._ask_to_save():
            self.part_waiting = False                               # unsaved shapes, discarded: not built
            event.accept()
        else:
            event.ignore()

    # ------------------------------------------------------------------ New, Open, Save
    def _folder(self):
        return os.path.dirname(self.path) if self.path else os.getcwd()

    def _location(self):
        """Where a new project folder goes by default: beside the project open now (in its own folder),
        or else the Documents folder."""
        from lsr_mmto.problem.project_folder import has_own_folder
        if self.project is not None and self.path and not self.template:
            here = os.path.dirname(self.path)
            return os.path.dirname(here) if has_own_folder(self.project) else here
        documents = os.path.join(os.path.expanduser("~"), "Documents")
        return documents if os.path.isdir(documents) else os.path.expanduser("~")

    def own_folder(self):
        """True when the project open is saved in a project folder of its own (not an example)."""
        from lsr_mmto.problem.project_folder import has_own_folder
        return self.project is not None and self.path is not None and not self.template and \
            has_own_folder(self.project)

    def run_going(self):
        """True, after saying so, when a run is going: no other project, no closing, until it stops."""
        run = getattr(self, "run_window", None)
        if in_open_strip(run) and run.optimization_running:
            QtWidgets.QMessageBox.information(self, APP, "A run is going. Stop it first (Run > Stop); the design "
                                                         "reached so far is kept.")
            return True
        return False

    def new_project(self, stl=None, folder=None):
        """A project in a new folder of its own, every setting at its default: the folder is made, and the
        project saved there with no part yet (or with stl copied into it). With no folder given, a dialog asks
        for the name, the location and the physics; a project with no part opens the Geometry step."""
        from lsr_mmto.problem import project_folder
        if self.run_going() or not self._ask_to_save():
            return False
        if folder is None:
            dialog = ProjectFolderDialog(self, "New project", self._location(), new=True)
            if not dialog.exec_():
                return False
            folder, physics = dialog.folder(), dialog.physics_name()
        else:
            physics = None
        try:
            p, path = project_folder.create(folder, stl, physics=physics)
            project_folder.write_project_script(p)
        except (OSError, ValueError) as e:
            QtWidgets.QMessageBox.warning(self, "New project", f"The project was not made: {e}")
            return False
        self._show(p, path)
        if not p.has_part():
            self.open_geometry_panel()
        return True

    def open_project(self, path=None):
        from lsr_mmto.problem.project import Project
        if self.run_going() or not self._ask_to_save():
            return False
        if path is None:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open project", self._folder(), PROJECT_FILTER,
                                                            options=FILE_DIALOG_OPTIONS)
            if not path:
                return False
        from gui import crash_report
        crash_report.write(f"opening the project {os.path.abspath(path)}")
        error = mmto_file_error(path)
        if error is None:
            try:
                p = Project.load(path)
            except Exception as e:                                  # noqa: BLE001
                error = f"{os.path.basename(path)} could not be loaded: {e}"
        if error:
            QtWidgets.QMessageBox.warning(self, "Open project", error)
            self.message_text.append(error)
            return False
        p.keep_database_version()                   # a change made to its database outside the app, kept
        self._show(p, os.path.abspath(path))
        return True

    def save_project(self):
        """Save in place; a project never saved, or an example, is saved as a new project (Save As)."""
        if self.project is None:
            return False
        if self.path is None or self.template:
            return self.save_project_as()
        return self._write(self.path)

    def save_project_as(self, path=None):
        """Save as a new project: with no path, a dialog asks for a name and a location and makes the
        project folder there. Everything the project uses (the STL, the database and its network) is
        copied into the folder, and the project takes the new name. Results stay with the old project."""
        from lsr_mmto.problem import project_folder
        if self.project is None:
            return False
        if path is None:
            dialog = ProjectFolderDialog(self, "Save as a new project", self._location(),
                                         name=self.project.name if self.template else f"{self.project.name} copy")
            if not dialog.exec_():
                return False
            path = os.path.join(dialog.folder(), f"{os.path.basename(dialog.folder())}.mmto")
        if not path.lower().endswith(".mmto"):
            path += ".mmto"
        packed = self.project.copy(name=os.path.splitext(os.path.basename(path))[0])
        try:
            project_folder.pack(packed, os.path.dirname(os.path.abspath(path)))
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Save project", f"Not saved: {e}")
            return False
        p = self.project
        old = p.name, p.base_dir, p.stl, p._database, p.selections
        # the regions too: pack points a region's own files (an inside_stl surface) at their copies in part/;
        # the database is the same one moved, so its settings stay as they are
        p.name, p.base_dir, p.stl, p._database, p.selections = (packed.name, packed.base_dir, packed.stl,
                                                               packed.database, packed.selections)
        if not self._write(path):
            p.name, p.base_dir, p.stl, p._database, p.selections = old
            return False
        if self.template:
            self.template = False
            self.message_text.append("Saved as a project of your own; the example is unchanged.")
            self._refresh_title()
        self.update_part_facts()
        return True

    # ------------------------------------------------------------------ the project as a Python script
    def export_script(self):
        """The project's project script, <name>_setup.py in its folder (project_folder.project_script), written
        again from the project after a save, so that it matches the file. Every save writes it too; this
        says where it is. Edited in any editor, it comes back with Run script."""
        from lsr_mmto.problem import project_folder
        if self.project is None:
            return None
        if self.path is None or self.template or self.is_dirty():
            answer = QtWidgets.QMessageBox.question(
                self, "Export as script", "The project is saved first, so the script matches the file. Save now?",
                QtWidgets.QMessageBox.Save | QtWidgets.QMessageBox.Cancel)
            if answer != QtWidgets.QMessageBox.Save or not self.save_project():
                return None
        try:
            path = project_folder.write_project_script(self.project)
        except (OSError, ValueError) as e:
            QtWidgets.QMessageBox.warning(self, "Export as script", f"Not written: {e}")
            return None
        self.message_text.append(f"Script written: {path}. Edit it in any editor, then File > Run script.")
        return path

    def run_script(self, path=None):
        """A Python script run with this Python, in the background; what it prints goes to the message
        panel, and the project it saves (the newest .mmto written in its folder while it ran) is opened.
        Unsaved changes are asked about first, since the script may save over the project file."""
        if self.run_going() or not self._ask_to_save():
            return False
        if getattr(self, "script_process", None) is not None:
            QtWidgets.QMessageBox.information(self, "Run script", "A script is running; wait for it to finish.")
            return False
        if path is None:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Run script", self._folder(), SCRIPT_FILTER,
                                                            options=FILE_DIALOG_OPTIONS)
            if not path:
                return False
        import time
        path = os.path.abspath(path)
        folder = os.path.dirname(path)
        process = QtCore.QProcess(self)
        process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        process.setWorkingDirectory(folder)
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")                    # what it prints, read the same on Windows
        process.setProcessEnvironment(env)
        self._script_text = ""
        process.readyReadStandardOutput.connect(lambda: self._script_output(process))
        started = time.time()
        process.finished.connect(lambda code, _status: self._script_finished(path, code, started))
        self.script_process = process
        self.message_text.append(f"Running {path}...")
        process.start(sys.executable, ["-u", path])
        if not process.waitForStarted(10000):
            self.script_process = None
            self.message_text.append(f"The script could not be started: {process.errorString()}")
            return False
        return True

    def _script_output(self, process, final=False):
        """What the script printed, a whole line at a time, into the message panel."""
        self._script_text += bytes(process.readAllStandardOutput()).decode("utf-8", errors="replace")
        lines = self._script_text.replace("\r\n", "\n").split("\n")
        self._script_text = "" if final else lines.pop()
        for line in lines:
            if line.strip():
                self.message_text.append(line)

    def _script_finished(self, path, code, started):
        self._script_output(self.script_process, final=True)
        self.script_process = None
        name = os.path.basename(path)
        if code != 0:
            self.message_text.append(f"{name} stopped with an error; what it printed is above.")
            return
        folder = os.path.dirname(path)
        saved = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".mmto")]
        saved = [f for f in saved if os.path.getmtime(f) >= started]
        if not saved:
            self.message_text.append(f"{name} ran, but saved no project in its folder (a script ends with "
                                     f"p.save(...)).")
            return
        newest = max(saved, key=os.path.getmtime)
        if self.project is not None:
            self._saved = self._state()                             # asked about already: no second question
        if self.open_project(newest):
            self.message_text.append(f"{name} ran: {newest} opened.")

    def _write(self, path):
        """The project saved to path, and its project script written again to match (the window's saves only)."""
        from lsr_mmto.problem.project_folder import write_project_script
        try:
            self.project.save(path)
        except Exception as e:                                      # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "Save project", f"Not saved: {e}")
            return False
        self.path, self._saved = os.path.abspath(path), self._state()
        self.message_text.append(f"Saved {self.path}")
        try:
            write_project_script(self.project)
        except (OSError, ValueError) as e:
            self.message_text.append(f"The project script was not written: {e}")
        self._refresh_title()
        return True

    def _show(self, project, path):
        """Make project the one in the window: PyTO-AD's state reset, units synced, the STL drawn."""
        self.part_waiting = False                                   # the last project's shape edits: not built
        for attr in ("geometry_panel", "supports_panel", "run_window", "results_window") + \
                tuple(c.ATTR for c in PICK_WINDOWS):
            w = getattr(self, attr, None)                           # windows on the previous project
            if w is not None:
                try:
                    w.close()
                except RuntimeError:
                    pass
        self.preview_on = False
        self.part_waiting = False
        self.project, self.path = project, path
        self.template = is_example(path)
        self._design, self.view, self._shown_wide = None, "setup", False    # the previous project's design goes
        self._shown_run = None
        self._remove_design()                                       # its drawing, colour bars and legend too
        filled = project.complete_settings()                        # a file missing settings: filled from defaults
        self._saved = self._state() if path else None                # ... which is not a change; Save writes them
        self.init_state()                                           # PyTO-AD's own fresh state
        self._units_to_window()
        for actor in self._rulers:                                  # the old part's scales
            self.plotter.remove_actor(actor, reset_camera=False)
        self._rulers = []
        self._marks_later = True                                    # the side marks once the part is drawn
        try:
            if os.path.isfile(project.stl_path()):
                loader = PartLoader(self)                           # draws the STL, picking on
                loader.load_geometry(project.stl_path())
                loader.deleteLater()
            else:
                self.plotter.clear_actors()
        finally:
            self._marks_later = False
        QtCore.QTimer.singleShot(0, self.update_side_marks)
        self.draw_ruler()
        self._view_changed()
        self.message_text.clear()                                   # the loader's own lines go too
        self.message_text.append(f"Project {project.name}" + (f": {path}" if path else " (not saved yet)"))
        if self.template:
            self.message_text.append("This is an example. Save makes a copy in a project folder of your own; the "
                                     "example itself stays as it is.")
        if not project.has_part():
            self.message_text.append("No part yet: add one in Geometry, the first button on the right.")
        elif not os.path.isfile(project.stl_path()):
            said = [str(e) for e in project.validate(network=False) if e.gui_step == "part"]
            self.message_text.append(said[0] if said else f"STL not found: {project.stl_path()}")
        if filled:
            self.message_text.append(f"{len(filled)} settings missing from the file were set to their defaults; "
                                     f"Save writes them.")
        self._refresh_title()
        self._project_or_not()

    # ------------------------------------------------------------------ units
    def _units_to_window(self):
        """PyTO-AD's Settings take the project's unit system (MKS for a project that declares none,
        since the Units dialog has no 'none')."""
        s = self.settings
        units = self.project.units if self.project.units in UNIT_SYSTEMS else "MKS"
        s.update_settings(units, s.temperature_unit, s.angle_unit)

    def open_units_window(self):
        """PyTO-AD's Units dialog (as MainWindow.open_units_window); Apply sets the project's units.
        Nothing is converted: the numbers stay as written, the unit warnings are checked again, and the
        lengths shown with their unit (the part's extent, the ruler, the Snap steps) are written again."""
        dialog = UnitsWindow(self, self.settings)
        if dialog.exec_() and self.project is not None and self.project.units != self.settings.unit_system:
            self.project.units = self.settings.unit_system
            self.close_picking_windows()                            # their values are in the units they opened in
            self.draw_ruler()
            self.message_text.append(f"Project units: {self.project.units}. Numbers are not converted.")
            self._refresh_title()

    # ------------------------------------------------------------------ Materials, Formulation, Settings
    def open_panel(self, name):
        """One of PANELS on the project; OK puts its changes in, Cancel drops them."""
        if self.project is None:
            QtWidgets.QMessageBox.information(self, APP, "Start a project first: File > New or File > Open.")
            return None
        panel = PANELS[name](self, self.project)
        if panel.exec_():
            self.apply_panel(panel)
        return panel

    def apply_panel(self, panel):
        lines = panel.apply(self.project)
        if isinstance(panel, MaterialsPanel):         # a limit still at its starting value follows the materials
            from lsr_mmto.formulation.quantities import restarted_limits
            lines += restarted_limits(panel.starting_limits, self.project)
        if lines and isinstance(panel, MaterialsPanel) and self.own_folder():
            from lsr_mmto.problem.project_folder import bring_in_database
            try:
                copied = bring_in_database(self.project)
            except OSError as e:
                copied, lines = None, lines + [f"The database could not be copied into the project: {e}"]
            if copied:
                lines.append(f"Copied into the project folder: {copied}, with its trained network if it has one")
        if isinstance(panel, MaterialsPanel):
            self.project.keep_database_version()    # the database the project uses now has its version
        self.update_part_facts()
        for line in lines:
            self.message_text.append(line)
        self._refresh_title()

    def convert_database_units(self, parent=None):
        """Convert to <units> units (Materials): a window shows each database column in other units than the
        project's and the limits written for the old numbers; its OK writes the converted database as the
        project's own copy (project_folder.convert_database_units; a shipped one is never written), with its
        network unchanged, converts the limits when ticked, says what was converted and saves the project, so
        that its file and the database always go together. Returns those lines, or None when nothing was
        converted."""
        from lsr_mmto.problem.project_folder import convert_database_units
        from .materials_panel import ConvertUnitsDialog, conversion_lines
        columns, limits = self.project.unit_conversion() if self.project is not None else ([], [])
        if not columns or not self.own_folder():
            return None
        dialog = ConvertUnitsDialog(parent or self, self.project, columns, limits)
        if not dialog.exec_():
            return None
        try:
            columns, limits = convert_database_units(self.project, limits=dialog.limits.isChecked())
        except (OSError, ValueError) as e:
            QtWidgets.QMessageBox.warning(parent or self, "Convert units", f"Nothing was converted: {e}")
            return None
        column_lines, limit_lines = conversion_lines(self.project, columns, limits)
        lines = [f"Database converted to {self.project.units} units ({self.project.database}, its trained network "
                 f"kept): {'; '.join(column_lines)}"]
        if limit_lines:
            lines.append(f"Limits converted: {'; '.join(limit_lines)}")
        self.update_part_facts()
        for line in lines:
            self.message_text.append(line)
        self._write(self.path)                                      # the project file matches the database
        self._refresh_title()
        return lines

    def rename_database(self, name, parent=None):
        """Rename... (Materials): the project's own database renamed name, with its network and all its versions
        (database_versions.rename_database), the project pointed at the new name and saved, so that its file and
        the database always go together (as Convert units does). Returns the line said, or None when nothing was
        renamed (why, in a message)."""
        from lsr_mmto.materials.database_versions import rename_database
        from lsr_mmto.materials.databases import in_shipped_folder
        from lsr_mmto.problem.project_folder import inside
        if self.project is None or self.project.database is None or not self.own_folder() or self.run_going():
            return None
        xlsx = self.project.database_paths()[0]
        if in_shipped_folder(xlsx) or not inside(xlsx, self.project.base_dir):
            return None
        old = self.project.database
        try:
            path = rename_database(xlsx, name)
        except (OSError, ValueError) as e:
            QtWidgets.QMessageBox.warning(parent or self, "Rename database", f"Not renamed: {e}.")
            return None
        self.project.database = os.path.relpath(path, self.project.base_dir).replace("\\", "/")
        with_network = os.path.isfile(os.path.splitext(path)[0] + ".nt")
        line = (f"Database renamed: {os.path.splitext(os.path.basename(old))[0]} is now {name.strip()}"
                + (", with its trained network and its versions" if with_network else ", with its versions"))
        self.message_text.append(line)
        self._write(self.path)                                      # the project file matches the database
        return line

    def database_folder(self):
        """Where New database... writes by default: the project's materials folder; for an example,
        not beside it (the examples never change)."""
        if self.own_folder():
            folder = os.path.join(self.project.base_dir, "materials")
            os.makedirs(folder, exist_ok=True)
            return folder
        return self._location() if self.template else self.project.base_dir

    def open_materials_panel(self):
        return self.open_panel("Materials")

    def open_formulation_panel(self):
        return self.open_panel("Formulation")

    def open_settings_panel(self):
        return self.open_panel("Settings")

    # ------------------------------------------------------------------ supports and loads
    def open_geometry_panel(self):
        """The Geometry strip: the project's part, from an STL file or from shapes, beside the 3D view."""
        if self.project is None:
            QtWidgets.QMessageBox.information(self, APP, "Start a project first: File > New or File > Open.")
            return None
        self.show_setup_view()
        self.show_part()                                            # the step's shape is drawn over the part
        if not self._raise_if_open("geometry_panel"):
            from .geometry_panel import GeometryPanel
            self.geometry_panel = GeometryPanel(self)
            Strip(self.geometry_panel, self, "geometry_panel")
        return self.geometry_panel

    def open_geometry_window(self):
        """PyTO-AD's Geometry button (its handler, which BUTTON_CONFIG takes for a button of PyTO-AD's name) opens
        our Geometry strip, never PyTO-AD's own Load STL window."""
        return self.open_geometry_panel()

    def part_up_to_date(self):
        """The part built and drawn from its shapes when Geometry changed them and Update part was not pressed
        (before Supports and loads and a run, which work on the part as drawn)."""
        if self.part_waiting and self.project is not None:
            panel = getattr(self, "geometry_panel", None)
            if in_open_strip(panel):
                panel.update_part()
            else:
                self.update_part_from_shapes()

    def part_steps_changed(self):
        """The part's shapes were changed in Geometry: the project shows as changed, and the checks and the
        drawing wait for Update part (they would build the part on every change)."""
        self.part_waiting = True
        self._supports_need_a_part()
        self._refresh_title()

    def update_part_from_shapes(self):
        """Update part: the project's part built from its shapes and drawn; the checks follow. Returns the
        message of a part that cannot be made (the drawing then keeps the last part built), or None."""
        from lsr_mmto.problem.part_from_shapes import part_stl
        from lsr_mmto.problem.shapes import ShapeError
        self.part_waiting = False
        if not self.project.has_part():                             # every step deleted: no part to draw
            self._part_gone()
            return None
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            part_stl(self.project)
        except (ShapeError, OSError) as e:
            self._refresh_title()
            return str(e)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        names = triangle_selections(self.project)
        lines = ["Part updated"]
        if names:
            lines.append(f"Check the selections {', '.join(names)}: they are triangle numbers, and a changed part "
                         f"numbers its triangles anew.")
        self._mesh, self._mesh_key = None, None
        self._part_changed(lines)
        return None

    def _part_gone(self):
        """The drawing of the part taken away (its last step deleted); the checks follow."""
        self.plotter.clear_actors()
        for actor in self._rulers:
            self.plotter.remove_actor(actor, reset_camera=False)
        self._rulers = []
        self.stl_geom = None
        self._mesh, self._mesh_key = None, None
        self.update_part_facts()
        self._refresh_title()

    def show_step_shape(self, surface):
        """One step's shape drawn see-through over the part (the step chosen in Geometry); None takes it away.
        With no part drawn yet the view is fitted to the shape, since the camera may still be the last
        project's; with a part, the view stays and only the depth range the view draws takes the shape in."""
        import pyvista as pv
        self.plotter.remove_actor("step_shape", reset_camera=False)
        if surface is not None:
            faces = np.hstack([np.full((len(surface.faces), 1), 3), surface.faces]).ravel()
            self.plotter.add_mesh(pv.PolyData(np.asarray(surface.vertices), faces), name="step_shape",
                                  color="#2f5fe0", opacity=0.35, pickable=False, reset_camera=False)
            if self.part_actor() is None:
                self.plotter.reset_camera()
            else:
                self.plotter.renderer.ResetCameraClippingRange()
        self.plotter.render()

    def open_supports_and_loads_panel(self):
        if self.project is None:
            QtWidgets.QMessageBox.information(self, APP, "Start a project first: File > New or File > Open.")
            return None
        self.part_up_to_date()
        if not self.project.has_part():
            QtWidgets.QMessageBox.information(self, APP, "Add a part first, in Geometry.")
            return None
        self.show_setup_view()
        if not self._raise_if_open("supports_panel"):
            self.supports_panel = SupportsPanel(self)
            Strip(self.supports_panel, self, "supports_panel")
        return self.supports_panel

    def open_run_panel(self):
        """The Current run strip (PyTO-AD's Optimize window on LSR MMTO's run), beside Supports and loads."""
        if self.project is None:
            QtWidgets.QMessageBox.information(self, APP, "Start a project first: File > New or File > Open.")
            return None
        if not self._raise_if_open("run_window"):
            from .run_panel import RunWindow
            self.run_window = RunWindow(self)
            self._dock_beside(Strip(self.run_window, self, "run_window"))
        return self.run_window

    def open_results_panel(self, folder=None):
        """The Results strip: this project's runs, each shown on the part and in tabs; folder, a run
        to show at once."""
        if self.project is None:
            QtWidgets.QMessageBox.information(self, APP, "Start a project first: File > New or File > Open.")
            return None
        if not self._raise_if_open("results_window"):
            from .results_panel import ResultsWindow
            self.results_window = ResultsWindow(self)
            self._dock_beside(Strip(self.results_window, self, "results_window"))
        else:
            self.results_window.refresh()
        if folder is not None:
            self.results_window.select(folder)
        return self.results_window

    def _dock_beside(self, strip):
        """A new strip as a tab beside the strips already open, in front."""
        for attr in ("supports_panel", "run_window", "results_window"):
            other = getattr(self, attr, None)
            if other is not strip.widget() and in_open_strip(other):
                self.tabifyDockWidget(other.parentWidget(), strip)
                break
        strip.raise_()

    def picking_window(self):
        """The picking window open in front, or None: clicks on the part pick for it. With several open
        (thermoelastic, as tabs), the one whose tab is in front."""
        open_ = [getattr(self, c.ATTR, None) for c in PICK_WINDOWS]
        open_ = [w for w in open_ if in_open_strip(w)]
        front = [w for w in open_ if not w.visibleRegion().isEmpty()]
        return (front or open_ or [None])[0]

    def close_picking_windows(self, keep=None):
        """Every picking window open, but keep; picks not applied go with each."""
        for cls in PICK_WINDOWS:
            w = getattr(self, cls.ATTR, None)
            if w is not keep and in_open_strip(w):
                w.close()

    def pick_windows(self):
        """The picking windows (PICK_WINDOWS) that make a pick a kind of the project's physics takes: what Click
        on the part offers; none for a physics with nothing to pick."""
        wanted = picked_types(self.project)
        return [cls for cls in PICK_WINDOWS if cls.makes() & wanted]

    def open_pick_window(self, cls):
        """A picking window (one of PICK_WINDOWS), docked in the list's place, as a tab beside it; the part is
        shown, for its faces to be picked."""
        self.show_setup_view()
        self.show_part()
        if not self._raise_if_open(cls.ATTR):
            window = cls(self)
            setattr(self, cls.ATTR, window)
            strip = Strip(window, self, cls.ATTR)
            strip.visibilityChanged.connect(                        # its tab in front: its Selection mode
                lambda shown, w=window: shown and in_open_strip(w) and w.on_selection_mode_changed(0))
            panel = getattr(self, "supports_panel", None)
            if in_open_strip(panel):
                self.tabifyDockWidget(panel.parentWidget(), strip)
            strip.raise_()

    def open_structural_loads_window(self):
        """The Pick window of supports and forces (in place of MainWindow's)."""
        self.open_pick_window(PickWindow)

    def open_thermal_loads_window(self):
        """The Pick window of temperatures and heat (in place of MainWindow's)."""
        self.open_pick_window(ThermalPickWindow)

    def _raise_if_open(self, attr):
        """A docked window that is open, also behind a tab, comes to the front: no second copy."""
        w = getattr(self, attr, None)
        if in_open_strip(w):
            w.parentWidget().raise_()
            return True
        return super()._raise_if_open(attr)

    def project_changed(self):
        self._refresh_title()

    def update_LivVar(self, key, value=True):
        """PyTO-AD's state update; after an Apply in its Structural Loads window, the pick is adopted
        into the project (once the Apply has finished)."""
        super().update_LivVar(key, value)
        if self.project is not None and key in ("structural_loads.forces_applied",
                                                "structural_loads.fixed_constraints", "thermal_loads.applied"):
            QtCore.QTimer.singleShot(0, self.adopt_picks)

    def adopt_picks(self):
        """The supports and loads applied in a picking window (PICK_WINDOWS) become regions and supports and loads
        of the project, and leave the window's lists: the project is the only list. The Structural Loads
        window keeps its picks in this window's constraint_data and force_data; the others give theirs
        (picked_entries) and forget them (forget_picks)."""
        torques = [f for f in self.force_data if f.get("type") == "torque"]
        forces = [f for f in self.force_data if f.get("type", "force_xyz") == "force_xyz"]
        sets = sorted({f.get("load_set", 0) for f in forces} - {0})
        others = [w for w in (getattr(self, cls.ATTR, None) for cls in PICK_WINDOWS) if hasattr(w, "picked_entries")]
        picked = [entry for w in others for entry in w.picked_entries()]
        names, before = [], len(self.project.bcs)
        if self.constraint_data or forces or picked:
            try:
                names = self.project.adopt_picks({"constraint_data": list(self.constraint_data),
                                                  "force_data": forces, "picked": picked})
            except (NotImplementedError, ValueError) as e:
                self.message_text.append(f"Not added: {e}")
        for w in others:
            try:
                w.forget_picks()
            except RuntimeError:                                    # the window was already deleted
                pass
        for bc in self.project.bcs[before:]:                        # say what each pick became
            self.message_text.append(f"Added: {bc_name(bc['kind'])} on {bc['on']} "
                                     f"({bc_value(bc, self.project.units)})")
        if torques:
            self.message_text.append("A torque is not one of LSR MMTO's loads, so it was not added.")
        if sets:
            self.message_text.append(f"Load sets {sets}: LSR MMTO has one load case for now, so these loads "
                                     f"were added to it.")
        self.constraint_data, self.force_data = [], []
        self.constrained_triangles.clear()
        w = getattr(self, "structural_loads_window", None)
        try:
            if w is not None:
                w.redraw_loads()
                w.refresh_applied_list()
        except RuntimeError:                                        # the window was already deleted
            pass
        for name in list(self.plotter.actors):     # a load's label is two actors; the redraw leaves the
            if re.search(r"(force|torque|temp|total_heat|heat_flux)_text_\d+(-points)?$", str(name)):   # a dot
                self.plotter.remove_actor(name, reset_camera=False)
        panel = getattr(self, "supports_panel", None)
        if in_open_strip(panel):
            panel.after_change()
            if len(self.project.bcs) > before:                      # the round trip: back to the list,
                picking = self.picking_window()                     # the new entry selected; another
                if picking is not None:                             # picking window (a tab) stays as it is
                    picking.close()
                panel.parentWidget().raise_()
                panel.bcs.selectRow(len(self.project.bcs) - 1)
            return names
        if self.preview_on:
            self.draw_supports_and_loads()
        self._refresh_title()
        return names

    def preview_mesh(self):
        """The mesh a run of the project uses, built once and kept until the STL or the dofs change."""
        from lsr_mmto.problem.mesh import make_mesh
        p = self.project
        key = (os.path.abspath(p.stl_path()), p.n_dof, p.single_layer, p.unknowns_per_node())
        if key != self._mesh_key:
            self.message_text.append(f"Building the mesh ({p.n_dof} dofs) for the preview...")
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            try:
                QtWidgets.QApplication.processEvents()
                self._mesh = make_mesh(*key)
                self._mesh_key = key
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
        return self._mesh

    def draw_points(self, name, points, colour, size=10):
        import pyvista as pv
        self.plotter.remove_actor(name, reset_camera=False)
        if len(points):
            self.plotter.add_mesh(pv.PolyData(np.asarray(points, dtype=float)), color=colour, point_size=size,
                                  render_points_as_spheres=True, pickable=False, name=name)

    def clear_picks(self):
        """Faces and nodes picked but not applied: unselected, their markers gone."""
        self.selected_points, self.selected_regions = [], []
        self.update_point_markers()
        if self.stl_geom:
            self.stl_geom.tri_highlight = [False] * len(self.stl_geom.tri_highlight)
            self.update_highlights()
        if self.measured.text().endswith("selected"):
            self.measured.setText("")

    def _remove_preview(self):
        for name in [n for n in list(self.plotter.actors) if str(n).startswith("mmto_")]:
            self.plotter.remove_actor(name, reset_camera=False)
        self.preview_on = False
        self.show_part()

    def reads_mouse_on_part(self):
        """True while a picking window or a form under Supports and loads is open, or Measure is on: each reads
        the mouse on the part, so the part, not the run's mesh, is shown."""
        panel = getattr(self, "supports_panel", None)
        form_open = in_open_strip(panel) and panel.stack.currentIndex() > 0
        return self.picking_window() is not None or form_open or self.measure.isChecked()

    def show_part(self):
        """The part in place of the run's mesh (draw_run_mesh), on the Setup view: a form or a picking window
        reads the mouse on the part. The preview's nodes and arrows stay."""
        self.plotter.remove_actor("mmto_mesh", reset_camera=False)
        part = self.part_actor()
        if part is not None and self.view == "setup":
            part.SetVisibility(True)

    def draw_run_mesh(self, mesh, keep=()):
        """The run's mesh in place of the part, so supports and loads are checked on what the run solves: its
        elements on the outside as blocks with their edges, in the part's colour; the elements in keep (drawn
        apart, as keep-solid) left out. The part comes back with show_part. Nothing changes while the mouse is
        read on the part (reads_mouse_on_part)."""
        from .draw_design import _blocks
        if self.reads_mouse_on_part():
            return
        centres, h = np.asarray(mesh.elem_centers, dtype=float), np.asarray(mesh.elem_size, dtype=float)
        outside = outer_elements(centres, h)
        outside[np.asarray(keep, dtype=int)] = False
        self.plotter.remove_actor("mmto_mesh", reset_camera=False)
        if outside.any():
            self.plotter.add_mesh(_blocks(centres[outside], h, {}), color=MATERIAL_COLOR, show_edges=True,
                                  edge_color=MESH_EDGE_COLOUR, pickable=False, name="mmto_mesh", reset_camera=False)
        part = self.part_actor()
        if part is not None:
            part.SetVisibility(False)

    def clear_preview(self):
        """The preview drawings gone, back to the Setup view. The design is kept (Design, in the top row)."""
        self._remove_preview()
        self.show_setup_view(render=False)
        self.plotter.render()

    # ------------------------------------------------------------------ Setup view and Design view
    def set_design(self, draw, show=True, wide=False, run=None):
        """draw(window) draws a design (design.py); it is kept for the Design view until another is set
        (the next run) or the project changes. Shown now when show, or when the Design view is on.
        wide: it reaches beyond the part (two designs side by side), so the view is fitted to it.
        run: (folder, run, mesh) of the finished run of this project it is the design of, for Export STL."""
        self._design, self._wide = draw, wide
        self._shown_run = run if draw is not None else None
        if show or self.view == "design":
            self.show_design_view()
        else:
            self._view_changed()

    def _remove_design(self):
        from .draw_design import PREFIX
        for name in [n for n in list(self.plotter.actors) if str(n).startswith(PREFIX)]:
            self.plotter.remove_actor(name, reset_camera=False)
        for title in list(self.design_bars):
            try:
                self.plotter.remove_scalar_bar(title, render=False)
            except (KeyError, ValueError, TypeError):
                pass
        self.design_bars.clear()
        self.design_legend.clear()
        self.show_legend()

    def show_legend(self):
        """The design's materials at the top left of the 3D view: a swatch, the label and the share of each,
        largest first, from what the drawing put in design_legend (two columns, left and right, for two
        runs side by side). Shown only on the Design view, and only for a database of more than one material,
        also when the design uses one of them; it lists the materials the design uses."""
        from .draw_design import rgb
        several = any(len(column) >= 2 for column in self.design_legend)
        columns = [[row for row in column if row[2] > 0] for column in self.design_legend]
        if self.view != "design" or not several or not any(columns):
            self.legend.hide()
            return
        labels = list(dict.fromkeys(label for column in columns for _, label, _ in column))
        colour = {label: c for column in reversed(columns) for c, label, _ in column}
        shares = [{label: share for _, label, share in column} for column in columns]
        two = len(columns) > 1
        rows = ["<tr><td></td><td></td>" + "".join(f"<td align='right'><i>{side}</i></td>" for side in
                                                    ("left", "right")[:len(columns)]) + "</tr>"] if two else []
        for label in labels:
            r, g, b = (int(v) for v in rgb(colour[label]))
            rows.append(f"<tr><td><span style='color:#{r:02x}{g:02x}{b:02x}; font-size:13pt'>&#9632;</span></td>"
                        f"<td style='padding-left:6px; padding-right:12px'>{html_escape(label)}</td>" +
                        "".join(f"<td align='right' style='padding-left:10px'>{s.get(label, 0) * 100:.0f}%</td>"
                                for s in shares) + "</tr>")
        self.legend.setText(f"<table cellspacing='0' cellpadding='1'>{''.join(rows)}</table>")
        self.legend.adjustSize()
        self.legend.move(12, 12)
        self.legend.show()
        self.legend.raise_()

    def show_design_view(self):
        """The design in place of the part; previews are cleared. False when there is no design."""
        if self._design is None:
            return False
        self._remove_design()
        self._remove_preview()
        part = self.part_actor()
        if part is not None:
            part.SetVisibility(False)
        self.view = "design"
        try:
            self._design(self)
        except Exception as e:                                      # noqa: BLE001
            self.message_text.append(f"The design could not be drawn: {e}")
        self.show_legend()
        wide = getattr(self, "_wide", False)
        if wide or getattr(self, "_shown_wide", False):             # into or out of two designs: fit the view
            self.plotter.reset_camera()
        self._shown_wide = wide
        self._view_changed()
        self.plotter.render()
        return True

    def show_setup_view(self, render=True):
        """The part, for its supports, loads and previews; the design is kept for Design, in the top row."""
        if self.view == "setup":
            return
        self._remove_design()
        part = self.part_actor()
        if part is not None:
            part.SetVisibility(True)
        if getattr(self, "_shown_wide", False):                     # back from two designs: the part fills
            self.plotter.reset_camera()                             # the view again
            self._shown_wide = False
        self.view = "setup"
        self._view_changed()
        if render:
            self.plotter.render()

    def _view_changed(self):
        """The Part / Design switch follows the view; Design is greyed while there is no design."""
        if not hasattr(self, "design_button"):
            return
        self.part_button.setEnabled(self.project is not None)
        self.part_button.setToolTip("Show the part, with its supports and loads" if self.project is not None else
                                    NO_PROJECT)
        self.design_button.setEnabled(self._design is not None)
        self.design_button.setToolTip(NO_PROJECT if self.project is None else "Show the design" if
                                      self._design is not None else "A design shows here once a run has made one")
        (self.design_button if self.view == "design" and self._design is not None else self.part_button).setChecked(True)

    def _arrow(self, i, direction, points, size):
        """A load's arrows on its nodes (points; at most MAX_ARROWS of them, spread over the load), each along
        the load, its tip on its node, coming from outside the part. Where an arrow coming in would pass through
        the part anywhere along it (a load pulling away from the part, a thin plate too), it starts on its node
        instead."""
        import pyvista as pv
        d = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
        points = np.asarray(points, dtype=float)
        at, length = points[spread_out(points, MAX_ARROWS)], ARROW_SHARE * size
        step = 0.5 * float(np.min(self._mesh.elem_size)) if self._mesh is not None else length
        n = int(np.ceil(length / step))                             # points half an element apart along each
        along = np.arange(1, n + 1) / n                             # arrow coming in
        coming_in = at[:, None, :] - length * along[None, :, None] * d
        inside = self._inside_part(coming_in.reshape(-1, 3)).reshape(len(at), n).any(axis=1)
        starts = np.where(inside[:, None], at, at - length * d)
        cloud = pv.PolyData(starts)
        cloud["along"] = np.tile(d, (len(starts), 1))
        arrows = cloud.glyph(orient="along", scale=False, factor=length, geom=pv.Arrow())
        self.plotter.add_mesh(arrows, color=LOAD_COLOUR, pickable=False, name=f"mmto_arrow{i}", reset_camera=False)

    def _inside_part(self, points):
        """For each of points (n, 3), True when it is inside an element of the preview mesh (within half an
        element of its centre along each axis), or on its outside surface (an arrow along an edge of the part)."""
        points = np.atleast_2d(np.asarray(points, dtype=float))
        mesh = self._mesh
        if mesh is None:
            return np.zeros(len(points), dtype=bool)
        h = np.asarray(mesh.elem_size, dtype=float)
        if getattr(self, "_centre_tree", (None,))[0] is not mesh:
            from scipy.spatial import cKDTree
            self._centre_tree = (mesh, cKDTree(np.asarray(mesh.elem_centers, dtype=float) / h))
        distance, _ = self._centre_tree[1].query(points / h, p=np.inf)  # in element sizes, along the worst axis
        return distance <= 0.5 + 1e-9

    def draw_outline(self, name, selection, colour):
        """The selection's shape as edges, always in OUTLINE_COLOUR, apart from every colour the nodes use
        (place_outline); nothing for a place without one. colour is the nodes', kept for the call."""
        from lsr_mmto.problem import selections as S
        self.plotter.remove_actor(name, reset_camera=False)
        shape = place_outline(S.resolved(selection, self.project.selections), self.preview_mesh(),
                              self.project.base_dir)
        if shape is not None:
            self.plotter.add_mesh(shape, color=OUTLINE_COLOUR, style="wireframe", line_width=2, pickable=False, name=name,
                                  reset_camera=False)       # edges, not a see-through surface: transparency
                                                            # can hide the text over the 3D view

    def draw_one(self, name, colour, bc_index=None):
        """Only one selection on the run's mesh (a row clicked in Supports and loads): its nodes, its shape, and
        the arrows of the load at bc_index. Returns its node count."""
        p, mesh = self.project, self.preview_mesh()
        self.clear_preview()
        self.draw_run_mesh(mesh)
        xyz = np.asarray(mesh.node_xyz, dtype=float)
        nodes = p.evaluate(name, mesh, "nodes")
        self.draw_points(f"mmto_{name}", xyz[nodes], colour)
        self.draw_outline("mmto_outline", p.selections[name], colour)
        bc = p.bcs[bc_index] if bc_index is not None else None
        d = load_direction(bc) if bc is not None else None
        if d is not None and len(nodes) and np.linalg.norm(d) > 0:
            self._arrow(bc_index, d, xyz[nodes], float(np.linalg.norm(np.ptp(xyz, axis=0))))
        self.plotter.render()
        return len(nodes)

    def _material_colour(self, name):
        """The database colour of the material named name, or the keep-solid grey when it cannot be read."""
        try:
            from lsr_mmto.materials.databases import database_table, material_display
            xlsx = self.project.database_paths()[0]
            return material_display(xlsx)[0][[str(n) for n in database_table(xlsx)[0]].index(str(name))]
        except Exception:                                           # noqa: BLE001
            return KEEP_COLOUR

    def draw_supports_and_loads(self):
        """Every region on the run's mesh: supports blue, loads red with their arrows, other regions
        orange, keep-solid elements grey, fixed-material elements in their material's colour. Returns (report
        lines, {region: node count})."""
        from lsr_mmto.problem.boundary_conditions import BC_KINDS
        from .draw_design import _blocks
        p, mesh = self.project, self.preview_mesh()
        self.clear_preview()
        xyz, centres = np.asarray(mesh.node_xyz, dtype=float), np.asarray(mesh.elem_centers, dtype=float)
        role = {}
        for bc in p.bcs:
            if bc.get("kind") in BC_KINDS:
                role.setdefault(bc["on"], set()).add(BC_KINDS[bc["kind"]].role)
        lines, counts, kept = [], {}, []
        for name, s in p.selections.items():
            nodes = p.evaluate(name, mesh, "nodes")
            counts[name] = len(nodes)
            colour = (SUPPORT_COLOUR if "support" in role.get(name, ()) else
                      LOAD_COLOUR if "load" in role.get(name, ()) else OTHER_COLOUR)
            if name in role or name not in p.keep_solid_names:
                self.draw_points(f"mmto_{name}", xyz[nodes], colour)
            if name in p.keep_solid_names:                         # the kept elements, as grey blocks
                elems = p.evaluate(name, mesh, "elements")
                if len(elems):
                    blocks = _blocks(centres[elems], np.asarray(mesh.elem_size, dtype=float), {})
                    self.plotter.add_mesh(blocks, color=KEEP_COLOUR, pickable=False, name=f"mmto_keep_{name}")
                    kept.append(np.asarray(elems, dtype=int))
                lines.append(f"Keep solid {name}: {len(elems)} elements")
            if name in p.fixed_materials:                          # in its material's colour, unless kept solid
                elems = p.evaluate(name, mesh, "elements")
                if len(elems) and name not in p.keep_solid_names:
                    blocks = _blocks(centres[elems], np.asarray(mesh.elem_size, dtype=float), {})
                    self.plotter.add_mesh(blocks, color=self._material_colour(p.fixed_materials[name]),
                                          pickable=False, name=f"mmto_fixed_{name}")
                    kept.append(np.asarray(elems, dtype=int))
                lines.append(f"Material of {name}: {p.fixed_materials[name]}, {len(elems)} elements")
            if len(nodes) == 0:
                lines.append(f"<span style='color:#b00000'>{name} has no nodes on this mesh</span>")
        self.draw_run_mesh(mesh, np.concatenate(kept) if kept else ())
        size = float(np.linalg.norm(np.ptp(xyz, axis=0)))
        for i, bc in enumerate(p.bcs):
            d = load_direction(bc)
            if d is None or bc.get("on") not in p.selections:
                continue
            nodes = p.evaluate(bc["on"], mesh, "nodes")
            if np.linalg.norm(d) == 0 or len(nodes) == 0:
                continue
            self._arrow(i, d, xyz[nodes], size)
        try:
            bcs, _ = p.supports_and_loads(mesh)
            error = p.supports_and_loads_error(mesh, bcs) if p.bcs else None
            lines.append(f"<span style='color:#b00000'>Error: {error}</span>" if error else
                         "<span style='color:#1a7f37'>The supports hold the part against the loads.</span>"
                         if p.bcs else "No supports or loads yet.")
        except (ValueError, KeyError) as e:
            lines.append(f"<span style='color:#b00000'>Error: {e}</span>")
        lines.insert(0, f"Mesh of the run: {mesh.num_elems} elements, {mesh.num_nodes} nodes")
        self.preview_on = True
        self.plotter.render()
        return lines, counts

    # ------------------------------------------------------------------ the part
    def replace_part(self, stl=None):
        """Geometry, From an STL file, Browse...: the project's part made this STL, after a warning when selections
        are triangle numbers of the current part, and after asking when it would drop the part's shapes. stl: the
        new STL, or None to choose it in a dialog. In a project folder of its own, the new STL is copied into its
        part folder. True when it was replaced."""
        if self.project is None:
            return False
        self.show_setup_view()
        names = triangle_selections(self.project)
        if names:
            answer = QtWidgets.QMessageBox.question(
                self, "Replace part",
                f"These selections are triangle numbers of the current STL: {', '.join(names)}. On another "
                f"STL the same numbers are other triangles. Replace the part anyway?")
            if answer != QtWidgets.QMessageBox.Yes:
                return False
        steps = len(self.project.part_shapes or [])
        if steps and QtWidgets.QMessageBox.question(
                self, "Replace part", f"The part is made of {steps} shape step{'s' if steps != 1 else ''}. Use an STL "
                                      f"file instead? The steps are removed.") != QtWidgets.QMessageBox.Yes:
            return False
        if stl is None:
            here = os.path.dirname(self.project.stl_path()) if self.project.stl is not None else self.project.base_dir
            stl, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Replace part", here, "STL Files (*.stl *.STL)",
                                                           options=FILE_DIALOG_OPTIONS)
            if not stl:
                return False
        stl = os.path.abspath(stl)
        if self.project.stl is not None and \
                os.path.normcase(stl) == os.path.normcase(os.path.abspath(self.project.stl_path())):
            return False
        if self.own_folder():                                       # the new part goes into the project folder
            from lsr_mmto.problem.project_folder import PART, copy_in
            stl = copy_in(stl, self.project.base_dir, PART)
        self.project.stl, self.project.part_shapes = stl, None      # an STL now, no longer made of shapes
        lines = [f"Part replaced: {os.path.basename(self.project.stl_path())}"]
        if names:
            lines.append(f"Check the selections {', '.join(names)}: they are triangle numbers of the old STL.")
        self._part_changed(lines)
        return True

    def scale_part(self, factor=None):
        """Geometry, Scale...: every coordinate of the project's part multiplied by factor (None: asked in a
        window), in the project's own copy of the part (project_folder.scale_part). The selections typed in
        lengths are named first, since they are not scaled. A project not in a folder of its own (an example)
        is saved as one first, so no STL outside the project's folder is ever written. True when scaled."""
        from lsr_mmto.problem import project_folder
        from lsr_mmto.problem.selections import holds_typed_lengths
        from .draw_design import forget_meshes
        if self.project is None or self.part_bounds() is None:
            return False
        self.show_setup_view()
        if factor is None:
            lo, hi = self.part_bounds()
            dialog = ScalePartDialog(self, hi - lo, self.length_unit())
            if not dialog.exec_():
                return False
            factor = dialog.factor()
        if factor is None or factor == 1:
            return False
        typed = [name for name, s in self.project.selections.items() if holds_typed_lengths(s)]
        if typed:
            answer = QtWidgets.QMessageBox.question(
                self, "Scale part", f"These selections were typed for the old size and are not scaled: "
                                    f"{', '.join(typed)}.", QtWidgets.QMessageBox.Ok | QtWidgets.QMessageBox.Cancel)
            if answer != QtWidgets.QMessageBox.Ok:
                return False
        picked = triangle_selections(self.project) if self.project.part_shapes is not None else []
        if picked:                                                  # the part is built again, its triangles anew
            answer = QtWidgets.QMessageBox.question(
                self, "Scale part", f"These selections are triangle numbers of the part: {', '.join(picked)}. The "
                                    f"scaled part is made again from its shapes, so the same numbers may be other "
                                    f"triangles. Scale the part anyway?",
                QtWidgets.QMessageBox.Ok | QtWidgets.QMessageBox.Cancel)
            if answer != QtWidgets.QMessageBox.Ok:
                return False
        if not self.own_folder():
            answer = QtWidgets.QMessageBox.question(
                self, "Scale part", "The part is scaled in a project folder of your own, so the STL it came from "
                                    "stays as it is. Save the project there first?",
                QtWidgets.QMessageBox.Save | QtWidgets.QMessageBox.Cancel)
            if answer != QtWidgets.QMessageBox.Save or not self.save_project() or not self.own_folder():
                return False
        try:
            stl = project_folder.scale_part(self.project, factor)
        except (OSError, ValueError) as e:
            QtWidgets.QMessageBox.warning(self, "Scale part", f"The part was not scaled: {e}")
            return False
        self._mesh, self._mesh_key = None, None                     # the same file at a new size: built again
        forget_meshes(stl)
        self._part_changed([f"Part scaled by {factor:.12g}"])
        return True

    def _part_changed(self, lines):
        """The part drawn again after it changed (Replace part, Scale part, Update part): the picks and drawings
        on the old part go, and a design of it; the extent, the ruler and the checks follow; lines go to the
        messages."""
        self.part_waiting = False
        if not os.path.isfile(self.project.stl_path()):             # a part of shapes that cannot be made
            self._refresh_title()
            return
        self.constrained_triangles.clear()                          # picks on the old part
        self.constraint_data, self.force_data, self.selected_points, self.selected_regions = [], [], [], []
        loader = PartLoader(self)                                   # draws the new STL, picking on
        loader.load_geometry(self.project.stl_path())
        loader.deleteLater()
        self.preview_on = False                                     # the old drawings went with the old part
        self._design, self._shown_run = None, None                  # a design of the old part no longer fits
        self.view = "setup"
        self._view_changed()
        self.draw_ruler()
        for line in lines:
            self.message_text.append(line)
        self._refresh_title()

def install_error_handler(window):
    """An error inside the app (in what a button or a field does) shown in a message box and written to the
    log, with the app left running. Without it, PyQt ends the whole app at once and unsaved work is lost."""
    import html
    import traceback

    from gui import crash_report

    def handler(kind, value, tb):
        if issubclass(kind, KeyboardInterrupt):
            return sys.__excepthook__(kind, value, tb)
        print("".join(traceback.format_exception(kind, value, tb)), file=sys.stderr, flush=True)
        crash_report.error(kind, value, tb)
        try:
            window.message_text.append(f"Error: {kind.__name__}: {value}")
            text = (f"Something went wrong:\n\n{kind.__name__}: {value}\n\nLSR MMTO is still running. If anything "
                    f"looks wrong, save the project and start the app again.")
            if crash_report.started():                              # the path on one line: the box made wide enough
                path = crash_report.where()
                width = QtGui.QFontMetrics(QtWidgets.QApplication.font()).horizontalAdvance(path) + 24
                text = (html.escape(text).replace("\n", "<br>") +
                        f"<br><br>Details are saved in<table width='{width}' cellspacing='0' cellpadding='0'>"
                        f"<tr><td>{html.escape(path)}</td></tr></table>")
            QtWidgets.QMessageBox.critical(window, APP, text)
        except Exception:                                           # noqa: BLE001
            pass
    sys.excepthook = handler
    return handler


def main(argv=(), splash=None):
    """The window, with argv[0] open if given; splash (run_gui.py's start-up picture) closes when it shows."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    apply_style(app)
    from PyQt5.QtGui import QIcon
    app.setWindowIcon(QIcon(ICON))                                 # title bar and taskbar
    from gui import crash_report
    crash_report.start()
    window = MMTOWindow()
    install_error_handler(window)
    window.show()
    if splash is not None:                                          # closed outright: finish() can wait forever
        app.processEvents()
        splash.close()
    if argv:
        window.open_project(argv[0])
    return app.exec_()
