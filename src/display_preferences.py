"""User-local visibility settings. Never modifies an analysis result."""
from __future__ import annotations

import re
from PySide6.QtCore import QObject, QSettings, Qt, Signal
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLineEdit, QPushButton,
    QTreeWidget, QTreeWidgetItem, QLabel,
)


def metric_key(section: str, label: str) -> str:
    return f"metric/{section}/" + re.sub(r"[^a-z0-9]+", "_", label.casefold()).strip("_")


class DisplayPreferences(QObject):
    changed = Signal()
    catalog_changed = Signal()

    def __init__(self, settings: QSettings | None = None):
        super().__init__()
        self.settings = settings if settings is not None else QSettings(
            QSettings.IniFormat, QSettings.UserScope, "AeroCom", "DisplayPreferences")
        self.catalog: dict[str, tuple[str, str]] = {}

    def register(self, key: str, group: str, label: str) -> None:
        if key not in self.catalog:
            self.catalog[key] = (group, label)
            self.catalog_changed.emit()

    def visible(self, key: str) -> bool:
        return self.settings.value("visibility/" + key, True, type=bool)

    def set_many(self, keys: list[str], visible: bool) -> None:
        for key in keys:
            self.settings.setValue("visibility/" + key, visible)
        self.settings.sync()
        self.changed.emit()

    def reset(self) -> None:
        self.settings.remove("visibility")
        self.settings.sync()
        self.changed.emit()


class DisplayPreferencesPage(QWidget):
    def __init__(self, preferences: DisplayPreferences):
        super().__init__()
        self.preferences = preferences
        self.setStyleSheet("""
            QTreeWidget { background: #0e1822; color: #e4edf5; border: 1px solid #2b4156; font-size: 14px; }
            QTreeWidget::item { height: 32px; }
            QTreeWidget::item:selected { background: #173c40; color: white; }
            QTreeWidget::item:hover { background: #1d2c3a; }
            QHeaderView::section { background: #182735; color: #b8d1e7; padding: 9px; border: 0; }
            QLineEdit { background: #0a121b; color: #e4edf5; border: 1px solid #2b4156; border-radius: 6px; padding: 10px; font-size: 14px; }
            QLabel { color: #a6bed2; }
        """)
        layout = QVBoxLayout(self)
        toolbar = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search metrics and plots")
        toolbar.addWidget(self.search, 1)
        for title, action in (("Show all", lambda: self.set_filtered(True)),
                              ("Hide all", lambda: self.set_filtered(False)),
                              ("Restore defaults", preferences.reset)):
            button = QPushButton(title)
            button.clicked.connect(action)
            toolbar.addWidget(button)
        layout.addLayout(toolbar)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Display item"])
        self.tree.setUniformRowHeights(True)
        self.tree.setIndentation(22)
        layout.addWidget(self.tree, 1)
        self.status = QLabel()
        layout.addWidget(self.status)
        self.search.textChanged.connect(self.filter)
        self.tree.itemChanged.connect(self.toggled)
        preferences.catalog_changed.connect(self.rebuild)
        preferences.changed.connect(self.sync)
        self.rebuild()

    def rebuild(self):
        self.tree.blockSignals(True)
        self.tree.clear()
        groups: dict[tuple[str, ...], QTreeWidgetItem] = {}
        for key, (group, label) in sorted(self.preferences.catalog.items(), key=lambda x: (x[1][0], x[1][1])):
            parts = tuple(part.strip() for part in group.split(" - ") if part.strip())
            parent = None
            for depth in range(1, len(parts) + 1):
                path = parts[:depth]
                if path not in groups:
                    host = self.tree if parent is None else parent
                    node = QTreeWidgetItem(host, [path[-1]])
                    node.setFlags(node.flags() | Qt.ItemIsUserCheckable)
                    node.setExpanded(depth == 1)
                    groups[path] = node
                parent = groups[path]
            item = QTreeWidgetItem(parent or self.tree, [label])
            item.setData(0, Qt.UserRole, key)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
        self.tree.blockSignals(False)
        self.sync()
        self.filter()

    def sync(self):
        self.tree.blockSignals(True)
        def update(item: QTreeWidgetItem) -> Qt.CheckState:
            key = item.data(0, Qt.UserRole)
            if key:
                enabled = self.preferences.visible(key)
                state = Qt.Checked if enabled else Qt.Unchecked
                item.setCheckState(0, state)
                return state
            states = [update(item.child(i)) for i in range(item.childCount())]
            state = (
                Qt.Checked if states and all(value == Qt.Checked for value in states)
                else Qt.Unchecked if states and all(value == Qt.Unchecked for value in states)
                else Qt.PartiallyChecked
            )
            item.setCheckState(0, state)
            return state

        for i in range(self.tree.topLevelItemCount()):
            update(self.tree.topLevelItem(i))
        self.tree.blockSignals(False)
        self.status.setText("Saved automatically" if self.preferences.settings.status() == QSettings.NoError
                            else "Settings could not be saved. Check your user-folder permissions.")

    def filter(self, _text=""):
        query = self.search.text().strip().casefold()
        def apply(item: QTreeWidgetItem, ancestors: str = "") -> bool:
            text = (ancestors + " " + item.text(0)).strip()
            own_match = not query or query in text.casefold()
            child_results = [
                apply(item.child(i), text) for i in range(item.childCount())
            ]
            child_match = any(child_results)
            visible = own_match or child_match
            item.setHidden(not visible)
            if query and child_match:
                item.setExpanded(True)
            return visible

        for i in range(self.tree.topLevelItemCount()):
            apply(self.tree.topLevelItem(i))

    @staticmethod
    def _keys(item: QTreeWidgetItem, *, visible_only: bool = False) -> list[str]:
        key = item.data(0, Qt.UserRole)
        if key:
            return [key] if not visible_only or not item.isHidden() else []
        keys: list[str] = []
        for index in range(item.childCount()):
            keys.extend(DisplayPreferencesPage._keys(item.child(index), visible_only=visible_only))
        return keys

    def toggled(self, item, _column):
        key = item.data(0, Qt.UserRole)
        keys = [key] if key else self._keys(item, visible_only=True)
        self.preferences.set_many(keys, item.checkState(0) == Qt.Checked)

    def set_filtered(self, enabled):
        keys = []
        for i in range(self.tree.topLevelItemCount()):
            parent = self.tree.topLevelItem(i)
            keys.extend(self._keys(parent, visible_only=True))
        self.preferences.set_many(keys, enabled)
