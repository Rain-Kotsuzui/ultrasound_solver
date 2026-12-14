"""Qt four corner editor using original image coordinates."""

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from .manual_calibration import validate_corners


class CornerPicker(QtWidgets.QWidget):
    changed = QtCore.Signal()
    LABELS = ("1 左上", "2 右上", "3 右下", "4 左下")

    def __init__(self, image_bgr, parent=None):
        super().__init__(parent)
        rgb = np.ascontiguousarray(image_bgr[:, :, ::-1])
        self.image = QtGui.QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0],
                                 QtGui.QImage.Format.Format_RGB888).copy()
        self.points = []
        self.dragged = None
        self.setMinimumSize(480, 270)
        self.setMouseTracking(True)

    def sizeHint(self):
        return QtCore.QSize(960, 540)

    def image_rect(self):
        scale = min(self.width() / self.image.width(), self.height() / self.image.height())
        width, height = self.image.width()*scale, self.image.height()*scale
        return QtCore.QRectF((self.width()-width)/2, (self.height()-height)/2, width, height)

    def image_point(self, position):
        rect = self.image_rect()
        if not rect.contains(position):
            return None
        x = (position.x()-rect.left())*self.image.width()/rect.width()
        y = (position.y()-rect.top())*self.image.height()/rect.height()
        return (x, y) if 0 <= x < self.image.width() and 0 <= y < self.image.height() else None

    def widget_point(self, point):
        rect = self.image_rect()
        return QtCore.QPointF(rect.left()+point[0]*rect.width()/self.image.width(),
                             rect.top()+point[1]*rect.height()/self.image.height())

    def undo(self):
        if self.points:
            self.points.pop()
            self.dragged = None
            self.changed.emit()
            self.update()

    def reset(self):
        self.points.clear()
        self.dragged = None
        self.changed.emit()
        self.update()

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.MouseButton.RightButton:
            self.undo()
        elif event.button() == QtCore.Qt.MouseButton.LeftButton:
            for index, point in enumerate(self.points):
                if (self.widget_point(point)-event.position()).manhattanLength() <= 14:
                    self.dragged = index
                    return
            point = self.image_point(event.position())
            if point is not None and len(self.points) < 4:
                self.points.append(point)
                self.changed.emit()
                self.update()

    def mouseMoveEvent(self, event):
        if self.dragged is not None:
            point = self.image_point(event.position())
            if point is not None:
                self.points[self.dragged] = point
                self.changed.emit()
                self.update()

    def mouseReleaseEvent(self, event):
        self.dragged = None

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QtGui.QColor("#182534"))
        painter.drawImage(self.image_rect(), self.image)
        displayed = [self.widget_point(point) for point in self.points]
        painter.setPen(QtGui.QPen(QtGui.QColor("#51dacb"), 2))
        if len(displayed) == 4:
            painter.setBrush(QtGui.QColor(81, 218, 203, 40))
            painter.drawPolygon(QtGui.QPolygonF(displayed))
        elif len(displayed) > 1:
            painter.drawPolyline(QtGui.QPolygonF(displayed))
        for index, point in enumerate(displayed):
            painter.setBrush(QtGui.QColor("#ffc857"))
            painter.drawEllipse(point, 5, 5)
            painter.setPen(QtGui.QColor("#ffffff"))
            painter.drawText(point+QtCore.QPointF(9, -9), self.LABELS[index])
            painter.setPen(QtGui.QPen(QtGui.QColor("#51dacb"), 2))


class CornerCalibrationDialog(QtWidgets.QDialog):
    def __init__(self, frame, orientation, parent=None):
        super().__init__(parent)
        self.setWindowTitle("手动四边形标定 · 冻结相机帧")
        self.resize(1000, 700)
        layout = QtWidgets.QVBoxLayout(self)
        instruction = QtWidgets.QLabel(
            f"冻结帧 #{frame.sequence} · 阵列方向 {orientation}\n"
            "依次点击最外侧阵元中心：左上 → 右上 → 右下 → 左下（中心跨度 157.5 mm）。\n"
            "左键拖动已有点调整位置；右键撤销。使用同一帧的深度，请保持阵列与相机固定。")
        instruction.setWordWrap(True)
        layout.addWidget(instruction)
        self.picker = CornerPicker(frame.image_bgr)
        layout.addWidget(self.picker, 1)
        self.state = QtWidgets.QLabel()
        self.state.setWordWrap(True)
        layout.addWidget(self.state)
        row = QtWidgets.QHBoxLayout()
        for label, callback in (("撤销一点", self.picker.undo), ("清空重选", self.picker.reset)):
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(callback)
            row.addWidget(button)
        row.addStretch()
        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).setText("计算三维标定")
        self.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Cancel).setText("取消")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        row.addWidget(self.buttons)
        layout.addLayout(row)
        self.picker.changed.connect(self.update_state)
        self.update_state()

    def update_state(self):
        count, valid = len(self.picker.points), False
        if count == 4:
            try:
                validate_corners(self.picker.points, (self.picker.image.height(), self.picker.image.width()))
                self.state.setText("已选 4/4 点 · 确认方向与四角位置后计算深度配准")
                valid = True
            except ValueError as exc:
                self.state.setText(str(exc))
        else:
            self.state.setText(f"已选 {count}/4 点 · 下一点：{CornerPicker.LABELS[count]}")
        self.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).setEnabled(valid)

    def accept(self):
        try:
            validate_corners(self.picker.points, (self.picker.image.height(), self.picker.image.width()))
        except ValueError as exc:
            self.state.setText(str(exc))
            return
        super().accept()
