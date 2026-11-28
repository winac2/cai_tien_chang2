from PyQt6.QtWidgets import (
    QWidget, QLabel, QTextEdit,
    QVBoxLayout, QApplication
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QTextCursor
from language_vi import translate_text


class MessageGUI(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Sign Machine - Message")
        self.resize(800, 480)
        self.last_message = None

        self.setStyleSheet("""
            QWidget {
                background: #F1F5F9;
                font-family: "DejaVu Sans";
            }
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        header = QLabel("SIGN MACHINE")
        header.setFixedHeight(54)
        header.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )
        header.setStyleSheet("""
            background: #123D30;
            color: white;
            font-size: 28px;
            font-weight: bold;
            border-radius: 6px;
        """)
        root.addWidget(header)

        title = QLabel("NỘI DUNG GIAO TIẾP")
        title.setFixedHeight(35)
        title.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )
        title.setStyleSheet("""
            color: #475569;
            font-size: 22px;
            font-weight: bold;
        """)
        root.addWidget(title)

        self.message = QTextEdit()
        self.message.setReadOnly(True)
        self.message.setFocusPolicy(
            Qt.FocusPolicy.NoFocus
        )

        self.message.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )

        self.message.setStyleSheet("""
            QTextEdit {
                background: white;
                color: #166534;
                border: 1px solid #CBD5E1;
                border-radius: 8px;
                padding: 14px;
                font-size: 54px;
                font-weight: bold;
            }
        """)

        root.addWidget(self.message, 1)

        footer = QLabel(
            "KẾT NỐI GIAO TIẾP BẰNG NGÔN NGỮ KÝ HIỆU"
        )
        footer.setFixedHeight(28)
        footer.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )
        footer.setStyleSheet("""
            color: #64748B;
            font-size: 14px;
            font-weight: bold;
        """)

        root.addWidget(footer)
        self.update_message("")

    def update_message(self, message):
        message = translate_text(message)
        message = translate_text(message).strip()

        if message == self.last_message:
            return

        self.last_message = message

        self.message.setPlainText(
            message or "Đang chờ ký hiệu..."
        )

        self.message.selectAll()
        self.message.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        cursor = self.message.textCursor()
        cursor.clearSelection()
        cursor.movePosition(
            QTextCursor.MoveOperation.End
        )
        self.message.setTextCursor(cursor)
        self.message.ensureCursorVisible()

    def show_on_waveshare(self):
        self.winId()

        for screen in QApplication.screens():
            if screen.name() == "HDMI-A-1":
                self.windowHandle().setScreen(screen)
                self.move(screen.geometry().topLeft())
                break

        self.showFullScreen()
