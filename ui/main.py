import sys
from PySide6.QtWidgets import QApplication
from ui.main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Jira Voice Assistant")
    app.setLayoutDirection(__import__("PySide6.QtCore", fromlist=["Qt"]).Qt.LayoutDirection.RightToLeft)

    window = MainWindow()
    window.show()

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
