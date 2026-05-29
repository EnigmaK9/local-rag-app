"""Local RAG Document Analyzer - entry point."""

import sys

from PyQt6.QtWidgets import QApplication, QMessageBox

from ui.main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Local RAG Analyzer")
    app.setStyle("Fusion")

    # Quick dependency check
    missing: list[str] = []
    try:
        import fitz  # noqa: F401
    except ImportError:
        missing.append("PyMuPDF (pip install PyMuPDF)")
    try:
        import chromadb  # noqa: F401
    except ImportError:
        missing.append("chromadb (pip install chromadb)")
    try:
        from sentence_transformers import SentenceTransformer  # noqa: F401
    except ImportError:
        missing.append("sentence-transformers (pip install sentence-transformers)")

    if missing:
        QMessageBox.critical(
            None,
            "Missing Dependencies",
            "The following packages are required:\n\n" + "\n".join(f"  - {m}" for m in missing),
        )
        sys.exit(1)

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
