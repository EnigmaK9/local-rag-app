"""Main application window for the Local RAG Document Analyzer."""

from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QAction, QFont
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.chunker import chunk_document
from core.embedder import Embedder
from core.llm_client import LLMClient
from core.pdf_processor import extract_text_from_pdf
from core.vector_store import VectorStore


class IngestWorker(QThread):
    """Background thread for PDF ingestion and embedding."""
    progress = pyqtSignal(str)
    finished_signal = pyqtSignal(int)
    error = pyqtSignal(str)

    def __init__(self, file_paths: list[str], store: VectorStore, embedder: Embedder):
        super().__init__()
        self.file_paths = file_paths
        self.store = store
        self.embedder = embedder

    def run(self):
        total_added = 0
        for fp in self.file_paths:
            try:
                self.progress.emit(f"Extracting: {Path(fp).name}")
                text = extract_text_from_pdf(fp)
                if not text.strip():
                    self.progress.emit(f"Skipped (no text): {Path(fp).name}")
                    continue

                self.progress.emit(f"Chunking: {Path(fp).name}")
                chunks = chunk_document(text, source=str(fp))

                self.progress.emit(f"Embedding {len(chunks)} chunks: {Path(fp).name}")
                chunk_texts = [c["text"] for c in chunks]
                embeddings = self.embedder.embed(chunk_texts)

                self.progress.emit(f"Storing: {Path(fp).name}")
                added = self.store.add_chunks("documents", chunks, embeddings)
                total_added += added
                self.progress.emit(f"Done: {Path(fp).name} ({added} chunks)")

            except Exception as e:
                self.error.emit(f"Failed to process {Path(fp).name}: {e}")

        self.finished_signal.emit(total_added)


class QueryWorker(QThread):
    """Background thread for RAG query execution."""
    progress = pyqtSignal(str)
    finished_signal = pyqtSignal(str, list)
    error = pyqtSignal(str)

    def __init__(
        self,
        query: str,
        store: VectorStore,
        embedder: Embedder,
        llm: LLMClient,
        n_results: int = 5,
    ):
        super().__init__()
        self.query = query
        self.store = store
        self.embedder = embedder
        self.llm = llm
        self.n_results = n_results

    def run(self):
        try:
            self.progress.emit("Embedding query...")
            q_embedding = self.embedder.embed_query(self.query)

            self.progress.emit("Retrieving relevant chunks...")
            hits = self.store.query("documents", q_embedding, n_results=self.n_results)
            if not hits:
                self.finished_signal.emit(
                    "No relevant documents found in the index. Try ingesting some PDFs first.",
                    [],
                )
                return

            self.progress.emit(f"Generating answer with {self.llm.model}...")
            prompt = self.llm.build_rag_prompt(self.query, hits)
            answer = self.llm.generate(
                prompt,
                system="You are a helpful research assistant. Answer questions based only on the provided documents. Cite sources when possible.",
            )
            self.finished_signal.emit(answer, hits)
        except Exception as e:
            self.error.emit(str(e))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Local RAG Document Analyzer")
        self.setMinimumSize(1200, 800)

        # Core components
        self.store = VectorStore(persist_dir="./rag_data")
        self.embedder = Embedder()
        self.llm = LLMClient()

        # Settings
        self._chunk_size = 500
        self._chunk_overlap = 100
        self._n_results = 5

        # Workers (prevent GC)
        self._ingest_worker: IngestWorker | None = None
        self._query_worker: QueryWorker | None = None

        self._setup_ui()
        self._setup_menu()

        # Load embedder in background on first use, not at startup
        self.status_bar.showMessage("Ready. Load a PDF or configure settings to begin.", 5000)

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        # Main horizontal splitter
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # ---- LEFT PANEL: Documents ----
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(8, 8, 8, 8)

        left_layout.addWidget(QLabel("<b>Documents</b>"))

        self.doc_list = QListWidget()
        self.doc_list.setAlternatingRowColors(True)
        left_layout.addWidget(self.doc_list)

        btn_row = QHBoxLayout()
        add_btn = QPushButton("Add PDFs")
        add_btn.clicked.connect(self._on_add_pdfs)
        btn_row.addWidget(add_btn)

        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self._refresh_doc_list)
        btn_row.addWidget(refresh_btn)
        left_layout.addLayout(btn_row)

        self.ingest_progress = QProgressBar()
        self.ingest_progress.setRange(0, 0)
        self.ingest_progress.hide()
        left_layout.addWidget(self.ingest_progress)

        self.ingest_status = QLabel("")
        self.ingest_status.setWordWrap(True)
        left_layout.addWidget(self.ingest_status)

        left_layout.addStretch()

        splitter.addWidget(left_panel)

        # ---- RIGHT PANEL: Query + Results ----
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(8, 8, 8, 8)

        # Query input
        right_layout.addWidget(QLabel("<b>Ask a question about your documents</b>"))
        query_row = QHBoxLayout()
        self.query_input = QLineEdit()
        self.query_input.setPlaceholderText("e.g., What are the key findings from the report?")
        self.query_input.returnPressed.connect(self._on_query)
        query_row.addWidget(self.query_input)
        ask_btn = QPushButton("Ask")
        ask_btn.clicked.connect(self._on_query)
        ask_btn.setDefault(True)
        query_row.addWidget(ask_btn)
        right_layout.addLayout(query_row)

        self.query_progress = QProgressBar()
        self.query_progress.setRange(0, 0)
        self.query_progress.hide()
        right_layout.addWidget(self.query_progress)

        self.query_status = QLabel("")
        self.query_status.setWordWrap(True)
        right_layout.addWidget(self.query_status)

        # Results tabs
        self.results_tabs = QTabWidget()

        # Answer tab
        self.answer_text = QTextEdit()
        self.answer_text.setReadOnly(True)
        self.answer_text.setFont(QFont("system-ui", 13))
        self.results_tabs.addTab(self.answer_text, "Answer")

        # Sources tab
        self.sources_text = QTextEdit()
        self.sources_text.setReadOnly(True)
        self.results_tabs.addTab(self.sources_text, "Sources")

        right_layout.addWidget(self.results_tabs, stretch=1)

        splitter.addWidget(right_panel)
        splitter.setSizes([300, 900])

        layout = QHBoxLayout(central)
        layout.addWidget(splitter)

        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)

    def _setup_menu(self):
        menubar = self.menuBar()

        file_menu = menubar.addMenu("File")
        add_action = QAction("Add PDFs...", self)
        add_action.triggered.connect(self._on_add_pdfs)
        file_menu.addAction(add_action)
        file_menu.addSeparator()
        quit_action = QAction("Quit", self)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        settings_menu = menubar.addMenu("Settings")
        config_action = QAction("Configuration...", self)
        config_action.triggered.connect(self._on_settings)
        settings_menu.addAction(config_action)

    # ---- Slots ----

    def _on_add_pdfs(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select PDF files", "", "PDF Files (*.pdf);;All Files (*)"
        )
        if not files:
            return

        self._ingest_pdfs(files)

    def _ingest_pdfs(self, file_paths: list[str]):
        self.ingest_progress.show()
        self.ingest_status.setText("Starting...")
        self.embedder.load()

        self._ingest_worker = IngestWorker(file_paths, self.store, self.embedder)
        self._ingest_worker.progress.connect(self.ingest_status.setText)
        self._ingest_worker.error.connect(
            lambda msg: QMessageBox.warning(self, "Ingest Error", msg)
        )
        self._ingest_worker.finished_signal.connect(self._on_ingest_done)
        self._ingest_worker.start()

    def _on_ingest_done(self, total: int):
        self.ingest_progress.hide()
        self.ingest_status.setText(f"Done. {total} chunks added to index.")
        self._refresh_doc_list()
        self.status_bar.showMessage(f"Ingested {total} chunks.", 5000)

    def _refresh_doc_list(self):
        self.doc_list.clear()
        sources = self.store.get_unique_sources()
        for src in sources:
            item = QListWidgetItem(Path(src).name)
            item.setToolTip(src)
            self.doc_list.addItem(item)
        if not sources:
            self.doc_list.addItem(QListWidgetItem("(no documents ingested)"))

    def _on_query(self):
        query = self.query_input.text().strip()
        if not query:
            return

        if self.store.get_document_count() == 0:
            QMessageBox.information(
                self, "No documents", "Add PDF documents first before querying."
            )
            return

        if not self.llm.check_connection():
            QMessageBox.warning(
                self,
                "Ollama not reachable",
                "Cannot connect to Ollama. Make sure it is running:\n\n"
                "  ollama serve\n\n"
                "Then pull a model:\n\n"
                "  ollama pull llama3.2",
            )
            return

        self.query_progress.show()
        self.query_status.setText("Working...")
        self.answer_text.clear()
        self.sources_text.clear()

        self._query_worker = QueryWorker(
            query, self.store, self.embedder, self.llm, self._n_results
        )
        self._query_worker.progress.connect(self.query_status.setText)
        self._query_worker.error.connect(
            lambda msg: QMessageBox.warning(self, "Query Error", msg)
        )
        self._query_worker.finished_signal.connect(self._on_query_done)
        self._query_worker.start()

    def _on_query_done(self, answer: str, sources: list[dict]):
        self.query_progress.hide()
        self.query_status.setText("Done.")
        self.answer_text.setMarkdown(answer)

        if sources:
            src_lines: list[str] = []
            for i, s in enumerate(sources):
                src_name = Path(s["source"]).name
                dist = s.get("distance", 0)
                similarity = max(0.0, 1.0 - dist)
                src_lines.append(
                    f"### Source {i+1}: {src_name} (relevance: {similarity:.2f})\n\n"
                    f"{s['text']}\n"
                )
            self.sources_text.setMarkdown("\n---\n".join(src_lines))
            self.results_tabs.setCurrentIndex(0)

    def _on_settings(self):
        from ui.settings_dialog import SettingsDialog
        dlg = SettingsDialog(
            llm=self.llm,
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            n_results=self._n_results,
            parent=self,
        )
        if dlg.exec():
            self.llm = dlg.get_llm_client()
            self._chunk_size = dlg.chunk_size
            self._chunk_overlap = dlg.chunk_overlap
            self._n_results = dlg.n_results
