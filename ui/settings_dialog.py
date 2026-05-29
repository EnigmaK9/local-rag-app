"""Settings dialog for configuring chunking, LLM, and retrieval parameters."""

from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.llm_client import DEFAULT_OLLAMA_URL, LLMClient


class SettingsDialog(QDialog):
    def __init__(
        self,
        llm: LLMClient,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        n_results: int = 5,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(450)

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.n_results = n_results
        self._llm = llm

        layout = QVBoxLayout(self)

        # ---- Chunking ----
        chunk_group = QGroupBox("Chunking")
        chunk_form = QFormLayout(chunk_group)

        self.chunk_size_spin = QSpinBox()
        self.chunk_size_spin.setRange(100, 4000)
        self.chunk_size_spin.setValue(chunk_size)
        self.chunk_size_spin.setSingleStep(50)
        chunk_form.addRow("Chunk size (characters):", self.chunk_size_spin)

        self.chunk_overlap_spin = QSpinBox()
        self.chunk_overlap_spin.setRange(0, 1000)
        self.chunk_overlap_spin.setValue(chunk_overlap)
        self.chunk_overlap_spin.setSingleStep(25)
        chunk_form.addRow("Chunk overlap:", self.chunk_overlap_spin)

        layout.addWidget(chunk_group)

        # ---- Retrieval ----
        ret_group = QGroupBox("Retrieval")
        ret_form = QFormLayout(ret_group)

        self.n_results_spin = QSpinBox()
        self.n_results_spin.setRange(1, 20)
        self.n_results_spin.setValue(n_results)
        ret_form.addRow("Chunks to retrieve:", self.n_results_spin)

        layout.addWidget(ret_group)

        # ---- LLM ----
        llm_group = QGroupBox("LLM (Ollama)")
        llm_form = QFormLayout(llm_group)

        self.ollama_url = QLineEdit(llm.base_url)
        llm_form.addRow("Ollama URL:", self.ollama_url)

        model_row = QHBoxLayout()
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.setCurrentText(llm.model)
        model_row.addWidget(self.model_combo)

        refresh_btn = QPushButton("Refresh models")
        refresh_btn.clicked.connect(self._refresh_models)
        model_row.addWidget(refresh_btn)
        llm_form.addRow("Model:", model_row)

        self.connection_label = QLabel("")
        llm_form.addRow("", self.connection_label)

        layout.addWidget(llm_group)

        # ---- Test connection ----
        test_btn = QPushButton("Test Connection")
        test_btn.clicked.connect(self._test_connection)
        layout.addWidget(test_btn)

        # ---- Buttons ----
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._check_connection()

    def _refresh_models(self):
        url = self.ollama_url.text().strip()
        temp_client = LLMClient(base_url=url)
        models = temp_client.list_models()
        self.model_combo.clear()
        if models:
            self.model_combo.addItems(models)
        else:
            self.model_combo.addItem("llama3.2")

    def _test_connection(self):
        url = self.ollama_url.text().strip()
        temp_client = LLMClient(base_url=url)
        if temp_client.check_connection():
            self.connection_label.setText("Connected.")
            self.connection_label.setStyleSheet("color: green")
        else:
            self.connection_label.setText("Not reachable.")
            self.connection_label.setStyleSheet("color: red")

    def _check_connection(self):
        if self._llm.check_connection():
            self.connection_label.setText("Connected.")
            self.connection_label.setStyleSheet("color: green")
        else:
            self.connection_label.setText("Not reachable.")
            self.connection_label.setStyleSheet("color: red")

    def _on_accept(self):
        self.chunk_size = self.chunk_size_spin.value()
        self.chunk_overlap = self.chunk_overlap_spin.value()
        self.n_results = self.n_results_spin.value()
        self._llm = LLMClient(
            base_url=self.ollama_url.text().strip(),
            model=self.model_combo.currentText().strip(),
        )
        self.accept()

    def get_llm_client(self) -> LLMClient:
        return self._llm
