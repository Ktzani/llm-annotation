"""
Evaluation Sheet Writer - Generates the evaluation spreadsheets (one copy per evaluator)
"""
from pathlib import Path
from typing import List

import pandas as pd
from loguru import logger
from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation


class EvaluationSheetWriter:
    """
    Generates the blind evaluation spreadsheets.

    Responsibilities:
    - Write only id_anonimo and text (other columns blank)
    - Apply list validation to rotulo_escolhido (classes + insufficient information
      option), qual_outro_rotulo (classes) and outro_rotulo_possivel (sim/não)
    - Write the evaluators' copies with the same row order
    - Do not overwrite existing spreadsheets (they may already be filled in)
    """

    COLUMNS = ["id_anonimo", "texto", "rotulo_escolhido", "outro_rotulo_possivel", "qual_outro_rotulo"]
    YES_NO = ["sim", "não"]
    EXCEL_CELL_LIMIT = 32_000
    EXCEL_LIST_LIMIT = 255

    def __init__(self, class_names: List[str], insufficient_option: str):
        self.class_names = class_names
        self.chosen_options = class_names + [insufficient_option]
        for options in (self.chosen_options, self.YES_NO):
            if len(",".join(options)) > self.EXCEL_LIST_LIMIT or any("," in o for o in options):
                raise ValueError(f"Lista inválida para validação do Excel: {options}")
        logger.debug(f"EvaluationSheetWriter inicializado ({len(class_names)} classes)")

    def _clean_text(self, text: str) -> str:
        text = ILLEGAL_CHARACTERS_RE.sub("", str(text))
        if len(text) > self.EXCEL_CELL_LIMIT:
            logger.warning(f"Texto truncado em {self.EXCEL_CELL_LIMIT} caracteres (limite da célula do Excel)")
            text = text[: self.EXCEL_CELL_LIMIT] + " [...]"
        return text

    def _list_validation(self, options: List[str], column: str, n_rows: int) -> DataValidation:
        validation = DataValidation(
            type="list",
            formula1=f'"{",".join(options)}"',
            allow_blank=True,
            showErrorMessage=True,
            errorTitle="Valor inválido",
            error="Escolha um valor da lista.",
        )
        validation.add(f"{column}2:{column}{n_rows + 1}")
        return validation

    def build(self, rows: pd.DataFrame) -> Workbook:
        """Workbook from a DataFrame with id_anonimo and text, already in the final order."""
        wb = Workbook()
        ws = wb.active
        ws.title = "avaliacao"
        ws.append(self.COLUMNS)

        for id_anonimo, texto in zip(rows["id_anonimo"], rows["texto"]):
            ws.append([id_anonimo, self._clean_text(texto), None, None, None])

        n = len(rows)
        ws.add_data_validation(self._list_validation(self.chosen_options, "C", n))
        ws.add_data_validation(self._list_validation(self.YES_NO, "D", n))
        ws.add_data_validation(self._list_validation(self.class_names, "E", n))

        for cell in ws[1]:
            cell.font = Font(bold=True)
        for col, width in zip("ABCDE", (14, 90, 26, 22, 26)):
            ws.column_dimensions[col].width = width
        for row in ws.iter_rows(min_row=2, min_col=2, max_col=2):
            row[0].alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "C2"
        return wb

    def write_copies(self, rows: pd.DataFrame, evaluators: List[str], output_dir: Path) -> List[Path]:
        """One spreadsheet per evaluator, all from the same `rows`."""
        paths = []
        for evaluator in evaluators:
            path = Path(output_dir) / f"planilha_avaliacao_{evaluator}.xlsx"
            if path.exists():
                logger.info(f"Planilha já existe, mantida: {path.name}")
            else:
                self.build(rows).save(path)
                logger.success(f"Planilha salva: {path}")
            paths.append(path)
        return paths
