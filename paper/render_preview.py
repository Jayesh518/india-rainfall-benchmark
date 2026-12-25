"""Render the paper's pages to PNG for the README (pip install pypdfium2)."""

from pathlib import Path

import pypdfium2 as pdfium

HERE = Path(__file__).parent
(HERE / "preview").mkdir(exist_ok=True)
pdf = pdfium.PdfDocument(HERE / "main.pdf")
for i, page in enumerate(pdf, 1):
    page.render(scale=1.6).to_pil().convert("RGB").save(HERE / "preview" / f"page{i}.png", optimize=True)
print(len(pdf), "pages")
