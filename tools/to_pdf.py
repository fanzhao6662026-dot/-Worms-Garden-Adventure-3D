"""Convert the report DOCX to PDF with Microsoft Word and report the page count.

The handbook (section 17.1) accepts the report as PDF or DOCX; producing both is
safer, and the page count is evidence that the document meets the 6-10 page
requirement.

    python tools/to_pdf.py
"""

from __future__ import annotations

import os
import sys

import win32com.client as win32

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCX = os.path.join(ROOT, "report", "Worms_Garden_3D_Report.docx")
PDF = os.path.join(ROOT, "report", "Worms_Garden_3D_Report.pdf")


def main() -> int:
    if not os.path.exists(DOCX):
        print("missing:", DOCX)
        return 1
    if os.path.exists(PDF):
        try:
            os.remove(PDF)
        except OSError as exc:
            print("could not remove old pdf:", exc)

    word = win32.Dispatch("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    doc = None
    try:
        doc = word.Documents.Open(os.path.abspath(DOCX), ReadOnly=False)
        doc.Repaginate()
        pages = int(doc.ComputeStatistics(2))          # wdStatisticPages
        words = int(doc.ComputeStatistics(0))          # wdStatisticWords
        doc.SaveAs(os.path.abspath(PDF), FileFormat=17)  # wdFormatPDF
        print("pages:", pages)
        print("words:", words)
        print("pdf:", PDF, os.path.getsize(PDF), "bytes")
    finally:
        if doc is not None:
            doc.Close(SaveChanges=0)
        word.Quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
