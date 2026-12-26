from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest
from src.preprocessing import phantom
from src.visualization import csv_report, pdf_report

def test_reports():
    img, mask = phantom()
    assert b"Area" in csv_report({}, {"Area": 1})
    assert pdf_report({"Source": "test"}, {"Area": 1}, {"Mask": mask}).startswith(b"%PDF")

@pytest.mark.parametrize("page", ["home", "workspace", "segmentation", "results", "about"])
def test_pages_render(page):
    def script(page):
        from ui import pages
        getattr(pages, page)()
    at = AppTest.from_function(script, args=(page,), default_timeout=60).run()
    assert not at.exception

def test_demo_flow():
    def script():
        import streamlit as st
        from ui import pages
        pages.workspace(); pages.segmentation(); pages.results()
    at = AppTest.from_function(script, default_timeout=60).run()
    at.button[0].click().run()
    assert not at.exception and len(at.table) == 1

def test_entrypoint():
    at = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=60).run()
    assert not at.exception
