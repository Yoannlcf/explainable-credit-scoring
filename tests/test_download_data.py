"""Tests for src/download_data.py. No network: the HTTP call is replaced by a fake."""

import io
import zipfile

import pandas as pd
import pytest

from src import download_data


def test_clean_columns_renames_pay_0_and_target():
    raw = pd.DataFrame(columns=["ID", "LIMIT_BAL", "PAY_0", "PAY_2", "default payment next month"])

    cleaned = download_data.clean_columns(raw)

    assert list(cleaned.columns) == ["id", "limit_bal", "pay_1", "pay_2", "default"]


class FakeResponse:
    """Mimics the object returned by requests.get()."""

    def __init__(self, content: bytes):
        self.content = content

    def raise_for_status(self):
        pass


def make_zip(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def test_download_excel_returns_the_xls_inside_the_zip(monkeypatch):
    fake_zip = make_zip({"readme.txt": b"hello", "default of credit card clients.xls": b"XLS-BYTES"})
    monkeypatch.setattr(download_data.requests, "get", lambda url, timeout: FakeResponse(fake_zip))

    assert download_data.download_excel() == b"XLS-BYTES"


def test_download_excel_fails_clearly_without_xls(monkeypatch):
    fake_zip = make_zip({"readme.txt": b"hello"})
    monkeypatch.setattr(download_data.requests, "get", lambda url, timeout: FakeResponse(fake_zip))

    with pytest.raises(ValueError, match="No .xls file"):
        download_data.download_excel()
