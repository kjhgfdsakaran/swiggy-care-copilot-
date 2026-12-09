import re
from pathlib import Path

import pandas as pd
import pytest

from src import text


ROOT = Path(__file__).resolve().parents[1]


def test_clean_text_removes_noise_and_order_references():
    assert text.clean_text('Hi @care! Order #ORD000123 is LATE!!! #help https://example.com/123') == 'hi is late'
    assert text.clean_text('order ORD000123 order #123456 www.example.com @agent #food') == ''
    with pytest.raises(ValueError, match="string"):
        text.clean_text(None)
    assert text.preprocess('The deliveries are delayed') == 'deliveri delay'


def test_all_900_tickets_are_cleaned_and_report_is_preserved(tmp_path):
    tickets = pd.read_csv(ROOT / "data/raw/tickets.csv")
    cleaned = tickets.ticket_text.map(text.clean_text)
    assert len(cleaned) == 900 and cleaned.str.fullmatch(r'[a-z]+(?: [a-z]+)*').all()
    assert not cleaned.str.contains(r'https?://|www\.|@|#|\bord\d+\b').any()
    path = tmp_path / "text_report.md"
    note = '# Text report\n\n## Notes\n\nKeep this note.\n'
    path.write_text(note, encoding='utf-8')
    text.write_cleaning_report(tickets, cleaned, path)
    first = path.read_text(encoding='utf-8')
    text.write_cleaning_report(tickets, cleaned, path)
    assert first == path.read_text(encoding='utf-8') and first.startswith(note)
