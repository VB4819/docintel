from docintel.fusion import rrf
from docintel.ingest import load_units


def test_rrf_rewards_agreement():
    assert rrf([["a", "b"], ["b", "c"]])[0] == "b"


def test_csv_rows_keep_numbers(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("item,price\npen,10\nbook,50\n")
    assert list(load_units(f))[1] == ("item: book; price: 50", None, 2)
