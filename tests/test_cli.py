from proteinatlas.cli import main


def test_demo_runs_offline(capsys):
    code = main(["demo"])
    out = capsys.readouterr().out
    assert code == 0
    assert "bucket" in out
    assert "assay:" in out
