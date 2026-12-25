"""Inputs as they come from real platforms and resource sites."""
import pathlib

import numpy as np
import pandas as pd

from mirburden.data import read_mirna
from mirburden.names import stems_of, translate_accessions
from mirburden.resources import _save, build_target_maps, gmt_mirna_names, read_target_gmt


def test_mirbase_accessions_are_translated():
    new, done, unknown = translate_accessions(["MIMAT0000062", "MIMAT0000062.1", "hsa-miR-21-5p", "MIMAT9999999", "MI0000060"])
    assert new[0] == "hsa-let-7a-5p" and new[1] == "hsa-let-7a-5p"
    assert new[2] == "hsa-miR-21-5p" and new[3] == "MIMAT9999999"
    assert stems_of(new[4]) == ["let-7a"]
    assert done == 3 and unknown == 1


def test_matrix_with_accessions_log_values_and_repeated_names(tmp_path):
    rng = np.random.default_rng(0)
    cols = ["MIMAT0000062", "MIMAT0000063", "MIMAT0000076", "MIMAT0000076", "NEGATIVE_CONTROL_1"]
    lin = rng.gamma(2.0, 50.0, size=(30, len(cols)))
    D = pd.DataFrame(np.log2(lin + 1.0), index=[f"S{i}" for i in range(30)], columns=cols)
    p = tmp_path / "m.csv"
    D.T.to_csv(p)                                   # miRNAs in rows, as in a GEO series matrix
    K, _ = read_mirna(p, log=lambda *a: None)
    assert list(K.index) == list(D.index)
    assert "mir-21" in K.columns                    # MIMAT0000076 = hsa-miR-21-5p
    # a repeated column is summed once per column on the linear scale, not twice
    assert np.allclose(K["mir-21"].values, lin[:, 2] + lin[:, 3], rtol=1e-6)
    # let-7a and let-7b are different stems
    assert {"let-7a", "let-7b"} <= set(K.columns)


def test_target_libraries_as_gmt(tmp_path):
    assert gmt_mirna_names("MIR140_3P") == ["MIR140-3p"]
    assert gmt_mirna_names("TGCACTG_MIR148A_MIR152_MIR148B") == ["MIR148A", "MIR152", "MIR148B"]
    assert gmt_mirna_names("hsa-miR-21-5p") == ["hsa-miR-21-5p"]
    t = tmp_path / "targets"
    t.mkdir()
    (t / "mirdb.gmt").write_text("MIR140_3P\tsource\tTP53\tMYC\nTGCACTG_MIR148A_MIR152\tsource\tDNMT1\n")
    P = read_target_gmt(t / "mirdb.gmt")
    assert set(map(tuple, P[["mkey", "gene"]].values)) == {("mir-140-3p", "TP53"), ("mir-140-3p", "MYC"),
                                                           ("mir-148a", "DNMT1"), ("mir-152", "DNMT1")}
    assert "mirdb" in build_target_maps(str(tmp_path))


def test_a_web_page_in_place_of_a_file_is_refused(tmp_path):
    page = tmp_path / "page.html"
    page.write_text("<!DOCTYPE html><html><body>Making sure you are not a bot</body></html>")
    dest = tmp_path / "out" / "x.zip"
    assert not _save(page.as_uri(), str(dest), log=lambda *a: None, kind="zip")
    assert not dest.exists() and not pathlib.Path(str(dest) + ".part").exists()
    gmt = tmp_path / "ok.gmt"
    gmt.write_text("".join(f"SET{i}\tdesc\tG{i}\tG{i + 1}\n" for i in range(12)))
    dest2 = tmp_path / "out" / "ok.gmt"
    assert _save(gmt.as_uri(), str(dest2), log=lambda *a: None, kind="gmt") and dest2.exists()


def test_normalization_is_the_researchers_choice(tmp_path):
    rng = np.random.default_rng(1)
    cols = ["hsa-miR-21-5p", "hsa-let-7a-5p", "hsa-miR-16-5p", "UniSP100"]
    C = pd.DataFrame(rng.poisson(500, size=(20, 4)) * np.arange(1, 21)[:, None], index=[f"S{i}" for i in range(20)], columns=cols)
    p = tmp_path / "counts.csv"
    C.to_csv(p)
    msgs = []
    K0, _ = read_mirna(p, log=msgs.append)                       # default: nothing is applied, but raw counts are flagged
    assert K0.attrs["preprocessing"]["normalize"] == "none" and np.allclose(K0["mir-21"].values, C.iloc[:, 0].values)
    assert any("WARNING" in m and "--normalize cpm" in m for m in msgs)
    K, _ = read_mirna(p, log=lambda *a: None, normalize="cpm")   # asked for: CPM over the miRNAs (spike-ins excluded)
    mir = C[cols[:3]]
    assert K.attrs["normalization"] == "cpm"
    assert np.allclose(K["mir-21"].values, mir.iloc[:, 0].values / mir.sum(axis=1).values * 1e6)
    Ka, _ = read_mirna(p, log=lambda *a: None, normalize="auto")
    assert Ka.attrs["normalization"] == "cpm"
    L = C.astype(float) + 0.5                                    # not counts: auto leaves them as they are
    L.to_csv(p)
    K3, _ = read_mirna(p, log=lambda *a: None, scale="abundance", normalize="auto")
    assert K3.attrs["normalization"] == "none"


def test_expression_filter_is_optional_and_outcome_blind(tmp_path):
    rng = np.random.default_rng(2)
    names = [f"hsa-miR-{i}-5p" for i in range(1, 31)]
    X = rng.gamma(2.0, 100.0, size=(40, 30))
    X[:, :5] = 0.0
    X[:2, :5] = 3.0                                             # five miRNAs detected in only 2 of 40 samples
    p = tmp_path / "m.csv"
    pd.DataFrame(X, index=[f"S{i}" for i in range(40)], columns=names).to_csv(p)
    K, _ = read_mirna(p, log=lambda *a: None, scale="abundance")
    assert K.shape[1] == 30
    Kf, _ = read_mirna(p, log=lambda *a: None, scale="abundance", min_expression=1.0, min_samples=0.1)
    assert Kf.shape[1] == 25 and Kf.attrs["preprocessing"]["min_expression"] == 1.0
