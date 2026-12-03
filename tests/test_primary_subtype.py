import polars as pl
import pytest

from preprocessing.parquet_io import read_metadata, write_metadata
from tasks import primary_subtype as ps


def _write(tmp_path, name, rows, versions=None):
    spec, _ = ps.PIPELINES[name]
    path = tmp_path / f"{spec.prefix}_labels.parquet"
    pl.DataFrame(rows, strict=False).write_parquet(path)
    meta = {"run_config": "{}", **ps.expected_label_versions(spec), **(versions or {})}
    write_metadata(ps.labels_meta_path(path), meta)
    return path


# mrn: (nepc_status, nepc_tier, is_avpc, c1_met, is_avpc_adjacent, adj_c1)
PATIENTS = {
    1: ("nepc", "t1", True, True, True, True),       # definitive NEPC
    2: ("nepc", "t2", True, False, True, False),     # t2 outranks AVPC
    3: ("non_nepc", "unclassified", True, True, True, True),
    4: ("non_nepc", "unclassified", False, False, True, False),
    5: ("non_nepc", "t4", False, False, False, False),
    6: (None, None, False, False, False, False),      # NEPC review incomplete
    7: ("non_nepc", "unclassified", None, None, None, None),
    8: ("nepc", "t3", True, False, True, False),     # t3 outranks AVPC
    9: ("non_nepc", "t4", True, False, True, False), # t4 does not outrank AVPC
    10: ("nepc", "unclassified", False, False, False, False), # broad-only evidence
    11: (None, None, True, False, True, False),       # missing tier falls through
    12: (None, None, None, None, True, False),        # adjacent fallback in the second label
}


@pytest.fixture
def paths(tmp_path):
    nepc = [{"DFCI_MRN": m, "review_status": "ok", "gate_rejections": [], "nepc_status": s,
             "nepc_tier": tier} for m, (s, tier, *_) in PATIENTS.items()]
    avpc = [{"DFCI_MRN": m, "review_status": "ok", "gate_rejections": [], "is_avpc": a,
             "c1_met": c1, "c1_quote": "small cell carcinoma" if c1 else None}
            for m, (_, _, a, c1, _, _) in PATIENTS.items()]
    adjacent = [{"DFCI_MRN": m, "avpc_adj_review_status": "ok", "is_avpc_adjacent": j,
                 "avpc_adj_c1_met": c1, "avpc_adj_c1_quote": None,
                 "avpc_adj_a4_statement_met": False}
                for m, (*_, j, c1) in PATIENTS.items()]
    arlpc = [{"DFCI_MRN": 1, "arlpc_strict": True}, {"DFCI_MRN": 99, "arlpc_strict": False}]
    return {"nepc": _write(tmp_path, "nepc", nepc),
            "avpc": _write(tmp_path, "avpc", avpc),
            "avpc_adjacent": _write(tmp_path, "avpc_adjacent", adjacent),
            "arlpc": _write(tmp_path, "arlpc", arlpc)}


@pytest.mark.parametrize("label_column,include_adjacent", [
    ("primary_label", False), ("primary_label_with_avpc_adjacent", True),
])
def test_labels_and_discordance(paths, label_column, include_adjacent):
    merged, inputs = ps.build(paths)
    by = {r["DFCI_MRN"]: r for r in merged.iter_rows(named=True)}
    assert list(merged.columns[:4]) == list(ps.LEADING)
    assert "primary_label_definitive" not in merged.columns
    adjacent_label = "avpc_adjacent" if include_adjacent else "prad"
    assert {m: by[m][label_column] for m in PATIENTS} == {
        1: "nepc_t1", 2: "nepc_t2", 3: "avpc", 4: adjacent_label, 5: "prad",
        6: "prad", 7: "prad", 8: "nepc_t3", 9: "avpc", 10: "prad",
        11: "avpc", 12: adjacent_label}
    assert by[4]["is_avpc_adjacent"] is True
    assert [m for m in PATIENTS if by[m]["small_cell_discordant"]] == [3]
    assert ps.small_cell_discordance(merged)["DFCI_MRN"].to_list() == [3]
    # ARLPC is a left join: patient 99 is not added.
    assert 99 not in by and by[1]["arlpc_strict"] is True and by[2]["arlpc_strict"] is None
    assert set(inputs) == {"nepc", "avpc", "avpc_adjacent", "arlpc"}
    assert {"nepc_review_status", "avpc_review_status", "nepc_gate_rejections"} <= set(merged.columns)


@pytest.mark.parametrize("label_column,include_adjacent", [
    ("primary_label", False), ("primary_label_with_avpc_adjacent", True),
])
def test_explicit_avpc_statements_promote_main_label(paths, label_column, include_adjacent):
    # Include positive statements with negative, null, and missing main AVPC inputs.
    statements = [1, 2, 4, 8, 12]
    adjacent = pl.read_parquet(paths["avpc_adjacent"]).with_columns(
        pl.col("DFCI_MRN").is_in(statements).alias("avpc_adj_a4_statement_met")
    )
    adjacent.write_parquet(paths["avpc_adjacent"])
    avpc = pl.read_parquet(paths["avpc"]).filter(pl.col("DFCI_MRN") != 12)
    avpc.write_parquet(paths["avpc"])

    merged, _ = ps.build(paths)
    by = {r["DFCI_MRN"]: r for r in merged.iter_rows(named=True)}
    assert by[4][label_column] == by[12][label_column] == "avpc"
    assert [by[m][label_column] for m in [1, 2, 8]] == ["nepc_t1", "nepc_t2", "nepc_t3"]
    # Keep the original input flags as provenance; both primary labels include statements.
    assert by[4]["is_avpc"] is False and by[4]["avpc_adj_a4_statement_met"] is True


@pytest.mark.parametrize("label_column,include_adjacent", [
    ("primary_label", False), ("primary_label_with_avpc_adjacent", True),
])
def test_null_explicit_avpc_statement_is_not_positive(paths, label_column, include_adjacent):
    adjacent = pl.read_parquet(paths["avpc_adjacent"]).with_columns(
        pl.lit(None, dtype=pl.Boolean).alias("avpc_adj_a4_statement_met")
    )
    adjacent.write_parquet(paths["avpc_adjacent"])
    merged, _ = ps.build(paths)
    by = {r["DFCI_MRN"]: r for r in merged.iter_rows(named=True)}
    assert by[3][label_column] == "avpc"
    assert by[4][label_column] == ("avpc_adjacent" if include_adjacent else "prad")
    assert by[7][label_column] == "prad"


@pytest.mark.parametrize("name", ps.PIPELINES)
def test_ne_gate_only_change_is_allowed_and_preserves_provenance(paths, tmp_path, name):
    meta_path = ps.labels_meta_path(paths[name])
    meta = {**read_metadata(meta_path), "ne_gate_version": "ne-gate-v7"}
    write_metadata(meta_path, meta)
    merged, inputs = ps.build(paths)
    assert merged.height == len(PATIENTS)
    assert inputs[name]["meta"] == meta
    output_meta = ps.write_outputs(merged, inputs, tmp_path / "merged.parquet")
    assert '"ne_gate_version": "ne-gate-v7"' in read_metadata(output_meta)[f"{name}_labels_meta"]
    assert read_metadata(meta_path) == meta


@pytest.mark.parametrize("name,key", [
    (name, key)
    for name, (spec, _) in ps.PIPELINES.items()
    for key in ps.expected_label_versions(spec)
    if key != "ne_gate_version"
])
@pytest.mark.parametrize("ne_gate_changed", [False, True])
def test_other_stale_label_versions_raise(paths, name, key, ne_gate_changed):
    meta_path = ps.labels_meta_path(paths[name])
    meta = {**read_metadata(meta_path), key: "old-version"}
    if ne_gate_changed:
        meta["ne_gate_version"] = "ne-gate-v7"
    write_metadata(meta_path, meta)
    with pytest.raises(ValueError, match="rebuild-labels-only"):
        ps.build(paths)
    merged, _ = ps.build(paths, check_versions=False)
    assert merged.height == len(PATIENTS)


@pytest.mark.parametrize("name", ps.PIPELINES)
def test_missing_ne_gate_version_still_raises(paths, name):
    meta_path = ps.labels_meta_path(paths[name])
    meta = read_metadata(meta_path)
    del meta["ne_gate_version"]
    write_metadata(meta_path, meta)
    with pytest.raises(ValueError, match="ne_gate_version"):
        ps.build(paths)


def test_missing_label_meta_raises(paths):
    ps.labels_meta_path(paths["avpc"]).unlink()
    with pytest.raises(FileNotFoundError, match="rebuild-labels-only"):
        ps.build(paths)


def test_missing_required_input_raises(paths, tmp_path):
    with pytest.raises(FileNotFoundError, match="avpc_adjacent"):
        ps.build({**paths, "avpc_adjacent": tmp_path / "nope.parquet"})


def test_arlpc_is_optional(paths):
    merged, inputs = ps.build({k: v for k, v in paths.items() if k != "arlpc"})
    assert "arlpc" not in inputs and "arlpc_strict" not in merged.columns


def test_write_outputs_records_provenance(paths, tmp_path):
    merged, inputs = ps.build(paths)
    out = tmp_path / "out" / "primary_subtype_labels.parquet"
    meta_path = ps.write_outputs(merged, inputs, out)
    assert pl.read_parquet(out).equals(merged)
    meta = read_metadata(meta_path)
    assert meta["primary_subtype_version"] == ps.PRIMARY_SUBTYPE_VERSION
    assert meta["nepc_labels_sha256"] == inputs["nepc"]["sha256"]
    assert "ne_gate_version" in meta["nepc_labels_meta"]
