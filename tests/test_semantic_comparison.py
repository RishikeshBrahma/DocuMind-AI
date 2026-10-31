from types import SimpleNamespace

from app.rag.semantic_comparison import compare_document_versions, normalize_value


def doc(document_id, version, tables=None, text="", name="building.pdf"):
    return SimpleNamespace(
        id=document_id, filename=name, version_number=version,
        doc_metadata={"pages": [{"page_number": 1, "text": text,
                                  "tables": tables or []}]},
    )


def table(headers, *rows):
    return {"table_index": 2, "headers": headers, "rows": list(rows)}


def test_equivalent_quantity_aliases_are_unchanged_with_exact_citations():
    old = doc(10, 1, [table(["Floor", "Workstations"], ["Floor 1", "85 workstations"])])
    new = doc(11, 2, [table(["Level", "WS"], ["Level one", "85 WS"])])
    result = compare_document_versions(old, new)
    assert len(result["changes"]) == 1
    item = result["changes"][0]
    assert item["classification"] == "Unchanged"
    assert item["previous_source"]["document_id"] == "10"
    assert item["new_source"]["version_number"] == 2
    assert item["previous_source"]["page_number"] == item["new_source"]["page_number"] == 1


def test_numeric_change_reports_difference_and_original_values():
    old = doc(10, 1, [table(["Floor", "Workstations"], ["Floor 1", "85 workstations"])])
    new = doc(11, 2, [table(["Floor", "Workstations"], ["Floor 1", "100 workstations"])])
    item = compare_document_versions(old, new)["changes"][0]
    assert item["classification"] == "Modified"
    assert item["previous_value"] == "85 workstations"
    assert item["new_value"] == "100 workstations"
    assert item["difference"] == "15"


def test_table_row_addition_and_removal_require_matching_table_schema():
    old = doc(10, 1, [table(["Floor", "Workstations"], ["Floor 1", "85 WS"])])
    new = doc(11, 2, [table(["Floor", "Workstations"],
                            ["Floor 1", "85 workstations"], ["Floor 2", "40 WS"])])
    added = next(row for row in compare_document_versions(old, new)["changes"]
                 if row["entity"] == "floor:2")
    assert added["classification"] == "Added"
    removed = compare_document_versions(new, old)["changes"]
    assert any(row["entity"] == "floor:2" and row["classification"] == "Removed" for row in removed)


def test_missing_field_without_a_comparable_table_is_uncertain():
    old = doc(10, 1, text="Workstations: 85")
    new = doc(11, 2, text="Report date: 2026-10-01")
    item = next(row for row in compare_document_versions(old, new)["changes"]
                if row["field"] == "workstations")
    assert item["classification"] == "Unable to determine"
    assert item["new_value"] is None


def test_conflicting_values_in_one_version_are_not_arbitrarily_selected():
    old = doc(10, 1, [table(["Floor", "Workstations"],
                            ["Floor 1", "85 WS"], ["Floor 1", "90 WS"])])
    new = doc(11, 2, [table(["Floor", "Workstations"], ["Floor 1", "100 WS"])])
    item = compare_document_versions(old, new)["changes"][0]
    assert item["classification"] == "Unable to determine"
    assert "conflicting" in item["explanation"]


def test_currency_and_date_values_are_normalized_without_cross_currency_conversion():
    assert normalize_value("$1,200", "cost")[0] == normalize_value("USD 1200.00", "cost")[0]
    assert normalize_value("October 1, 2026", "report date")[0] == "2026-10-01"
    old = doc(10, 1, [table(["Property", "Total Cost", "Report Date"],
                            ["North", "$1,200", "October 1, 2026"])])
    new = doc(11, 2, [table(["Property", "Total Cost", "Report Date"],
                            ["North", "EUR 1200", "2026-10-01"])])
    changes = compare_document_versions(old, new)["changes"]
    assert next(row for row in changes if row["field"] == "report date")["classification"] == "Unchanged"
    assert next(row for row in changes if row["field"] == "currency amount")["classification"] == "Unable to determine"


def test_distinct_entities_and_fields_are_not_compared_as_one_value():
    old = doc(10, 1, [table(["Floor", "Workstations"], ["Floor 1", "85 WS"])])
    new = doc(11, 2, [table(["Floor", "Occupancy"], ["Floor 2", "85%"] )])
    changes = compare_document_versions(old, new)["changes"]
    assert len(changes) == 2
    assert all(row["classification"] == "Unable to determine" for row in changes)
    assert {row["field"] for row in changes} == {"workstations", "occupancy"}
