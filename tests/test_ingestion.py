import json

from openpyxl import Workbook

from app.rag.ingestion import (
    ExcelCellRow,
    ExcelKnowledgeIngestionService,
    deterministic_entry_id,
    generate_question,
    map_category,
)


def test_excel_loading(tmp_path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Hotel Info"
    sheet.append(["Core Information"])
    sheet.append(["Check-in", "13:00"])
    workbook_path = tmp_path / "hotel.xlsx"
    workbook.save(workbook_path)

    rows = ExcelKnowledgeIngestionService().load_excel(workbook_path)

    assert rows[0].sheet_name == "Hotel Info"
    assert rows[0].values == ["Core Information"]
    assert rows[1].values == ["Check-in", "13:00"]


def test_category_mapping_is_centralized() -> None:
    assert map_category("Core Information") == "hotel_info"
    assert map_category("Room Catalog") == "rooms"
    assert map_category("Food / Restaurant") == "food_and_beverage"


def test_deterministic_ids_are_stable() -> None:
    first = deterministic_entry_id("qusour_el_arab", "source.xlsx", "FAQ", 4, "Breakfast")
    second = deterministic_entry_id("qusour_el_arab", "source.xlsx", "FAQ", 4, "Breakfast")

    assert first == second
    assert first.startswith("kb_")


def test_faq_conversion_preserves_question_and_draft_status() -> None:
    rows = [
        ExcelCellRow("FAQ", 1, ["FAQ"]),
        ExcelCellRow("FAQ", 2, ["Question", "Answer"]),
        ExcelCellRow("FAQ", 3, ["Is breakfast included?", "It depends on the selected booking plan."]),
    ]

    result = ExcelKnowledgeIngestionService().extract_rows(rows, source_name="Chatbot discovery 2(1).xlsx")

    assert len(result.entries) == 1
    entry = result.entries[0]
    assert entry.category == "faq"
    assert entry.question == "Is breakfast included?"
    assert entry.answer == "It depends on the selected booking plan."
    assert entry.status == "draft"
    assert entry.source_type == "hotel_document"
    assert entry.source_name == "Chatbot discovery 2(1).xlsx"


def test_non_faq_field_generates_question_and_valid_knowledge_entry() -> None:
    rows = [
        ExcelCellRow("Policies", 1, ["Check-in / Check-out"]),
        ExcelCellRow("Policies", 2, ["Check-in", "13:00"]),
    ]

    result = ExcelKnowledgeIngestionService(hotel_id="qusour_el_arab").extract_rows(
        rows,
        source_name="Chatbot discovery 2(1).xlsx",
    )

    assert len(result.entries) == 1
    entry = result.entries[0]
    assert entry.hotel_id == "qusour_el_arab"
    assert entry.category == "check_in_out"
    assert entry.subcategory == "check_in"
    assert entry.question == "What time is check-in?"
    assert entry.answer == "Check-in: 13:00"
    assert entry.language == "en"


def test_generate_question_uses_template_without_inventing_answer() -> None:
    assert generate_question("Check-out") == "What time is check-out?"


def test_skips_and_logs_dynamic_data(caplog) -> None:
    rows = [
        ExcelCellRow("Room Availability", 1, ["Room Availability"]),
        ExcelCellRow("Room Availability", 2, ["Room Type", "Available Rooms"]),
        ExcelCellRow("Room Availability", 3, ["Double Room", "2"]),
    ]
    service = ExcelKnowledgeIngestionService()

    result = service.extract_rows(rows, source_name="Chatbot discovery 2(1).xlsx")
    service._log_summary(result)

    assert result.entries == []
    assert any("dynamic pricing/availability data skipped" in item.reason for item in result.skipped)
    assert "Skipped" in caplog.text


def test_extract_saves_valid_json(tmp_path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Contact"
    sheet.append(["Contact Information"])
    sheet.append(["Email", "frontdesk@example.test"])
    input_path = tmp_path / "hotel.xlsx"
    output_path = tmp_path / "knowledge_entries.json"
    workbook.save(input_path)

    result = ExcelKnowledgeIngestionService().extract(input_path=input_path, output_path=output_path)
    payload = json.loads(output_path.read_text(encoding="utf-8"))

    assert len(result.entries) == 1
    assert payload[0]["category"] == "contact"
    assert payload[0]["status"] == "draft"

def test_unrecognized_section_is_marked_ambiguous() -> None:
    rows = [
        ExcelCellRow("Hotel", 1, ["Something Unknown"]),
        ExcelCellRow("Hotel", 2, ["WiFi", "Free Wi-Fi"]),
    ]

    result = ExcelKnowledgeIngestionService().extract_rows(
        rows,
        source_name="hotel.xlsx",
    )

    assert "Something Unknown" in result.ambiguous_sections
    assert any(
        "unrecognized section: Something Unknown" in item.reason
        for item in result.skipped
    )

def test_invalid_row_is_skipped() -> None:
    rows = [
        ExcelCellRow("Contact", 1, ["Contact"]),
        ExcelCellRow("Contact", 2, ["Email"]),
    ]

    result = ExcelKnowledgeIngestionService().extract_rows(
        rows,
        source_name="hotel.xlsx",
    )

    assert result.entries == []
    assert len(result.skipped) == 1
    assert "could not read row structure" in result.skipped[0].reason

def test_language_detection() -> None:
    rows = [
        ExcelCellRow("FAQ", 1, ["FAQ"]),
        ExcelCellRow("FAQ", 2, ["Question", "Answer"]),
        ExcelCellRow("FAQ", 3, ["ما هو وقت تسجيل الدخول؟", "تسجيل الدخول الساعة 13:00"]),
    ]

    result = ExcelKnowledgeIngestionService().extract_rows(
        rows,
        source_name="hotel.xlsx",
    )

    assert len(result.entries) == 1
    assert result.entries[0].language == "ar"

def test_high_priority_categories_are_marked_high() -> None:
    rows = [
        ExcelCellRow("Policies", 1, ["Policies"]),
        ExcelCellRow("Policies", 2, ["Cancellation", "Free cancellation before arrival."]),
    ]

    result = ExcelKnowledgeIngestionService().extract_rows(
        rows,
        source_name="hotel.xlsx",
    )

    assert len(result.entries) == 1
    assert result.entries[0].priority == "high"

def test_deterministic_id_changes_when_source_changes() -> None:
    first = deterministic_entry_id(
        "qusour_el_arab",
        "source_a.xlsx",
        "FAQ",
        4,
        "Breakfast",
    )

    second = deterministic_entry_id(
        "qusour_el_arab",
        "source_b.xlsx",
        "FAQ",
        4,
        "Breakfast",
    )

    assert first != second

