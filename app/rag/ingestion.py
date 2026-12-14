import argparse
import hashlib
import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openpyxl import load_workbook
from pydantic import ValidationError

from app.schemas.knowledge import KnowledgeEntry


LOGGER = logging.getLogger(__name__)


DEFAULT_HOTEL_SLUG = "qusour_el_arab"
DEFAULT_SOURCE_TYPE = "hotel_document"
DEFAULT_OUTPUT_PATH = Path("data/knowledge_base/knowledge_entries.json")


CATEGORY_MAPPING = {
    "core": "hotel_info",
    "core information": "hotel_info",
    "hotel": "hotel_info",
    "hotel information": "hotel_info",
    "hotel description": "hotel_info",
    "description": "hotel_info",

    "location": "location",
    "address": "location",

    "contact": "contact",
    "contact information": "contact",

    "check in": "check_in_out",
    "check-in": "check_in_out",
    "check out": "check_in_out",
    "check-out": "check_in_out",

    "languages": "hotel_info",

    "facilities": "facilities",
    "amenities": "facilities",

    "rooms": "rooms",
    "room": "rooms",
    "room catalog": "rooms",
    "tents": "rooms",
    "tent": "rooms",

    "policies": "policies",
    "policy": "policies",
    "cancellation": "policies",
    "refund": "policies",
    "children": "policies",
    "pets": "policies",
    "smoking": "policies",

    "payment": "payment",

    "faq": "faq",
    "faqs": "faq",

    "food": "food_and_beverage",
    "restaurant": "food_and_beverage",
    "breakfast": "food_and_beverage",

    "activities": "services",
    "activity": "services",
    "services": "services",
    "service": "services",
}


DYNAMIC_KEYWORDS = {
    "availability",
    "available rooms",
    "inventory",
    "remaining",
    "sold out",
    "price",
    "prices",
    "pricing",
    "rate",
    "rates",
    "nightly rate",
    "room rate",
    "discount",
    "offer",
}


QUESTION_TEMPLATES = {
    "address": "Where is the hotel located?",
    "location": "Where is the hotel located?",

    "phone": "What is the hotel phone number?",
    "telephone": "What is the hotel phone number?",
    "mobile": "What is the hotel phone number?",

    "email": "What is the hotel email address?",
    "website": "What is the hotel website?",

    "check in": "What time is check-in?",
    "check-in": "What time is check-in?",
    "check in time": "What time is check-in?",
    "check-in time": "What time is check-in?",

    "check out": "What time is check-out?",
    "check-out": "What time is check-out?",
    "check out time": "What time is check-out?",
    "check-out time": "What time is check-out?",

    "breakfast": "What breakfast information should guests know?",
    "breakfast time": "What time is breakfast?",

    "wifi": "Is Wi-Fi available?",
    "wi-fi": "Is Wi-Fi available?",

    "parking": "Is parking available?",
    "languages": "What languages are supported at the hotel?",
    "payment": "What payment information should guests know?",

    "cancellation": "What is the cancellation policy?",
    "refund": "What is the refund policy?",
    "children": "What is the children policy?",
    "pets": "What is the pets policy?",
    "smoking": "What is the smoking policy?",
}


# Single-cell values that are much more likely to be fields
# than section titles.
FIELD_LIKE_SINGLETONS = {
    "question",
    "answer",
    "field",
    "key",
    "value",
    "name",
    "title",
    "item",
    "description",
    "details",
    "information",
    "info",
    "email",
    "phone",
    "telephone",
    "mobile",
    "website",
    "address",
    "location",
    "check in",
    "check-in",
    "check out",
    "check-out",
    "breakfast",
    "parking",
    "wifi",
    "wi-fi",
    "languages",
    "payment",
    "cancellation",
    "refund",
    "children",
    "pets",
    "smoking",
}


HEADER_ALIASES = {
    "question": "question",
    "faq question": "question",
    "q": "question",

    "answer": "answer",
    "faq answer": "answer",
    "a": "answer",
    "response": "answer",

    "field": "field",
    "key": "field",
    "name": "field",
    "title": "field",
    "item": "field",

    "value": "value",
    "description": "value",
    "details": "value",
    "information": "value",
    "info": "value",
    "content": "value",
}


@dataclass(frozen=True)
class ExcelCellRow:
    sheet_name: str
    row_number: int
    values: list[str]


@dataclass
class SkippedRecord:
    sheet_name: str
    row_number: int
    reason: str
    values: list[str] = field(default_factory=list)


@dataclass
class ExcelIngestionResult:
    entries: list[KnowledgeEntry]
    skipped: list[SkippedRecord]
    ambiguous_sections: set[str]

    @property
    def category_breakdown(self) -> Counter:
        return Counter(entry.category for entry in self.entries)


class ExcelKnowledgeIngestionService:
    def __init__(
        self,
        hotel_slug: str = DEFAULT_HOTEL_SLUG,
        source_type: str = DEFAULT_SOURCE_TYPE,
    ):
        self.hotel_slug = hotel_slug
        self.source_type = source_type

    def load_excel(self, input_path: str | Path) -> list[ExcelCellRow]:
        workbook_path = Path(input_path)

        if not workbook_path.exists():
            raise FileNotFoundError(
                f"Excel file not found: {workbook_path}"
            )

        workbook = load_workbook(
            workbook_path,
            data_only=True,
        )

        rows: list[ExcelCellRow] = []

        for sheet in workbook.worksheets:
            for row in sheet.iter_rows():
                values = [
                    normalize_cell(cell.value)
                    for cell in row
                ]

                if not any(values):
                    continue

                values = trim_empty_edges(values)

                if not values:
                    continue

                rows.append(
                    ExcelCellRow(
                        sheet_name=sheet.title,
                        row_number=row[0].row,
                        values=values,
                    )
                )

        workbook.close()

        return rows

    def extract(
        self,
        input_path: str | Path,
        output_path: str | Path | None = None,
    ) -> ExcelIngestionResult:
        source_name = Path(input_path).name

        rows = self.load_excel(input_path)

        result = self.extract_rows(
            rows=rows,
            source_name=source_name,
        )

        destination = (
            Path(output_path)
            if output_path
            else DEFAULT_OUTPUT_PATH
        )

        self.save_entries(
            entries=result.entries,
            output_path=destination,
        )

        self._log_summary(result)

        return result

    def extract_rows(
        self,
        rows: list[ExcelCellRow],
        source_name: str,
    ) -> ExcelIngestionResult:
        entries: list[KnowledgeEntry] = []
        skipped: list[SkippedRecord] = []
        ambiguous_sections: set[str] = set()

        current_section_by_sheet: dict[str, str] = {}
        header_by_sheet: dict[str, list[str]] = {}

        for row in rows:
            values = row.values

            # ---------------------------------------------------------
            # Section detection
            # ---------------------------------------------------------
            if is_section_row(values):
                section = values[0]

                current_section_by_sheet[row.sheet_name] = section
                header_by_sheet.pop(row.sheet_name, None)

                if map_category(section) is None:
                    ambiguous_sections.add(section)

                    skipped.append(
                        to_skip(
                            row,
                            f"unrecognized section: {section}",
                        )
                    )

                continue

            section = current_section_by_sheet.get(
                row.sheet_name,
                row.sheet_name,
            )

            # ---------------------------------------------------------
            # Header detection
            # ---------------------------------------------------------
            if looks_like_header(values):
                header_by_sheet[row.sheet_name] = [
                    normalize_header(value)
                    for value in values
                ]
                continue

            # ---------------------------------------------------------
            # Record conversion
            # ---------------------------------------------------------
            header = header_by_sheet.get(row.sheet_name)

            record = row_to_record(
                values=values,
                header=header,
            )

            if not record:
                skipped.append(
                    to_skip(
                        row,
                        "could not read row structure",
                    )
                )
                continue

            converted = self._record_to_entry(
                record=record,
                section=section,
                source_name=source_name,
                sheet_name=row.sheet_name,
                row_number=row.row_number,
            )

            if isinstance(converted, SkippedRecord):
                skipped.append(converted)
                continue

            try:
                entry = KnowledgeEntry.model_validate(
                    converted
                )
            except ValidationError as exc:
                skipped.append(
                    to_skip(
                        row,
                        f"schema validation failed: {exc.errors()}",
                    )
                )
                continue

            entries.append(entry)

        return ExcelIngestionResult(
            entries=entries,
            skipped=skipped,
            ambiguous_sections=ambiguous_sections,
        )

    def save_entries(
        self,
        entries: list[KnowledgeEntry],
        output_path: str | Path,
    ) -> None:
        destination = Path(output_path)

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        payload = [
            entry.model_dump(
                mode="json",
                exclude_none=True,
            )
            for entry in entries
        ]

        with destination.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                payload,
                file,
                ensure_ascii=False,
                indent=2,
            )
            file.write("\n")

    def _record_to_entry(
        self,
        record: dict[str, str],
        section: str,
        source_name: str,
        sheet_name: str,
        row_number: int,
    ) -> dict[str, Any] | SkippedRecord:

        field_name = first_present(
            record,
            [
                "field",
                "name",
                "title",
                "item",
                "question",
            ],
        )

        value = first_present(
            record,
            [
                "value",
                "answer",
            ],
        )

        question = first_present(
            record,
            [
                "question",
            ],
        )

        answer = first_present(
            record,
            [
                "answer",
            ],
        )

        # -------------------------------------------------------------
        # FAQ / explicit Question + Answer
        # -------------------------------------------------------------
        if question and answer:
            field_name = field_name or question

        # -------------------------------------------------------------
        # Normal field/value row
        # -------------------------------------------------------------
        elif field_name and value:
            question = generate_question(field_name)
            answer = format_answer(
                field_name,
                value,
            )

        else:
            return SkippedRecord(
                sheet_name=sheet_name,
                row_number=row_number,
                reason=(
                    "missing usable question/answer "
                    "or field/value pair"
                ),
                values=list(record.values()),
            )

        # -------------------------------------------------------------
        # Dynamic data must never enter static knowledge base
        # -------------------------------------------------------------
        if is_dynamic_record(
            section,
            field_name or "",
            question or "",
            answer or "",
        ):
            return SkippedRecord(
                sheet_name=sheet_name,
                row_number=row_number,
                reason=(
                    "dynamic pricing/availability data skipped"
                ),
                values=list(record.values()),
            )

        category = (
            map_category(section)
            or map_category(field_name or "")
            or "hotel_info"
        )

        subcategory = normalize_subcategory(
            field_name
            or question
            or section
        )

        entry_id = deterministic_entry_id(
            hotel_slug=self.hotel_slug,
            source_name=source_name,
            sheet_name=sheet_name,
            row_number=row_number,
            field_name=field_name or question or "",
        )

        return {
            "knowledge_id": entry_id,
            "hotel_slug": self.hotel_slug,
            "category": category,
            "subcategory": subcategory,
            "question": question,
            "answer": answer,
            "language": detect_language(
                f"{question} {answer}"
            ),
            "status": "pending",
            "source_type": self.source_type,
            "source_name": source_name,
            "priority": infer_priority(
                category,
                subcategory,
            ),
        }

    @staticmethod
    def _log_summary(
        result: ExcelIngestionResult,
    ) -> None:
        LOGGER.info(
            "Generated %s KnowledgeEntry objects.",
            len(result.entries),
        )

        LOGGER.info(
            "Skipped/unrecognized records: %s.",
            len(result.skipped),
        )

        LOGGER.info(
            "Category breakdown: %s.",
            dict(result.category_breakdown),
        )

        for skipped in result.skipped:
            LOGGER.warning(
                "Skipped sheet=%s row=%s reason=%s values=%s",
                skipped.sheet_name,
                skipped.row_number,
                skipped.reason,
                skipped.values,
            )

        for section in sorted(
            result.ambiguous_sections
        ):
            LOGGER.warning(
                "Ambiguous/unrecognized section "
                "requires review: %s",
                section,
            )


def normalize_cell(value: Any) -> str:
    if value is None:
        return ""

    text = str(value)

    text = text.replace(
        "\xa0",
        " ",
    )

    text = text.strip()

    return re.sub(
        r"\s+",
        " ",
        text,
    )


def trim_empty_edges(
    values: list[str],
) -> list[str]:
    trimmed = list(values)

    while trimmed and not trimmed[-1]:
        trimmed.pop()

    while trimmed and not trimmed[0]:
        trimmed.pop(0)

    return trimmed


def normalize_header(value: str) -> str:
    normalized = value.lower().strip()

    normalized = re.sub(
        r"[^a-z0-9]+",
        " ",
        normalized,
    )

    return normalized.strip()


def slugify(value: str) -> str:
    normalized = normalize_header(value)

    return (
        normalized.replace(" ", "_")
        or "general"
    )


def is_section_row(
    values: list[str],
) -> bool:
    non_empty = [
        value
        for value in values
        if value
    ]

    if len(non_empty) != 1:
        return False

    text = non_empty[0]
    normalized = normalize_header(text)

    if not normalized:
        return False

    if len(text) > 80:
        return False

    if "?" in text:
        return False

    # Important:
    # "Email", "Phone", "Address", etc. are fields,
    # not section headings.
    if normalized in FIELD_LIKE_SINGLETONS:
        return False

    # Dynamic singleton rows are not sections.
    if looks_dynamic_text(text):
        return False

    return True


def looks_like_header(
    values: list[str],
) -> bool:
    normalized_headers = {
        normalize_header(value)
        for value in values
        if value
    }

    if not normalized_headers:
        return False

    canonical_headers = {
        HEADER_ALIASES.get(
            header,
            header,
        )
        for header in normalized_headers
    }

    # A real data header needs at least two recognizable columns.
    return len(
        canonical_headers
        & {"question", "answer", "field", "value"}
    ) >= 2


def normalize_record_key(
    key: str,
) -> str:
    normalized = normalize_header(key)

    return HEADER_ALIASES.get(
        normalized,
        normalized,
    )


def row_to_record(
    values: list[str],
    header: list[str] | None,
) -> dict[str, str] | None:
    non_empty = [
        value
        for value in values
        if value
    ]

    if len(non_empty) < 2:
        return None

    if header:
        record: dict[str, str] = {}

        for index, value in enumerate(values):
            if (
                index >= len(header)
                or not value
            ):
                continue

            key = normalize_record_key(
                header[index]
            )

            if not key:
                continue

            record[key] = value

        return record or None

    return {
        "field": non_empty[0],
        "value": " | ".join(
            non_empty[1:]
        ),
    }


def first_present(
    record: dict[str, str],
    keys: list[str],
) -> str | None:
    for key in keys:
        value = record.get(key)

        if value:
            return value.strip()

    return None


def map_category(
    section_or_field: str,
) -> str | None:
    normalized = normalize_header(
        section_or_field
    )

    if not normalized:
        return None

    # Exact match first.
    exact = CATEGORY_MAPPING.get(
        normalized
    )

    if exact:
        return exact

    # Then match complete normalized words/phrases,
    # not arbitrary substrings.
    for key, category in CATEGORY_MAPPING.items():
        normalized_key = normalize_header(key)

        if normalized_key == normalized:
            return category

        if (
            normalized_key in normalized.split()
            and len(normalized_key.split()) == 1
        ):
            return category

        if normalized.startswith(
            normalized_key + " "
        ):
            return category

        if normalized.endswith(
            " " + normalized_key
        ):
            return category

    return None


def normalize_subcategory(
    value: str,
) -> str:
    return slugify(value)[:80]


def generate_question(
    field_name: str,
) -> str:
    normalized = normalize_header(
        field_name
    )

    # Exact template first.
    if normalized in QUESTION_TEMPLATES:
        return QUESTION_TEMPLATES[
            normalized
        ]

    # Then controlled phrase matching.
    for key, question in QUESTION_TEMPLATES.items():
        normalized_key = normalize_header(key)

        if normalized == normalized_key:
            return question

    readable = (
        field_name
        .strip()
        .rstrip(":")
    )

    return f"What is the hotel {readable}?"


def format_answer(
    field_name: str,
    value: str,
) -> str:
    label = (
        field_name
        .strip()
        .rstrip(":")
    )

    cleaned_value = value.strip()

    if not label:
        return cleaned_value

    if cleaned_value.lower().startswith(
        label.lower()
    ):
        return cleaned_value

    return f"{label}: {cleaned_value}"


def looks_dynamic_text(
    text: str,
) -> bool:
    normalized = normalize_header(text)

    if not normalized:
        return False

    words = set(
        normalized.split()
    )

    for keyword in DYNAMIC_KEYWORDS:
        normalized_keyword = normalize_header(
            keyword
        )

        if (
            normalized == normalized_keyword
            or normalized_keyword in normalized
        ):
            return True

        keyword_words = set(
            normalized_keyword.split()
        )

        if keyword_words.issubset(words):
            return True

    return False


def is_dynamic_record(
    *parts: str,
) -> bool:
    return any(
        looks_dynamic_text(part)
        for part in parts
        if part
    )


def detect_language(
    text: str,
) -> str:
    if not text:
        return "en"

    # Arabic Unicode.
    if re.search(
        r"[\u0600-\u06ff]",
        text,
    ):
        return "ar"

    normalized = text.lower()

    # Strong Franco-Arabic indicators.
    franco_word_patterns = [
        r"\bana\b",
        r"\benta\b",
        r"\benti\b",
        r"\beh\b",
        r"\beih\b",
        r"\bezay\b",
        r"\bkeda\b",
        r"\bkida\b",
        r"\bfein\b",
        r"\bfen\b",
        r"\bel\b",
        r"\bfi\b",
        r"\bmesh\b",
        r"\bmsh\b",
        r"\bmafeesh\b",
    ]

    # Arabic numerals used inside Latin words:
    # 3 = ع, 5 = خ, 7 = ح, 2 = ء, etc.
    franco_digit_pattern = r"\b[a-z]*[23578][a-z]+\b"

    if any(
        re.search(pattern, normalized)
        for pattern in franco_word_patterns
    ):
        return "franco_ar"

    if re.search(franco_digit_pattern, normalized):
        return "franco_ar"

    return "en"

def infer_priority(
    category: str,
    subcategory: str | None,
) -> str:
    high_categories = {
        "hotel_info",
        "location",
        "contact",
        "check_in_out",
        "policies",
        "payment",
    }

    if category in high_categories:
        return "high"

    if subcategory in {
        "wifi",
        "parking",
        "breakfast",
    }:
        return "high"

    return "medium"


def deterministic_entry_id(
    hotel_slug: str,
    source_name: str,
    sheet_name: str,
    row_number: int,
    field_name: str,
) -> int:
    raw = (
        f"{hotel_slug}|"
        f"{source_name}|"
        f"{sheet_name}|"
        f"{row_number}|"
        f"{normalize_header(field_name)}"
    )

    digest = hashlib.sha1(
        raw.encode("utf-8")
    ).hexdigest()[:15]

    return int(digest, 16)


def to_skip(
    row: ExcelCellRow,
    reason: str,
) -> SkippedRecord:
    return SkippedRecord(
        sheet_name=row.sheet_name,
        row_number=row.row_number,
        reason=reason,
        values=row.values,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert hotel Excel knowledge "
            "into KnowledgeEntry JSON."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to the hotel Excel workbook.",
    )

    parser.add_argument(
        "--hotel-slug",
        default=DEFAULT_HOTEL_SLUG,
        help=(
            "Hotel identifier for generated entries."
        ),
    )

    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help=(
            "Output JSON path. "
            "Defaults to "
            "data/knowledge_base/"
            "knowledge_entries.json."
        ),
    )

    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(message)s",
    )

    args = build_arg_parser().parse_args()

    service = ExcelKnowledgeIngestionService(
        hotel_slug=args.hotel_slug,
    )

    result = service.extract(
        input_path=args.input,
        output_path=args.output,
    )

    print(
        "Generated KnowledgeEntry objects: "
        f"{len(result.entries)}"
    )

    print(
        "Skipped/unrecognized records: "
        f"{len(result.skipped)}"
    )

    print(
        "Breakdown by category: "
        f"{dict(result.category_breakdown)}"
    )

    if result.ambiguous_sections:
        print(
            "Ambiguous sections requiring review: "
            f"{sorted(result.ambiguous_sections)}"
        )


if __name__ == "__main__":
    main()
