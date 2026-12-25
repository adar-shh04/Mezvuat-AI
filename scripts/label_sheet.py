"""Label in a spreadsheet instead of the terminal: export the pending review items, then import the filled-in file.

Run from backend/ (openpyxl is overlaid for this run only, not added to the project):
  uv run --no-sync --with openpyxl python ../scripts/label_sheet.py export OUT.xlsx
  uv run --no-sync --with openpyxl python ../scripts/label_sheet.py import FILLED.xlsx            # check only
  uv run --no-sync --with openpyxl python ../scripts/label_sheet.py import FILLED.xlsx --write    # append the labels

The sheet shows only what the terminal review shows: no relevance pre-label, no hint of the source passage, no NLI
construction, and no draft for the temporal items whose draft is hidden. Import reads only the key, check and answer
columns; everything else comes from the repository. It writes through the review sessions, so records have the usual
shape, with `tool_version` = label-sheet-v1, `entry` = spreadsheet (or --entry) and `seconds` = null (no timing).
Blank rows stay pending and items that already have a label are skipped.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

from mezvuat.evaluation import dataset_cli, nli_review, temporal_review
from mezvuat.evaluation.domain import sha256_text
from mezvuat.evaluation.review import ReviewSession, build_items

TOOL_VERSION = "label-sheet-v1"
REVIEWER = "product-owner"
HIDDEN = "(hidden: please write your own answer)"
BEHAVIOR = {"answerable": "answer", "cannot be determined": "abstain"}
NLI = {**nli_review.LABELS, "x": "unusable"}


@dataclass
class Row:
    key: str
    shown: list[str]
    index: int
    blind: bool = False

    @property
    def check(self) -> str:
        """Ties the answer to the exact text shown, so a changed item is refused rather than mislabelled."""
        return sha256_text("\x1f".join([self.key, *self.shown]))[:12]


@dataclass
class Tab:
    name: str
    headers: list[str]
    widths: list[int]
    answers: list[tuple[str, int, list[str]]]  # header, width, allowed values ([] = free text)
    session: Any
    rows: list[Row] = field(default_factory=list)


def clean(text: str) -> str:
    """Paragraphs kept, PDF line breaks inside them joined (as the terminal does); control characters removed."""
    text = ILLEGAL_CHARACTERS_RE.sub("", text)
    return "\n".join(" ".join(p.split()) for p in re.split(r"\n\n+", text) if p.strip())


def pending(session: Any, done: set[Any], key: Callable[[Any], Any], items: list[Any]) -> list[int]:
    return [i for i, item in enumerate(items) if key(item) not in done]


def build_tabs(data_root: Path, *, include_done: bool = False) -> list[Tab]:
    chunks = dataset_cli.ensure_corpus()
    dataset, temporal, nli = data_root / "v1", data_root / "temporal" / "v1", data_root / "nli" / "v1"

    def relevance(split: str, name: str) -> Tab:
        items = build_items(dataset, split, seed=dataset_cli.SEED, hide_all=True)
        session = ReviewSession(
            items, dataset / "labels" / f"{split}.human.jsonl", reviewer=REVIEWER, split=split, blind_policy="all"
        )
        done = set() if include_done else set(session.labelled())
        tab = Tab(name, ["Question", "Passage", "From"], [32, 140, 24], [("GRADE", 11, ["0", "1", "2"])], session)
        for i in pending(session, done, lambda t: (t.query_id, t.chunk_id), items):
            item, chunk = items[i], chunks[items[i].chunk_id]
            where = f"{chunk.title} | {' > '.join(chunk.section_path) or 'no section'} | page {chunk.page_start or '?'}"
            shown = [clean(item.question), clean(chunk.text), clean(where)]
            tab.rows.append(Row(f"{item.query_id}/{item.passage_id}", shown, i))
        return tab

    t_items = temporal_review.load_items(temporal, seed=dataset_cli.SEED)
    t_session = temporal_review.TemporalReviewSession(
        t_items, temporal / temporal_review.REVIEW_FILE, reviewer=REVIEWER
    )
    t_tab = Tab(
        "2 Temporal",
        ["Question", "Paper and versions", "Evidence", "Draft answer", "Draft says"],
        [38, 32, 62, 42, 14],
        [
            ("DECISION", 12, ["accept", "edit", "write", "reject"]),
            ("YOUR ANSWER", 42, []),
            ("ANSWERABLE?", 20, list(BEHAVIOR)),
        ],
        t_session,
    )
    names = {v: k for k, v in BEHAVIOR.items()}
    for i in pending(t_session, set() if include_done else set(t_session.decided()), lambda t: t.item_id, t_items):
        item, d = t_items[i], t_items[i].data
        versions = "\n".join(f"{v['label']} submitted {v['submitted']}" for v in d["versions"])
        paper = f"{clean(d['title'])} (arXiv {d['arxiv_id']})\n{versions}"
        if d.get("as_of"):
            paper += f"\nAs-of date in the question: {d['as_of']}"
        evidence = "\n".join(
            f'[{e["version"]}, {e["submitted"]}, p.{e["page"]}] "{clean(e["quote"])}"' for e in d["evidence"]
        )
        draft = [HIDDEN, ""] if item.blind else [clean(d["draft_answer"]), names[d["expected_behavior"]]]
        t_tab.rows.append(Row(item.item_id, [clean(d["question"]), paper, evidence, *draft], i, item.blind))

    pairs = nli_review.load_pairs(nli)
    n_session = nli_review.NliReviewSession(pairs, nli / nli_review.REVIEW_FILE, reviewer=REVIEWER)
    n_tab = Tab("3 Claims", ["Claim", "Evidence text", "From"], [55, 90, 30], [("LABEL", 11, list(NLI))], n_session)
    for i in pending(n_session, set() if include_done else set(n_session.labelled()), lambda p: p.pair_id, pairs):
        p = pairs[i].data["premise"]
        section = " > ".join(p.get("section_path") or []) or "no section"
        where = f"{p['title']} (arXiv {p['arxiv_id']}) | {section} | page {p.get('page_start') or '?'}"
        n_tab.rows.append(Row(pairs[i].pair_id, [clean(pairs[i].data["claim"]), clean(p["text"]), clean(where)], i))

    return [relevance("test", "1 Relevance test"), t_tab, n_tab, relevance("val", "4 Relevance val")]


# --- export -----------------------------------------------------------------------------------------------------------

FONT = "Arial"
INPUT = PatternFill("solid", fgColor="FFF9D6")
DONE = PatternFill("solid", fgColor="DDF0DD")
HEAD = PatternFill("solid", fgColor="26364A")
LINE = Border(bottom=Side(style="thin", color="D5D9DE"))
GUIDE = [
    ("h", "How to use this file"),
    ("", "Fill in only the yellow cells. Each has a dropdown, or you can type the value. A row turns green when done."),
    ("", "Save and send the file back at any point: blank rows simply stay pending."),
    ("", "Please don't edit the ID or text columns. Sorting and filtering are fine."),
    ("h", "Tabs 1 and 4: does the passage answer the question?"),
    ("", "2 = answers it: you could answer from this passage alone."),
    ("", "1 = partly: on topic, with part of the answer or needed context, but you would need another passage."),
    ("", "0 = not relevant: it doesn't help, even if it shares words or the topic. Unreadable text is also 0."),
    ("", "Judge only the text shown. A passage from a different paper that answers the question is still a 2."),
    (
        "",
        'Example: "What is the nDCG@20 gain for e5-large with SHIFT?" A passage giving "+0.039" = 2; one describing '
        "how SHIFT works, without a result = 1; one saying nDCG is a common metric = 0.",
    ),
    ("h", "Tab 2: is the drafted question and answer good?"),
    ("", "accept = the question is clear and the draft answer is right and fully supported by the evidence."),
    ("", "edit = the question is good but the answer is wrong. Fill in YOUR ANSWER and ANSWERABLE?."),
    ("", "write = the draft is hidden on this row. Fill in YOUR ANSWER and ANSWERABLE?."),
    ("", "reject = the question is unclear, trivial, or not about a real change between versions."),
    ("", 'Example: DECISION "edit", YOUR ANSWER "v2 reports 0.71, up from 0.68 in v1", ANSWERABLE? "answerable".'),
    ("h", "Tab 3: does the evidence support the claim?"),
    ("", "y = supported: the evidence states it, or it follows directly."),
    ("", "c = contradicted: the evidence and the claim cannot both be true."),
    ("", "n = neither: the evidence doesn't settle it."),
    ("", "x = cannot judge: the text is broken."),
    (
        "",
        'Example: evidence "The trial ran in Oslo in spring." Claim "The trial ran in spring" = y; "The trial '
        'ran only in autumn" = c; "The trial was expensive" = n.',
    ),
]


def lines(text: str, width: int) -> int:
    return sum(max(1, -(-len(part) // max(1, int(width * 0.88)))) for part in text.split("\n"))


def export(tabs: list[Tab], out: Path) -> None:
    wb = Workbook()
    start = wb.active
    start.title = "Start here"
    start.sheet_view.showGridLines = False
    start.column_dimensions["A"].width = 30
    for col, width in (("B", 12), ("C", 12), ("D", 12), ("E", 60)):
        start.column_dimensions[col].width = width
    start["A1"] = "Mezvuat AI labelling"
    start["A1"].font = Font(name=FONT, size=16, bold=True)
    for col, text in enumerate(["Tab", "Items", "Done", "Left"], start=1):
        cell = start.cell(3, col, text)
        cell.font, cell.fill = Font(name=FONT, bold=True, color="FFFFFF"), HEAD
    for r, tab in enumerate(tabs, start=4):
        letter = chr(ord("A") + 1 + len(tab.headers))
        last = len(tab.rows) + 1
        values = [
            tab.name,
            f"=COUNTA('{tab.name}'!A2:A{last})",
            f"=COUNTA('{tab.name}'!{letter}2:{letter}{last})",
            f"=B{r}-C{r}",
        ]
        for col, value in enumerate(values, start=1):
            start.cell(r, col, value).font = Font(name=FONT)
        start.cell(r, 1).hyperlink = f"#'{tab.name}'!A1"
    total = 4 + len(tabs)
    for col, value in enumerate(["Total", *(f"=SUM({c}4:{c}{total - 1})" for c in "BCD")], start=1):
        start.cell(total, col, value).font = Font(name=FONT, bold=True)
    row = total + 2
    for kind, text in GUIDE:
        start.merge_cells(start_row=row, start_column=1, end_row=row, end_column=5)
        cell = start.cell(row, 1, text)
        cell.font = Font(name=FONT, bold=kind == "h", size=12 if kind == "h" else 10)
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        start.row_dimensions[row].height = 24 if kind == "h" else 14 * lines(text, 120) + 3
        row += 1

    for tab in tabs:
        ws = wb.create_sheet(tab.name)
        n_shown = len(tab.headers)
        headers = ["ID", *tab.headers, *(a[0] for a in tab.answers), "check"]
        widths = [17, *tab.widths, *(a[1] for a in tab.answers), 14]
        for col, (header, width) in enumerate(zip(headers, widths, strict=True), start=1):
            cell = ws.cell(1, col, header)
            cell.font, cell.fill = Font(name=FONT, bold=True, color="FFFFFF"), HEAD
            cell.alignment = Alignment(vertical="center")
            ws.column_dimensions[cell.column_letter].width = width
        ws.row_dimensions[1].height = 24
        for r, item in enumerate(tab.rows, start=2):
            for col, value in enumerate([item.key, *item.shown], start=1):
                cell = ws.cell(r, col)
                cell.value = value
                cell.data_type = "s"  # passage text starting with "=" is text, not a formula
                cell.font = Font(name=FONT, size=8 if col == 1 else 10, color="7A828C" if col == 1 else "000000")
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                cell.border = LINE
            for offset in range(len(tab.answers)):
                cell = ws.cell(r, n_shown + 2 + offset)
                cell.fill, cell.border = INPUT, LINE
                cell.font = Font(name=FONT, size=10 if offset else 12, bold=not offset)
                cell.alignment = Alignment(wrap_text=True, vertical="top", horizontal=None if offset else "center")
            ws.cell(r, len(headers), item.check)
            height = max(lines(t, w) for t, w in zip(item.shown, tab.widths, strict=True))
            ws.row_dimensions[r].height = min(409, max(30, 13.2 * height + 6))
        last = len(tab.rows) + 1
        for offset, (_, _, allowed) in enumerate(tab.answers):
            if not allowed:
                continue
            letter = ws.cell(1, n_shown + 2 + offset).column_letter
            groups: dict[tuple[str, ...], list[int]] = {}
            for r, item in enumerate(tab.rows, start=2):
                options = tuple(allowed)
                if "write" in allowed:
                    options = ("write", "reject") if item.blind else ("accept", "edit", "reject")
                groups.setdefault(options, []).append(r)
            for options, rows in groups.items():
                rule = DataValidation(type="list", formula1=f'"{",".join(options)}"', allow_blank=True)
                rule.error, rule.errorTitle, rule.showErrorMessage = "Use: " + ", ".join(options), "Not a label", True
                for r in rows:
                    rule.add(f"{letter}{r}")
                ws.add_data_validation(rule)
        first = ws.cell(1, n_shown + 2).column_letter
        end = ws.cell(1, len(headers) - 1).column_letter
        ws.conditional_formatting.add(f"{first}2:{end}{last}", FormulaRule(formula=[f'${first}2<>""'], fill=DONE))
        ws.column_dimensions[ws.cell(1, len(headers)).column_letter].hidden = True
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = f"A1:{end}{last}"
        ws.sheet_view.zoomScale = 90
    wb.save(out)


# --- import -----------------------------------------------------------------------------------------------------------


def value_of(raw: Any) -> str:
    if isinstance(raw, float) and raw.is_integer():
        raw = int(raw)
    return "" if raw is None else str(raw).strip()


def read_answers(tab: Tab, ws: Any) -> tuple[list[tuple[Row, list[str]]], list[str], int]:
    head = {value_of(c.value): c.column - 1 for c in ws[1]}
    missing = [h for h in ("ID", "check", *(a[0] for a in tab.answers)) if h not in head]
    if missing:
        return [], [f"{tab.name}: missing columns {missing}"], 0
    known = {row.key: row for row in tab.rows}
    found: list[tuple[Row, list[str]]] = []
    errors: list[str] = []
    seen: set[str] = set()
    blank = 0
    for cells in ws.iter_rows(min_row=2, values_only=True):
        key = value_of(cells[head["ID"]])
        answers = [value_of(cells[head[a[0]]]) for a in tab.answers]
        if not any(answers):
            blank += bool(key)
            continue
        row = known.get(key)
        problem = None
        if row is None:
            problem = "unknown ID"
        elif key in seen:
            problem = "appears twice"
        elif value_of(cells[head["check"]]) != row.check:
            problem = "the item changed since the export"
        else:
            for i, (header, _, allowed) in enumerate(tab.answers):
                if allowed:
                    answers[i] = answers[i].lower()
                    if answers[i] not in allowed and (i == 0 or answers[i]):
                        problem = f"{header} is {answers[i]!r}, expected one of {allowed}"
            if problem is None and len(tab.answers) == 3:
                decision, answer, behavior = answers
                if decision not in (("write", "reject") if row.blind else ("accept", "edit", "reject")):
                    problem = f"{decision!r} is not possible on this row"
                elif decision in ("edit", "write") and not (answer and behavior):
                    problem = f"{decision} needs YOUR ANSWER and ANSWERABLE?"
                elif decision == "accept" and (answer or behavior):
                    problem = "accept keeps the draft; use edit to change the answer"
        seen.add(key)
        if problem:
            errors.append(f"{tab.name} {key}: {problem}")
        elif row is not None:
            found.append((row, answers))
    return found, errors, blank


def apply(tab: Tab, row: Row, answers: list[str]) -> None:
    session = tab.session
    if isinstance(session, ReviewSession):
        session.grade(row.index, int(answers[0]))
    elif isinstance(session, nli_review.NliReviewSession):
        session.label(row.index, NLI[answers[0]])
    elif answers[0] in ("edit", "write"):
        session.decide(row.index, answers[0], answer=answers[1], behavior=BEHAVIOR[answers[2]])
    else:
        session.decide(row.index, answers[0])


def is_done(tab: Tab, row: Row) -> bool:
    session = tab.session
    if isinstance(session, ReviewSession):
        item = session.items[row.index]
        return (item.query_id, item.chunk_id) in session.labelled()
    done = session.labelled() if isinstance(session, nli_review.NliReviewSession) else session.decided()
    return row.key in done


def import_sheet(tabs: list[Tab], path: Path, *, write: bool, entry: str) -> None:
    wb = load_workbook(path, data_only=True)
    todo: list[tuple[Tab, Row, list[str]]] = []
    errors: list[str] = []
    for tab in tabs:
        if tab.name not in wb.sheetnames:
            print(f"{tab.name}: tab not in the file, skipped")
            continue
        found, problems, blank = read_answers(tab, wb[tab.name])
        errors += problems
        new = [(row, answers) for row, answers in found if not is_done(tab, row)]
        todo += [(tab, row, answers) for row, answers in new]
        counts = dict(sorted(Counter(answers[0] for _, answers in new).items()))
        print(
            f"{tab.name}: {len(new)} new {counts}, {len(found) - len(new)} already labelled, {blank} blank, "
            f"{len(problems)} problems"
        )
    for error in errors:
        print("  PROBLEM", error)
    if not write:
        print("Check only: nothing written.")
        return
    if errors:
        raise SystemExit("Nothing written: fix the problems above first.")
    for tab in tabs:
        append = tab.session._append
        extra = {"seconds": None, "tool_version": TOOL_VERSION, "entry": entry}
        tab.session._append = lambda record, append=append, extra=extra: append({**record, **extra})
    for tab, row, answers in todo:
        apply(tab, row, answers)
    print(f"Wrote {len(todo)} labels.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["export", "import"])
    parser.add_argument("file", type=Path)
    parser.add_argument("--write", action="store_true", help="import: append the labels (default: check only)")
    parser.add_argument("--entry", default="spreadsheet", help="import: how the answers were collected")
    parser.add_argument("--data-root", type=Path, default=dataset_cli.REPO / "data" / "domain")
    args = parser.parse_args()
    if args.command == "export":
        if args.file.exists():
            raise SystemExit(f"{args.file} exists; not overwriting it, since it may hold your labels.")
        tabs = build_tabs(args.data_root)
        export(tabs, args.file)
        print({tab.name: len(tab.rows) for tab in tabs})
    else:
        import_sheet(build_tabs(args.data_root, include_done=True), args.file, write=args.write, entry=args.entry)


if __name__ == "__main__":
    main()
