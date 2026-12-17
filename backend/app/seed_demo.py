import asyncio
import shutil
from pathlib import Path
from uuid import uuid4

from fpdf import FPDF
from docx import Document
from openpyxl import Workbook
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis
from sqlalchemy import select

from app.core.config import get_settings
from app.core.database import Chat, IngestedFile, Project, get_session_factory, init_db
from app.core.redis_client import RedisCache
from app.ingestion.pipeline import process_file_ingestion
from app.memory.qdrant_memory import upsert_memory


def generate_seed_files(seed_dir: Path) -> dict[str, Path]:
    seed_dir.mkdir(parents=True, exist_ok=True)

    # 1. Legal PDF (2 pages)
    legal_pdf = seed_dir / "acme_nda_breach_case.pdf"
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_font("Helvetica", size=10.5)
    pdf.add_page()
    pdf.multi_cell(
        0,
        5,
        "CASE BRIEF: APEX CORP v. MERIDIAN TECH INC. (CASE NO. 2026-CV-412)\n\n"
        "1. Background & Breach:\n"
        "On March 12, 2026, Meridian Tech disclosed proprietary pricing algorithms to a third-party\n"
        "competitor in violation of Section 2.1 (Confidentiality Obligations) of the Mutual NDA\n"
        "dated January 10, 2025.\n\n"
        "2. Key Contractual Clauses:\n"
        "- Section 4.2 (Indemnity Cap): Direct liability is capped at USD 500,000, except in cases\n"
        "  of willful misconduct or gross negligence where liability is uncapped.\n"
        "- Section 7.1 (Remedies): Non-breaching party may seek immediate preliminary injunctive\n"
        "  relief in the Chancery Division without posting bond.\n",
    )
    pdf.add_page()
    pdf.multi_cell(
        0,
        5,
        "3. Damages & Precedent Assessment:\n"
        "- Claimed Direct Damages: USD 420,000 (forensic audit + customer churn remediation).\n"
        "- Precedent (Vanguard Systems v. Orion LLC, 2024): Courts enforce contractual indemnity\n"
        "  caps unless clear documentary evidence proves intentional misappropriation.\n"
        "- Settlement Posture: Meridian offered USD 275,000; Apex counsel recommends countering\n"
        "  at USD 410,000 plus a 24-month non-compete audit covenant.\n",
    )
    pdf.output(str(legal_pdf))

    # 2. Banking DOCX
    banking_docx = seed_dir / "commercial_loan_kyc_policy.docx"
    wdoc = Document()
    wdoc.add_heading("Commercial Lending & KYC/AML Compliance Policy (2026)", level=1)
    wdoc.add_paragraph(
        "All corporate borrowers must complete Tier-1 Beneficial Ownership (UBO >= 25%) verification "
        "and OFAC/sanctions screening before credit committee sign-off."
    )
    wdoc.add_heading("Loan Facility Covenant Matrix", level=2)
    table = wdoc.add_table(rows=3, cols=5)
    headers = ["Facility", "Max LTV", "Min DSCR", "Interest Rate", "Prepayment Fee"]
    rows_data = [
        ["Term Loan A (Secured)", "70%", "1.35x", "7.50% Fixed", "2% within 3 years"],
        ["Revolving Credit Line", "80%", "1.20x", "8.25% Floating", "0% (No penalty)"],
    ]
    for col_idx, h in enumerate(headers):
        table.cell(0, col_idx).text = h
    for r_idx, row_vals in enumerate(rows_data, start=1):
        for c_idx, val in enumerate(row_vals):
            table.cell(r_idx, c_idx).text = val
    wdoc.add_heading("Escalation & Compliance Steps", level=2)
    wdoc.add_paragraph("1. Verify certificate of incorporation and UBO registry filings.")
    wdoc.add_paragraph("2. Confirm DSCR stress test at +200 bps interest rate shock.")
    wdoc.add_paragraph("3. Escalate any PEP or cross-border high-risk jurisdiction match to AML Officer.")
    wdoc.save(banking_docx)

    # 3. Finance XLSX (multi-sheet)
    finance_xlsx = seed_dir / "acme_q4_financials.xlsx"
    wb = Workbook()
    ws_inc = wb.active
    ws_inc.title = "IncomeStatement"
    ws_inc.append(["LineItem", "Q3_2025_USD", "Q4_2025_USD", "YoY_Change"])
    ws_inc.append(["Revenue", 4200000, 4850000, "+15.5%"])
    ws_inc.append(["COGS", 2100000, 2328000, "+10.9%"])
    ws_inc.append(["GrossProfit", 2100000, 2522000, "+20.1%"])
    ws_inc.append(["OperatingExpenses", 1350000, 1450000, "+7.4%"])
    ws_inc.append(["EBITDA", 750000, 1072000, "+42.9%"])
    ws_inc.append(["NetIncome", 490000, 725000, "+48.0%"])

    ws_bal = wb.create_sheet("BalanceSheet")
    ws_bal.append(["Account", "Q3_2025_USD", "Q4_2025_USD"])
    ws_bal.append(["CashAndEquivalents", 1100000, 1520000])
    ws_bal.append(["AccountsReceivable", 980000, 1040000])
    ws_bal.append(["CurrentAssets", 2450000, 2910000])
    ws_bal.append(["CurrentLiabilities", 1320000, 1410000])
    ws_bal.append(["TotalDebt", 2200000, 2050000])
    ws_bal.append(["ShareholdersEquity", 3150000, 3875000])

    ws_rat = wb.create_sheet("KeyRatios")
    ws_rat.append(["Ratio", "Q3_2025", "Q4_2025", "Target"])
    ws_rat.append(["CurrentRatio", "1.86x", "2.06x", ">= 1.50x"])
    ws_rat.append(["DebtToEquity", "0.70x", "0.53x", "<= 1.00x"])
    ws_rat.append(["NetMargin", "11.67%", "14.95%", ">= 12.0%"])
    ws_rat.append(["ROE_Annualized", "15.56%", "18.71%", ">= 15.0%"])
    wb.save(finance_xlsx)

    return {"legal": legal_pdf, "banking": banking_docx, "finance": finance_xlsx}


async def seed_workspace() -> None:
    settings = get_settings()
    await init_db()
    seed_dir = Path("/app/seed") if Path("/app/seed").exists() else Path("../seed")
    files = generate_seed_files(seed_dir)

    qdrant = AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
        check_compatibility=False,
    )
    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    cache = RedisCache(redis)
    session_factory = get_session_factory()
    user_id = settings.default_user_id

    specs = [
        (
            "Project 1 — Legal NDA Dispute",
            "legal",
            "Apex Corp vs. Meridian Tech NDA breach & indemnity analysis",
            "Case Summary & Liability",
            files["legal"],
            "application/pdf",
            ".pdf",
            "Counsel prefers concise executive bullets citing exact NDA section numbers.",
        ),
        (
            "Project 2 — Banking & KYC",
            "banking",
            "Commercial lending covenants, LTV/DSCR rules, and KYC/AML policy",
            "Loan Covenants & KYC",
            files["banking"],
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ".docx",
            "Always verify UBO >= 25% and +200 bps DSCR stress testing before credit sign-off.",
        ),
        (
            "Project 3 — Finance Q4 Analysis",
            "finance",
            "Acme Q4 financial statements, liquidity, leverage, and profitability ratios",
            "Ratio & Cash Flow Review",
            files["finance"],
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ".xlsx",
            "Present financial ratios in comparison tables with Q3 vs Q4 variance.",
        ),
    ]

    try:
        async with session_factory() as db:
            for name, domain, desc, chat_title, src_path, mime, ext, sample_mem in specs:
                existing = (
                    await db.execute(
                        select(Project).where(Project.user_id == user_id, Project.name == name)
                    )
                ).scalar_one_or_none()
                if existing is not None:
                    print(f"Skipping existing project: {name}")
                    continue

                proj = Project(user_id=user_id, name=name, domain=domain, description=desc)
                db.add(proj)
                await db.flush()

                chat = Chat(project_id=proj.id, user_id=user_id, title=chat_title)
                db.add(chat)

                file_id = str(uuid4())
                dest_dir = Path(settings.upload_dir) / user_id / proj.id
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest_path = dest_dir / f"{file_id}_{src_path.name}"
                shutil.copy2(src_path, dest_path)

                ing = IngestedFile(
                    id=file_id,
                    project_id=proj.id,
                    user_id=user_id,
                    file_name=src_path.name,
                    content_type=mime,
                    file_ext=ext,
                    size_bytes=dest_path.stat().st_size,
                    storage_path=str(dest_path),
                    domain=domain,
                    status="queued",
                )
                db.add(ing)
                await db.commit()

                await process_file_ingestion(file_id, qdrant, redis)
                await upsert_memory(
                    qdrant=qdrant,
                    cache=cache,
                    user_id=user_id,
                    project_id=proj.id,
                    memory_type="procedural",
                    content=sample_mem,
                    confidence=0.92,
                    source_chat_id=chat.id,
                )
                print(f"Seeded '{name}' with file '{src_path.name}'")
    finally:
        await qdrant.close()
        await redis.aclose()


if __name__ == "__main__":
    asyncio.run(seed_workspace())
