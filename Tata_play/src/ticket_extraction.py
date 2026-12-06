"""
ticket_extraction.py -- Part D Task 3: Pydantic-Validated Extraction with Retry.

What this module does:
1. Defines the Pydantic v2 TicketRecord schema (subscriber_id, category, urgency, wants_refund).
2. Demonstrates Pydantic validation on 3 hand-made inputs (string coercion,
   out-of-range integer error, invalid Literal error).
3. Uses LangChain's PydanticOutputParser and ChatPromptTemplate.partial() to extract
   structured JSON from all 150 tickets in tickets.csv.
4. On OutputParserException, retries up to 2 times by appending the invalid assistant
   reply plus a user message starting with 'VALIDATION ERROR:'.
5. Logs persistently failing tickets (the 4 unreadable '...') as status='manual_review'
   without crashing, and saves outputs/ticket_extractions.jsonl.
"""

import json
import os
from typing import Literal, Optional
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

import mock_llm
from src.llm_client import call_llm, get_stats, reset_stats


class TicketRecord(BaseModel):
    """
    Validated structured schema extracted from a free-text support ticket.

    Fields:
        subscriber_id: Optional subscriber identifier (e.g., 'TP00123') or None.
        category: One of the five allowed support ticket categories.
        urgency: Priority score constrained strictly between 1 and 5 inclusive.
        wants_refund: True if the subscriber requests a refund or mentions extra charges.
    """

    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def demonstrate_pydantic_validation():
    """
    Demonstrate Pydantic v2 type coercion and field-level ValidationError reporting
    on three hand-made inputs.

    Output:
        dict: Results of the 3 validation examples (coercion, urgency=9, category='refund').
    """

    coerced = TicketRecord(
        subscriber_id="TP00001",
        category="billing",
        urgency="3",
        wants_refund=True,
    )

  
    urgency_err_info = None
    try:
        TicketRecord(subscriber_id=None, category="billing", urgency=9, wants_refund=False)
    except ValidationError as exc:
        err = exc.errors()[0]
        urgency_err_info = {
            "field": err["loc"],
            "error_type": err["type"],
            "msg": err["msg"],
        }


    category_err_info = None
    try:
        TicketRecord(subscriber_id=None, category="refund", urgency=3, wants_refund=True)
    except ValidationError as exc:
        err = exc.errors()[0]
        category_err_info = {
            "field": err["loc"],
            "error_type": err["type"],
            "msg": err["msg"],
        }

    return {
        "coerced_urgency_value": coerced.urgency,
        "coerced_urgency_type": type(coerced.urgency).__name__,
        "urgency_9_error": urgency_err_info,
        "category_refund_error": category_err_info,
    }


def extract_single_ticket(ticket_text, base_prompt, parser, max_retries=2):
    """
    Extract and validate a TicketRecord from one ticket, retrying up to 2 times
    with validation error feedback if JSON parsing or Pydantic checks fail.

    Input:
        ticket_text (str): Raw ticket text from tickets.csv.
        base_prompt (ChatPromptTemplate): System + human prompt with format_instructions.
        parser (PydanticOutputParser): LangChain parser wrapping TicketRecord.
        max_retries (int): Maximum corrective retries after first failure (default 2).

    Output:
        dict: Extraction outcome including status ('valid' or 'manual_review'),
              attempts taken, first_attempt_failure_kind (if any), and record.
    """

    lc_msgs = base_prompt.format_prompt(ticket_text=ticket_text).to_messages()
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    messages = [{"role": role_map[m.type], "content": m.content} for m in lc_msgs]

    first_failure_kind = None

    for attempt in range(1, max_retries + 2): 
        raw_reply = call_llm(messages, temperature=0.0, max_tokens=300)

        try:
            
            parsed_record = parser.parse(raw_reply)
            return {
                "status": "valid",
                "attempts": attempt,
                "first_failure_kind": first_failure_kind,
                "record": parsed_record,
            }
        except OutputParserException as exc:
            error_msg = str(exc)

           
            if attempt == 1:
                try:
                    bad_obj = json.loads(raw_reply)
                    if isinstance(bad_obj, dict) and bad_obj.get("urgency", 0) not in (1, 2, 3, 4, 5):
                        first_failure_kind = "schema_urgency_out_of_range"
                    else:
                        first_failure_kind = "schema_invalid_category"
                except json.JSONDecodeError:
                    if ticket_text.strip() in ("", "..."):
                        first_failure_kind = "unreadable_ticket"
                    else:
                        first_failure_kind = "invalid_json_chatty_prose"

            
            if attempt <= max_retries:
                messages.append({"role": "assistant", "content": raw_reply})
                messages.append({"role": "user", "content": f"VALIDATION ERROR: {error_msg}"})
            else:
                
                return {
                    "status": "manual_review",
                    "attempts": attempt,
                    "first_failure_kind": first_failure_kind,
                    "record": None,
                }


def run_ticket_extraction(
    raw_dir=os.path.join("data", "raw"),
    outputs_dir="outputs",
):
    """
    Run validated structured extraction over all 150 tickets in tickets.csv
    and write outputs/ticket_extractions.jsonl.

    Input:
        raw_dir (str): Directory containing tickets.csv.
        outputs_dir (str): Directory for outputs/ticket_extractions.jsonl.

    Output:
        dict: Validation demo output, extraction summary statistics, and output path.
    """
    os.makedirs(outputs_dir, exist_ok=True)

    validation_demo = demonstrate_pydantic_validation()

  
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "TICKET EXTRACTOR\n"
                "Extract structured fields from the customer support ticket.\n"
                "{format_instructions}",
            ),
           
            ("human", "{ticket_text}"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    
    tickets_df = pd.read_csv(os.path.join(raw_dir, "tickets.csv"))
    mock_llm.reset()
    reset_stats()

    out_path = os.path.join(outputs_dir, "ticket_extractions.jsonl")
    records_summary = []

    with open(out_path, "w", encoding="utf-8") as f:
        for _, row in tickets_df.iterrows():
            tid = row["ticket_id"]
            text = row["text"]
            res = extract_single_ticket(text, prompt, parser, max_retries=2)

           
            record_payload = json.loads(res["record"].model_dump_json()) if res["record"] else None
            line_obj = {
                "ticket_id": tid,
                "status": res["status"],
                "attempts": res["attempts"],
                "record": record_payload,
            }
            f.write(json.dumps(line_obj) + "\n")

            records_summary.append(
                {
                    "ticket_id": tid,
                    "status": res["status"],
                    "attempts": res["attempts"],
                    "first_failure_kind": res["first_failure_kind"],
                    "wants_refund": record_payload["wants_refund"] if record_payload else None,
                    "subscriber_id": record_payload["subscriber_id"] if record_payload else None,
                }
            )

    summary_df = pd.DataFrame(records_summary)
    stats = get_stats()

    valid_first = int(((summary_df["status"] == "valid") & (summary_df["attempts"] == 1)).sum())
    valid_after_retry = int(((summary_df["status"] == "valid") & (summary_df["attempts"] > 1)).sum())
    manual_review = int((summary_df["status"] == "manual_review").sum())

    first_failures = summary_df["first_failure_kind"].value_counts().to_dict()
    valid_rows = summary_df[summary_df["status"] == "valid"]

    return {
        "validation_demo": validation_demo,
        "total_tickets": int(len(summary_df)),
        "valid_first_attempt": valid_first,
        "valid_after_retry": valid_after_retry,
        "manual_review": manual_review,
        "first_attempt_failures_total": int(summary_df["first_failure_kind"].notna().sum()),
        "first_attempt_failure_kinds": first_failures,
        "rate_limits_recovered": stats["rate_limits_recovered"],
        "total_http_calls": stats["total_http_calls"],
        "wants_refund_true_count": int((valid_rows["wants_refund"] == True).sum()),
        "null_subscriber_id_count": int(valid_rows["subscriber_id"].isna().sum()),
        "out_path": out_path,
    }
