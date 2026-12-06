"""
ticket_classification.py -- Part D Task 2: Prompt Design & Few-Shot Classification.

What this module does:
1. Loads tickets.csv (dropping the 4 unreadable '...' rows -> 146 tickets)
   and few_shot_examples.csv (13 labeled examples).
2. Builds LangChain chains using ChatPromptTemplate.from_messages, a custom
   plain-Python callable wrapping call_llm, and StrOutputParser using the '|' pipe.
3. Evaluates three prompts on all 146 readable tickets:
   - Weak prompt
   - Strong zero-shot prompt
   - Few-shot prompt (strong prompt + 13 formatted Ticket/Label examples)
4. Tracks valid label counts, accuracy, recovered 429 rate limits, and inspects
   the 4 tickets still misclassified by the few-shot prompt.
5. Saves outputs/ticket_classification.csv.
"""

import os
import pandas as pd
from langchain_core.messages import SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import mock_llm
from src.llm_client import call_llm, get_stats, reset_stats



VALID_LABELS = ["billing", "signal", "plan_change", "cancellation"]


ROLE_MAP = {
    "system": "system",
    "human": "user",
    "ai": "assistant",
}


def langchain_llm_adapter(prompt_value):
    """
    Plain Python function used inside a LangChain LCEL pipe (prompt | fn | parser).

    Why we write this adapter:
    LangChain ChatPromptTemplate outputs a ChatPromptValue object. Calling
    .to_messages() extracts the message objects (each having .type and .content),
    which we convert into standard role/content dictionaries for call_llm().

    Input:
        prompt_value (ChatPromptValue): Formatted messages produced by ChatPromptTemplate.

    Output:
        str: Raw text response returned by call_llm().
    """
    lc_messages = prompt_value.to_messages()
    api_messages = [
        {"role": ROLE_MAP[msg.type], "content": msg.content}
        for msg in lc_messages
    ]
    return call_llm(api_messages, temperature=0.0, max_tokens=300)


def build_classification_prompts(examples_df):
    """
    Build the three system prompts required for Part D Task 2.

    Input:
        examples_df (pd.DataFrame): 13 rows with columns 'text' and 'label'.

    Output:
        dict[str, str]: Weak, zero_shot, and few_shot system prompt strings.
    """
 
    weak_prompt = "TICKET CLASSIFIER. Classify the ticket."


    zero_shot_prompt = (
        "TICKET CLASSIFIER\n"
        "Role: You are an expert Tata Play customer support triage assistant.\n"
        "Task: Classify the customer's support ticket into its single primary intent.\n"
        "Allowed labels: billing, signal, plan_change, cancellation.\n"
        "Rules:\n"
        "- Respond with only the label (one of the four allowed labels above).\n"
        "- Do not create new labels, explain your reasoning, or add punctuation."
    )

 
    example_lines = [
        f"Ticket: {row['text']}\nLabel: {row['label']}"
        for _, row in examples_df.iterrows()
    ]
    few_shot_prompt = (
        zero_shot_prompt
        + "\n\nExamples:\n"
        + "\n\n".join(example_lines)
    )

    return {
        "weak": weak_prompt,
        "zero_shot": zero_shot_prompt,
        "few_shot": few_shot_prompt,
    }


def run_prompt_over_tickets(system_prompt, tickets_df):
    """
    Run one classification prompt across all readable tickets using a LangChain pipe.

    Input:
        system_prompt (str): System prompt text for the classifier.
        tickets_df (pd.DataFrame): Readable tickets DataFrame (146 rows).

    Output:
        dict: Predictions list, valid label count, exact accuracy, and rate limits recovered.
    """
  
    mock_llm.reset()
    reset_stats()

  
    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessage(content=system_prompt),
            ("human", "{ticket_text}"),
        ]
    )
    chain = prompt | langchain_llm_adapter | StrOutputParser()

    predictions = []
    for text in tickets_df["text"]:
        pred = chain.invoke({"ticket_text": text}).strip()
        predictions.append(pred)

    pred_series = pd.Series(predictions)
    valid_count = int(pred_series.isin(VALID_LABELS).sum())
    correct_count = int((pred_series.values == tickets_df["true_category"].values).sum())
    accuracy = float(correct_count / len(tickets_df))
    stats = get_stats()

    return {
        "predictions": predictions,
        "total": int(len(tickets_df)),
        "valid_count": valid_count,
        "correct_count": correct_count,
        "accuracy_pct": round(accuracy * 100, 2),
        "rate_limits_recovered": stats["rate_limits_recovered"],
        "total_http_calls": stats["total_http_calls"],
    }


def run_ticket_classification(
    raw_dir=os.path.join("data", "raw"),
    outputs_dir="outputs",
):
    """
    Evaluate weak, zero-shot, and few-shot classification prompts on 146 readable tickets
    and write outputs/ticket_classification.csv.

    Input:
        raw_dir (str): Directory containing tickets.csv and few_shot_examples.csv.
        outputs_dir (str): Directory for outputs/ticket_classification.csv.

    Output:
        dict: Metrics for all 3 prompts, the misclassified few-shot rows, and CSV path.
    """
    os.makedirs(outputs_dir, exist_ok=True)

    tickets_all = pd.read_csv(os.path.join(raw_dir, "tickets.csv"))
    examples_df = pd.read_csv(os.path.join(raw_dir, "few_shot_examples.csv"))

    readable_tickets = tickets_all[tickets_all["text"].str.strip() != "..."].reset_index(drop=True)

    prompts = build_classification_prompts(examples_df)

    weak_res = run_prompt_over_tickets(prompts["weak"], readable_tickets)
    zero_res = run_prompt_over_tickets(prompts["zero_shot"], readable_tickets)
    few_res = run_prompt_over_tickets(prompts["few_shot"], readable_tickets)

 
    out_df = pd.DataFrame(
        {
            "ticket_id": readable_tickets["ticket_id"],
            "true_category": readable_tickets["true_category"],
            "zero_shot": zero_res["predictions"],
            "few_shot": few_res["predictions"],
        }
    )
    out_path = os.path.join(outputs_dir, "ticket_classification.csv")
    out_df.to_csv(out_path, index=False)

  
    misclassified = readable_tickets.loc[
        out_df["few_shot"] != out_df["true_category"],
        ["ticket_id", "true_category", "text"],
    ].copy()
    misclassified["zero_shot"] = out_df.loc[misclassified.index, "zero_shot"].values
    misclassified["few_shot"] = out_df.loc[misclassified.index, "few_shot"].values

    return {
        "readable_count": int(len(readable_tickets)),
        "weak": {k: v for k, v in weak_res.items() if k != "predictions"},
        "zero_shot": {k: v for k, v in zero_res.items() if k != "predictions"},
        "few_shot": {k: v for k, v in few_res.items() if k != "predictions"},
        "misclassified_few_shot": misclassified.reset_index(drop=True),
        "out_path": out_path,
    }
