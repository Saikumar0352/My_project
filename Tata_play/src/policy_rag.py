"""
policy_rag.py -- Part D Task 4: ChromaDB Retrieval-Augmented Policy Assistant.

What this module does:
1. Splits the 5 policy text files into overlapping character chunks using
   chunk_text(text, size, overlap).
2. Embeds all chunks using Chroma's built-in ONNXMiniLM_L6_V2 embedding function
   (which runs all-MiniLM-L6-v2 locally without requiring PyTorch) and stores them
   in an in-memory ChromaDB collection configured with cosine distance.
3. Implements retrieve(query, k=3) returning source, similarity (1 - distance), and text.
4. Evaluates retrieval on the 16 questions in policy_eval.csv against a keyword
   overlap baseline.
5. Implements grounded answer(question) with a similarity rejection threshold and
   compares it against an ungrounded prompt.
6. Repeats the experiment with smaller chunks (size=200, overlap=30) to show why
   over-splitting hurts RAG accuracy, and saves outputs/rag_eval.csv.
"""

import glob
import os
import re
import chromadb
from chromadb.utils import embedding_functions
import pandas as pd

import mock_llm
from src.llm_client import call_llm, get_stats, reset_stats



FALLBACK_ANSWER = "I don't have enough information to answer that."


def chunk_text(text, size=400, overlap=60):
    """
    Split text into overlapping character chunks.

    Rule from specification:
    - Chunks start at 0, (size - overlap), 2*(size - overlap), ...
    - Each chunk is text[start : start + size].
    - A start position is used only while start + overlap < len(text), ensuring
      no trailing chunk consists solely of text already covered by the previous chunk.

    Input:
        text (str): Full document text.
        size (int): Maximum characters per chunk (default 400).
        overlap (int): Overlapping characters between adjacent chunks (default 60).

    Output:
        list[str]: Ordered list of text chunks.
    """
    step = size - overlap
    chunks = []
    start = 0

    while start + overlap < len(text):
        chunks.append(text[start : start + size])
        start += step

    return chunks


class PolicyRAG:
    """
    In-memory ChromaDB vector store and grounded policy Q&A helper.
    """

    def __init__(
        self,
        policies_dir=os.path.join("data", "policies"),
        chunk_size=400,
        overlap=60,
        collection_name="tata_play_policies",
        rejection_threshold=0.32,
    ):
        """
        Load policy files, chunk them, embed them with all-MiniLM-L6-v2 (ONNX),
        and index them inside an in-memory ChromaDB cosine collection.
        """
        self.policies_dir = policies_dir
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.rejection_threshold = rejection_threshold

     
        self.policy_texts = {}
        for path in sorted(glob.glob(os.path.join(policies_dir, "*.txt"))):
            fname = os.path.basename(path)
            with open(path, "r", encoding="utf-8") as f:
                self.policy_texts[fname] = f.read().strip()

     
        self.client = chromadb.Client()
        self.embedding_fn = embedding_functions.ONNXMiniLM_L6_V2()

        try:
            self.client.delete_collection(name=collection_name)
        except Exception:
            pass

     
        self.collection = self.client.create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
.
        ids, docs, metas = [], [], []
        self.chunk_counts_by_file = {}

        for fname, text in self.policy_texts.items():
            chunks = chunk_text(text, size=chunk_size, overlap=overlap)
            self.chunk_counts_by_file[fname] = len(chunks)
            for idx, chunk in enumerate(chunks):
                ids.append(f"{fname}::chunk_{idx}")
                docs.append(chunk)
                metas.append({"source": fname, "chunk": idx})

        self.collection.add(ids=ids, documents=docs, metadatas=metas)
        self.total_chunks = len(docs)

    def retrieve(self, query, k=3):
        """
        Retrieve the top-k most semantically similar policy chunks for a query.

        Input:
            query (str): User question or retention query.
            k (int): Number of top chunks to return (default 3).

        Output:
            list[dict]: Each dict contains 'source', 'similarity' (1 - cosine distance),
                        and 'text'.
        """
        results = self.collection.query(query_texts=[query], n_results=k)
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]

        hits = []
        for doc, meta, dist in zip(docs, metas, distances):
            hits.append(
                {
                    "source": meta["source"],
                    "similarity": float(1.0 - dist),
                    "text": doc,
                }
            )
        return hits

    def answer(self, question, grounded=True):
        """
        Answer a policy question using retrieved chunks (grounded) or without
        grounding instructions/threshold (ungrounded comparison).

        Input:
            question (str): Policy question string.
            grounded (bool): If True, apply rejection threshold and strict context-only prompt.

        Output:
            dict: 'answer', 'sources', 'top1_source', 'top1_similarity', and 'hits'.
        """
        hits = self.retrieve(question, k=3)
        top1 = hits[0]

        if grounded and top1["similarity"] < self.rejection_threshold:
     
            return {
                "answer": FALLBACK_ANSWER,
                "sources": [h["source"] for h in hits],
                "top1_source": top1["source"],
                "top1_similarity": top1["similarity"],
                "hits": hits,
            }

        context_blocks = [f"[{h['source']}]\n{h['text']}" for h in hits]
        user_content = "CONTEXT:\n" + "\n\n".join(context_blocks) + f"\n\nQUESTION:\n{question}"

        if grounded:
            system_content = (
                "POLICY ASSISTANT\n"
                "Answer the user's question using ONLY the context provided below. "
                f"If the context does not answer the question, reply exactly: {FALLBACK_ANSWER}"
            )
        else:
            system_content = "POLICY ASSISTANT. Answer the question."

        reply = call_llm(
            [
                {"role": "system", "content": system_content},
                {"role": "user", "content": user_content},
            ],
            temperature=0.0,
            max_tokens=300,
        )

        return {
            "answer": reply,
            "sources": [h["source"] for h in hits],
            "top1_source": top1["source"],
            "top1_similarity": top1["similarity"],
            "hits": hits,
        }


def keyword_baseline_predict(question, policy_texts):
    """
    Simple keyword-overlap baseline for policy file retrieval.

    Rule:
    Extract lowercase [a-z]+ words minus mock_llm.STOP, count shared unique words
    between question and each policy file, and pick the highest-overlap file
    (breaking ties alphabetically).

    Input:
        question (str): Policy question.
        policy_texts (dict[str, str]): Mapping filename -> policy text.

    Output:
        str: Predicted policy filename.
    """
    q_words = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    best_file = None
    best_overlap = -1

    for fname in sorted(policy_texts.keys()):
        doc_words = set(re.findall(r"[a-z]+", policy_texts[fname].lower())) - mock_llm.STOP
        overlap = len(q_words & doc_words)
        if overlap > best_overlap:
            best_overlap = overlap
            best_file = fname

    return best_file


def run_policy_rag_evaluation(
    raw_dir=os.path.join("data", "raw"),
    policies_dir=os.path.join("data", "policies"),
    outputs_dir="outputs",
):
    """
    Run the complete Part D Task 4 RAG evaluation:
    1. Build 400/60 ChromaDB index and evaluate retrieval vs keyword baseline.
    2. Calibrate rejection threshold from answerable vs unanswerable similarities.
    3. Compare grounded vs ungrounded answers across all 16 questions and save outputs/rag_eval.csv.
    4. Rebuild with 200/30 chunks and report the chunk-size comparison.

    Output:
        dict: Full evaluation metrics for 400/60 and 200/30 experiments.
    """
    os.makedirs(outputs_dir, exist_ok=True)
    eval_df = pd.read_csv(os.path.join(raw_dir, "policy_eval.csv")).fillna("")

   
    rag_400 = PolicyRAG(
        policies_dir=policies_dir,
        chunk_size=400,
        overlap=60,
        collection_name="policies_400_60",
    )

  
    retrieval_rows = []
    kw_top1_hits = 0

    for _, row in eval_df.iterrows():
        q = row["question"]
        exp_file = row["expected_file"]
        hits = rag_400.retrieve(q, k=3)
        top1_src = hits[0]["source"]
        top1_sim = hits[0]["similarity"]
        hit_at_3 = int(exp_file in [h["source"] for h in hits]) if exp_file else 0
        hit_at_1 = int(exp_file == top1_src) if exp_file else 0

        if exp_file:
            kw_pred = keyword_baseline_predict(q, rag_400.policy_texts)
            if kw_pred == exp_file:
                kw_top1_hits += 1

        retrieval_rows.append(
            {
                "question": q,
                "expected_file": exp_file,
                "expected_fact": row["expected_fact"],
                "top1_source": top1_src,
                "top1_similarity": top1_sim,
                "hit_at_3": hit_at_3,
                "hit_at_1": hit_at_1,
            }
        )

    ret_df = pd.DataFrame(retrieval_rows)
    ans_mask = ret_df["expected_file"] != ""
    unans_sims = ret_df.loc[~ans_mask, "top1_similarity"].tolist()
    ans_sims = ret_df.loc[ans_mask, "top1_similarity"].tolist()

  
    min_ans_sim = float(min(ans_sims))
    max_unans_sim = float(max(unans_sims))
    calibrated_threshold = round((min_ans_sim + max_unans_sim) / 2.0, 3)
    rag_400.rejection_threshold = calibrated_threshold


    mock_llm.reset()
    reset_stats()
    grounded_answers = []
    grounded_fact_hits = 0
    unanswerable_fallbacks = 0

    for _, row in eval_df.iterrows():
        ans_res = rag_400.answer(row["question"], grounded=True)
        ans_text = ans_res["answer"]
        grounded_answers.append(ans_text)

        if row["expected_file"]:
            if row["expected_fact"].lower() in ans_text.lower():
                grounded_fact_hits += 1
        else:
            if ans_text == FALLBACK_ANSWER:
                unanswerable_fallbacks += 1

    mock_llm.reset()
    reset_stats()
    ungrounded_answers = []
    for _, row in eval_df.iterrows():
        ans_res = rag_400.answer(row["question"], grounded=False)
        ungrounded_answers.append(ans_res["answer"])

    
    rag_eval_out = pd.DataFrame(
        {
            "question": ret_df["question"],
            "expected_file": ret_df["expected_file"],
            "top1_source": ret_df["top1_source"],
            "top1_similarity": ret_df["top1_similarity"].round(4),
            "hit_at_3": ret_df["hit_at_3"],
            "grounded_answer": grounded_answers,
            "ungrounded_answer": ungrounded_answers,
        }
    )
    out_path = os.path.join(outputs_dir, "rag_eval.csv")
    rag_eval_out.to_csv(out_path, index=False)

 
    rag_200 = PolicyRAG(
        policies_dir=policies_dir,
        chunk_size=200,
        overlap=30,
        collection_name="policies_200_30",
        rejection_threshold=calibrated_threshold,
    )
    mock_llm.reset()
    reset_stats()
    top3_fact_hits_200 = 0
    grounded_fact_hits_200 = 0

    for _, row in eval_df[eval_df["expected_file"] != ""].iterrows():
        ans_res = rag_200.answer(row["question"], grounded=True)
        combined_top3 = " ".join(h["text"] for h in ans_res["hits"])
        if row["expected_fact"].lower() in combined_top3.lower():
            top3_fact_hits_200 += 1
        if row["expected_fact"].lower() in ans_res["answer"].lower():
            grounded_fact_hits_200 += 1

   
    top3_fact_hits_400 = 0
    for _, row in eval_df[eval_df["expected_file"] != ""].iterrows():
        hits_400 = rag_400.retrieve(row["question"], k=3)
        combined_top3 = " ".join(h["text"] for h in hits_400)
        if row["expected_fact"].lower() in combined_top3.lower():
            top3_fact_hits_400 += 1

    return {
        "rag_400_instance": rag_400,
        "chunk_counts_400": rag_400.chunk_counts_by_file,
        "total_chunks_400": rag_400.total_chunks,
        "top3_file_hits_12": int(ret_df.loc[ans_mask, "hit_at_3"].sum()),
        "top1_file_hits_12": int(ret_df.loc[ans_mask, "hit_at_1"].sum()),
        "answerable_sim_min": round(min_ans_sim, 3),
        "answerable_sim_max": round(max(ans_sims), 3),
        "answerable_sim_mean": round(float(sum(ans_sims) / len(ans_sims)), 3),
        "unanswerable_sims": [round(s, 3) for s in unans_sims],
        "keyword_baseline_top1_12": kw_top1_hits,
        "calibrated_threshold": calibrated_threshold,
        "threshold_margin": round(min_ans_sim - max_unans_sim, 3),
        "grounded_fact_hits_12": grounded_fact_hits,
        "unanswerable_fallbacks_4": unanswerable_fallbacks,
        "top3_fact_hits_400_12": top3_fact_hits_400,
        "unique_ungrounded_answers": list(dict.fromkeys(ungrounded_answers)),
        "chunk_200_comparison": {
            "total_chunks_200": rag_200.total_chunks,
            "top3_fact_hits_12": top3_fact_hits_200,
            "grounded_fact_hits_12": grounded_fact_hits_200,
        },
        "eval_table": rag_eval_out,
        "out_path": out_path,
    }
