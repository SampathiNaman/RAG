# Advanced Semantic Search & RAG Pipeline

An end-to-end Retrieval-Augmented Generation (RAG) system built to verify scientific claims against a document corpus. The pipeline progresses from **bi-encoder dense retrieval** (using FAISS) to **cross-encoder reranking**, includes **contrastive fine-tuning** for domain adaptation, and concludes with text generation via a localized LLM.

## 🚀 Features

*   **Two-Stage Retrieval:** 
    *   *Stage 1:* Rapid candidate retrieval via a Bi-Encoder (`multi-qa-MiniLM-L6-cos-v1`) paired with an optimized inner-product **FAISS** index.
    *   *Stage 2:* High-precision reranking utilizing a Cross-Encoder (`ms-marco-MiniLM-L-6-v2`).
*   **Domain Adaptation:** Contrastive fine-tuning of the Bi-Encoder using `MultipleNegativesRankingLoss` on local training pairs.
*   **Ablation Evaluation:** Automated reporting comparing **Bi-encoder Only** vs. **Bi-encoder + Cross-encoder** using **Recall@K** and **MRR** (Mean Reciprocal Rank).
*   **Gemma-Powered RAG:** End-to-end factual answer generation conditioned strictly on retrieved evidence contexts using `google/gemma-1b-it`.

---

## 📁 Repository Structure

```text
├── data/
│   ├── cross_validation/
│   ├── claims_dev.jsonl
│   ├── claims_test.jsonl
│   ├── claims_train.jsonl
│   └── corpus.jsonl
├── src/
│   └── semantic_retrieval.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt

```

---

## 🛠️ Installation & Setup

1. **Clone the Repository**
```bash
git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)
cd your-repo-name

```


2. **Install Dependencies**
Ensure you have Python 3.8+ and PyTorch installed.
```bash
pip install sentence-transformers faiss-cpu transformers torch tqdm

```


3. **Data Schemas**
Place your dataset files inside the `data/` directory matching these explicit JSONL formats:
* **`corpus.jsonl`** *(Note: abstracts must be an array of string fragments)*:
```json
{"doc_id": "doc_001", "title": "Deep Learning", "abstract": ["Sentence one.", "Sentence two."]}

```


* **`claims_train.jsonl` / `claims_dev.jsonl**`:
```json
{"claim": "The claim text to verify.", "cited_doc_ids": ["doc_001"]}

```





> ⚠️ **Hardware Note:** Running the embedding models, fine-tuning phase, and the `gemma-1b-it` generation pipeline requires significant compute. A CUDA-capable GPU (such as an NVIDIA T4 or better) is highly recommended.

---

## 💻 Usage

To execute the baseline retrieval, run the ablation study, fine-tune the dense retriever, and generate RAG answers, execute the source script:

```bash
python src/semantic_retrieval.py

```

### Pipeline Execution Flow:

1. **Index Generation:** Embeds the corpus, normalizes vectors ($L_2$), builds an Inner Product FAISS index, and caches it to `faiss_index.bin`.
2. **Ablation Assessment:** Prints comparative matrix benchmarks showcasing the performance lift provided by the Cross-Encoder stage.
3. **Contrastive Tuning:** Fine-tunes the baseline dense retriever using `MultipleNegativesRankingLoss` over 1 epoch and saves it to `fine_tuned_bi_encoder/`.
4. **RAG Generation:** Builds the final generation prompt restricting the LLM context window to the top $K$ retrieved document fragments.

---

## 📊 Sample Metrics Evaluation

The pipeline outputs evaluation structures following this layout:

| Metric | Bi-encoder Only | + Cross-encoder | Improvement |
| --- | --- | --- | --- |
| **Recall@1** | 0.XXXX | 0.XXXX | +X.XX% |
| **Recall@5** | 0.XXXX | 0.XXXX | +X.XX% |
| **Recall@10** | 0.XXXX | 0.XXXX | +X.XX% |
| **MRR** | 0.XXXX | 0.XXXX | +X.XX% |

---

## 📄 License

This project is licensed under the MIT License.
