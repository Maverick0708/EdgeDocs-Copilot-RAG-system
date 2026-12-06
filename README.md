# EdgeDocs Copilot

If you've trained a model in PyTorch and want to run it with ONNX Runtime, the export instructions and the Python code for loading the model live on different sites. EdgeDocs Copilot is a Jupyter notebook that searches the PyTorch, ONNX, ONNX Runtime, OpenCV and OpenVINO docs in one place, then asks a local language model to answer with citations. You can expand every source and read exactly what the model was given.

It's still an experiment. In the latest Colab run, 6 of the 8 answerable test questions got a checked answer, none of those six was wrong, and both questions the docs can't answer were declined. The answers are short, though, and two questions still fell back to source excerpts. The notebook in this repo is the one from that run, with all its outputs saved, so you can read the results without running anything.

[Open the notebook](./EdgeDocsCopilotRAG.ipynb) | [Run in Google Colab](https://colab.research.google.com/github/Maverick0708/EdgeDocs-Copilot-RAG-system/blob/main/EdgeDocsCopilotRAG.ipynb)


## A citation worth opening

One of the test questions is "Do I have to specify execution providers when creating an ONNX Runtime session?" In the first run, the notebook answered yes and quoted the ONNX Runtime Python API page: "Since ONNX Runtime 1.10, you must explicitly specify the execution provider for your target." The quote is real, but the next sentence says that running on CPU is the only time you can leave the provider unspecified. The answer passed because the exception check only looked inside the quote.

In the second run, the model got it wrong in a new way and claimed you *can* create a session without specifying providers. That was rejected only because the model had wrapped its quote in extra quote marks. The checks confirmed that a quote existed, not that it supported the claim.

In the third run, with a 7B model, a support check and an exception check that reads the sentences around a quote, the first draft again said "you must" without the exception. It was rejected because its own quote states the exception, and the retry kept the CPU sentence and passed. The same question in the "ask your own question" cell, with reranking and question splitting on, fell back to excerpts in that run, so the result isn't stable yet.

## How it works

Before you ask anything, the notebook builds a local Qdrant index from web pages or local PDF, HTML, Markdown and text files. Cleaning strips navigation, Doxygen markup, Markdown link syntax and the reference lists of PDF papers. Chunk sizes are counted with the embedding model's own tokenizer, so no chunk is longer than what the embedder reads. The semantic splitter keeps a code block or table with the sentence that introduces it, and keeps a sentence like "Running on CPU is the only time..." with the rule it qualifies.

There are two ways to split documents, and the notebook builds both so you can compare them. Parent-child chunking searches short passages and hands the model the whole section around a match. Semantic chunking cuts where the meaning shifts between neighbouring sentences. Re-indexing is incremental: unchanged chunks keep their IDs and aren't embedded again.

Keyword search (BM25) matches a name like `torch.onnx.export` exactly, but someone asking "How do I export my model?" might never type it. That's what dense search with `BAAI/bge-small-en-v1.5` is for. You can run either one alone, combine them with reciprocal rank fusion, rerank the candidates with a MiniLM cross-encoder, or let the LLM split a question into sub-questions. The default is dense search over semantic chunks, with reranking and question splitting off.

Before the model sees anything, a gate checks two things. First, the cosine similarity between the question and the best passage has to clear a threshold. The threshold is calibrated on the indexed corpus with off-topic questions ("What is a good recipe for banana bread?"), because bge-small gives even unrelated text a fairly high score. Second, code names, dotted API names, acronyms and precisions like INT4 in the question have to appear in the sources. A capitalised name such as "Qualcomm" only blocks the answer if nothing in the corpus mentions it.

Then the model (Qwen 2.5 7B through Ollama on a GPU, 3B on CPU) returns a list of claims, each with a source ID and an exact quote. A claim is kept only if:
- the quote is in that source (formatting differences are ignored, and near-exact quotes are replaced with the exact source text),
- numbers and API names in the claim also appear in the quote,
- an exception stated next to the quote is kept in the claim, and
- an entailment model (`cross-encoder/nli-deberta-v3-small`) agrees that the quote supports the claim.

A rejected draft gets up to two repair attempts, where the model sees its draft, the problems and the closest real passages. Claims that pass are kept even if others fail. If none pass, you get labelled source excerpts instead of a made-up answer.

## Results

There have been three Colab runs so far, each on a different version of the notebook. The notebook in this repo is the run 3 version.

| | Run 1: original, 3B on CPU | Run 2: 3B on a T4 | Run 3: 7B on a T4 |
| --- | --- | --- | --- |
| Documents indexed | 8 of 9 (OpenCV tutorial returned 403) | 8 of 9 (ONNX Runtime `Versioning.md` returned 404) | 9 of 9 (two from fallback copies) |
| Checked answers | 2 | 4 (one partial) | 6 |
| Excerpt fallbacks | 5 | 4 | 2 |
| Unanswerable questions declined | 2 of 2 | 2 of 2 | 2 of 2 |
| Answerable questions wrongly declined | 1 (its document was missing) | 0 | 0 |
| Dense Recall@5 | 0.66 | 0.50 | 0.56 |
| Median time per generated answer | 1 to 10 min | 2.8 s | 4.2 s |
| Index build (parent-child / semantic) | 117 s / 474 s | 15 s / 18 s | 18 s / 19 s |

Recall@5 is the share of a question's evidence labels found in the five passages the model gets, averaged over the 8 answerable questions. With so few questions, one passage moving a few places shifts it by 12.5 points, and the labels and corpus changed between runs, so the three numbers aren't strictly comparable. In run 3, reranking left Recall@5 unchanged but moved the first relevant passage up (MRR from 0.54 to 0.65). In run 1, the gate's fixed term list still contained words from the two unanswerable test questions, so that run's 2 of 2 doesn't say much.

### Run 3

Every kept claim scored above 0.94 on the support check, and the check rejected nothing, including a claim whose quote was a block of code. The opset question was answered correctly ("opset version 7 and higher") from ONNX Runtime's compatibility page. The provider question is described above.

The two fallbacks:
- Validating an exported model. The model's claim was right ("Use `torch.onnx.export()` with `verify=True` to validate the exported model"), but it was rejected three times because `torch.onnx.export` wasn't in the quote, which only described the `verify` parameter. The error didn't say which name was missing, so the model sent the same draft each time.
- The compound export-and-deploy question. While copying a code block with long runs of alignment spaces, the model got stuck writing tab escapes (`\t\t\t...`) until the output limit, on all three attempts (94 s). The same question had worked earlier in the run through `ask()`, so the 7B model isn't stable on this prompt.

Weak spots in the accepted answers:
- Every answer had exactly one claim, which is thin for a question that asks for steps and compatibility issues.
- The OpenCV answer restated the tutorial's goals instead of the steps, and its "not covered" note said the sources had no steps or code, although one of them had the whole pipeline. Nothing checks the model's list of what's missing.
- The session answer cited `rt.InferenceSession`, an alias from a TensorFlow example, instead of `onnxruntime.InferenceSession`.

### Earlier runs

In run 2, four answers fell back. Two of them were wrong answers that the checks blocked only by accident: the provider claim above, and an opset answer that misread ONNX's own release table. One accepted claim said much more than its quote. In run 1, the reranker covered less labelled evidence in the top five than plain dense search (0.47 vs 0.66) and took about 6 seconds per query on CPU. On a T4 it takes 80 to 100 ms.

## Next steps

- Name the missing API name or number in the error message, so a repair knows what to fix.
- Stop retrying when the model sends the same draft again.
- Collapse alignment spaces inside code lines before the model sees them.
- Ask for one claim per step or condition in the question, so answers aren't limited to one claim.

## Known limitations

- Answers are short, and completeness isn't measured. Nothing checks whether a claim answers the question, or whether the model's "not covered" list is true.
- The 7B model's output varies between identical runs of the same question.
- The similarity gate alone doesn't catch near-domain gaps. Both unanswerable questions scored above the calibrated threshold and were caught by the term rules.
- The evaluation set is small. Eight answerable questions are too few to separate methods reliably, and the labels are strict: a good passage from a different page scores zero.
- Sources are live pages that can change or disappear between runs (ONNX Runtime's `Versioning.md` did), and dependencies aren't pinned.
- There's no human-rated accuracy score yet. The scores come from retrieval labels and automatic answer checks.
- Only the end-to-end evaluation saves answer traces. For a question asked with `ask()`, the attempts are in `resp.attempts`.

## Try it in Colab

Open the notebook in Google Colab on a GPU runtime and run the cells in order through the definition of `ask`. The default setup installs Ollama, starts it and downloads Qwen 2.5 7B (a few minutes on the first run), so you don't need an API key. Without a GPU the notebook switches to the 3B model, which is much slower and less reliable. If you only want to explore retrieval, uncomment `cfg.llm_provider = "none"` in the LLM choice & keys cell before running the next cell. Once the documents are indexed, try this in a new cell and expand the sources under the answer:

```python
ask("Do I have to specify execution providers when creating an ONNX Runtime session?")
```

The "ask your own question" form has reranking and question splitting switched on. The evaluation cells write per-question scores, full answer traces (including why rejected drafts failed and each claim's support score) and a blank human-review sheet to `/content/edgedocs/results`. Colab deletes them when the session ends, so download anything you want to keep.

## AI assistance

I designed the architecture and logical flow of the pipeline. Debugging the implementation was AI-assisted, and so was writing up this README from my run results.
