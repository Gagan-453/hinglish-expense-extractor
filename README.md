# Hinglish expense extractor

Log expenses in casual Hinglish ("kal 250 ka petrol, aur 80 chai pe") and get
structured records. A small open model fine-tuned by us extracts spans;
deterministic code resolves amounts, dates and splits.

- Plan and status: [PLAN.md](PLAN.md)
- Concepts, glossary and architecture: [docs/concepts.md](docs/concepts.md)
- Labelling rules: [docs/annotation_guidelines.md](docs/annotation_guidelines.md)

```bash
uv sync
uv run pytest
```
