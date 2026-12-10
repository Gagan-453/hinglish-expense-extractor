# Leaderboard

Latest run per extractor and dataset. Brackets: bootstrap 95% CI.

## data/synthetic/template_v0_seed1.jsonl

| extractor | n | exact_match | record_f1 | e2e_exact | is_expense_acc | field_amount | field_item | field_category | field_date | valid_rate | hallucinated_span_rate | latency_p50_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rules | 2000 | 0.943 [0.93–0.95] | 0.952 [0.94–0.96] | 0.974 [0.97–0.98] | 0.999 [1.00–1.00] | 0.992 | 0.972 | 0.986 | 0.977 | 1.000 | 0.000 | 0.043 |

## data/synthetic/template_v0_seed2.jsonl

| extractor | n | exact_match | record_f1 | e2e_exact | is_expense_acc | field_amount | field_item | field_category | field_date | valid_rate | hallucinated_span_rate | latency_p50_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 500 | 1.000 [1.00–1.00] | 1.000 [1.00–1.00] | 1.000 [1.00–1.00] | 1.000 [1.00–1.00] | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.001 |
| rules | 500 | 0.978 [0.96–0.99] | 0.981 [0.97–0.99] | 0.990 [0.98–1.00] | 0.998 [0.99–1.00] | 0.998 | 0.991 | 0.995 | 0.992 | 1.000 | 0.000 | 0.042 |
| nothing | 500 | 0.166 [0.13–0.20] | 0.000 [0.00–0.00] | 0.166 [0.13–0.20] | 0.166 [0.13–0.20] | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.001 |
