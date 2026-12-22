| Setup | Dev R@5 | Test R@5 | flask test | gin test | hono test | Test R@10 | Test file R@5 | Test MRR | ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25, line windows (baseline) | 0.28 | 0.56 | 0.79 | 0.46 | 0.42 | 0.67 | 0.78 | 0.26 | 1 |
| BM25, code-aware chunks | 0.14 | 0.57 | 0.79 | 0.46 | 0.46 | 0.75 | 0.78 | 0.37 | 1 |
| Vector, static model | 0.06 | 0.28 | 0.54 | 0.21 | 0.08 | 0.40 | 0.56 | 0.17 | 0 |
| BM25 + structure, line windows | 0.36 | 0.74 | 0.83 | 0.62 | 0.75 | 0.89 | 0.89 | 0.50 | 2 |
| BM25 + structure | 0.28 | 0.78 | 1.00 | 0.71 | 0.62 | 0.89 | 0.86 | 0.59 | 1 |
| Hybrid + structure, static model | 0.42 | 0.67 | 0.92 | 0.71 | 0.38 | 0.78 | 0.86 | 0.54 | 2 |
| Vector, bge-small | 0.14 | 0.58 | 0.92 | 0.42 | 0.42 | 0.74 | 0.78 | 0.37 | 11 |
| Hybrid (RRF), bge-small | 0.22 | 0.62 | 0.92 | 0.62 | 0.33 | 0.86 | 0.78 | 0.44 | 16 |
| Hybrid + structure, bge-small, line windows | 0.50 | 0.89 | 1.00 | 1.00 | 0.67 | 0.97 | 0.97 | 0.61 | 11 |
| **Hybrid + structure, bge-small (default)** | 0.53 | 0.83 | 1.00 | 0.92 | 0.58 | 0.89 | 0.89 | 0.66 | 15 |
| Hybrid + structure + re-rank, bge-small | 0.36 | 0.61 | 0.75 | 0.58 | 0.50 | 0.81 | 0.75 | 0.41 | 479 |
