# Evaluation Report

## Metric Summary

The RAG pipeline was evaluated using the RAGAS framework across 20 test questions against ground-truth labels. The summary of the performance metrics is as follows:

- **Faithfulness**: 0.65 
- **Answer Relevancy**: 0.44
- **Context Precision**: 0.67
- **Context Recall**: 0.79

*Analysis*: Context recall is strong (0.79), demonstrating that the hybrid retrieval pipeline (Semantic + BM25 + Intent Boosting) effectively fetches the relevant 10-K chunks. Answer relevancy (0.44) and faithfulness (0.65) indicate that the generative generation chain could benefit from prompt engineering or more strict context-grounding instructions to reduce hallucination and directly address the user's intent.

## Test Questions

The evaluation dataset consists of the following 20 financial questions derived from the SEC 10-K filings:

1. What caused revenue growth?
2. Why did profits decline?
3. What risks were highlighted in the filings?
4. How did services revenue perform?
5. What impacted gross margins?
6. Which segment contributed most to growth?
7. What supply chain risks were mentioned?
8. How did foreign exchange affect performance?
9. What assumptions were made in forward-looking guidance?
10. How did operating expenses change?
11. What risks were associated with manufacturing?
12. What trends were reported in iPhone sales?
13. How did Mac revenue change over the years?
14. What was discussed about shareholder returns?
15. What factors affected net income?
16. How did Apple describe competitive risks?
17. What were the major business uncertainties?
18. How did Apple discuss inflation impacts?
19. What operational risks were mentioned?
20. How did Apple discuss international market risks?
