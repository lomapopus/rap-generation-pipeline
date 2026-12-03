# Earlier research experiments

The earlier research pipeline compared separate style adapters and tested repeatability with a pinned Nemotron Q4_K_M release and llama.cpp. These results concern the historical research setup.

| Experiment | Observation |
|---|---|
| Two CPU runs with the same model inputs and seeds | All 12 generated texts matched exactly. |
| Paired comparison of a shared adapter and style-specific adapters | A task-specific classifier agreed with 13/30 shared-adapter responses and 23/30 individual-adapter responses. |

Classifier agreement measures a narrow classification task. It does not measure general writing quality or transfer to arbitrary styles. The current public CLI reports line count and end rhymes for each verse.
