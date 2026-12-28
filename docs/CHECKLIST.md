# Completion checklist

Mezvuat is finished when every box is ticked. A box is ticked only when the result exists in this repository, whether or not the result is favourable. Last updated 2026-12-29.

## Built

- [x] Ingestion with provenance, hybrid search, reranking (M1 to M3)
- [x] Research workflow with verified citations, claim checking, temporal reasoning (M4, M5)
- [x] Web interface (M7)
- [x] ModelMesh client, tested against a simulated gateway (M8)

## Labels and tuning

- [x] 495 relevance, 81 temporal and 150 claim labels imported
- [x] Claim checker calibrated (`docs/adr/0009`, "Calibration")

## Measure

- [x] Search test reads the owner's labels
- [ ] Search quality on the validation questions
- [ ] Search quality on the held-out test questions, run once
- [ ] Reranker fine-tuning experiment, reported either way (M9)
- [ ] Answer quality on the reviewed temporal questions (M6)

## Run it for real

- [ ] Images built and the whole stack started
- [ ] One full run from upload to cited answer in the browser
- [ ] The skipped database and vector-store integration tests
- [ ] Claim checker running inside the stack, with its memory use measured

## Together with ModelMesh

- [ ] One research run through a real ModelMesh gateway
- [ ] Direct providers compared with ModelMesh's routing

## Finish

- [ ] README brought up to date (status, ModelMesh integration, headline results)
- [ ] Setup from a fresh clone, following the README
- [ ] All checks green and `main` updated
