# Research limitations

- Acquisition-session independence remains unknown. The exploratory split checks image IDs and SHA-256 and records perceptual similarity candidates, which can identify similar appearances but cannot establish acquisition group identity.
- The eight checkpoints share the same evaluation frames. Four seeds support descriptive paired variation. The official test split remains closed and independent-session performance is unmeasured.
- The 50% precision target selects a threshold on development selection data. Evaluation precision can differ. Reliability is conditional on exported candidates and refreshed matching after any cross-size reranking.
- ARMBench Object labels have no verified semantic mapping to the local pretrained 80-class mask head. A validated ARMBench-compatible Object-mask checkpoint and aligned development masks are needed.
- Box overlap and clutter counts provide difficulty proxies. They cannot recover physical visibility, depth, pose or grasp success.
