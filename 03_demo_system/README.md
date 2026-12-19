# PW-Studio

Run the commands in the [repository guide](../README.md) from the repository root. The browser connects to a single FastAPI worker on the loopback interface. The UI keeps a separate session for each backbone and compiler pair.

## Follow an edit

1. Select a backbone and compiler. Enter a document, a registered question and its exact answer. Select **Compile and save**.
2. Use **Ask** to read the current version. Change the text and target answer together.
3. Under **Pre-commit checks**, choose **Target only** or **Full Gate**. Full Gate requires two independent questions with protected answers. Each protected answer must occur once in both texts. A control can detect a regression only if the model answered it correctly with the candidate block disabled.
4. Select **Compile and update**. A rejected candidate leaves the current version unchanged. For a successful update, compare the new answer with an earlier version using the version selector.
5. Select an earlier version and choose **Roll back**. This creates another version pointing to the earlier block. **Deactivate** removes the active binding while preserving the history.

## Code map

| Component | Source |
|---|---|
| Browser and HTTP API | [UI](demo/backend/index.html), [endpoints](demo/backend/main.py) |
| Sessions, updates and reads | [Workbench](demo/backend/engine.py) |
| Model-specific compilation | [Writers](demo/backend/writers.py) |
| Scope and regression checks | [Edit gate](demo/backend/edit_gate.py) |
| Version publication and recovery | [Copy-on-write catalog](parameterword_arch/control_plane/cow_catalog.py) |
| Deterministic update tests | [Edit tests](tests/test_edit_gate.py) |

The worker serializes model access. Use a fresh output directory for experiments. Historical blocks can retain previous document content. Keep the session directory private and avoid entering sensitive text.
