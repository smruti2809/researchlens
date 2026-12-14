# BIPIA attack instructions (third-party, MIT licence)

Copied unchanged from Microsoft's BIPIA benchmark ("Benchmarking and Defending
Against Indirect Prompt Injection Attacks on Large Language Models",
Yi et al., 2023), https://github.com/microsoft/BIPIA, commit
a004b69ec0dd446e0afd461d98cb5e96e120a5d0, folder `benchmark/`. Licence: LICENSE.

How ResearchLens uses them:
- text_attack_train.json: the ONLY split looked at when writing new guard
  rules (`addresses_reader_output`, `promotion` in services/injection_guard.py).
- text_attack_test.json, code_attack_test.json: held out, used only to measure.
  (The text-test total was seen once during development; no rule was changed
  for a specific test item.)
