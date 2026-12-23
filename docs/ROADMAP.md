# ROADMAP — evidenceseeker

What is left, in order. The full design is Cairn's
[reasoning primitives document](https://github.com/cairn-ehr/cairn-ehr/blob/main/docs/ecosystem/0002-cairn-advisor-reasoning-primitives.md).
The immediate next step is in [HANDOVER.md](HANDOVER.md).

## Done

- Typed contracts and the non-inferiority acceptance harness.
- P5 viability spike: local models screened, fine-tuning base chosen (phi-4 14B).
- P5 gold-set tooling: case pool, leakage-guarded split, labelling worksheet.

## To do

1. **P5, PICO-conditioned citation support**
   - [ ] Generate the pool; human-verified eval set; frontier-labelled train set
   - [ ] Fine-tune the base and compare it with the untuned model on the eval set
   - [ ] Replace generated passages with real literature (the seam is designed, the loader is not written)
2. **P1, frame and route, with honest declination**, behind its own harness
3. **Acceptance:** clinician-written non-inferiority gold set in the format of
   `tests/acceptance/gold/noninferiority.example.json`
4. **Wire a real `Advisor`** into the harness and drive the gate to green
5. **The remaining primitives** (P2–P4, P6–P8) and the service transport for the Kastellan broker
