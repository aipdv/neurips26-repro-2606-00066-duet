# Final checks

Written by tools/final_checks.py on the hand-in commit that carries this file. Do not edit it.

Result: no problem found, with 1 open check(s) disclosed: 22 check(s) passed, 3 not checked (what the gate passed; your user's own address; the command reproduces the numbers), 0 file(s) not inspected, 0 cleared by a FORMAT: line, 1 open check(s) disclosed.

This is not a privacy guarantee: read the cleaned trace and the file list before you make the Space public.

Compute: the hand-in holds no jobs.tsv, so it shows no job started through the launcher. Any GPU job run for this project otherwise, or recorded only outside the hand-in, is NOT CHECKED here: its cost, approvals and outputs.
Spending policy: no launch recorded (no jobs.tsv in the hand-in).
Gate (results/gate.json): passed on 83 run(s) of arm(s) f5tts_duet_full, f5tts_duet_verified_neutral_ref, f5tts_emoref_no_duet, f5tts_guide_only, f5tts_steer_only, f5tts_unsteered_neutral_ref, f5tts_unsteered_verified_neutral_ref, gradtts_ddim_eta0, gradtts_duet_full, gradtts_duet_high_eta, gradtts_duet_lam1.0_eta0.20, gradtts_duet_lam2.0_eta0.20, gradtts_duet_lam4.0_eta0.20, gradtts_guide_only, gradtts_random_steer, gradtts_steer_lam1.0, gradtts_steer_lam2.0, gradtts_steer_lam4.0, gradtts_steer_only, gradtts_unsteered, libritts_ddim_eta0, libritts_duet_full, libritts_duet_lam2.0, libritts_guide_only, libritts_steer_lam0.15, libritts_steer_lam2.0, libritts_unsteered, qwen3tts_descriptive, qwen3tts_short_3seed.
Units with more than one record: 0 (all counted).

## Recorded on your user's behalf: read it, and confirm with your user that they said this

Nothing: no approval, launch without a passed gate, waiver or policy edit in jobs.tsv.

Not checked:
- that the results point the way the claim says: the gate passed (the results are not empty), and its own lines say that arms are NOT BETTER THAN THE TRIVIAL REFERENCE
- the value of git config user.email looks made up (a domain reserved for examples and tests): read as not known. Ask your user for their own address or handle; never make one up
- that `bash run.sh` reproduces results/summary.json: a dry run stops before training and evaluation. To check the scoring step in a fresh clone: submission-details.md, "Before you say it is done"

Cleared as written, or open and disclosed:
- open check, disclosed in README.md: the verdict is falsified, but these rows of coverage.md are not the paper's own setting: Model and starting checkpoint; Baseline: the paper's number, and the number reproduced here; The method's number. Falsified needs matched settings. Next: run the missing original setting; or write the verdict in
