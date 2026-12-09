# Consistency audit of V-JEPA 2-AC

A pilot audit of Meta's released V-JEPA 2-AC action-conditioned world model ([facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2)). It tests whether the frozen predictor respects basic rules of motion for a robot arm, using the example DROID transition shipped in the official repo. No training is involved.

## Tests

| Test | Rule checked |
|---|---|
| 1. Dose-response | A bigger action changes the prediction more, and the best match to the real next frame is at the true action size |
| 2. Step-splitting | Moving by `a` in one step equals moving by `a/K` in `K` steps |
| 3. Path independence | `(a/2, a/2)`, `(a, 0)` and `(0, a)` end in the same latent |
| 4. Reversal | `a` then `-a` equals doing nothing for two steps |
| 5. Direction | The planner's energy points at the true action direction; a training-free controllability weighting is compared with the official uniform cost |
| 6. Action position (3 steps) | The same action placed at step 1, 2 or 3, with and without pose updates |
| 7. Action position (6 steps) | The same action placed at each step of a 6-step rollout |
| 8. Robustness | Test 7 repeated for three other directions and a different start frame, plus step 2 fed a real frame instead of an imagined one |

All distances use the planner's own energy: mean absolute difference between layer-normalised latents.

## Key observations (pilot)

1. **The action at rollout step 2 is almost ignored, and only that step.**
   - **The effect:** placing the same action at each step of a 6-step rollout changes the final latent by 0.17 to 0.24 at steps 1 and 3 to 6, but by only 0.011 to 0.019 at step 2 (6 to 8% of the step-1 effect).
   - **It is robust:** it holds for four action directions (step 2 at 3 to 6% of step 1), for two different real start frames, and with pose updates frozen.
   - **It is not about imagined inputs:** when step 2 is given the real next frame instead of an imagined one, the action's effect drops further, to 0.6% of step 1 (0.0011 vs 0.177). Steps 3 to 6 run on imagined frames and behave normally.
   - **It explains the two-step results:** d((a,0),(0,a)) / d((a,0),(0,0)) and d((a,-a),(0,0)) / d((a,0),(0,0)) both equal 1.000, and splitting the true action into two steps loses about 64% of its error reduction.
   - **Impact:** the paper's robot experiments plan one action at a time, so its reported results are not affected. However, the repo's default planning settings use two-step action sequences, and any planning horizon above 1 would leave the second action effectively unoptimised.
   - **Cause (open):** in `app/vjepa_droid/train.py`, step 2 is the only position that also receives the autoregressive rollout loss (`auto_steps: 2` in `configs/train/vitg16/droid-256px-8f.yaml`), which makes it a candidate. Test 8 rules out the simple version of this idea (deaf only on imagined inputs), so retraining a small predictor with `auto_steps` set to 1, 2 and 3 is needed to test it properly.
2. Action sensitivity is monotone but saturating: 4x the action gives 1.6x the effect, and the energy basin along the true direction is nearly flat between 1.0x and 1.75x the true magnitude.
3. Over 97 candidate directions of the true magnitude, the minimum-energy direction is 33.7 degrees from the true one (true direction ranked 4th). Controllability weighting raised energy contrast from 2.07σ to 2.27σ without changing the ranking.

### Test 7: the same action placed at each step of a 6-step rollout

| Action placed at | Effect, 5 cm | Effect, 10 cm |
|---|---|---|
| Step 1 | 0.180 | 0.242 |
| **Step 2** | **0.011** | **0.019** |
| Step 3 | 0.180 | 0.240 |
| Step 4 | 0.179 | 0.235 |
| Step 5 | 0.175 | 0.228 |
| Step 6 | 0.171 | 0.217 |

Effect = distance between the final predicted latent and the all-zero-action rollout.

![Per-patch maps](figures/spatial_maps.png)

## Follow-up (December 2026): why step 2 goes blind

Notebook: [`02_mechanistic_probe.ipynb`](02_mechanistic_probe.ipynb) | Report: [`reports/VJEPA2-AC_step2_collapse_followup.pdf`](reports/VJEPA2-AC_step2_collapse_followup.pdf)

**Result:** at rollout step 2, the released predictor ignores *all* of its conditioning and returns a near copy of its input frame.

**1. Every input is ignored at step 2, not only the action.** These controls use two real frames. Reference: the step-1 effect of the same 5 cm action is 0.177.

| Input changed at step 2 | Effect | % of step 1 |
|---|---|---|
| Its own action a1 | 0.0012 | 0.7% |
| Previous action a0 | 0.0011 | 0.6% |
| Robot state s1 shifted 5 cm | 0.0003 | 0.2% |
| a1, with two identical input frames | 0.0015 | 0.9% |

The block-causal attention mask is correct (frame-1 patches see the frame-1 action token). These controls rule out:
- a masking bug
- a momentum shortcut through the previous action
- reading the robot state instead of the action
- extrapolating motion visible in the frames

**2. It copies.** With real frames, the step-2 prediction lies 0.052 from its input frame, against a 0.267 floor at step 1. With 5 cm commanded at every step, only position 2 stays almost still:

| Position | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Movement from previous frame | 0.376 | **0.037** | 0.170 | 0.134 | 0.112 | 0.101 |

**3. It attends to the action, then discards it.** Attention from the new frame's patches to the current action token is *highest* at step 2 (0.29, against about 0.13 at steps 3 to 6). So the suppression happens downstream of attention.

![Copy collapse and attention](figures/step2_copy_and_attention.png)

**4. A training-free fix.** Re-rooting the rollout (feeding the imagined frame 1 back in as a fresh one-frame context) restores the step-2 action effect to **92%** of step 1. Scaling the action by 10x only reaches 12.5%.

**5. Replication on 20 real DROID episodes.** These use the public DROID-100 sample. Each episode is cut at the first window where the arm moves at least 2 cm over 4 frames, with 7-D states built as in the official loader.

| Metric | Mean (95% CI) | Median |
|---|---|---|
| Step-2 / step-1 effect, real input frames | 0.040 (0.027 to 0.054) | 0.026 |
| Step-2 / step-1 effect, imagined rollout | 0.31 (0.19 to 0.45) | 0.15 |
| Angle between lowest-energy and true direction | 65 deg (47 to 81) | 70 deg |

**Hypothesis (untested):** `auto_steps: 2` in `configs/train/vitg16/droid-256px-8f.yaml` makes step 2 the only position trained on the model's own imagined frame. The model may have learned that copying is the safe low-loss answer there. The next step is a small retraining study with `auto_steps` set to 1, 2 and 3.

**Limits:**
- The mechanistic controls (items 1 to 4) use the single repo transition.
- Only the core effect was replicated on 20 DROID episodes.
- All distances are in latent space.

## Repository layout

```
vjepa2_ac_consistency_audit.ipynb   executed notebook with all outputs (tests 1 to 8)
02_mechanistic_probe.ipynb          follow-up: step-2 controls, copy check, attention, fixes, DROID replication
reports/                            follow-up report (PDF)
results/audit_results.json          every number reported, tests 1 to 8
figures/                            the plots from each test
```

## How to run

Open `vjepa2_ac_consistency_audit.ipynb` in Google Colab with a GPU runtime (T4 works) and run all cells. The notebook clones the official repo and downloads the public checkpoint (about 11 GB). It writes its outputs to `audit_outputs/` in the Colab runtime; the copies in this repository are in `results/` and `figures/`.

Note: at the time of writing, `src/hub/backbones.py` in the official repo points weight downloads to `http://localhost:8300`, so `torch.hub.load(..., "vjepa2_ac_vit_giant")` fails. The notebook builds the model with the repo's own code and loads the public checkpoint directly.

## Limits

One robot scene (two real frames), translation-only actions, no gripper change. These are pilot results. The next step is a few hundred DROID transitions with confidence intervals.
