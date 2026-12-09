# How well do frontier LLMs read and write protein 3D structure as text?

Behavioral probes of general-purpose LLMs, with no training and no tools, run December 2026. They ask two
questions. What can these models do with protein coordinates written as text? And does the way a structure is
written (PDB, or a hierarchical scene in the spirit of MoleculeSVG) change what they can do?

Models: Claude Fable 5.2, Claude Opus 5.5 (and Opus 4.7, 4.8, 5 in experiment 1), GPT-6.2 Sol and Astra, Gemini 4 Carbon
and Neon, Muse Spark 1.3, Kimi K3.1 Pro, and open models in raw-continuation mode. Effort or reasoning set to
low unless noted. The open models (DeepSeek V4.1 Flash, Qwen 3.8, MiniMax M3, Nemotron 3 Ultra, Kimi K3.1 Pro)
were also run with the instruction in experiments 1 and 14. "New" structures were released after 2026-08-01, after every model's training cutoff.

## Findings in brief

The write-up is the Phylo research post *Claude was trained on PDB files and learned 3D geometry* (Xinming Tu and
Xi Fu, December 2026). Its claims, with the numbers behind them:

1. **Two models learned PDB.** Next-residue psi error, every structure rotated at random: Fable 5.2 3.8 degrees and
   Opus 5.5 5.7 on 90 proteins (4.4 and 5.9 on the 41 new ones), against 9.3 (12.1 on new) for copying the most
   similar fragments of known proteins. As a plain coordinate table (71 proteins, baseline 9.4) they lose that
   edge: Fable 12.2 and Opus 71.8; with O atoms, so the table holds every atom of the PDB file, 11.1 and 20.0.
2. **What they learned is geometry, not text.** As filed or rotated, Fable's error is the same (3.7 vs 3.6 on 49
   pre-cutoff proteins). Sent 8 times, rotating adds +0.3 degrees (-0.2 to +0.7) to how much the answers differ;
   rewriting only serial numbers and B-factors adds +0.6.
3. **What they learned is local.** Whole chains: Fable lDDT 0.61 where a relative existed (copying it: 0.63), 0.37
   without one. Docking with no contacts: Fable places 10 of 20 well-known complexes, none of the obscure or new.
4. **Other models work out 3D geometry too, but often don't write PDB.** Given 4 contacts, on 44 new dimers, GPT-6.2
   Astra and Sol place 45% and 30% when rewriting chain B in PDB, 93% and 84% when giving only the rigid move
   (R, t); a solver that only satisfies the contacts reaches 90%. Most of their failed PDB replies decline to
   rewrite chain B or give code instead of coordinates.
5. **Thinking is not intrinsic understanding.** At medium effort Fable thinks on 57 of 123 next-residue cases; on
   those its error rises from 3.9 to 23.0 degrees (50 of 57 worse). At high effort 112 of 123 cases get worse. In
   docking with one contact, more effort helps (Fable 7% to 43%).

Older notes below (experiments 1-10) predate some of these runs; where numbers differ, the blog and the tables
here are current.

## Experiments

| # | Experiment | Question | Result | Figure | Files |
|---|---|---|---|---|---|
| 1 | Next residue | Given a backbone cut after residue k, where is residue k+1? PDB, mmCIF, coordinate table, table with O, angle table; famous, obscure and new proteins; structure rotated | Rotated, PDB, 90 proteins: Fable 5.2 psi error 3.8 degrees, Opus 5.5 5.7; others 10-85. Table (71 proteins): Fable 12.2, Opus 5.5 71.8 | `fig_a_next_residue` | `tables/summary_a.tsv`, `tables/a*/`, `raw/a*/` |
| 2 | Continuation | How many residues does a continuation stay within 2 A of the truth? | 3-17 residues; Fable longest in mmCIF (about 14); tables and angles at most about 5 | `fig_b_continuation` | `tables/summary_b.tsv`, `tables/b/` |
| 3 | Whole chain | From the first 20 residues and the sequence, write the whole chain (lDDT, TM); template baseline and ESMFold | New proteins: Fable 0.44 lDDT; template copy 0.63 vs Fable 0.61 where a template exists (13 of 41); 0.37 without one | `fig_c_whole_chain` | `tables/c*/` (`template.tsv`, `esmfold.tsv`) |
| 4 | Conformer pairs | What changed between two conformers of one protein? With calculation allowed, or answering at a glance | 76-100% with calculation. Told not to calculate, only Opus 5.5 complied (42%); others calculated in hidden reasoning | `fig_l2_read_structure` | `tables/l2*/` |
| 5 | Point cloud | Two sets of 50 points related by a rotation and translation: what is the relation? One set, two replies per model | Frontier models name the rigid move; Fable and Muse recover the matrix almost exactly; open models fail. Anecdotal (n = 1 set) | none | `point_cloud/` |
| 6 | Fold pilot | Does a scene format help folding from sequence? | No | none | `tables/fold_pilot*/` |
| 7 | Edit pilot | Rotate the C-terminal part 40 degrees about a hinge | Scene format 100% for Opus and GPT with the fewest tokens; PDB worst, GPT declined it | none | `tables/edit_pilot/` |
| 8 | Docking | 44 new dimers (40 homo, 4 hetero), chain B moved away; put it back with 0, 1, 2 or 4 contact pairs; PDB, scene, USD, Blender; each format's own output | 4 contacts: scene Fable 91% / 43% medium, GPT 82%, Muse 68%, Opus 45%; PDB 30-70%. Solver 6/55/90% at 1/2/4 contacts | `fig_dock_hints`, `fig_dock_tiers`, `fig_dock_rmsd`, `fig_dock_tokens`, `fig_dock_cost` | `tables/dock/`, `data/dimers.tsv` |
| 9 | Docking, R and t | Same, every format asked only for the rigid move (R, t) | PDB catches up: Fable 89%, GPT 84%, Muse 77% with 4 contacts | `fig_dock_pose` | `tables/dock_pose/` |
| 10 | Docking, old dimers | 20 famous (docking-benchmark classics and heavily studied dimers) and 20 obscure (2018-2021); PDB and scene, own output and R, t | No contacts: Fable 20-50% on famous, 0-5% on obscure and new; interface F1 0.53 vs 0.25 | `fig_dock_old` | `tables/dock_old/`, `data/dimers_old.tsv` |
| 11 | Reasoning effort | The same next-residue and docking tasks at low, medium and high effort (Fable, Opus 5.5, GPT-6.2 Sol); a hint sentence for docking | Next residue: Fable 4.4 / 7.7 / 37.5 degrees, Opus 5.9 / 6.6 / 13.4, Sol 21.1 / 12.5 / 11.1. Docking with 1 contact: Fable 7 / 14 / 43% | none | `tables/a_effort/`, `tables/dock_effort*/`, `raw/a_effort/`, `raw/dock_effort*/` |
| 12 | Docking with side chains | Experiment 9 with every heavy atom given | Almost no change: Fable 91% vs 89% backbone only, 4 contacts | none | `tables/dock_full/` |
| 13 | Rotation check | Each of 71 proteins sent 8 times as filed, 8 times with only the text rewritten and 8 times rotated (every model) | Extra spread of the psi answers when rotated: Fable +0.3 degrees, Opus 5.5 +1.2, Opus 5 +1.7, GPT-6.2 Astra +1.8, Sol +3.6, Opus 4.8 +4.5, 4.7 +6.4, Gemini 4 Carbon +7.4, DeepSeek V4.1 Flash +12.7, Qwen 3.8 +16.6, MiniMax M3 +23.7, Kimi K3.1 Pro +63, Nemotron 3 Ultra +77 (Muse Spark 1.3 near random throughout; Gemini 4 Neon noisy) | none | `tables/equivariance/`, `raw/equivariance/` |
| 14 | Next residue, amino acid named | Experiment 1 (PDB, rotated, all 15 models) with the prompt naming the next amino acid ("then write residue k+1, which is GLU"); the fragment baseline searches only stretches followed by that amino acid | Obscure and new proteins (243 cuts): Fable 4.0 to 4.1 degrees, Opus 5.5 5.9 to 6.1, baseline 9.4 to 8.9; no model clearly improves, GPT-6.2 Astra gets worse (11.3 to 16.1) | none | `tables/a_named/`, `raw/a_named/`, `data/reference_names.npz` |
| 15 | Docking, open-weight models | Experiments 8 and 9 for DeepSeek V4.1 Flash, Qwen 3.8, MiniMax M3, Kimi K3.1 Pro and Nemotron 3 Ultra: the 44 new dimers, 4 contacts, chain B rewritten in PDB or as a scene (scene_bb), or the rigid move (R, t) with 0 and 4 contacts; cut replies rerun once at 262,144 tokens | Qwen, MiniMax and Nemotron answer readably and place almost none; DeepSeek places 20/44 in PDB (as many as GPT-6.2 Astra) and 18/44 with R, t, while 31 of its 176 replies loop to the limit | `app_openweight_dock` | `tables/dock/`, `tables/dock_pose/`, `raw/dock*/` |
| - | Docking pilot | 10 dimers chosen without excluding earlier relatives | Blind successes came from dimers with relatives; not comparable with 8 | none | `tables/dock_pilot/` |

DockQ is computed on C-alphas (fnat, interface RMSD, ligand RMSD), with the CAPRI tiers: acceptable >= 0.23,
medium >= 0.49, high >= 0.80. A reply with no readable pose scores 0.

## The scene format

Each level has a frame: a center plus unit z and x axes, written out. Chains are placed in the complex,
secondary-structure elements in their chain, C-alphas in their element. Moving a chain is one row of the chains
table, as moving an SVG group is one transform. USD and Blender versions use the same hierarchy with Euler
angles. Writers and static parsers are in `code/src/structure_probe/scene.py` and `dock.py`; the Blender parser
reads literal calls only and never runs model code.

## Limits

- One sample per prompt at low effort; about 20-44 structures per group, so differences under about 10 points
  are within noise.
- The docking set is mostly homodimers. Contact pairs are C-alpha pairs within 8 A.
- Opus and GPT costs are tokens times list price; GPT's list price was not checked.
- Experiments 5-7 are pilots.
- Earlier pilots, kept as run and not used in the post: `a_pilot` (first next-residue prompts), `b_pilot`, `b_check`, `b_guess`, `c_check`, `l2_pilot`, `l2_b_pilot`. `a_glm_partial` is GLM 5.3's stopped run (appendix, open-weight models).

## Layout and reproducing

```
README.md     this file
figures/      the figures named above
tables/       scored results, one row per reply (tables/<experiment>/scored.tsv) and summaries
data/         the structure and dimer sets (RCSB ids, chains, sequences)
raw/          every model reply, gzipped JSON lines, one file per model
point_cloud/  experiment 5: points, prompt script and replies
code/         the probe: src/structure_probe (formats, scoring), scripts (data, probe, analysis, figures), tests;
              blog_figures/ builds the blog's figures from the tables
```

Replies are stored without their prompts; `code/scripts/probe/` rebuilds every prompt from `data/` and the
structures. Paths in the code read `results/<experiment>/`, which is `raw/` and `tables/` here.

The code is a `uv` project: `cd code && uv sync`. API keys come from a local `.env` (FIREWORKS_API_KEY,
OPENROUTER_API_KEY, GEMINI_API_KEY, plus the Anthropic and OpenAI keys their SDKs read). Every paid script dry-runs
unless given `--run`. Structures are downloaded from RCSB on first use. `scripts/data/01_select.py` also reads
candidate lists from a sibling project (llm-bioseq-probe) and will not run without it; its output is
`data/structures.tsv`.
