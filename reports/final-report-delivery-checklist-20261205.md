# COMP7608A Team 32 — Final Report Delivery Checklist
*Working coordination record, 6 December 2026. Based on GitHub discussion and independently audited saved experiment outputs. Not a substitute for the official Moodle instructions.*

## 1. Course hand-in information

A **course Moodle home-page screenshot supplied on 5 December 2026** confirms a separate assignment named **Project_Final_Report** (opened Wed 25 November 2026 12:00 AM) with due time **Tuesday 15 December 2026, 11:59 PM** as displayed in Moodle. A different assignment named **Assignment_Final_Report** is due **Friday 18 December 2026, 11:59 PM** and must **not** be confused with the team project hand-in. This agrees with [Leo's earlier report of the course notice](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/34#issuecomment-7163680184). The screenshot is of the *course list*, not the assignment-detail submission settings: it does **not** show Moodle's timezone, file extension, file size, word/page limit, template, citation style, AI/tool-use disclosure, or submission receipt. The student has since confirmed (5 December) that the **Project_Final_Report assignment detail page itself provides no additional textual instructions**. No explicit word/page limit, template or citation rule has been identified from that page, but absence of text is **not** confirmation that no constraints exist. Check any attached files, upload acceptance settings or course announcements before final submission. For now, prepare a clearly formatted English research report and a **PDF as the provisional export format**; confirm that the submission form accepts it before uploading.

### Verified access path (not a verified assignment rubric)

HKU Information Technology Services officially documents: [HKU Portal](https://hkuportal.hku.hk) → **My eLearning** → Moodle course page ([HKU Moodle guidance](https://its.hku.hk/services/teaching-learning/moodle/), [student instructions](https://its.hku.hk/kb/my-elearning-tab-2/)). This only confirms how to reach Moodle, not the COMP7608A `Project_Final_Report` settings. Course login is required to inspect those settings; ChatGPT has not authenticated or uploaded anything.

**When opening the COMP7608A course:** record the Moodle-displayed due time (already confirmed as **15 Dec, 11:59 PM**) and the configured timezone, the assignment's allowed upload file types/size and individual-vs-group submission rule, any word/page limit or template, reference and AI-assistance policies, and whether a Turnitin or academic-integrity declaration appears. An “end of day” statement is not a verified 23:59 timestamp.

### Bibliographic spot-check

Checked public paper records (5 December 2026) for the identities of **WebShop** ([NeurIPS 2022](https://papers.nips.cc/paper_files/paper/2022/hash/82ad13ec01f9fe44c01cb91814fd7b8c-Abstract-Conference.html)), **SPA-RL** ([arXiv:2505.20732](https://arxiv.org/abs/2505.20732)), **LoRA** ([arXiv:2106.09685](https://arxiv.org/abs/2106.09685)) and **Qwen2.5 Technical Report** ([arXiv:2412.15115](https://arxiv.org/abs/2412.15115)). Their identifiers and titles in the draft are consistent with the source pages. This is **not** a comprehensive bibliography style or plagiarism/quotation audit, and does not establish that any particular citation format meets course requirements.

## 2. Actual state at this check

| Work item | Status as of 6 Dec | Owner / next action |
| --- | --- | --- |
| Full-pool **3-step** PPO: terminal vs frozen Arm 4 neural potential, seeds 42/43 | **Independently checked**, five archived val160 endpoints and paired inference | Qiu and Zqqq: preserve evidence and statistical boundaries; [#70](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/70) |
| **6-step neural** PPO, seed43, 522 training tasks / 131 updates | **Completed**; 56/160 full successes, mean return 0.726291667; comparison with historical 3-step 39/160, 0.681604167 independently reproduced | Qiu signed off saved evidence; **68** 3-step replay episodes matched exactly and **92** historical episodes reused; one seed and historical dev set, [audit](https://github.com/Zqqq-qq/webshop-stepwise-rl/blob/1de71e9/results/prm-hidden-review-20261124/PR70_SIX_STEP_ACCEPTANCE.md) |
| **Matched 6-step reward comparison**, seed 43 | **Qiu independently recomputed the archived rollouts.** Each arm records 56/160 full successes. Neural minus terminal mean return is +0.01552, with a 95% paired interval of [−0.02657, +0.05979]. [Statistical audit](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72#issuecomment-7441227211) | Jun verified both training configurations, shared B1 and zero-initialized critic, final checkpoints, and reload records. [Training acceptance](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72#issuecomment-7455147820) |
| Chinese experimental draft and English working report | **Updated** to center the matched reward comparisons and cite the independent six-step statistics. | [PR #65](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/65) · [English draft](final-report-english-draft.md) |
| Historical shopping cases 104, 5604, 4360 | **Delivered** as B1 vs historic three-step examples; new six-step actions also described from audited data | Leo: check presentation clarity; no invented per-attribute reward attribution or generalization claims |
| Reserved **test200** | **Unopened by explicit team decision** | Keep as stated. Zqqq approved reporting val160 as **development evaluation only**; [decision](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/70#issuecomment-7404555532) |

## 3. Actionable outstanding items before submission

- [ ] **Leo / member with Moodle access:** Open `Project_Final_Report` details; record (for group review) the Moodle timezone, allowed upload format and size, page/word count, citation format, whether a shared group submission is required, and any generative-AI acknowledgment policy. Save the original announcement or screenshot in the team’s permitted workspace; do not expose private account details.
- [ ] **Leo:** Review English readability, notation, headings, tables and references against the official format. Keep the primary question and outcome consistent across the abstract, results, and conclusion.
- [x] **Zhang Qing (张青), `Zqqq-qq`:** Confirmed registered name, GitHub account, and contribution description.
- [x] **Qiu Yaxuan (仇雅萱), `QiuQiu-xuan`:** Confirmed registered Chinese name, English spelling, GitHub account and evidence-backed contribution description. [Confirmation](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/65#issuecomment-7457981154)
- [x] **Liu Yuxiao · `Yuxiao-Liu233`:** Registered English name, GitHub account and documented personal contribution scope explicitly confirmed on 6 December 2026. [Member's approval](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/65#issuecomment-7458341611).
- [x] **Lin Haoxiang (林浩翔) · `HowseaonLink`:** Report name, GitHub account, and contribution description personally confirmed. [Confirmation](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/65#issuecomment-7459107891)
- [x] **Gu Junwei · `Jun040504`:** Report name, GitHub account, and contribution description personally confirmed. [Confirmation](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/65#issuecomment-7463400629)
- [ ] **All five members:** Verify the author details required for submission against the registration sheet and confirm any required tool or AI disclosure.
- [x] **Qiu:** Independently recompute the six-step paired statistics from the raw rollouts. [Audit](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72#issuecomment-7441227211)
- [x] **Zqqq:** Sync the six-step evidence status into both report drafts.
- [x] **Jun:** Verify both training configurations, shared B1 and zero-initialized critic, final checkpoints, and reload records. [Acceptance](https://github.com/Zqqq-qq/webshop-stepwise-rl/pull/72#issuecomment-7455147820)
- [ ] **All reviewers:** Re-review the **latest** report head (not old approvals from pre-English versions); verify statistical denominators, source links, hashes, seed/horizon definitions, attribution and scope. Existing old approvals do not certify all later changes.
- [ ] **Submission coordinator:** Produce and visually inspect the official-format PDF/DOCX if required; check page breaks, font consistency, equations, figure/table captions, hyperlinks, bibliography, author block and appendix; submit on Moodle **before the verified cutoff** and preserve the receipt.

## 4. Reporting guardrails

- The primary outcome is mean environment return under matched PPO training budgets. The three-step reward comparison covers seeds 42 and 43. The six-step reward comparison covers seed 43 and its interval includes zero. B1 is an auxiliary SFT baseline. The supplementary training-cap analysis holds the neural reward fixed.
- The six-step-versus-three-step point difference is **+0.0446875 mean return** (95% paired-task CI **[+0.016653646,+0.075315104]**) and **+10.625 percentage points full success** (CI **[+5.000,+16.875]**). The three-step anchor reuses audited historical val160 after 68 exact matches, not a fresh full 160 replay.
- For both six-step policies, the task-paired intervals versus B1 include zero for mean return and full success.
- The six-step inference runner recorded **28,713 actual generated tokens** from output tensor lengths; full original three-step and B1 token totals remain unknown. **Do not** infer token efficiency from action counts.
- All conclusions remain restricted to the **historically used val160 development evaluation**; test200 stays frozen.

*Coordination only — this checklist is not a record that Moodle requirements, individual contributions, final approval or submission have been completed.*
