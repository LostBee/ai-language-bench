# Codebook Relay (`ai-language-bench`) — Related Work & Literature Positioning Notes

> **Scope & Verification Note:** Every citation below corresponds 1-to-1 to a verified BibTeX entry in [`references.bib`](references.bib) (45 entries total across 5 pillars). All authors, titles, venues, years, DOIs, and arXiv IDs were verified via web search.

---

## Executive Framing for Introduction & Section 2

**Codebook Relay** sits at the intersection of five research traditions that have largely developed in parallel:

1. **Emergent communication & iterated learning (Pillar A)** showed that neural agents playing signaling games only evolve structured, compositional codes under explicit pressures for *brevity* and *ease-of-teaching*—yet relied on thousands of gradient-descent or RL episodes between co-trained agents rather than one-shot explicit pedagogy between frozen LLMs.
2. **Prompt compression & LLM-to-LLM protocols (Pillar B)** optimize token or KV-cache efficiency using pretrained token pruners, learned soft vectors, or latent cache projectors—either requiring white-box weight/cache access or stripping redundancy from existing English without testing whether a model can *invent and teach* an original discrete protocol.
3. **Metalinguistic reasoning, conlangs & novel grammar induction (Pillar C)** evaluate whether LLMs can *read* a fixed human grammar book (MTOB), solve *fixed* Olympiad puzzles (LINGOLY / LINGOLY-TOO), decode *fixed* ciphers (CipherBench), or generate *creative/typological* conlangs judged on linguistic realism (ConlangCrafter / IASC)—leaving untested the *end-to-end communicative loop* where a model designs a compact language from scratch and must get unrelated, smaller frozen LLMs to decode unseen sentences accurately from a bounded rulebook alone.
4. **Modern benchmark methodology (Pillar D)** established why LLM-as-a-judge introduces self-preference and family bias, why reliability requires worst-case / `pass^k` metrics and hierarchical confidence intervals, and why contamination demands strict public/private splits and verifiable pre-run commitments.
5. **Information theory & communicative efficiency in human languages (Pillar E)** explains *why* language design is a non-trivial optimization problem: natural languages balance speaker brevity (Zipf's Law of Abbreviation) against listener disambiguation and cognitive learnability—the exact Pareto frontier captured by Codebook Relay's hardened Repair-adjusted Compression Ratio (RCR) and `Spec Lift`.

---

## Pillar A — Emergent Communication, Compositionality & Ease-of-Teaching

### Core Synthesis (Ready for Section 2.1)

The formal study of how arbitrary conventions arise to solve coordination problems begins with **Lewis signaling games** (`\citet{lewis1969convention}`), in which a sender observes a state of the world and transmits a signal so a receiver can take a matching action. Deep multi-agent reinforcement learning operationalized Lewis games with neural senders and receivers (`\citet{lazaridou2017multi}`) and extended them from atomic symbols to variable-length symbol sequences trained via REINFORCE or Gumbel-Softmax (`\citet{havrylov2017emergence}`).

Crucially, however, early empirical work quickly overturned naive hopes that task success alone produces human-like, reusable languages:
- **Degenerate, uninterpretable codes:** `\citet{kottur2017natural}` showed that unconstrained multi-agent dialog solves cooperative referential games via idiosyncratic, non-compositional shortcuts unless explicit structural bottlenecks are imposed.
- **Anti-efficient encoding:** `\citet{chaabouni2019anti}` demonstrated that standard neural speakers actually violate Zipf's Law of Abbreviation—assigning the *longest* messages to the *most frequent* inputs—because listeners discriminate longer vectors more easily and speakers face no brevity cost. Human-like brevity only emerges when an explicit length penalty is added.
- **Transmission, not just task generalization, drives structure:** `\citet{chaabouni2020compositionality}` proved that emergent languages can generalize well without being compositional; compositionality instead confers a decisive advantage during **language transmission** to new, architecturally distinct learners.
- **Ease-of-teaching & iterated learning:** Mirroring cognitive-science experiments showing that cultural transmission trades off **compressibility** (learnability) against **expressivity** (communicative accuracy) (`\citet{kirby2015compression}`), `\citet{li2019ease}` introduced periodic listener resets ("ease-of-teaching" pressure) and `\citet{ren2020compositional}` introduced Neural Iterated Learning (NIL), showing that passing a protocol through a learning bottleneck forces compositional structure. `\citet{mu2021emergent}` similarly showed that requiring agents to communicate abstract generalizations over sets yields more systematic, interpretable codes.
- **Emergent conventions in LLM populations (2024–2025):** Moving from small MARL policies to pretrained LLMs, `\citet{ashery2025emergent}` showed that decentralized populations of LLM agents spontaneously converge on shared social/naming conventions—and even collective biases—through natural-language interaction without central programming.

### Bridge to Codebook Relay
Codebook Relay can be viewed as a **one-shot, zero-gradient, cross-family Lewis signaling & ease-of-teaching benchmark for LLMs**. Rather than co-training sender and receiver weights over $10^5$ episodes (`\citet{lazaridou2017multi,ren2020compositional}`), Codebook Relay compresses the entire transmission bottleneck into a **single written rulebook ($\le 3{,}000$ ASCII characters)** read cold by **three unrelated, frozen, smaller open-weight LLMs**. Just as `\citet{chaabouni2019anti}` required an explicit length cost to prevent anti-efficient verbosity and `\citet{li2019ease}` required fresh learners to induce teachable structure, Codebook Relay combines an explicit byte-length objective (`RCR`) with blind cross-family decoders—testing whether frontier LLMs can *deliberately engineer* the efficiency–learnability trade-off in one shot.

### Pillar A Reference Map (11 Entries)
- `lewis1969convention`: Foundational game-theoretic definition of conventions and signaling systems.
- `kirby2015compression`: Cultural evolution lab & simulation proof that linguistic structure emerges from compressibility vs. expressivity trade-offs.
- `lazaridou2017multi`: Landmark neural referential game for multi-agent emergent communication.
- `havrylov2017emergence`: Variable-length discrete symbol sequences via RNNs + Gumbel-Softmax in multi-agent games.
- `kottur2017natural`: Cautionary proof that unconstrained MARL dialog produces non-compositional, uninterpretable shortcuts.
- `chaabouni2019anti`: Shows neural emergent codes are *anti-efficient* (violating Zipf's Law of Abbreviation) absent explicit brevity cost.
- `li2019ease`: Periodic learner resets ("ease-of-teaching") drive compositional structure in emergent languages.
- `chaabouni2020compositionality`: Compositionality is unnecessary for single-pair generalization but crucial for transmission to new, architecturally distinct learners.
- `ren2020compositional`: Neural Iterated Learning (NIL) amplifies compositionality and learning-speed advantages across generations.
- `mu2021emergent`: Set-reference and concept games foster systematic, logically compositional emergent codes.
- `ashery2025emergent`: Decentralized LLM populations spontaneously bootstrap shared conventions and collective biases (*Science Advances* 2025).

---

## Pillar B — Prompt Compression & LLM-to-LLM Communication Protocols

### Core Synthesis (Ready for Section 2.2)

From an information-theoretic perspective, language modeling itself is mathematically equivalent to lossless compression (`\citet{deletang2024language}`), yet practical LLM inference and multi-agent pipelines incur heavy latency and cost from verbose natural-language text. Three distinct approaches have emerged to compress LLM inputs and inter-agent messages:

1. **Extractive natural-language prompt pruning:** **Selective Context** (`\citet{li2023compressing}`) prunes low-self-information lexical units using a base LM, **LLMLingua** (`\citet{jiang2023llmlingua}`) introduces coarse-to-fine budget control and iterative token pruning aligned to black-box LLMs, and **LLMLingua-2** (`\citet{pan2024llmlingua2}`) distills an extractive token-classification encoder (XLM-RoBERTa/mBERT) from GPT-4 for fast, task-agnostic compression. All three operate strictly by *deleting* tokens from existing human text—no new grammar, codebook, or decoder rulebook is created.
2. **Soft-token & continuous latent compression:** **Gist Tokens** (`\citet{mu2023learning}`) fine-tune a Transformer with modified attention masks to compress prompts into cached virtual tokens, while **AutoCompressors** (`\citet{chevalier2023adapting}`) adapt LMs to summarize long segments into continuous summary vectors. More recently, multi-LLM systems have extended this paradigm directly to cross-model hidden states: **Cache-to-Cache (C2C)** (`\citet{fu2026cache}`) trains neural cache fusers and layer gates to project one LLM's KV cache directly into a heterogeneous receiver LLM, bypassing discrete text tokens entirely. While highly efficient when weights and KV caches are accessible, these methods require model fine-tuning or trained cross-model adapters and produce opaque latent states that cannot cross black-box APIs or be audited by humans.
3. **LLM-authored shorthand & codified text protocols:** Early exploratory work by `\citet{gilbert2023semantic}` tested whether GPT-4 could perform lossy "semantic compression" into compact text and self-decompress it, proposing Exact and Semantic Reconstruction Effectiveness—but evaluated single-model roundtrips without an explicit rulebook, unseen cross-family small decoders, or deterministic fact-level grading. In multi-agent reasoning, **CodeAgents** (`\citet{yang2025codeagents}`) replaces free-form conversational prose with a human-designed codified pseudocode protocol to cut token overhead.

### Bridge to Codebook Relay
Codebook Relay isolates the **missing quadrant** of LLM communication efficiency: **zero-training, black-box, discrete-text protocol invention**. Unlike LLMLingua (`\citet{jiang2023llmlingua,pan2024llmlingua2}`), models are not limited to deleting words from English (indeed, Codebook Relay's `Spec Lift` and boilerplate-stripped baselines explicitly separate shallow English pruning from genuine notation design). Unlike Gist Tokens, AutoCompressors, and Cache-to-Cache (`\citet{mu2023learning,chevalier2023adapting,fu2026cache}`), the protocol must be transmitted solely as human-readable ASCII text to frozen, unrelated open-weight decoders with zero gradient updates or shared KV caches. Unlike CodeAgents (`\citet{yang2025codeagents}`), the *model itself*—not the benchmark author—must invent the syntax and teach it in $\le 3{,}000$ characters.

### Pillar B Reference Map (9 Entries)
- `li2023compressing`: Selective Context — self-information-based lexical pruning for LLM inference efficiency (EMNLP 2023).
- `jiang2023llmlingua`: LLMLingua — coarse-to-fine budget controller + iterative token-level prompt compression (EMNLP 2023).
- `pan2024llmlingua2`: LLMLingua-2 — data-distilled bidirectional encoder for extractive task-agnostic prompt compression (ACL 2024 Findings).
- `mu2023learning`: Gist Tokens — attention-mask fine-tuning to compress prompts into reusable virtual KV tokens (NeurIPS 2023).
- `chevalier2023adapting`: AutoCompressors — adapts pretrained LMs to compress long contexts into continuous summary vectors (EMNLP 2023).
- `gilbert2023semantic`: Early study of LLM semantic compression/decompression roundtrips (single-model, no cross-family rulebook).
- `deletang2024language`: Formal & empirical demonstration that next-token language modeling is general-purpose lossless compression (ICLR 2024).
- `yang2025codeagents`: CodeAgents — codified pseudocode protocol for token-efficient multi-agent LLM reasoning (2025).
- `fu2026cache`: Cache-to-Cache (C2C) — direct KV-cache semantic communication between heterogeneous LLMs via learned neural cache fusers (ICLR 2026).

---

## Pillar C — Metalinguistic Reasoning, Constructed Languages & Novel Grammar Induction

### Core Synthesis (Ready for Section 2.3)

A vibrant line of NLP benchmarks evaluates whether LLMs possess genuine **metalinguistic reasoning**—the ability to acquire, manipulate, or invent formal linguistic systems beyond memorized pretraining corpora:

1. **In-context grammar induction from sparse puzzles & reference books:** **PuzzLing Machines** (`\citet{sahin2020puzzling}`) introduced Linguistics Olympiad "Rosetta Stone" puzzles across 81 languages to test small-data rule deduction. **LINGOLY** (`\citet{bean2024lingoly}`) scaled this to 1,133 UK Linguistics Olympiad problems across 90+ low-resource and extinct languages (pairing context accuracy with a no-context baseline to detect memorization), and **LINGOLY-TOO** (`\citet{khouja2026lingolytoo}`) added templatised orthographic obfuscation to cleanly disentangle structural reasoning from memorized language knowledge. Most closely related to reading a rulebook, **MTOB** (`\citet{tanzer2024mtob}`) evaluates whether an LLM can learn to translate Kalamang (an endangered language virtually absent from the web) from a single field-linguistics grammar book. Similarly, **RuleArena** (`\citet{zhou2025rulearena}`) tests precise rule-guided reasoning over complex real-world natural-language regulations (airline fees, NBA transactions, tax codes).
2. **Impossible languages, ciphers & constructed languages (conlangs):** To probe architectural inductive biases, `\citet{kallini2024mission}` trained GPT-2 models on synthetic "impossible languages" (word shuffles, reversals, unnatural counting-hop inflections), showing that Transformers mirror human learnability gradients rather than learning arbitrary rules equally well. In security and reasoning, **CipherBench** (`\citet{handa2024cipherbench}`) measures LLM accuracy at decoding standard and novel ciphers, revealing that stronger cipher-decoding competency also enables cipher-based jailbreaks. Most recently, three 2025–2026 works directly connect LLMs and constructed languages:
   - **ConlangCrafter** (`\citet{alper2026conlangcrafter}`) uses a multi-hop LLM pipeline with self-refinement to synthesize typologically diverse conlangs (phonology, morphology, syntax, lexicon).
   - **Taguchi & Sproat (IASC)** (`\citet{taguchi2026creating}`) uses an interactive agentic conlang-creation pipeline to probe LLMs' metalinguistic grammatical knowledge, finding stronger competence on typologically common patterns than rare ones.
   - **ConlangBench** (`\citet{jeong2026conlangbench}`) compiles parallel data across 21 existing human-authored constructed languages to benchmark conlang translation and from-scratch learning.

### Bridge to Codebook Relay
Existing Pillar C benchmarks test **half of the linguistic loop** at a time:
- MTOB, PuzzLing Machines, LINGOLY/LINGOLY-TOO, RuleArena, CipherBench, and ConlangBench test **comprehension/decoding** of a *pre-existing* human language, cipher, or rulebook—never asking the model to *design* the language itself.
- Conversely, ConlangCrafter (`\citet{alper2026conlangcrafter}`) and IASC (`\citet{taguchi2026creating}`) ask LLMs to *construct* languages, but evaluate them on typological diversity, internal grammaticality, or linguistic plausibility—not on **functional communicative efficiency and zero-shot learnability by unrelated smaller models under strict deterministic fact recovery**.
- Codebook Relay closes this loop: the frontier model is simultaneously **language architect, technical writer (pedagogue), and encoder**, while three independent small open-weight LLMs act as MTOB-style in-context learners operating under a severe **3,000-character grammar-book budget** (vs. a multi-hundred-page field grammar in MTOB). Moreover, `\citet{kallini2024mission}` provides theoretical context for *why* certain model-invented notations fail on small decoders: notations that violate Transformer-friendly structural regularities (e.g., fragile positional counting or unanchored symbol swaps) hit sharp decoder learnability cliffs.

### Pillar C Reference Map (10 Entries)
- `sahin2020puzzling`: PuzzLing Machines — ~100 Rosetta-Stone Linguistics Olympiad puzzles across 81 languages (ACL 2020).
- `tanzer2024mtob`: MTOB — learning to translate endangered Kalamang from one human-written grammar book (ICLR 2024).
- `kallini2024mission`: Mission: Impossible Language Models — Transformers exhibit naturalness/learnability biases across synthetic impossible grammars (ACL 2024 Best Paper).
- `handa2024cipherbench`: CipherBench — benchmarks LLM decoding across common, uncommon, and novel ciphers and links decoding competence to jailbreak vulnerability (2024).
- `bean2024lingoly`: LINGOLY — 1,133 Olympiad linguistic reasoning puzzles across 90+ low-resource/extinct languages with no-context controls (NeurIPS 2024 Oral).
- `zhou2025rulearena`: RuleArena — benchmark for applying complex, multi-clause natural-language rules with exact computation (ACL 2025).
- `khouja2026lingolytoo`: LINGOLY-TOO — templatised orthographic obfuscation of LINGOLY to strip memorization shortcuts (ICLR 2026).
- `alper2026conlangcrafter`: ConlangCrafter — multi-hop LLM pipeline with self-refinement for constructing typologically diverse conlangs (ACL 2026).
- `taguchi2026creating`: Interactive Agentic System for ConLangs (IASC) — probes LLMs' metalinguistic grammatical knowledge via layered conlang creation (ACL 2026 Findings).
- `jeong2026conlangbench`: ConlangBench — large-scale benchmark over 21 human-authored constructed languages comparing *a posteriori* vs. *a priori* learning (2026).

---

## Pillar D — Evaluation Methodology, Deterministic Grading, Contamination & Reliability

### Core Synthesis (Ready for Section 2.4)

Codebook Relay's evaluation protocol directly addresses four widely documented pathologies in modern LLM benchmarking:

1. **LLM-as-a-Judge & own-family bias:** `\citet{zheng2023judging}` popularized LLM-as-a-judge (MT-Bench) while documenting position, verbosity, and self-enhancement biases. `\citet{panickssery2024llm}` subsequently proved that LLM evaluators recognize and systematically favor their own generations, with bias scaling alongside self-recognition accuracy. To eliminate subjective grading bias entirely, Codebook Relay uses **100% deterministic pure-Python grading** over a canonicalized 16-slot JSON schema—and because three small open-weight LLMs serve as *decoders* in the task channel, Codebook Relay explicitly reports **Leave-Own-Family-Out (LOFO)** scores whenever a tested model shares a lab lineage with a panel decoder (e.g., Google Gemini alongside Gemma).
2. **Consistency & worst-case reliability (`pass^k`) + statistical rigor:** Standard single-run averages mask severe run-to-run variance. `\citet{yao2025taubench}` ($\tau$-bench) introduced the **`pass^k`** metric—measuring the probability that all $k$ independent trials succeed—to expose reliability failures in deployed agents. Codebook Relay adopts `pass^5` (lossless recovery of a sentence across *all 5* independently invented rulebooks) alongside Worst-Run RCR to expose "syntax cliffs" where a model's design collapses on one run out of five. Following statistical evaluation best practices in `\citet{miller2024adding}` (clustered/paired uncertainty quantification) and benchmark-quality auditing criteria in **BetterBench** (`\citet{reuel2024betterbench}`), Codebook Relay pairs headline RCR with hierarchical bootstrap 95% confidence intervals, paired significance tests, sensitivity sweeps over $\lambda$, and explicit offline red-team proofs ruling out gaming exploits.
3. **Contamination resistance & verifiable test-set freezes:** Plain-text public test sets rapidly leak into pretraining crawls (`\citet{jacovi2023stop}`), and post-hoc contamination detection in black-box models requires careful statistical auditing (`\citet{oren2024proving}`). Recent benchmarks mitigate contamination via continuous monthly refreshes with objective deterministic grading (**LiveBench**, `\citet{white2025livebench}`) or strictly private expert-authored holdout pools (**FrontierMath**, `\citet{glazer2024frontiermath}`). Codebook Relay combines four complementary defenses: (i) strictly held-out private test pools and seeds (`\citet{jacovi2023stop,glazer2024frontiermath}`), (ii) a **public pre-run SHA-256 cryptographic commitment** proving the test set was frozen before any model ran, (iii) disjoint hidden technical domains and naturalistic non-template strata unseen in the public dev set, and (iv) per-run sentence shuffling and fresh randomized IDs.

### Pillar D Reference Map (9 Entries)
- `zheng2023judging`: MT-Bench & Chatbot Arena — establishes LLM-as-a-judge and characterizes position, verbosity, and self-enhancement biases (NeurIPS 2023).
- `jacovi2023stop`: Practical taxonomy and mitigation guidelines against plain-text test-set contamination (EMNLP 2023).
- `oren2024proving`: Statistical test proving test-set contamination in black-box LLMs via exchangeability of canonical orderings (ICLR 2024).
- `panickssery2024llm`: Demonstrates LLM evaluators recognize and favor their own generations — direct motivation for deterministic grading and LOFO audits (NeurIPS 2024).
- `miller2024adding`: Statistical framework for LLM evals: super-population CIs, clustered standard errors, paired model comparisons, and power analysis (Anthropic, 2024).
- `reuel2024betterbench`: BetterBench — 46-criterion rubric assessing AI benchmark validity, reliability, statistical rigor, and documentation (NeurIPS 2024).
- `glazer2024frontiermath`: FrontierMath (Epoch AI) — strictly held-out private test set and deterministic programmatic verification for contamination-resistant frontier eval (2024).
- `yao2025taubench`: $\tau$-bench — introduces `pass^k` to measure multi-trial reliability rather than average-case performance (ICLR 2025).
- `white2025livebench`: LiveBench — contamination-limited benchmark combining dynamic updates with objective, LLM-judge-free ground-truth grading (ICLR 2025).

---

## Pillar E — Information Theory, Zipf's Law of Abbreviation & Communicative Efficiency

### Core Synthesis (Ready for Introduction & Section 2.5)

Why is inventing a compact, learnable language fundamentally harder than running `zlib` or dropping vowels? Classical information theory and modern quantitative linguistics provide the exact theoretical frame:

- **Channel capacity vs. noisy decoding:** `\citet{shannon1948mathematical}` established that optimal source coding removes redundancy down to entropy $H$, whereas reliable transmission over a noisy channel requires structured redundancy to prevent catastrophic decoding errors. In Codebook Relay, the **three frozen small open-weight LLMs act as capacity-limited, noisy semantic decoders**—which is why an optimal byte compressor like `zlib + base64` achieves high compression yet 0% fidelity (`RCR = 0.667` / near-empty floor).
- **Zipf's Law of Abbreviation & predictability:** `\citet{zipf1949human}` hypothesized that human languages minimize joint speaker–listener effort (the Principle of Least Effort), yielding shorter forms for more frequent meanings. Refining Zipf, `\citet{piantadosi2011word}` showed across 11 languages that word length tracks *average contextual information content (surprisal)* even more strongly than raw unigram frequency.
- **Ambiguity vs. precision & Information Bottleneck:** `\citet{piantadosi2012communicative}` argued that ambiguity can be communicatively efficient *when context disambiguates it*—saving speaker effort without harming recovery. However, in Codebook Relay, every sentence is decoded **in isolation** (1 message per call, zero surrounding discourse context) and must recover exact slot values (including polarity, tense, modality, quantities, and unseen domain entities). Over-aggressive ambiguity—such as omitting markers distinguishing `recipient` from `location` or overloading a delimiter—triggers unrecoverable decoding collisions.
- **Complexity–accuracy Pareto frontier:** Synthesizing decades of cognitive linguistics, `\citet{gibson2019efficiency}` formalize language design as optimizing **communicative efficiency** under joint constraints of speaker effort (message length), listener processing effort (parsing clarity), and code learnability. `\citet{zaslavsky2018efficient}` formalize this via the Information Bottleneck principle, showing that human semantic systems (color naming) lie near the optimal Pareto frontier trading off lexicon complexity against communicative accuracy.

### Bridge to Codebook Relay
Codebook Relay operationalizes Gibson et al.'s efficiency trade-off (`\citet{gibson2019efficiency}`) directly as an LLM benchmark:
- **Speaker effort** $\leftrightarrow$ encoded message length $L_i$ (and rulebook length $\le 3{,}000$ chars).
- **Listener decoding accuracy** $\leftrightarrow$ chance-corrected, per-fact byte-weighted fidelity $F_{\text{chance}}(i)$ across three independent small decoders.
- **Code complexity / learnability constraint** $\leftrightarrow$ bounded one-shot rulebook read zero-shot by 8B–26B open-weight models.
- **Pareto optimality** $\leftrightarrow$ `RCR(i)` (with $\lambda = 1.5$ rigorously ensuring that omitting facts or guessing defaults never beats faithful encoding).

### Pillar E Reference Map (6 Entries)
- `shannon1948mathematical`: Mathematical foundation of entropy, source coding, and reliable transmission over noisy channels (1948).
- `zipf1949human`: Principle of Least Effort and Zipf's Law of Abbreviation balancing speaker brevity and listener effort (1949).
- `piantadosi2011word`: Cross-linguistic proof (11 languages) that word length is optimized for contextual information content / surprisal (PNAS 2011).
- `piantadosi2012communicative`: Explains when ambiguity aids efficiency (with rich context) vs. fails (isolated unambiguous transmission) (Cognition 2012).
- `zaslavsky2018efficient`: Information Bottleneck framing of human linguistic systems on the complexity–accuracy Pareto frontier (PNAS 2018).
- `gibson2019efficiency`: Landmark synthesis of communicative efficiency across lexicon and syntax balancing brevity, clarity, and learnability (*TiCS* 2019).

---

## Positioning & Comparison Table (Closest Benchmarks & Studies)

| Benchmark / Study | Primary Pillar | Task Construct | One-Shot Language Design? | Cross-Family Zero-Shot Transfer? | Deterministic Grading? | Analytical Anti-Gaming Proofs? | Contamination Control? |
|---|---|---|---|---|---|---|---|
| **Neural Lewis Games / NIL** (`lazaridou2017multi`, `li2019ease`, `ren2020compositional`) | A (Emergent Comm.) | Multi-agent referential games trained over thousands of RL/iterated episodes | No (iterative gradient/RL co-training) | Partial (reset/new neural learners in same framework; requires training) | Yes (exact target selection accuracy) | No (empirical length/reset pressures only; anti-efficiency discovered post-hoc) | N/A (synthetic toy referential spaces) |
| **LLM Social Conventions** (`ashery2025emergent`) | A (Emergent Comm.) | Multi-turn naming games in decentralized LLM populations | No (multi-round interactive convergence) | No (homogeneous or paired interaction; no rulebook transfer) | Yes (exact convention string match) | No (observational convergence study) | N/A (arbitrary naming tokens) |
| **Semantic Compression w/ LLMs** (`gilbert2023semantic`) | B (Prompt Comp.) | Prompting an LLM to compress text/code and reconstruct it | Informal (ad-hoc prompt, no bounded spec) | No (same model compresses & decompresses) | Partial (ERE exact; SRE semantic/embedding) | No | No (public text/code samples) |
| **LLMLingua / LLMLingua-2** (`jiang2023llmlingua`, `pan2024llmlingua2`) | B (Prompt Comp.) | Extractive token pruning of existing English prompts | No (prunes existing English; no new language) | Partial (small pruner $\to$ black-box LLM; no novel rulebook learned) | Task-dependent (downstream benchmark metrics) | No | Relies on upstream public benchmarks |
| **Cache-to-Cache (C2C)** (`fu2026cache`) | B (LLM Protocols) | Direct KV-cache projection between heterogeneous LLMs via trained neural fuser | No (continuous latent vectors; requires training fuser) | Partial (heterogeneous models, but requires white-box KV access & trained adapter) | Task-dependent (downstream QA/reasoning) | No | Relies on upstream public benchmarks |
| **CodeAgents** (`yang2025codeagents`) | B (LLM Protocols) | Human-designed codified pseudocode framework for multi-agent reasoning | No (protocol designed by paper authors) | No (fixed human pseudocode spec) | Task-dependent (downstream task success) | No | Relies on upstream public benchmarks |
| **MTOB** (`tanzer2024mtob`) | C (Grammar Induction) | Translating endangered Kalamang from one human-written field grammar book | No (reads fixed human grammar book) | No (single tested model reads human book) | Yes (chrF surface metric) | No | Strong (endangered language, near-zero web text) |
| **LINGOLY / LINGOLY-TOO** (`bean2024lingoly`, `khouja2026lingolytoo`) | C (Metalinguistic) | Solving Linguistics Olympiad deduction puzzles (with orthographic obfuscation in TOO) | No (deduces fixed natural-language rules) | No (single-model puzzle solving) | Yes (exact/normalized string match) | Partial (no-context baseline & obfuscation) | Strong (low-resource/extinct + obfuscated templates) |
| **ConlangCrafter / IASC** (`alper2026conlangcrafter`, `taguchi2026creating`) | C (Conlang Gen.) | Multi-hop/agentic pipelines prompting LLMs to build full conlangs (phonology–syntax) | Multi-hop pipeline (not one-shot compression spec) | No (no independent small-model decoding benchmark) | Partial (rule/typology checks + LLM/linguistic evaluation) | No | Synthetic generation (no hidden factual test set) |
| **ConlangBench** (`jeong2026conlangbench`) | C (Conlang Eval) | Evaluating LLM translation/learning on 21 existing human-authored conlangs | No (fixed human conlangs) | No (single-model eval / from-scratch training) | Yes (translation / perplexity metrics) | No | Partial (existing public conlangs, some rare) |
| **CipherBench** (`handa2024cipherbench`) | C (Ciphers) | Decoding common, uncommon, and novel ciphers (linked to safety jailbreaks) | No (fixed/author-defined ciphers) | No (single-model decryption) | Yes (decryption accuracy) | No | Partial (includes newly constructed ciphers) |
| **LiveBench / $\tau$-bench** (`white2025livebench`, `yao2025taubench`) | D (Eval Methods) | Dynamic contamination-limited tasks (LiveBench) / tool-agent reliability with `pass^k` ($\tau$-bench) | No (general reasoning / agent tasks) | No (single model; $\tau$-bench uses simulated user) | Yes (objective programmatic / DB state verification) | No (not a compression metric) | Strong in LiveBench (monthly refresh); static in $\tau$-bench |
| **Codebook Relay (Ours)** | **A–E Bridge** | **One-shot compact ASCII language + $\le 3{,}000$-char rulebook taught cold to 3 small open-weight decoders to recover 16 atomic facts** | **Yes** (blind Call 1 design, 5 independent rulebooks) | **Yes** (3 frozen unrelated open-weight labs; LOFO audited) | **Yes** (100% pure-Python 16-slot normalizer + 2-of-3 majority; zero LLM judge) | **Yes** (per-fact byte-span weighting + unclamped chance correction + offline red-team proofs) | **Yes** (private test/seed holdout, pre-run SHA-256 commitment, hidden-domain & naturalistic strata, per-run shuffling) |

---

## Differentiation & Honest Scope Boundaries (Pre-Emptive Reviewer Defense)

To pre-empt common reviewer misunderstandings in `cs.CL` / `cs.AI`, the paper should explicitly address the following eight potential points of confusion and scope boundaries:

### 1. "Isn't this just prompt compression (like LLMLingua or Selective Context)?"
- **Clear distinction:** Prompt compressors (`\citet{jiang2023llmlingua,pan2024llmlingua2,li2023compressing}`) take an existing English prompt and prune redundant tokens while keeping the text readable as degraded English; they never ask an LLM to *invent a formal notation and write a standalone specification* that transfers across unseen technical domains.
- **Empirical separation built into the benchmark:** Codebook Relay explicitly tests this distinction via **`Spec Lift`** (`RCR_with_spec - RCR_no_spec`), the **3-line English shorthand baseline**, and the **boilerplate-stripped baseline**. A model that merely drops English filler words gets near-zero `Spec Lift` (e.g., `gpt-6.2-sol` at `+0.053`), whereas genuine codebook designers gain `+0.75` to `+0.85` RCR strictly from their rulebook being read by the decoders.

### 2. "Isn't this just LLM conlang generation (like ConlangCrafter or Taguchi & Sproat's IASC)?"
- **Clear distinction:** ConlangCrafter (`\citet{alper2026conlangcrafter}`) and IASC (`\citet{taguchi2026creating}`) study artistic/typological language construction (phonology, morphology, syntax) through multi-hop pipelines and evaluate linguistic realism or grammatical rule adherence. They do *not* impose a hard compression–fidelity objective or test whether unrelated, smaller frozen LLMs can learn the language cold from a 3,000-character rulebook to decode unseen structured facts with zero-shot exactness.
- **Complementary construct:** ConlangCrafter/IASC measure *linguistic/typological creativity*; Codebook Relay measures *functional protocol engineering, communicative efficiency, and pedagogical clarity*.

### 3. "You claim 'zero LLM judge,' yet you run 3 open-weight LLMs as decoders—isn't that LLM-as-a-judge in disguise?"
- **Crucial methodological distinction:** In LLM-as-a-judge (`\citet{zheng2023judging,panickssery2024llm}`), an LLM reads an output and *subjectively scores its quality* (creating verbosity, position, and self-preference biases). In Codebook Relay, the 3 open-weight LLMs are **not evaluators—they are the communication channel (the learners/receivers)**, analogous to the user simulator in $\tau$-bench (`\citet{yao2025taubench}`) or a human learner in an iterated-learning experiment (`\citet{kirby2015compression}`). They never see the ground-truth English sentence or assign any score; they solely parse an encoded message into a 16-slot JSON record. All grading of that JSON against ground truth is **100% deterministic pure Python**.
- **Residual channel-bias control:** Could a frontier model's notation still happen to align better with a decoder from its own lab (e.g., Gemini $\to$ Gemma)? Yes—which is precisely why we lock a **3-lab open-weight panel** (Qwen, Google Gemma, Mistral), require **2-of-3 majority**, validate near-ceiling plain-English/paraphrase parity across all three decoders, and report **Leave-Own-Family-Out (LOFO)** non-family scores as a mandatory diagnostic.

### 4. "Why measure compression in ASCII bytes rather than BPE tokens or bits?"
- **Honest rationale + dual reporting:** There is no universal tokenizer across model families—Qwen, Gemma, and Mistral each use distinct BPE vocabularies, and frontier models use proprietary tokenizers. Printable ASCII byte length (`0x20–0x7E`) provides a **tokenizer-agnostic, deterministic, architecture-neutral** channel metric with clean analytical properties for per-fact byte-span weighting.
- **Honest caveat:** Dense punctuation/sigil notations can achieve strong ASCII byte compression while *inflating* BPE token counts on specific tokenizers (splitting single ASCII characters into separate tokens). Therefore, the paper should explicitly acknowledge this trade-off and report **offline BPE Token-RCR** alongside headline ASCII Byte-RCR (using the actual open-weight decoder tokenizers / `tiktoken`) to expose any byte-vs-token divergence transparently.

### 5. "Isn't a 16-slot semantic frame too narrow compared to open-ended human language?"
- **Honest scope boundary (own it directly):** Codebook Relay does **not** claim to measure open-ended natural-language expressivity, pragmatics, metaphor, discourse coherence, or spoken phonology. It intentionally scopes the semantic domain to **rich factual event records** (actors, actions, polarity, tense, modality, quantities/units, objects, recipients, locations, temporal relations/dates, and causal/conditional/threshold subordinate clauses) across core, hidden technical, and naturalistic strata.
- **Why this boundary is scientifically necessary:** Without a well-defined ground-truth atomic fact schema and known slot priors, it is impossible to perform **deterministic judge-free grading**, **analytical unclamped chance correction**, or **mathematical anti-gaming proofs** (proving that deleting any fact or abstaining strictly lowers score). Open-ended discourse compression with verifiable semantics remains an open direction for future work.

### 6. "Isn't the benchmark sensitive to the choice of $\lambda = 1.5$ and the specific 3-decoder panel?"
- **Pre-emptive defense:**
  - $\lambda = 1.5$ is not arbitrary: it guarantees analytically that empty messages score strictly below Plain English ($1/1.5 = 0.667 < 1.000$) and that dropping any active fact costs $1.5\times$ its English byte span (always a net loss). Furthermore, the paper reports a full **$\lambda$-sensitivity sweep** ($\lambda \in \{1.0, 1.25, 1.5, 2.0, 3.0\}$ with Spearman $\rho$ and Kendall $\tau$) demonstrating rank stability.
  - Because all model specs and encoded messages are archived locally, the harness supports **zero-cost offline replayability** onto alternative or stronger open-weight decoder panels (e.g., a secondary 3-lab panel or 24B–70B decoders) without re-calling frontier models.

### 7. "Why one-shot blind language design instead of multi-turn interactive negotiation?"
- **Clear construct isolation:** Interactive negotiation (`\citet{ashery2025emergent}`) tests multi-turn adaptation and error repair; Codebook Relay intentionally isolates **zero-shot pedagogical foresight**—can a model anticipate ambiguity, edge cases, and unseen domains *before* observing decoder failures, and communicate its specification clearly in one shot? Interactive multi-turn protocol co-evolution is a natural extension but a distinct capability.

### 8. "Could models just memorize template boilerplate patterns from the 20 dev examples?"
- **Pre-emptive defense:** This is explicitly tested and bounded via three v1.0 mechanisms: (i) **16+ diverse templates including zero-boilerplate and passive constructions**, (ii) a **boilerplate-stripped deterministic baseline** quantifying exactly how much compression comes from removing framing prose vs. inventing a language, and (iii) **disjoint hidden technical domains (5 unseen domains) + a naturalistic non-template holdout stratum**, verifying that strong rulebooks generalize cleanly beyond dev-set phrasing.
