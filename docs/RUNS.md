# Run

<!-- Generato da scripts/run_index.py. Non modificare a mano: rigenerare. -->

Ogni riga e' una run con manifest in `results/`. Il tag punta al commit a
cui la run e' girata: `git checkout <tag>` riporta quel codice. **sporco**
vuol dire modifiche non committate al momento della run; **fuori branch**
che il commit sopravvive solo grazie al tag; **superata** che la run sta
sotto `results/_superseded/`. Le decisioni sono solo quelle citate nel
manifest. Le run rimaste sul cluster non compaiono finche' il loro
manifest non e' copiato qui.

| Data | RQ | Esperimento | run_id | Commit | Tag | Stato | Decisioni |
|---|---|---|---|---|---|---|---|
| 2026-08-07 | rq3 | claim_syntax_measurement | `claim_syntax_measurement-e989273742ff` | `5df0b04` | `run/claim_syntax_measurement/5df0b04` | sporco |  |
| 2026-08-29 | corpus | corpus_stats | `corpus_stats-c0b1704cb82e` | `0fc38a6` | `run/corpus_stats/0fc38a6` | sporco |  |
| 2026-09-08 | rq3 | rq3_umath_final | `3a3e695b3767` | `37689e4` | `run/rq3_umath_final/37689e4` |  |  |
| 2026-09-09 | rq3 | rq3_ugmath_final | `d5c72dd5877f` | `78b2637` | `run/rq3_ugmath_final/78b2637` |  |  |
| 2026-09-12 | rq1 | rq1_chunking_baseline_fixed | `f72d4a9c50f9` | `1ac0171` | `run/rq1_chunking_baseline_fixed/1ac0171` |  | D79 |
| 2026-09-12 | rq1 | rq1_chunking_unit_atomic | `fcbb7d916d05` | `1ac0171` | `run/rq1_chunking_unit_atomic/1ac0171` |  | D79 |
| 2026-09-12 | rq1 | rq1_chunking_unit_couples | `a5dfca6ee842` | `1ac0171` | `run/rq1_chunking_unit_couples/1ac0171` |  | D79 |
| 2026-09-12 | rq1 | rq1_chunking_unit_overflow | `9d744a22e3fb` | `1ac0171` | `run/rq1_chunking_unit_overflow/1ac0171` |  | D75, D79 |
| 2026-09-12 | rq1 | rq1_chunking_baseline_fixed_no_overlap | `40d6e27608cb` | `1ac0171` | `run/rq1_chunking_baseline_fixed_no_overlap/1ac0171` |  | D79 |
| 2026-09-12 | rq1 | rq1_chunking_unit_atomic_matched_fill | `d5584fd56ba1` | `1ac0171` | `run/rq1_chunking_unit_atomic_matched_fill/1ac0171` |  | D79 |
| 2026-09-12 | rq1 | retrieval_v2_headers_baseline_fixed | `f785a35db00e` | `8e8f3ec` | `run/retrieval_v2_headers_baseline_fixed/8e8f3ec` |  | D79 |
| 2026-09-12 | rq1 | retrieval_v2_headers_unit_atomic | `fb7c203f0964` | `8e8f3ec` | `run/retrieval_v2_headers_unit_atomic/8e8f3ec` |  | D79 |
| 2026-09-12 | rq1 | retrieval_v2_headers_unit_couples | `9e01d4f767dd` | `8e8f3ec` | `run/retrieval_v2_headers_unit_couples/8e8f3ec` |  | D79 |
| 2026-09-12 | rq1 | retrieval_v2_headers_unit_overflow | `7de91f21e111` | `8e8f3ec` | `run/retrieval_v2_headers_unit_overflow/8e8f3ec` |  | D79 |
| 2026-09-12 | rq1 | retrieval_v2_bm25_baseline_fixed | `8219460cae1d` | `8e8f3ec` | `run/retrieval_v2_bm25_baseline_fixed/8e8f3ec` |  | D79 |
| 2026-09-12 | rq1 | retrieval_v2_hybrid_baseline_fixed | `2c7ce592bc31` | `8e8f3ec` | `run/retrieval_v2_hybrid_baseline_fixed/8e8f3ec` |  | D79 |
| 2026-09-12 | rq1 | retrieval_v2_hybrid_headers_baseline_fixed | `33d0d556ce9c` | `8e8f3ec` | `run/retrieval_v2_hybrid_headers_baseline_fixed/8e8f3ec` |  | D79 |
| 2026-09-13 | rq1 | retrieval_v2_query_reformulation | `d12f7678067d` | `a9ed665` | `run/retrieval_v2_query_reformulation/a9ed665` |  | D99 |
| 2026-09-13 | rq1 | retrieval_v2_query_baseline_fixed | `d1c3c907e193` | `a9ed665` | `run/retrieval_v2_query_baseline_fixed/a9ed665` |  | D99 |
| 2026-09-13 | rq1 | retrieval_v2_query_unit_atomic | `40dfcda760a4` | `a9ed665` | `run/retrieval_v2_query_unit_atomic/a9ed665` |  | D99 |
| 2026-09-13 | rq1 | retrieval_v2_query_unit_couples | `651d41f4114a` | `a9ed665` | `run/retrieval_v2_query_unit_couples/a9ed665` |  | D99 |
| 2026-09-13 | rq1 | retrieval_v2_query_unit_overflow | `54cc16f2e427` | `a9ed665` | `run/retrieval_v2_query_unit_overflow/a9ed665` |  | D99 |
| 2026-09-13 | rq1 | retrieval_v2_query_baseline_fixed | `b75eac39e08c` | `bbafe82` | `run/retrieval_v2_query_baseline_fixed/bbafe82` |  | D79, D99 |
| 2026-09-13 | rq1 | retrieval_v2_query_unit_atomic | `778ac68a4564` | `bbafe82` | `run/retrieval_v2_query_unit_atomic/bbafe82` |  | D79, D99 |
| 2026-09-13 | rq1 | retrieval_v2_query_unit_couples | `50ffc584623e` | `bbafe82` | `run/retrieval_v2_query_unit_couples/bbafe82` |  | D79, D99 |
| 2026-09-13 | rq1 | retrieval_v2_query_unit_overflow | `a8392b8a7d86` | `bbafe82` | `run/retrieval_v2_query_unit_overflow/bbafe82` |  | D79, D99 |
| 2026-09-14 | rq1 | rq1_embedder_baseline_fixed | `69de3fc50d5c` | `55c4271` | `run/rq1_embedder_baseline_fixed/55c4271` |  |  |
| 2026-09-14 | rq1 | rq1_embedder_unit_atomic | `dde9dc624de3` | `55c4271` | `run/rq1_embedder_unit_atomic/55c4271` |  |  |
| 2026-09-14 | rq1 | rq1_embedder_unit_couples | `6015b9a699eb` | `55c4271` | `run/rq1_embedder_unit_couples/55c4271` |  |  |
| 2026-09-14 | rq1 | rq1_embedder_unit_overflow | `b60f71949e23` | `55c4271` | `run/rq1_embedder_unit_overflow/55c4271` |  | D75 |
| 2026-09-15 | rq4 | rq4_corpus_tokens | `rq4_corpus_tokens-166ad637c5fb` | `c2c4b2e` | `run/rq4_corpus_tokens/c2c4b2e` | sporco |  |
| 2026-09-15 | rq4 | rq4_long_context | `88c277229c91` | `f958b24` | `run/rq4_long_context/f958b24` |  | D1 |
| 2026-09-15 | rq4 | rq4_long_context | `584ca1e0125a` | `f958b24` | `run/rq4_long_context/f958b24` |  | D1 |
| 2026-09-15 | rq5 | rq5_nemotron_no_retrieval | `5e46c85d51f0` | `f958b24` | `run/rq5_nemotron_no_retrieval/f958b24` |  | D1 |
| 2026-09-15 | rq4 | rq4_long_context | `6362149180c1` | `f958b24` | `run/rq4_long_context/f958b24` |  | D1 |
| 2026-09-15 | rq4 | rq4_long_context | `72242a695d90` | `f958b24` | `run/rq4_long_context/f958b24` |  | D1 |
| 2026-09-15 | rq5 | rq5_small_open_retrieval | `31e14df71d30` | `280b786` | `run/rq5_small_open_retrieval/280b786` |  | D1, D79 |
| 2026-09-16 | rq5 | rq5_small_open_no_retrieval | `8232f87d623d` | `280b786` | `run/rq5_small_open_no_retrieval/280b786` | superata | D1 |
| 2026-09-16 | rq5 | rq5_small_open_retrieval | `81a440993a39` | `280b786` | `run/rq5_small_open_retrieval/280b786` |  | D1, D79 |
| 2026-09-16 | rq5 | rq5_small_open_no_retrieval | `34e994311c83` | `280b786` | `run/rq5_small_open_no_retrieval/280b786` | superata | D1 |
| 2026-09-18 | rq2 | rq2_agentic_verify_regenerate | `03bb80d1f462` | `7c007f9` | `run/rq2_agentic_verify_regenerate/7c007f9` |  | D1 |
| 2026-09-18 | rq2 | rq2_agentic_agent_verifies | `2278e574840f` | `7c007f9` | `run/rq2_agentic_agent_verifies/7c007f9` |  | D1, D120 |
| 2026-09-18 | rq2 | rq2_agentic_verify_regenerate | `0fa5d3df95a1` | `583b91d` | `run/rq2_agentic_verify_regenerate/583b91d` |  | D1 |
| 2026-09-18 | rq2 | rq2_agentic_agent_verifies | `5157061eba95` | `583b91d` | `run/rq2_agentic_agent_verifies/583b91d` |  | D1, D120 |
| 2026-09-19 | rq2 | rq2_fixed_pipeline_control | `9f8c1ea01b6e` | `d55f5a8` | `run/rq2_fixed_pipeline_control/d55f5a8` |  | D1, D79 |
| 2026-09-19 | rq2 | rq2_agentic_verify_regenerate | `eba459f770aa` | `d55f5a8` | `run/rq2_agentic_verify_regenerate/d55f5a8` |  | D1 |
| 2026-09-19 | rq2 | rq2_agentic_verify_regenerate | `9dadaf986cb4` | `d55f5a8` | `run/rq2_agentic_verify_regenerate/d55f5a8` |  | D1 |
| 2026-09-19 | rq2 | rq2_agentic_agent_verifies | `f35eb38b69df` | `d55f5a8` | `run/rq2_agentic_agent_verifies/d55f5a8` |  | D1, D120 |
| 2026-09-26 | rq5 | rq5_commercial_no_retrieval | `16762618a274` | `4c94951` | `run/rq5_commercial_no_retrieval/4c94951` |  | D1 |
| 2026-09-26 | rq5 | rq5_commercial_no_retrieval | `091babaf0991` | `4c94951` | `run/rq5_commercial_no_retrieval/4c94951` |  | D1 |
| 2026-09-26 | rq5 | rq5_commercial_no_retrieval | `57e20dd00ce5` | `4c94951` | `run/rq5_commercial_no_retrieval/4c94951` |  | D1 |
| 2026-09-26 | rq5 | rq5_commercial_retrieval | `5ce17d333e35` | `4c94951` | `run/rq5_commercial_retrieval/4c94951` |  | D1, D79 |
| 2026-09-26 | rq5 | rq5_commercial_retrieval | `dafea7f87822` | `4c94951` | `run/rq5_commercial_retrieval/4c94951` |  | D1, D79 |
| 2026-09-27 | didactic | didactic_result | `didactic_result-1f7f8d08665c` | `9806360` | `run/didactic_result/9806360` |  |  |
| 2026-09-27 | alignment | automatic_coding_result | `automatic_coding_result-de8a758bc11f` | `9806360` | `run/automatic_coding_result/9806360` |  |  |
| 2026-09-27 | alignment | alignment_result | `alignment_result-bb759c47ff68` | `9806360` | `run/alignment_result/9806360` |  |  |
| 2026-09-28 | rq5 | rq5_qwen3_no_retrieval | `4415fe6705a2` | `699ec4b` | `run/rq5_qwen3_no_retrieval/699ec4b` |  | D1, D131 |
| 2026-09-28 | rq5 | rq5_small_open_no_retrieval | `178cd9edd704` | `699ec4b` | `run/rq5_small_open_no_retrieval/699ec4b` |  | D1 |
| 2026-09-28 | rq5 | rq5_qwen3_retrieval | `a0384ecba434` | `699ec4b` | `run/rq5_qwen3_retrieval/699ec4b` |  | D1, D79, D131 |
| 2026-09-28 | rq5 | rq5_small_open_no_retrieval | `0926ad70bc8c` | `699ec4b` | `run/rq5_small_open_no_retrieval/699ec4b` |  | D1 |
| 2026-09-29 | corpus | corpus_stats | `corpus_stats-708c6f5e4707` | `afe7e6d` | `run/corpus_stats/afe7e6d` |  |  |
| 2026-09-29 | rq3 | rq3_gal_final | `996eef25eaf4` | `37689e4` | `run/rq3_gal_final/37689e4` |  | D136 |
| 2026-09-29 | rq1 | rq1_downstream_baseline_fixed | `09e02c505814` | `9158b41` | `run/rq1_downstream_baseline_fixed/9158b41` |  | D1, D79, D136 |
| 2026-09-29 | rq1 | rq1_downstream_baseline_fixed | `576c87131582` | `78b2637` | `run/rq1_downstream_baseline_fixed/78b2637` |  | D1, D79, D136 |
| 2026-09-29 | rq1 | rq1_downstream_baseline_fixed | `8db226e68d72` | `443a745` | `run/rq1_downstream_baseline_fixed/443a745` |  | D1, D79, D136 |
| 2026-09-29 | rq1 | rq1_downstream_baseline_fixed | `295e423481fb` | `55c4271` | `run/rq1_downstream_baseline_fixed/55c4271` |  | D1, D79, D136 |
| 2026-09-29 | rq1 | rq1_downstream_baseline_fixed | `fa21edcda8f2` | `443a745` | `run/rq1_downstream_baseline_fixed/443a745` |  | D1, D79, D136 |
| 2026-09-29 | rq1 | rq1_downstream_unit_atomic | `97b7ee4cc2a6` | `9158b41` | `run/rq1_downstream_unit_atomic/9158b41` |  | D1, D79, D136 |
| 2026-09-29 | rq1 | rq1_downstream_unit_atomic | `e49e2285f923` | `443a745` | `run/rq1_downstream_unit_atomic/443a745` |  | D1, D79, D136 |
| 2026-09-29 | rq1 | rq1_downstream_unit_atomic | `76d7dbdeac01` | `443a745` | `run/rq1_downstream_unit_atomic/443a745` |  | D1, D79, D136 |
| 2026-09-29 | rq1 | rq1_downstream_unit_atomic | `c42ce5123b22` | `78b2637` | `run/rq1_downstream_unit_atomic/78b2637` |  | D1, D79, D136 |
| 2026-09-29 | rq1 | rq1_downstream_unit_atomic | `941c370f5e97` | `55c4271` | `run/rq1_downstream_unit_atomic/55c4271` |  | D1, D79, D136 |
| 2026-09-29 | rq1 | rq1_downstream_unit_couples | `0931704d4a88` | `4abd0d2` | `run/rq1_downstream_unit_couples/4abd0d2` |  | D1, D79, D136 |
| 2026-09-29 | rq1 | rq1_downstream_unit_couples | `720d3cae5bea` | `443a745` | `run/rq1_downstream_unit_couples/443a745` |  | D1, D79, D136 |
| 2026-09-29 | rq1 | rq1_downstream_unit_couples | `bc75f9e059b7` | `9158b41` | `run/rq1_downstream_unit_couples/9158b41` |  | D1, D79, D136 |
| 2026-09-29 | rq1 | rq1_downstream_unit_couples | `49c26ce4cbfb` | `78b2637` | `run/rq1_downstream_unit_couples/78b2637` |  | D1, D79, D136 |
| 2026-09-29 | rq1 | rq1_downstream_unit_couples | `8c6193e818bc` | `55c4271` | `run/rq1_downstream_unit_couples/55c4271` |  | D1, D79, D136 |
| 2026-09-29 | rq1 | rq1_downstream_unit_overflow | `24528ddd1214` | `4abd0d2` | `run/rq1_downstream_unit_overflow/4abd0d2` |  | D1, D75, D79, D136 |
| 2026-09-29 | rq1 | rq1_downstream_unit_overflow | `acd75b275526` | `443a745` | `run/rq1_downstream_unit_overflow/443a745` |  | D1, D75, D79, D136 |
| 2026-09-29 | rq1 | rq1_downstream_unit_overflow | `1bdefd786cb8` | `78b2637` | `run/rq1_downstream_unit_overflow/78b2637` |  | D1, D75, D79, D136 |
| 2026-09-29 | rq1 | rq1_downstream_unit_overflow | `04eed1e23e7e` | `9158b41` | `run/rq1_downstream_unit_overflow/9158b41` |  | D1, D75, D79, D136 |
| 2026-09-29 | rq1 | rq1_downstream_unit_overflow | `42c716afcdac` | `55c4271` | `run/rq1_downstream_unit_overflow/55c4271` |  | D1, D75, D79, D136 |
| 2026-09-29 | rq5 | rq5_nemotron_retrieval | `b9e5094baf62` | `f958b24` | `run/rq5_nemotron_retrieval/f958b24` |  | D1, D79, D136 |
| 2026-09-29 | rq2 | rq2_report | `rq2_report-220c08e02b51` | `118cc61` | `run/rq2_report/118cc61` |  |  |
| 2026-09-29 | rq4 | rq4_report | `rq4_report-c10d56ea2c73` | `118cc61` | `run/rq4_report/118cc61` |  | D115 |
| 2026-09-29 | rq5 | rq5_report | `rq5_report-13e44a52c717` | `118cc61` | `run/rq5_report/118cc61` |  |  |
| 2026-09-29 | rq1 | rq1_downstream_baseline_fixed | `49a2c6b9e836` | `32c60de` | `run/rq1_downstream_baseline_fixed/32c60de` |  | D1, D101 |
| 2026-09-29 | rq4 | rq4_discordant | `rq4_discordant-31ece187518d` | `d8dd91e` | `run/rq4_discordant/d8dd91e` |  | D115 |
| 2026-09-29 | rq2+rq4 | paired_tests | `bc888d7abbcf` | `8282977` | `run/paired_tests/8282977` |  | D115, D121 |
| 2026-10-01 | rq5 | rq5_nemotron_no_retrieval_repeat | `33d27fd1ef86` | `58290ea` | `run/rq5_nemotron_no_retrieval_repeat/58290ea` |  | D1 |
| 2026-10-02 | rq5 | run_variability | `7586c03ac0df` | `8ee7958` | `run/run_variability/8ee7958` |  |  |
