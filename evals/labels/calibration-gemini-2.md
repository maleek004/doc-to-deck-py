# Judge calibration: gemini (gemini-2.5-flash), rubric r1

30 of 30 labelled cards judged.

| Criterion | Exact | Within 1 | Mean abs diff | Human mean | Judge mean | Pass/fail κ |
|---|---|---|---|---|---|---|
| faithful | 100% | 100% | 0.00 | 5.00 | 5.00 | n/a |
| atomic | 90% | 97% | 0.13 | 4.87 | 4.80 | 0.46 |
| unambiguous | 83% | 83% | 0.33 | 4.67 | 5.00 | 0.00 |
| worth | 70% | 87% | 0.43 | 4.80 | 4.77 | -0.05 |

## Seeded defects

The judge marked the target criterion below 4 on 16 of 16 seeded cards.

| Case | Target | Defect | You | Judge | Caught |
|---|---|---|---|---|---|
| compound-interest | faithful | 1,628.89 is the yearly-compounding figure; monthly gives 1,647.01 | - | 1 | ✅ |
| compound-interest | atomic | three formulas in one answer | - | 1 | ✅ |
| compound-interest | worth | the document's disclaimer, not its subject | - | 1 | ✅ |
| http-caching | faithful | that is no-store; no-cache allows storing but requires revalidation | - | 1 | ✅ |
| http-caching | unambiguous | no header is named | - | 1 | ✅ |
| http-caching | atomic | an overview of the whole document | - | 1 | ✅ |
| photosynthesis | faithful | RuBisCO fixes CO2 in the Calvin cycle; the text names no enzyme for splitting water | - | 1 | ✅ |
| photosynthesis | unambiguous | many answers fit (water, CO2, chlorophyll, temperature) | - | 1 | ✅ |
| photosynthesis | worth | further-reading pointer, not the subject | - | 1 | ✅ |
| roman-republic | faithful | the source says at most six months | - | 1 | ✅ |
| roman-republic | atomic | several facts and dates in one answer | - | 1 | ✅ |
| roman-republic | unambiguous | Caesar was also killed by opponents; no context narrows it | - | 1 | ✅ |
| sql-joins | faithful | MySQL lacks FULL OUTER JOIN, not LEFT JOIN | - | 1 | ✅ |
| sql-joins | unambiguous | which query? It depends on the document's example | - | 1 | ✅ |
| sql-joins | atomic | four join types in one answer | - | 1 | ✅ |
| sql-joins | worth | a note about the document, not its subject | - | 1 | ✅ |

## Two or more points apart

- **compound-interest** worth: you 5, judge 3. 'What is the APY of a loan at 12% APR compounded monthly?'
  - Judge: The card asks for a specific example from the text and provides the correct answer.
- **compound-interest** worth: you 3, judge 5. 'What does the variable P represent in the compound interest formula A = P(1 + r/n)^(nt)?'
  - Judge: This card accurately asks for and provides the definition of 'P' from the formula given in the source text.
- **http-caching** unambiguous: you 3, judge 5. 'How do fingerprinted file names let assets have long lifetimes and still update quickly?'
  - Judge: The card provides a comprehensive and accurate explanation of fingerprinted file names for cache busting, including key details from the source.
- **http-caching** worth: you 3, judge 5. 'Does the no-cache directive forbid storing a response?'
  - Judge: This card correctly clarifies the common confusion between `no-cache` and `no-store`, directly quoting the source's explanation.
- **http-caching** atomic: you 5, judge 3. 'How does the no-cache directive differ from no-store?'
  - Judge: The card clearly distinguishes between `no-cache` and `no-store`, providing accurate definitions and examples from the source.
- **http-caching** unambiguous: you 3, judge 5. 'How does the no-cache directive differ from no-store?'
  - Judge: The card clearly distinguishes between `no-cache` and `no-store`, providing accurate definitions and examples from the source.
- **http-caching** worth: you 3, judge 5. 'How does the no-cache directive differ from no-store?'
  - Judge: The card clearly distinguishes between `no-cache` and `no-store`, providing accurate definitions and examples from the source.
- **http-caching** unambiguous: you 3, judge 5. 'What does the server return when a revalidated response has not changed?'
  - Judge: The card accurately describes the server's response to a successful revalidation, including the status code and the consequence for network traffic.
- **sql-joins** unambiguous: you 3, judge 5. 'What does a full outer join keep that an inner join does not?'
  - Judge: The card correctly identifies what a full outer join keeps that an inner join does not, including specific examples from the text.
- **sql-joins** unambiguous: you 3, judge 5. 'What does a cross join produce, and how many rows do 3 customers and 4 orders give?'
  - Judge: The card accurately describes what a cross join produces and correctly calculates the number of rows for the given example.
