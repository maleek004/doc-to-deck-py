# Judge calibration: gemini (gemini-2.5-flash), rubric r1

30 of 30 labelled cards judged.

| Criterion | Exact | Within 1 | Mean abs diff | Human mean | Judge mean | Pass/fail κ |
|---|---|---|---|---|---|---|
| faithful | 100% | 100% | 0.00 | 5.00 | 5.00 | n/a |
| atomic | 87% | 90% | 0.23 | 4.87 | 4.83 | -0.07 |
| unambiguous | 83% | 83% | 0.33 | 4.67 | 5.00 | 0.00 |
| worth | 67% | 83% | 0.50 | 4.80 | 4.70 | -0.09 |

## Two or more points apart

- **compound-interest** atomic: you 5, judge 3. 'What is the rule of 72 used to estimate?'
  - Judge: The card accurately describes the rule of 72 and its purpose, including a relevant example from the text. The answer is a bit long for an atomic fact.
- **compound-interest** worth: you 5, judge 3. 'What is the APY of a loan at 12% APR compounded monthly?'
  - Judge: This card asks for a specific example calculation provided in the text. It is a very specific detail rather than a general principle.
- **compound-interest** worth: you 3, judge 5. 'What does the variable P represent in the compound interest formula A = P(1 + r/n)^(nt)?'
  - Judge: This card accurately asks for and provides the definition of 'P' from the formula given in the source text.
- **http-caching** atomic: you 3, judge 5. 'How do fingerprinted file names let assets have long lifetimes and still update quickly?'
  - Judge: The card accurately explains the mechanism of fingerprinted file names for cache busting, including the example and the role of the HTML page.
- **http-caching** unambiguous: you 3, judge 5. 'How do fingerprinted file names let assets have long lifetimes and still update quickly?'
  - Judge: The card accurately explains the mechanism of fingerprinted file names for cache busting, including the example and the role of the HTML page.
- **http-caching** worth: you 3, judge 5. 'Does the no-cache directive forbid storing a response?'
  - Judge: The card correctly clarifies the common confusion between `no-cache` and `no-store`, explaining the function of each.
- **http-caching** unambiguous: you 3, judge 5. 'How does the no-cache directive differ from no-store?'
  - Judge: This card clearly distinguishes between `no-cache` and `no-store`, providing the correct function and use case for each.
- **http-caching** worth: you 3, judge 5. 'How does the no-cache directive differ from no-store?'
  - Judge: This card clearly distinguishes between `no-cache` and `no-store`, providing the correct function and use case for each.
- **http-caching** unambiguous: you 3, judge 5. 'What does the server return when a revalidated response has not changed?'
  - Judge: The card accurately describes the server's response to a revalidation request when the content has not changed, including the status code and the impact on network traffic.
- **roman-republic** worth: you 5, judge 3. 'In what year did Rome destroy the city of Carthage at the end of the third Punic War?'
  - Judge: This card accurately extracts a specific date and event from the source text, making it a good factual recall card.
- **roman-republic** atomic: you 5, judge 3. 'How many consuls were elected each year in the Roman Republic, and how could one check the other?'
  - Judge: The card asks two distinct questions that are closely related and answered together, making the answer slightly longer than ideal for a single atomic fact.
- **sql-joins** unambiguous: you 3, judge 5. 'What does a full outer join keep that an inner join does not?'
  - Judge: The card correctly identifies what a full outer join keeps that an inner join does not, and provides specific examples from the source.
- **sql-joins** unambiguous: you 3, judge 5. 'What does a cross join produce, and how many rows do 3 customers and 4 orders give?'
  - Judge: The card accurately defines a cross join and correctly calculates the number of rows for the given example.
