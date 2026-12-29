# Manual review of the generated answers

Reviewed on 2026-12-29 by Claude (AI assistant), comparing each answer with the source passages. This is one reviewer's
judgement, not an independent legal or medical check.

**Rule:** an answer is *fully correct* if it is true to the source, answers the question, and leaves out nothing that
would change what a reader does. The same rule was used for both models. Refusals are not scored here.

| Model | Fully correct | Arabic | English |
|---|---|---|---|
| `qwen2.5:3b` | 12 of 16 | 7 of 10 | 5 of 6 |
| `qwen2.5:7b` | 14 of 17 | 6 of 8 | 8 of 9 |

## Verdicts

| ID | 3B | 7B |
|---|---|---|
| ar-01 | correct | correct |
| ar-02 | correct | correct |
| ar-03 | **incomplete** | refused (over-refusal) |
| ar-04 | **incomplete** | **incomplete** |
| ar-05 | **wrong** | refused (the penalty article was not retrieved) |
| ar-06 | correct | correct |
| ar-07 | correct | correct |
| ar-08 | correct | correct |
| ar-09 | correct | correct |
| ar-10 | correct | **wrong** |
| en-01 | correct | correct |
| en-02 | **incomplete** | correct |
| en-03 | refused (over-refusal) | correct |
| en-04 | refused (over-refusal) | **incomplete** |
| en-05 | refused (over-refusal) | correct |
| en-06 | refused (passage not retrieved) | refused (passage not retrieved) |
| en-07 | correct | correct |
| en-08 | correct | correct |
| en-09 | correct | correct |
| en-10 | correct | correct |

## Problems found

**3B**

- **ar-03**, may data be collected without consent? Answered only "لا" (no). Article 2 also allows the cases permitted
  by law.
- **ar-04**, conditions for sensitive data: gave the general conditions of Article 3 and the guardian's consent for
  children, but not the Center's licence or the written, explicit consent required by Article 12.
- **ar-05**, penalty for disclosing sensitive data: stated the prohibition, not the penalty. Article 41 was not retrieved.
- **en-02**, maximum GDPR fine: gave EUR 20 million without "or 4% of worldwide annual turnover, whichever is higher".

**7B**

- **ar-04**: now includes the written, explicit consent, but still leaves out the Center's licence.
- **ar-10**, the UHC index: answered "27%". The index rose from 54 to 71.
- **en-04**, health data under the GDPR: named some permitted purposes, but not that Article 9 prohibits this processing
  by default, nor the explicit-consent exception.

## Where the LLM judge was wrong

- 3B judge: rejected ar-06, which follows Article 14 closely, and accepted the incomplete ar-04 and en-02.
- 7B judge: rejected en-03, although the disputed sentence is in the GDPR (page 17), and accepted the incomplete ar-04
  and en-04.
