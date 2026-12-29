# Documents to download

Save each file in `data/docs/` **with exactly the file name shown**. The evaluation checks citations against these
names. The folder is git-ignored: do not commit the documents.

For web pages, open the link in a browser and use *Save as… > Webpage, HTML only*.

## Privacy law

| Save as | Source | Language |
|---|---|---|
| `law-151-2020-ar.html` | [Full text of Law 151/2020, Ghazy law office](https://ghazylaw.com/personal-data-protection-law/) | Arabic |
| `gdpr-en.pdf` | [GDPR (EU) 2016/679 as adopted, legislation.gov.uk](https://www.legislation.gov.uk/eur/2016/679/pdfs/eur_20160679_adopted_en.pdf) | English |

**About the Egyptian law.** The authoritative text is the Official Gazette, issue 28 bis (e), 15 July 2020. The
[Ministry of Communications PDF](https://mcit.gov.eg/Upcont/Documents/Reports%20and%20Documents_1232021000_Law_No_151_2020_Personal_Data_Protection.pdf)
and the [Manshurat copy](https://manshurat.org/node/66932) are scans with no text layer, so they cannot be searched as
they are. The HTML page above is an unofficial transcription: compare anything you rely on with the Gazette scan.

Some PDFs with the law's name are only articles *about* it. Check that a file contains the numbered articles
(مادة 1 to مادة 49) before you use it as the law.

## WHO fact sheets

| Topic | Save English as | Save Arabic as |
|---|---|---|
| Patient safety: [en](https://www.who.int/news-room/fact-sheets/detail/patient-safety), [ar](https://www.who.int/ar/news-room/fact-sheets/detail/patient-safety) | `who-patient-safety-en.html` | `who-patient-safety-ar.html` |
| Universal health coverage: [en](https://www.who.int/news-room/fact-sheets/detail/universal-health-coverage-%28uhc%29), [ar](https://www.who.int/ar/news-room/fact-sheets/detail/universal-health-coverage-%28uhc%29) | `who-uhc-en.html` | `who-uhc-ar.html` |
| Diabetes: [en](https://www.who.int/news-room/fact-sheets/detail/diabetes), [ar](https://www.who.int/ar/news-room/fact-sheets/detail/diabetes) | `who-diabetes-en.html` | `who-diabetes-ar.html` |
| Hypertension: [en](https://www.who.int/news-room/fact-sheets/detail/hypertension), [ar](https://www.who.int/ar/news-room/fact-sheets/detail/hypertension) | `who-hypertension-en.html` | `who-hypertension-ar.html` |
| Antimicrobial resistance: [en](https://www.who.int/news-room/fact-sheets/detail/antimicrobial-resistance), [ar](https://www.who.int/ar/news-room/fact-sheets/detail/antimicrobial-resistance) | `who-antimicrobial-resistance-en.html` | `who-antimicrobial-resistance-ar.html` |

WHO updates these pages, and the Arabic version can lag behind the English one.

## Check your download

```
python -m evals.run_evals --check
```

This confirms that the passage behind every evaluation question is present. If a page has changed since the questions
were written, it names the question; update the evidence text in `evals/questions.jsonl` after reading the new page.

## Reuse terms

Confirm these yourself before publishing anything beyond short quotes.

- **WHO:** most publications are [CC BY-NC-SA 3.0 IGO](https://www.who.int/about/policies/publishing/copyright):
  non-commercial use, with attribution, and no suggestion that WHO endorses this project.
- **legislation.gov.uk:** see the licence statement in the site footer.
- **Egyptian law:** the text is an official document, but the web page and its layout belong to its publisher. Use it
  locally and do not redistribute it.

## Adding your own documents

Put any `.pdf`, `.html` or `.txt` file in `data/docs/` and run `python -m src.ingest` again.

- **Scanned PDFs** need OCR first, for example with [OCRmyPDF](https://ocrmypdf.readthedocs.io/) and the Tesseract
  Arabic language data: `ocrmypdf -l ara+eng --force-ocr scan.pdf law.pdf`. Proofread the result.
- **TXT files** must be UTF-8. A form feed character marks a page break, and `# Heading` marks a section.
