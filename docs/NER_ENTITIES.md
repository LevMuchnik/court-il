# NER Entity Types Reference

Named Entity Recognition (NER) for Israeli Supreme Court documents in Hebrew. Entities are extracted by an LLM from the full text of court decisions and highlighted in the document viewer.

---

## Entity Type Summary

| Code | Label | Hebrew | Color |
|------|-------|--------|-------|
| `PERSON` | Person | אדם | `#4CAF50` |
| `ORG` | Organization | ארגון | `#2196F3` |
| `COURT` | Court | בית משפט | `#9C27B0` |
| `LAW_REF` | Law Reference | הפניה לחוק | `#FF9800` |
| `CASE_REF` | Case Reference | הפניה לפסיקה | `#F44336` |
| `MONEY` | Monetary Amount | סכום כספי | `#795548` |
| `DATE` | Date | תאריך | `#607D8B` |
| `LOCATION` | Location | מיקום | `#00BCD4` |
| `LEGAL_TERM` | Legal Term | מונח משפטי | `#E91E63` |
| `ROLE` | Legal Role | תפקיד | `#8BC34A` |

---

## Detailed Definitions

### PERSON
**Label:** Person · **Hebrew:** אדם · **Color:** #4CAF50

Names of individuals mentioned in the document. This includes judges presiding over the case, attorneys representing the parties, the parties themselves (appellants, respondents, petitioners), and witnesses. Names are kept in their original language as they appear in the text.

**Examples:** שרה נתניהו, כבוד השופט חנן מלצר, עו"ד יוסי כהן

---

### ORG
**Label:** Organization · **Hebrew:** ארגון · **Color:** #2196F3

Organizations, companies, government bodies, and institutional entities. Covers private corporations, non-governmental organizations, government ministries, regulatory agencies, municipalities, and any other non-person legal entities.

**Examples:** משרד הבריאות, בנק לאומי, עיריית תל אביב, המוסד לביטוח לאומי

---

### COURT
**Label:** Court · **Hebrew:** בית משפט · **Color:** #9C27B0

Names of courts and judicial tribunals referenced in the document. This includes the court issuing the decision as well as lower courts or other tribunals mentioned in the context of appeals, prior proceedings, or cited case law.

**Examples:** בית המשפט העליון, בית המשפט המחוזי בירושלים, בית הדין הארצי לעבודה, בג"ץ

---

### LAW_REF
**Label:** Law Reference · **Hebrew:** הפניה לחוק · **Color:** #FF9800

References to laws, statutes, regulations, ordinances, and other legislative instruments. Includes the name of the law and, when present, specific section or article numbers. Covers both primary legislation (חוקים) and secondary legislation (תקנות), as well as Basic Laws (חוקי יסוד).

**Examples:** חוק העונשין, התשל"ז-1977, סעיף 34 לחוק החוזים, תקנות סדר הדין האזרחי, חוק יסוד: כבוד האדם וחירותו

**Optional metadata:** `law_name`, `section`

---

### CASE_REF
**Label:** Case Reference · **Hebrew:** הפניה לפסיקה · **Color:** #F44336

Citations to other court cases, including the standard Israeli case citation format. These references typically follow the pattern of court abbreviation + case number + year (e.g., בג"ץ 1234/05). Includes references to decisions from all court levels.

**Examples:** בג"ץ 5100/94, ע"א 6821/93, רע"א 4905/98, ע"פ 2831/95

---

### MONEY
**Label:** Monetary Amount · **Hebrew:** סכום כספי · **Color:** #795548

Financial amounts with or without explicit currency. Includes compensation awards, fines, contractual sums, damages, and any other monetary figures mentioned in the document. Captures the full amount expression including currency symbols or words.

**Examples:** 500,000 ₪, 1,000,000 שקלים חדשים, 50,000 דולר

**Optional metadata:** `currency`, `amount`

---

### DATE
**Label:** Date · **Hebrew:** תאריך · **Color:** #607D8B

Dates and time periods referenced in the document. Includes specific calendar dates (in both Hebrew and Gregorian formats), date ranges, and relative time expressions. Covers event dates, filing dates, statutory deadlines, and historical references.

**Examples:** 15.3.2020, כ"ג באדר התש"ף, ביום 1 בינואר 2019, תוך 30 ימים

---

### LOCATION
**Label:** Location · **Hebrew:** מיקום · **Color:** #00BCD4

Geographic locations, addresses, and place names. Includes cities, neighborhoods, streets, regions, and countries. Covers locations where events took place, addresses of parties, and any other geographic references in the text.

**Examples:** תל אביב, רחוב יפו 32 ירושלים, אזור התעשייה חולון, מדינת ישראל

---

### LEGAL_TERM
**Label:** Legal Term · **Hebrew:** מונח משפטי · **Color:** #E91E63

Domain-specific legal terminology and concepts. Covers procedural terms, substantive legal doctrines, causes of action, legal standards, and other specialized vocabulary used in Israeli legal practice. These are terms that carry specific legal meaning beyond their ordinary language usage.

**Examples:** תום לב, רשלנות רפואית, הפרת חוזה, עשיית עושר ולא במשפט, מאזן ההסתברויות, זכות השימוע

---

### ROLE
**Label:** Legal Role · **Hebrew:** תפקיד · **Color:** #8BC34A

Functional roles within the legal proceeding. Identifies the capacity in which individuals participate — as judges, prosecutors, defense attorneys, plaintiffs, defendants, witnesses, experts, or other procedural roles. Captures the role title as written in the document.

**Examples:** שופט, תובע, נתבע, עד, המערער, המשיב, עו"ד, פרקליט המדינה, סנגור

---

## Entity Output Schema

Each extracted entity includes:

| Field | Type | Description |
|-------|------|-------------|
| `entity_type` | string | One of the 10 type codes above |
| `entity_text` | string | Text as it appears in the document (original language) |
| `start_offset` | integer \| null | Character offset from start of document |
| `end_offset` | integer \| null | Character offset (exclusive) from start of document |
| `confidence` | float \| null | Model confidence score (0–1), if available |
| `metadata` | object \| null | Entity-specific attributes (see below) |

### Optional Metadata Attributes

| Attribute | Applicable Types | Description |
|-----------|-----------------|-------------|
| `normalized_name` | PERSON, ORG | Canonical form of the name |
| `role` | PERSON | Role of the person (judge, lawyer, party) |
| `currency` | MONEY | Currency code (ILS, USD, EUR) |
| `amount` | MONEY | Numeric value |
| `law_name` | LAW_REF | Name of the law/statute |
| `section` | LAW_REF | Section or article number |
