# Writing style for AI Agents from Scratch

This file is for anyone who writes or edits a chapter. Readers never see it.

## Who we write for
- Developers who know basic Python (variables, functions, lists, dicts, loops).
- No accounting, ERP, machine learning or AI background.
- Many readers speak English as a second language.
- Every chapter will later become a YouTube episode, so each chapter tells one clear story.
- Readers may or may not have read books 1 to 3 (General Ledger, Procure to Pay, E-commerce from
  Scratch). Explain an ERP idea again briefly (one or two sentences) when you need it, and point to
  the book for the full story ("book 1, chapter 8", "book 2", "book 3").

## Language
- Short sentences. One idea per sentence. Aim for 15 words or fewer.
- Common words. "use" not "utilize", "start" not "commence", "show" not "demonstrate".
- Explain every AI, accounting or technical word the first time it appears, in plain words, and put
  the word in **bold** once.
- No idioms or slang. No sarcasm. No hype ("revolutionary", "magic", "game changer").
- Use "we" for things we build together and "you" for the reader's actions.
- Active voice. No em-dashes (use a full stop or a comma).
- Prefer a small table or a list to a long paragraph when comparing things.

## Voice
- Write like a practitioner who knows large ERP systems (Oracle, PeopleSoft, SAP) and has built
  software with language models. Share real-world notes in neutral words ("Many companies...",
  "In a large ERP...").
- NEVER invent personal stories or first-person experience claims ("In my experience", "I once...").
  Stories about Pinecrest Outfitters are fine because the company is clearly sample data.
- Be honest and calm about AI. Agents make mistakes. Say what can go wrong and how we guard against
  it. Never claim a model "understands" or "thinks"; say it "predicts text", "picks a tool",
  "writes an answer".
- The series rule: an agent never posts to the ledger or sends anything by itself. It reads, and it
  proposes. A person approves. Then our own code acts and the step is logged.
- Do not name or rank specific commercial model versions. Talk about "a local model", "a hosted
  model", "a small model", "a larger model". Ollama and the model family name "qwen3" are fine as
  the book's local example. Providers may be named as APIs (Ollama, OpenAI-compatible, Anthropic).

## The stand-in model (very important)
- No language model is used when the book is built. By default every chapter runs with
  `StandInModel`, a rule-based stand-in (src/erp_agents/standin.py). It picks tools by matching
  words, fills arguments with patterns (dates, ids, account numbers, capitalized names), may chain one
  lookup, and writes a mechanical "Here is what I found." answer.
- So: never present stand-in output as if a real model wrote it. When a chapter shows a run, say
  plainly that the book's output comes from the stand-in, and describe what a real model would do
  differently (more natural wording, better choices, sometimes mistakes) in words, without inventing
  a real model's transcript.
- Never write a fake "real model" transcript. If you show what a real model's tool call looks like,
  build it from the actual request format (JSON) and label it as an example of the format.
- Code that would only work with a real model (for example asking it to write a sentence) must still
  run with the stand-in. Design examples so they make sense either way.

## The sample company
- Pinecrest Outfitters, a made-up online outdoor gear store from book 3. NOT a real company.
  Business unit PCO01, USD. Head office Denver. Fulfillment centers DEN (Commerce City, CO) and RNO
  (Sparks, NV).
- In this book Pinecrest also buys stock from suppliers (book 2's module). One ledger for everything.
- `erp_agents.company.build_pinecrest()` builds the company at the end of January 2026 (about 2
  seconds). The book's "today" is Monday 2 February 2026; the month to close is January 2026.
- Staff (made up): Dana Brooks (controller), Luis Ortega (accounts payable clerk), Priya Raman
  (accounts receivable and credit), Sam Whitfield (buyer), Grace Kim (chief financial officer).
- Every time a chapter builds or loads sample data, include this callout (adapt the details):

  ::: {.callout-note title="This is sample data"}
  Pinecrest Outfitters, its customers and suppliers are not real. We generate ... Real ERP data has
  the same shape, so everything you learn here works on real data too.
  :::

- Customer data is personal data. Use ids or clearly fake names and `example.com` emails.

## Code
- Packages: `erp_gl` (book 1), `erp_p2p` (book 2), `erp_o2c` (book 3), all copied unchanged, and
  `erp_agents` (this book).
- Code should look like it was written for a real business problem. Use real ERP names and ids
  (`voucher_id`, `po_id`, `customer_id`, `VCH-260002`, `PO-260003`, `CUS-W006`).
- Keep each code cell short (under ~25 lines). Explain it before or after in plain words.
- Every cell must run top to bottom with `quarto render`, with no network and no API key. Use fixed seeds.
- pandas for tables, matplotlib for charts. Label axes, add a title, money with thousands separators.
- Chart colours: `from erp_agents.charts import use_book_style, INDIGO, AMBER, TEAL, BRICK, MOSS, SKY, GREY, money_axis`
  and call `use_book_style()` once at the top of a chapter that draws charts.
- Every figure gets `#| label: fig-...` and `#| fig-cap:`.
- Do not print huge tables or whole transcripts with hundreds of lines. Use `.head()` or pick rows.

## Math
- LaTeX for every formula: inline `$...$`, display `$$ ... $$`. This book has little math; use it
  only where it helps (token cost, accuracy).
- After a formula, explain each symbol in a short list, then show the same formula in Python.
- Escape a literal dollar sign in prose as `\$` so Quarto does not read it as math.

## Diagrams
- Mermaid (```{mermaid}) for flows, entity diagrams, sequences and state diagrams.
- Start every flowchart with `%%{init: {"flowchart": {"htmlLabels": false}}}%%` on its own first line.
- No HTML tags (<b>, <br>) inside Mermaid labels.

## Chapter shape
1. Title (`# Title {#sec-chNN}`), then a short "In this chapter" list of 3-5 things the reader will learn.
2. A real-world story or problem to start (what happens at Pinecrest).
3. The concept in plain words, with a diagram.
4. Code with sample data.
5. A "Common mistakes" or "In the real world" callout where useful.
6. "Summary" (bullets) and "Try it yourself" (2-4 small exercises).
7. Optional "Words to remember" table (word | meaning).

Length: about 2,000 to 3,500 words of prose per chapter, plus code.
Cross references: `@sec-chNN` for chapters of this book, "book 1, chapter N" etc. for the others.
