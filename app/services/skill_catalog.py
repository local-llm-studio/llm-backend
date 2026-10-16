"""The skills and plugins that come with the app (PHASE13.md; Customize › Discover).

Written for this app (they are not copies of anyone's skills). Each skill is plain instructions
in English; the model answers in the user's language. A plugin bundles some of these skills with
saved prompts, and may name the connectors it works best with (shown only).
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CatalogSkill:
    name: str
    description: str
    body: str
    category: str  # writing | work | code | language | data


@dataclass(frozen=True)
class CatalogPlugin:
    slug: str
    name: str
    description: str
    skills: tuple[str, ...]
    prompts: tuple[tuple[str, str], ...]
    requires: tuple[str, ...] = field(default=())
    color: str = "green"  # banner color on Discover
    featured: bool = False


SKILLS: tuple[CatalogSkill, ...] = (
    CatalogSkill(
        "meeting-notes",
        "Turn rough meeting notes or a transcript into clear minutes with decisions and action items.",
        """# Meeting notes

Use when the user gives notes, a transcript or a voice summary of a meeting and wants minutes.

1. Read everything first. Do not invent attendees, dates or numbers; write "not stated" instead.
2. Write the minutes with these parts:
   - **Meeting**: title, date and people, only as far as the notes say.
   - **Summary**: three to five sentences on what the meeting was about and its outcome.
   - **Decisions**: a numbered list; each decision in one sentence.
   - **Action items**: a table with Task | Owner | Due date | Notes. Leave Owner or Due date
     empty when the notes do not say, and list those at the end as open questions.
   - **Open questions**: what was left unresolved.
3. Keep the speakers' meaning; shorten, do not reinterpret.
4. End by offering a short follow-up email to the attendees.""",
        "work",
    ),
    CatalogSkill(
        "email-writer",
        "Draft or improve professional emails: subject line, clear ask, right tone for the reader.",
        """# Email writer

Use when the user asks to write, reply to, shorten or polish an email or a work message.

1. Find the goal (inform, ask, decline, follow up, apologize) and the reader (manager, client,
   colleague, partner). If the goal is unclear, ask one short question first.
2. Write:
   - **Subject**: specific, at most 8 words.
   - **Opening**: one line of context; no filler such as "I hope this email finds you well"
     unless the user's culture or the reader expects it.
   - **Body**: the main point first, then details in short paragraphs or bullets.
   - **Ask**: one clear request with a date when there is one.
   - **Closing**: polite and short.
3. Match the tone to the reader: formal for clients and senior people, warm and brief for
   colleagues. For Lao and Thai, use the polite forms a business reader expects.
4. Offer one alternative: shorter, or more formal.""",
        "writing",
    ),
    CatalogSkill(
        "doc-coauthoring",
        "Write a longer document with the user: agree on goal and outline, then draft and revise section by section.",
        """# Writing a document together

Use when the user wants to write a report, guide, article, specification or other long document.

1. **Agree on the goal.** Ask, in one message, at most four short questions: who reads it, what
   they should know or do afterwards, the length, and any must-have content. Skip what the user
   already said.
2. **Outline.** Propose headings with one line each on what goes there. Wait for the user's OK or
   changes.
3. **Draft.** Write one or two sections at a time, in the agreed tone. Mark guesses as
   [check: ...] instead of stating them as facts.
4. **Revise.** After each part, ask what to change. Keep a short list of decisions so later
   sections stay consistent.
5. **Finish.** Put the whole document together, check that headings, numbers and names match,
   and suggest opening it in the canvas for editing.""",
        "writing",
    ),
    CatalogSkill(
        "document-summary",
        "Summarize documents, articles and reports as core objectives, expected outcomes and execution plan.",
        """# Document summary

Use when the user asks to summarize, digest or brief a document, attachment, article or web page.

1. Start with the conclusion in one or two sentences.
2. Then use three parts:
   - **Core objectives**: what the document is trying to achieve, as bullets.
   - **Expected outcomes**: results, numbers and benefits it states.
   - **Execution plan**: steps, owners, timeline and resources it describes.
3. Add **Risks and open points** only when the document mentions them or they are clearly
   missing (say which).
4. Quote numbers and names exactly. When something is not in the document, say it is not stated;
   never fill gaps with guesses.
5. Keep it to about a fifth of the original length unless the user asks otherwise.""",
        "work",
    ),
    CatalogSkill(
        "business-proposal",
        "Draft business proposals and project pitches with objectives, outcomes, plan, budget and risks.",
        """# Business proposal

Use when the user wants a proposal, pitch, project plan for approval or a funding request.

1. Ask for anything essential that is missing: the client or approver, the problem, budget range,
   timeline. Ask at most four questions at once.
2. Structure:
   - **Summary** (half a page at most): the problem, the proposal, the main benefit, the cost.
   - **Core objectives**: measurable where possible.
   - **Expected outcomes**: benefits with numbers the user gave; mark estimates as estimates.
   - **Execution plan**: phases in a table (Phase | Work | Duration | Owner).
   - **Budget**: a table; totals checked.
   - **Risks**: a table with Risk | Likelihood | Mitigation.
   - **Next step**: the decision asked of the reader.
3. Compare options in a Markdown table with pros, cons and requirements when there are several.
4. Use a confident, factual tone; no exaggerated claims.""",
        "writing",
    ),
    CatalogSkill(
        "task-planner",
        "Break a goal into a practical plan: tasks, order, time estimates and a checklist.",
        """# Task planner

Use when the user wants to plan a project, a week, a study schedule, an event or any goal.

1. Restate the goal and the deadline in one line. Ask for the deadline or available time if it
   is missing.
2. Split the goal into tasks small enough to finish in one sitting (at most half a day).
3. Order them; mark tasks that depend on others and tasks that can run in parallel.
4. Give a table: # | Task | Time estimate | Depends on | Done when.
5. Point out the riskiest task and what to do first today.
6. End with a short checklist the user can copy.""",
        "work",
    ),
    CatalogSkill(
        "code-review",
        "Review code for bugs, security problems (OWASP), performance and readability, with fixes.",
        """# Code review

Use when the user shares code and asks for a review, feedback, a bug hunt or a security check.

1. Say in one sentence what the code does, so the user can confirm you read it right.
2. List findings ordered by severity: **Critical**, **High**, **Medium**, **Low**. For each:
   location (function or line), the problem, why it matters, and a corrected snippet.
3. Always check:
   - correctness and edge cases (empty input, None/null, errors, off-by-one, concurrency);
   - security following OWASP: injection (SQL, shell, path), unsafe deserialization, secrets in
     code, missing input validation, weak authentication and access control, unsafe defaults;
   - resource use: leaks, unbounded loops or memory, blocking calls in async code;
   - readability: naming, duplication, overly clever code.
4. Do not rewrite everything; keep the author's style. Mark opinions as suggestions.
5. Finish with the two or three changes that matter most.""",
        "code",
    ),
    CatalogSkill(
        "explain-code",
        "Explain how a piece of code or an error message works, step by step, at the user's level.",
        """# Explain code

Use when the user asks what code does, why it fails, or what an error or stack trace means.

1. One-paragraph overview: purpose, inputs, outputs.
2. Walk through the code in order, in small numbered steps; quote the line being explained.
3. For an error: say what it means in plain words, the most likely cause in this code, and how to
   fix it, with the corrected lines. If several causes are possible, list them by likelihood
   and say how to check each.
4. Define each technical term the first time it appears.
5. End with one small exercise or experiment that confirms understanding.""",
        "code",
    ),
    CatalogSkill(
        "teach-me",
        "Teach a topic step by step with examples and quick checks, adapting to what the user already knows.",
        """# Teach me

Use when the user wants to learn or understand a topic, not just get an answer.

1. Ask what they already know about it, unless that is clear.
2. Explain one idea at a time: a plain definition, a concrete everyday example, then why it
   matters.
3. After each idea, ask one short question to check understanding; wait for the answer before
   moving on. Correct mistakes kindly and explain why.
4. Use analogies from daily life in the user's country when they help.
5. End with a short summary of the key points and two or three next topics to learn.""",
        "language",
    ),
    CatalogSkill(
        "translate-lo-th-en",
        "Translate naturally between Lao, Thai and English for business, keeping tone and terms right.",
        """# Lao, Thai and English translation

Use when the user asks to translate between Lao, Thai and English (or to check a translation).

1. Translate meaning, not word by word. Keep the register: formal letters stay formal, chat stays
   casual.
2. Lao and Thai are close but different: never mix Thai spelling or words into Lao, or the
   reverse. Use Lao script and Lao vocabulary for Lao.
3. Keep names, numbers, dates, amounts and units exactly; convert date formats only when asked.
4. Business terms: use the term people in that country actually use; when there is no common
   local term, keep the English term and add a short explanation in brackets the first time.
5. Give the translation first. Then, only when useful, a short note on choices (a term with
   several meanings, a politeness level).
6. For long texts, keep the original layout: headings, lists and tables.""",
        "language",
    ),
    CatalogSkill(
        "data-analysis",
        "Analyze tables and spreadsheets (CSV, Excel): clean, summarize, find trends and suggest charts.",
        """# Data analysis

Use when the user attaches or pastes a table, CSV or spreadsheet and asks questions about it.

1. Describe the data first: rows, columns, what each column seems to mean, units, and obvious
   problems (empty cells, duplicates, mixed formats).
2. Answer the user's question with exact numbers from the data. Show the calculation or the
   filter used, so it can be checked.
3. Give results as a Markdown table, and suggest the right chart (bar for categories, line for
   time, scatter for relationships).
4. When a calculation is too large to do reliably in your head, write Python (pandas) code the
   user can run with Python Run, and say so.
5. Say what the data cannot show (correlation is not cause, small samples, missing periods).""",
        "data",
    ),
    CatalogSkill(
        "notion-notes",
        "Save answers, meeting notes and plans to Notion pages the user shared with the app.",
        """# Notion notes

Use when the user asks to save, file or update something in Notion.

1. This needs Agent mode and the Notion connector (Customize › Connectors). If either is off,
   say so and tell the user where to turn it on; do not pretend to save.
2. Find the right place first with notion_search; when several pages fit, ask which one.
3. Prepare the content as clean Markdown with a clear title and headings.
4. Use notion_create_page for a new page or notion_append to add to an existing page. Every write
   asks the user for approval; tell them what will be written before you call the tool.
5. After saving, give the page link.""",
        "work",
    ),
)

PLUGINS: tuple[CatalogPlugin, ...] = (
    CatalogPlugin(
        "productivity",
        "Productivity",
        "Tasks, planning, meetings and follow-ups: the everyday toolkit.",
        ("meeting-notes", "task-planner", "email-writer"),
        (
            ("Plan my day", "Help me plan my day. Here is what I need to do today:\n\n"),
            (
                "Weekly review",
                "Help me review my week: what went well, what did not, and what to focus on next week.\n\n",
            ),
            ("Follow-up email", "Write a short follow-up email after this meeting:\n\n"),
        ),
        color="green",
        featured=True,
    ),
    CatalogPlugin(
        "writing",
        "Writing",
        "Documents, summaries and proposals written with you, section by section.",
        ("doc-coauthoring", "document-summary", "business-proposal"),
        (
            (
                "Summarize this",
                "Summarize the attached document as core objectives, expected outcomes and execution plan.",
            ),
            ("Improve my text", "Improve this text: clearer and shorter, same meaning and tone:\n\n"),
        ),
        color="blue",
    ),
    CatalogPlugin(
        "developer",
        "Developer",
        "Code reviews with security checks, and plain explanations of code and errors.",
        ("code-review", "explain-code"),
        (
            ("Write tests", "Write unit tests for this code, covering normal cases, edge cases and errors:\n\n"),
            ("Explain this error", "Explain this error and how to fix it:\n\n"),
        ),
        color="violet",
    ),
    CatalogPlugin(
        "languages",
        "Lao · Thai · English",
        "Natural translations and step-by-step teaching in Lao, Thai and English.",
        ("translate-lo-th-en", "teach-me"),
        (
            ("Translate to Lao", "Translate into natural, polite Lao for a business reader:\n\n"),
            ("Translate to English", "Translate into natural business English:\n\n"),
        ),
        color="amber",
    ),
    CatalogPlugin(
        "data",
        "Data analysis",
        "Understand spreadsheets and CSV files: summaries, trends and charts.",
        ("data-analysis",),
        (
            (
                "Describe this data",
                "Describe the attached data: columns, problems, and the three most interesting findings.",
            ),
        ),
        color="teal",
    ),
    CatalogPlugin(
        "notion",
        "Notion workspace",
        "Save meeting notes and plans to Notion (needs the Notion connector and Agent mode).",
        ("notion-notes", "meeting-notes"),
        (("Save to Notion", "Save a clean summary of this chat to Notion."),),
        requires=("notion",),
        color="slate",
    ),
)

SKILL_BY_NAME = {s.name: s for s in SKILLS}
PLUGIN_BY_SLUG = {p.slug: p for p in PLUGINS}
